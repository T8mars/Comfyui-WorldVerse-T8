"""Single-frame CPU SPZ preview. Project ellipses in batches and composite in depth order."""

from __future__ import annotations
import numpy as np

# Limit temporary arrays independently of the point count and projected footprint.
POINT_BATCH = 131072
PIXEL_BATCH = 524288


def _rotations(packed, version):
    if version == 2:
        xyz = packed.astype(np.float32) / 127.5 - 1
        w = np.sqrt(np.maximum(0, 1 - np.square(xyz).sum(1)))
        x, y, z = xyz.T
    else:
        # Smallest-three packing. The highest two bits select the omitted component.
        encoded = np.ascontiguousarray(packed).view("<u4").ravel()
        largest = encoded >> 30
        shift = np.zeros(len(packed), dtype=np.uint32)
        q = np.zeros((len(packed), 4), dtype=np.float32)
        for j in (3, 2, 1, 0):
            piece = encoded >> shift
            v = (piece & 511).astype(np.float32) * (0.70710678118655 / 511.0)
            v[(piece & 512) != 0] *= -1
            valid = largest != j
            q[:, j] = np.where(valid, v, 0)
            shift += valid.astype(np.uint32) * 10
        q[np.arange(len(q)), largest] = np.sqrt(np.maximum(0, 1 - np.square(q).sum(1)))
        x, y, z, w = q.T
    k = 2 / np.maximum(1e-8, x * x + y * y + z * z + w * w)
    result = np.empty((len(packed), 3, 3), dtype=np.float32)
    result[:, 0, 0] = 1 - k * (y * y + z * z)
    result[:, 0, 1] = k * (x * y - z * w)
    result[:, 0, 2] = k * (x * z + y * w)
    result[:, 1, 0] = k * (x * y + z * w)
    result[:, 1, 1] = 1 - k * (x * x + z * z)
    result[:, 1, 2] = k * (y * z - x * w)
    result[:, 2, 0] = k * (x * z - y * w)
    result[:, 2, 1] = k * (y * z + x * w)
    result[:, 2, 2] = 1 - k * (x * x + y * y)
    return result


def _sh_basis(ray, degree):
    x, y, z = ray.T
    yield -0.488602512 * y
    yield 0.488602512 * z
    yield -0.488602512 * x
    if degree < 2:
        return
    yield 1.09254843 * x * y
    yield -1.09254843 * y * z
    yield 0.315391565 * (3 * z * z - 1)
    yield -1.09254843 * x * z
    yield 0.546274215 * (x * x - y * y)
    if degree < 3:
        return
    yield -0.59004359 * y * (3 * x * x - y * y)
    yield 2.89061144 * x * y * z
    yield -0.4570458 * y * (5 * z * z - 1)
    yield 0.37317633 * z * (5 * z * z - 3)
    yield -0.4570458 * x * (5 * z * z - 1)
    yield 1.44530572 * z * (x * x - y * y)
    yield -0.59004359 * x * (x * x - 3 * y * y)


def _project(cloud, raw, view, lens, w, h, block):
    n = cloud["n"]
    degree, version = cloud["degree"], cloud["version"]
    rot_bytes = 3 if version == 2 else 4
    positions = raw[: 9 * n].reshape(n, 3, 3)[block].astype(np.int32)
    xyz = positions[..., 0] | (positions[..., 1] << 8) | (positions[..., 2] << 16)
    xyz = ((xyz ^ 0x800000) - 0x800000).astype(np.float32) / np.float32(1 << cloud["bits"])
    coords = np.einsum("nj,ij->ni", xyz, view[:3, :3]) + view[:3, 3]
    alpha = raw[9 * n : 10 * n][block]
    valid = (coords[:, 2] > 0.01) & (coords[:, 2] < 1e10) & (alpha > 0)
    ids = np.flatnonzero(valid) + block.start
    if not len(ids):
        return None
    coords = coords[valid]
    a = alpha[valid].astype(np.float32) / 255
    x, y, z = coords.T
    fx, fy, cx, cy = lens[0, 0], lens[1, 1], lens[0, 2], lens[1, 2]
    iz = 1 / z
    u, v = fx * x * iz + cx, fy * y * iz + cy
    tx = np.clip(x * iz, -(cx + w * 0.15) / fx, (w - cx + w * 0.15) / fx)
    ty = np.clip(y * iz, -(cy + h * 0.15) / fy, (h - cy + h * 0.15) / fy)
    packed = raw[16 * n : (16 + rot_bytes) * n].reshape(n, rot_bytes)[ids]
    axes = np.einsum("ij,njk->nik", view[:3, :3], _rotations(packed, version))
    sigma = np.exp(raw[13 * n : 16 * n].reshape(n, 3)[ids].astype(np.float32) * 0.0625 - 10)
    dx = sigma * (fx * iz)[:, None] * (axes[:, 0] - tx[:, None] * axes[:, 2])
    dy = sigma * (fy * iz)[:, None] * (axes[:, 1] - ty[:, None] * axes[:, 2])
    xx = 0.3 + np.square(dx).sum(1)
    yy = 0.3 + np.square(dy).sum(1)
    xy = (dx * dy).sum(1)
    det = xx * yy - xy * xy
    limit = 2 * np.log(np.maximum(a * 255, 1))
    # Enumerate just the pixels whose centers could lie inside the support ellipse.
    wx, wy = np.sqrt(limit * xx), np.sqrt(limit * yy)
    left = np.maximum(0, np.ceil(u - wx - 0.5001))
    top = np.maximum(0, np.ceil(v - wy - 0.5001))
    right = np.minimum(w, 1 + np.floor(u + wx - 0.4999))
    bottom = np.minimum(h, 1 + np.floor(v + wy - 0.4999))
    visible = (det > 1e-10) & (right > left) & (bottom > top)
    if not np.any(visible):
        return None
    ids = ids[visible]
    rgb = raw[10 * n : 13 * n].reshape(n, 3)[ids].astype(np.float32)
    rgb = 0.5 + 0.28209479177 * ((rgb / 255) - 0.5) / 0.15
    if degree:
        dim = (degree + 1) ** 2 - 1
        coeff = raw[(16 + rot_bytes) * n :].reshape(n, dim, 3)[ids]
        ray = np.einsum("nj,ji->ni", coords[visible], view[:3, :3])
        ray /= np.maximum(np.linalg.norm(coords[visible], axis=1, keepdims=True), 1e-10)
        for j, basis in enumerate(_sh_basis(ray, degree)):
            rgb += basis[:, None] * (coeff[:, j].astype(np.float32) - 128) / 128
    inv = 1 / det[visible]
    rows = np.column_stack(
        (
            u[visible],
            v[visible],
            z[visible],
            a[visible],
            yy[visible] * inv,
            -xy[visible] * inv,
            xx[visible] * inv,
            limit[visible],
            np.maximum(rgb, 0),
        )
    ).astype(np.float32, copy=False)
    bounds = np.column_stack((left[visible], top[visible], right[visible], bottom[visible]))
    return rows, bounds.astype(np.int32)


def _blend(data, which, px, py, out, trans, width):
    index = py * width + px
    pending = trans[index] > 1e-4
    if not pending.any():
        return
    index, which = index[pending], which[pending]
    x = px[pending].astype(np.float32) + 0.5 - data[which, 0]
    y = py[pending].astype(np.float32) + 0.5 - data[which, 1]
    power = x * x * data[which, 4] + 2 * x * y * data[which, 5] + y * y * data[which, 6]
    opacity = np.minimum(0.999, data[which, 3] * np.exp(-np.maximum(0, power) * 0.5))
    mask = (power >= 0) & (power <= data[which, 7]) & (opacity >= 1 / 255)
    if not mask.any():
        return
    index = index[mask]
    order = np.argsort(index, kind="stable")
    index, which = index[order], which[mask][order]
    opacity = opacity[mask][order].astype(np.float64)
    # A stable sort keeps samples front to back inside each pixel. Compute
    # exclusive transmission as a segmented sum of logs to avoid underflow.
    start = np.r_[0, 1 + np.flatnonzero(index[:-1] != index[1:])]
    pixels = index[start]
    counts = np.diff(np.r_[start, len(index)])
    sums = np.empty(len(index), np.float64)
    sums[0] = 0
    np.cumsum(np.log1p(-opacity[:-1]), out=sums[1:])
    before = trans[index] * np.exp(sums - np.repeat(sums[start], counts))
    weight = np.where(before > 1e-4, before * opacity, 0.0)
    trans[pixels] -= np.add.reduceat(weight, start)
    for target, col in enumerate((8, 9, 10, 2)):
        out[pixels, target] += np.add.reduceat(data[which, col] * weight, start)


def render(cloud, pose, intrinsics, height, width, check=lambda: None):
    """Return float32 RGB, expected Z, and opacity. One CPU frame, no CUDA context."""
    if not (0 < height <= 16384 and 0 < width <= 16384 and height * width <= 16777216):
        raise ValueError("CPU 几何预览画幅过大，请先降低预览尺寸")
    k = np.asarray(intrinsics, dtype=np.float32)
    c = np.asarray(pose, dtype=np.float32)
    if (
        c.shape != (4, 4)
        or k.shape != (3, 3)
        or not np.isfinite(c).all()
        or not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
    ):
        raise ValueError("SPZ 相机矩阵无效")
    view = np.linalg.inv(c.astype(np.float64)).astype(np.float32)
    raw = cloud["spz_bytes"].numpy()
    groups = []
    n = cloud["n"]
    for begin in range(0, n, POINT_BATCH):
        check()
        group = _project(cloud, raw, view, k, width, height, slice(begin, min(n, begin + POINT_BATCH)))
        if group is not None:
            groups.append(group)
    pixels = width * height
    output = np.zeros((pixels, 5), dtype=np.float32)
    if not groups:
        return output.reshape(height, width, 5)
    data = np.concatenate([g[0] for g in groups])
    bounds = np.concatenate([g[1] for g in groups])
    del groups
    order = np.argsort(data[:, 2], kind="stable")
    trans = np.ones(pixels, dtype=np.float64)
    # Stream bounded spans even when one foreground splat covers the entire frame.
    budget = 0
    for begin in range(0, len(order), 65536):
        check()
        ids = order[begin : begin + 65536]
        x0, y0, x1, y1 = bounds[ids].T
        widths = x1 - x0
        ends = np.cumsum(widths * (y1 - y0), dtype=np.int64)
        total = int(ends[-1])
        budget += total
        if budget > 1200000000:
            raise ValueError("SPZ 覆盖范围过大，请降低预览分辨率或改用 CUDA")
        starts = np.r_[0, ends[:-1]]
        for offset in range(0, total, PIXEL_BATCH):
            check()
            stop = min(total, offset + PIXEL_BATCH)
            first = int(np.searchsorted(ends, offset, side="right"))
            last = int(np.searchsorted(ends, stop - 1, side="right")) + 1
            sizes = np.minimum(ends[first:last], stop) - np.maximum(starts[first:last], offset)
            chunk = np.repeat(np.arange(first, last, dtype=np.int32), sizes)
            flat = np.arange(offset, stop, dtype=np.int64) - starts[chunk]
            dy, dx = np.divmod(flat.astype(np.int32), widths[chunk])
            _blend(data, ids[chunk], x0[chunk] + dx, y0[chunk] + dy, output, trans, width)
    np.clip(output[:, :3], 0, 1, out=output[:, :3])
    output[:, 4] = np.clip(1 - trans, 0, 1)
    output[:, 3] /= np.maximum(output[:, 4], 1e-8)
    return output.reshape(height, width, 5)
