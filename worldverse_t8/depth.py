"""Optional offline monocular depth and calibrated RGB-D novel-view conditioning.

Only the compact anchor depth travels with a shot. Reprojecting each requested
window keeps camera editing cheap and avoids a five-channel movie on disk.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .camera import crop_transform
from .common import sha256

DEPTH_DIR = "Depth-Anything-V2-Small-hf"
DEPTH_REVISION = "5426e4f0f36572d16453bbda7a8389317b1bef99"
DEPTH_FILES = {
    "config.json": "c56698d3643dde1f83ea2212759e6b31a22b8f827246a36dd007ee8a22b3ff75",
    "preprocessor_config.json": "d41175c0d889477ca8fc67191e540faef14baf6275157b3fdecf78469e6bbf84",
    "model.safetensors": "3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70",
    "README.md": "319566441daaac0c5ed83e75a8fd19bae0863f3275e23f147c06fe0906edf6fb",
}


def depth_location(roots):
    for base in roots:
        if not base:
            continue
        base = Path(base).expanduser().resolve()
        candidates = [base / DEPTH_DIR, base.parent / DEPTH_DIR, base]
        if base.is_dir():
            candidates.extend(k.parent / DEPTH_DIR for k in sorted(base.glob("*/t8_compact.json")))
        for candidate in candidates:
            if all((candidate / name).is_file() for name in DEPTH_FILES if name != "README.md"):
                return candidate
    raise FileNotFoundError(
        f"找不到估深模型。请把 {DEPTH_DIR} 放在 WorldVerse-AR 旁边，或改用自己的灰度深度图"
    )


def predict_inverse(image, roots, *, device="cpu", check=lambda: None):
    """Use only Transformers' built-in Depth Anything implementation and safetensors."""
    folder = depth_location(roots)
    for name, expected in DEPTH_FILES.items():
        check()
        if name != "README.md" and sha256(folder / name) != expected:
            raise ValueError(f"估深模型的 {name} 与已验证版本不符，请检查 {folder}")
    import torch
    from transformers import DPTImageProcessor, DepthAnythingForDepthEstimation

    local = {"local_files_only": True}
    with torch.inference_mode():
        processor = DPTImageProcessor.from_pretrained(str(folder), **local)
        model = (
            DepthAnythingForDepthEstimation.from_pretrained(str(folder), **local, use_safetensors=True)
            .eval()
            .to(device)
        )
        check()
        # Keep unusual panoramas from creating unbounded transformer sequences.
        ratio = max(image.size) / min(image.size)
        short = max(28, min(518, round(1120 / ratio / 14) * 14))
        batch = processor(images=image, return_tensors="pt", size={"height": short, "width": short})
        prediction = model(pixel_values=batch["pixel_values"].to(device)).predicted_depth
        check()
        field = (
            torch.nn.functional.interpolate(
                prediction[:, None].float(), size=image.size[::-1], mode="bicubic", align_corners=False
            )[0, 0]
            .cpu()
            .numpy()
        )
        return field.copy()


def depth_file(path):
    with Image.open(path) as photo:
        image = ImageOps.exif_transpose(photo)
        if image.mode not in ("F", "I", "I;16", "I;16B", "I;16L", "L"):
            image = image.convert("L")
        return np.array(image, dtype=np.float32)


def calibrate(scene, disparity, median=3.0, strength=1.0, invert=False, source="external"):
    """Map relative inverse depth to positive Z in the source camera, not metric depth."""
    if scene.render or scene.gaussian or scene.mask or len(scene.images) != 1:
        raise ValueError("估深仅适用于单张参考图。已有几何或遮罩时请先移除引导")
    if not 0.01 <= median <= 10000 or not 0 <= strength <= 2.0:
        raise ValueError("深度中距应为 0.01–10000，层次强度应为 0–2")
    src = np.asarray(disparity, dtype=np.float32)
    if src.ndim != 2 or min(src.shape) < 2 or not np.isfinite(src).all():
        raise ValueError("请使用有效的二维灰度深度图")
    if abs((src.shape[1] / src.shape[0]) / (scene.size[0] / scene.size[1]) - 1) > 0.01:
        raise ValueError("深度图应与首图同构图、同宽高比")
    if src.shape != scene.size[::-1]:
        src = np.asarray(Image.fromarray(src).resize(scene.size, Image.Resampling.BILINEAR))
    if invert:
        src = -src
    low, mid, hi = np.percentile(src[:: max(1, len(src) // 720)], (2, 50, 98))
    # NumPy 2 promotes a float32 image to float64 for the scalar returned by
    # percentile, while 1.x kept float32. Keep the two hosts bit-consistent.
    relative = np.clip((src - np.float32(mid)) / np.float32(max(hi - low, 1e-6)), -1, 1)
    denominator = np.float32(1) + relative * np.float32(1.45) * np.float32(strength)
    z = np.float32(median) / np.clip(denominator, np.float32(0.28), np.float32(3.8))
    return replace(
        scene, depth=z, depth_source=source, depth_params=(float(median), float(strength), bool(invert))
    )


def depth_preview(scene):
    if scene.depth is None:
        raise ValueError("请先建立单图深度引导")
    near = 1.0 / scene.depth
    v = np.clip((near - near.min()) / max(1e-6, float(np.ptp(near))), 0, 1)
    return Image.fromarray(np.rint(v * 255).astype(np.uint8)).convert("RGB")


def rgbd_scene(
    scene, roots=(), *, field=None, median=3.0, strength=1.0, invert=False, device="cpu", check=lambda: None
):
    if scene.render or scene.gaussian or scene.mask or len(scene.images) != 1:
        raise ValueError("请使用一张独立首图，已有几何或遮罩时请先移除引导")
    source = "external"
    if field is None:
        field = predict_inverse(scene.image, roots, device=device, check=check)
        source = DEPTH_DIR + "@" + DEPTH_REVISION
    check()
    return calibrate(scene, field, median, strength, invert, source)


class Projection:
    """Just-in-time five-channel guide. Bilinear forward splat with a two-pass Z buffer.

    Never fill a disocclusion by copying the closest edge. Leave zero alpha and Z
    there for the autoregressive model. Pixel centers use the upstream +0.5 convention.
    """

    def __init__(self, scene, path, size=None):
        scene.validate_path(path)
        if scene.depth is None:
            raise ValueError("场景缺少深度图")
        size = size or scene.size
        w, h = size
        image, z = scene.image, scene.depth
        self.poses = path.poses
        self.anchor = scene.poses[scene.anchor]
        self.shape = (len(path), h, w, 5)
        self.K = path.intrinsics
        k0 = scene.intrinsics[scene.anchor]
        if size != scene.size:
            resize, box, transform = crop_transform(scene.size, size)
            image = image.resize(resize, Image.Resampling.BILINEAR).crop(box)
            z = np.asarray(Image.fromarray(z).resize(resize, Image.Resampling.BILINEAR).crop(box))
            self.K = transform @ self.K
            k0 = transform @ k0
        self.rgb = (np.asarray(image, dtype=np.float32) / 255).reshape(-1, 3)
        self.z = z.reshape(-1)
        self.x = ((np.arange(w, dtype=np.float32) + 0.5 - k0[0, 2]) / k0[0, 0] * z).reshape(-1)
        self.y = ((np.arange(h, dtype=np.float32)[:, None] + 0.5 - k0[1, 2]) / k0[1, 1] * z).reshape(-1)

    def __getitem__(self, indices):
        if isinstance(indices, (int, np.integer)):
            return self.frame(int(indices))
        if isinstance(indices, slice):
            indices = range(*indices.indices(self.shape[0]))
        out = np.empty((len(indices), *self.shape[1:]), dtype=np.float32)
        for i, j in enumerate(indices):
            out[i] = self.frame(int(j))
        return out

    def frame(self, i):
        _, h, w, _ = self.shape
        if not 0 <= i < self.shape[0]:
            raise IndexError(i)
        out = np.zeros((w * h, 5), np.float32)
        if i == 0 or (np.array_equal(self.poses[i], self.anchor) and np.array_equal(self.K[i], self.K[0])):
            out[:, :3] = self.rgb
            out[:, 3] = self.z
            out[:, 4] = 1
            return out.reshape(h, w, 5)
        # target-space point = R_target^T (R_anchor point + t_anchor - t_target)
        target = self.poses[i]
        R = target[:3, :3].T @ self.anchor[:3, :3]
        t = target[:3, :3].T @ (self.anchor[:3, 3] - target[:3, 3])

        def coord(j):
            return R[j, 0] * self.x + R[j, 1] * self.y + R[j, 2] * self.z + t[j]

        k = self.K[i]
        z = coord(2)
        inv = 1.0 / np.maximum(z, 1e-5)
        x = k[0, 0] * coord(0) * inv + k[0, 2] - 0.5
        y = k[1, 1] * coord(1) * inv + k[1, 2] - 0.5
        valid = (z > 1e-5) & (x > -1) & (x < w) & (y > -1) & (y < h)
        src = np.flatnonzero(valid)
        if not len(src):
            return out.reshape(h, w, 5)
        x, y = x[src], y[src]
        ix, iy = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
        dx, dy = x - ix.astype(np.float32), y - iy.astype(np.float32)
        buffer = np.full(w * h, np.inf, np.float32)

        def neighbors():
            for u, wx in ((ix, 1 - dx), (ix + 1, dx)):
                for v, wy in ((iy, 1 - dy), (iy + 1, dy)):
                    weight = wx * wy
                    use = (weight > 0.002) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
                    yield v[use] * w + u[use], src[use], weight[use]

        for dst, p, _ in neighbors():
            np.minimum.at(buffer, dst, z[p])
        for dst, p, weight in neighbors():
            visible = z[p] <= buffer[dst] * 1.035
            p, dst, weight = p[visible], dst[visible], weight[visible]
            for c in range(3):
                out[:, c] += np.bincount(dst, weights=weight * self.rgb[p, c], minlength=w * h)
            out[:, 3] += np.bincount(dst, weights=weight * z[p], minlength=w * h)
            out[:, 4] += np.bincount(dst, weights=weight, minlength=w * h)
        out[:, :4] /= np.maximum(out[:, 4:], 1e-6)
        np.clip(out[:, :3], 0, 1, out=out[:, :3])
        # Use an alpha dead zone only at poorly sampled edges.
        out[:, 4] = np.minimum(1, out[:, 4] * 1.65)
        out[out[:, 4] < 0.06] = 0
        return out.reshape(h, w, 5)
