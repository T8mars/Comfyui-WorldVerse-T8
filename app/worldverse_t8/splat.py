"""SPZ 2/3 reader and local EWA splatting. Optical Z is normalized by opacity."""

from __future__ import annotations

import gzip
import struct

import torch
from .cuda_runtime import kernel

MAGIC = 1347635022
MAX_POINTS = 16000000


def spz_header(src):
    raw = src.read(16)
    if len(raw) != 16:
        raise ValueError("SPZ 文件头损坏")
    magic, version, n, degree, bits, flags, reserved = struct.unpack("<III4B", raw)
    if magic != MAGIC or version not in (2, 3):
        raise ValueError("本地渲染器支持 gzip SPZ v2 或 v3。其他格式请先转换或提供 rendering.npy")
    if not 1 <= n <= MAX_POINTS or not 0 <= degree <= 3 or bits > 24 or flags & ~1 or reserved:
        raise ValueError("SPZ 数据异常或不支持的扩展标记")
    return version, n, degree, bits


def read_cloud(path, device):
    # Keep the original compact arrays resident and unpack only visible splats.
    with gzip.open(path, "rb") as f:
        ver, n, degree, bits = spz_header(f)
        stride = 16 + (3 if ver == 2 else 4) + 3 * ((degree + 1) ** 2 - 1)
        total = stride * n
        if total > 1024**3:
            raise ValueError("解压后 SPZ 过大，请使用预渲染场景")
        data = bytearray(total)
        if f.readinto(data) != total or f.read(1):
            raise ValueError("SPZ 数据长度与文件头不符")
    array = torch.frombuffer(data, dtype=torch.uint8).to(device=device)
    return {"spz_bytes": array, "version": ver, "n": n, "degree": degree, "bits": bits, "native_t8": True}


def _frame(cloud, view, k, height, width):
    n = cloud["n"]
    raw = cloud["spz_bytes"]
    dev = raw.device
    kernels = kernel("splat", dev)
    count = width * height
    if not 0 < count <= 67108864 or width > 16384 or height > 16384:
        raise ValueError("SPZ 投影画幅超限")
    tiles = ((width + 15) // 16) * ((height + 15) // 16)
    view = view.contiguous().float()
    k = k.contiguous().float()
    if view.shape != (4, 4) or k.shape != (3, 3):
        raise ValueError("SPZ 相机矩阵无效")
    projected = torch.empty((n, 12), dtype=torch.float32, device=dev)
    bounds = torch.empty((n, 4), dtype=torch.int16, device=dev)
    counts = torch.empty(n, dtype=torch.int32, device=dev)
    kernels.run(
        "project",
        n,
        raw,
        n,
        cloud["version"],
        cloud["degree"],
        cloud["bits"],
        view,
        k,
        width,
        height,
        projected,
        bounds,
        counts,
    )
    offsets = counts.cumsum(0, dtype=torch.int64)
    length = int(offsets[-1].item())
    del counts
    if length == 0:
        return torch.zeros((height, width, 5), dtype=torch.float32, device=dev)
    if length > 100000000:
        raise ValueError("单帧 SPZ 覆盖枚举超出内存保护范围，请降低分辨率或检查尺度")
    keys = torch.empty(length, device=dev, dtype=torch.int64)
    ids = torch.empty(length, device=dev, dtype=torch.int32)
    kernels.run("enumerate_tiles", n, projected, bounds, offsets, n, width, keys, ids)
    del offsets, bounds
    sorted_keys, order = torch.sort(keys)
    del keys
    ordered = ids[order]
    del ids, order
    ranges = torch.zeros((tiles, 2), device=dev, dtype=torch.int32)
    kernels.run("intervals", length, sorted_keys, length, ranges)
    del sorted_keys
    result = torch.empty((height, width, 5), device=dev, dtype=torch.float32)
    kernels.run("composite", tiles * 256, projected, ranges, ordered, width, height, result)
    return result


def project_frames(cloud, poses, intrinsics, height, width, *, check=lambda: None):
    if tuple(poses.shape[:1]) != (1,) or poses.ndim != 4 or intrinsics.shape[:2] != poses.shape[:2]:
        raise ValueError("SPZ 渲染要求相机批次为 1，内外参逐帧对应")
    dev = cloud["spz_bytes"].device
    if dev.type == "cpu":
        from .splat_cpu import render

        if poses.shape[1] != 1:
            raise ValueError("CPU 预览每次只投影一个机位")
        frame = render(
            cloud,
            poses[0, 0].detach().float().cpu().numpy(),
            intrinsics[0, 0].detach().float().cpu().numpy(),
            int(height),
            int(width),
            check,
        )
        stacked = torch.from_numpy(frame)[None, None]
        return {"rgb": stacked[..., :3], "depth": stacked[..., 3:4], "alpha": stacked[..., 4:5]}
    with torch.cuda.device(dev), torch.inference_mode():
        cameras = poses[0].to(device=dev, dtype=torch.float32)
        k = intrinsics[0].to(device=dev, dtype=torch.float32)
        views = torch.linalg.inv(cameras)
        results = [_frame(cloud, v, m, int(height), int(width)) for v, m in zip(views, k)]
        stacked = torch.stack(results)[None]
    return {"rgb": stacked[..., :3], "depth": stacked[..., 3:4], "alpha": stacked[..., 4:5]}
