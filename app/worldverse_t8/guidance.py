"""Geometry utilities. Never write inside the source scene."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from .common import commit_file
from .preview import coverage_image
from .camera import crop_transform


def overlay(scene, path, index, device=None, size=None, *, check=lambda: None):
    """RGB, expected camera Z, opacity, heat map, retained coverage."""
    scene.validate_path(path)
    if not 0 <= index < len(path):
        raise ValueError("所选帧超过轨迹")
    if scene.kind == "camera_only":
        raise ValueError("请先添加单图深度或载入 SPZ、rendering.npy 场景")
    render, masks = scene.arrays(path)
    mask = masks[index] if masks is not None else None
    if scene.depth is not None:
        from .depth import Projection

        frame = Projection(scene, path, size)[index]
        if mask is not None and size and size != scene.size:
            resize, box, _ = crop_transform(scene.size, size)
            mask = np.asarray(
                Image.fromarray(mask[:, :, 0]).resize(resize, Image.Resampling.NEAREST).crop(box)
            )[:, :, None]
    elif render is not None:
        frame = render[index]
    else:
        import torch
        from .splat import project_frames, read_cloud

        dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        if dev.type != "cuda":
            dev = torch.device("cpu")
        size = size or scene.size
        _, box, T = crop_transform(scene.size, size)
        if mask is not None and size != scene.size:
            mask = np.asarray(
                Image.fromarray(mask[:, :, 0])
                .resize(crop_transform(scene.size, size)[0], Image.Resampling.NEAREST)
                .crop(box)
            )[:, :, None]
        with torch.inference_mode():
            check()
            cloud = read_cloud(scene.gaussian, dev)
            data = project_frames(
                cloud,
                torch.tensor(path.poses[None, index : index + 1], device=dev),
                torch.tensor(T @ path.intrinsics[None, index : index + 1], device=dev),
                size[1],
                size[0],
                check=check,
            )
            frame = torch.cat([data[k][0, 0] for k in ("rgb", "depth", "alpha")], dim=-1).cpu().numpy()
    valid = (frame[:, :, 3] > 0) & (frame[:, :, 4] > 0.5)
    if mask is not None:
        valid &= mask[:, :, 0].astype(bool)
    return frame, coverage_image(frame, mask), float(valid.mean())


def make_mask(scene, path, destination, provider, *, check=lambda: None):
    """Provider returns one keep map per frame, in source coordinates."""
    scene.validate_path(path)
    if scene.kind == "camera_only":
        raise ValueError("只有带几何引导的场景支持遮罩")
    if scene.render and len(path) != len(scene.original_path):
        raise ValueError("请先为完整预渲染轨迹编辑遮罩，再按需截取")
    out = Path(destination)
    out.parent.mkdir(exist_ok=True, parents=True)
    w, h = scene.size
    if out.exists():
        raise FileExistsError("保留原遮罩，请选择新文件名")
    if shutil.disk_usage(out.parent).free < len(path) * w * h + 10 * 1024**2:
        raise OSError("没有足够的磁盘空间保存遮罩")
    tmp = out.with_name("." + out.name + ".partial")
    try:
        arr = np.lib.format.open_memmap(tmp, mode="w+", shape=(len(path), h, w, 1), dtype=np.uint8)
        try:
            for i in range(len(path)):
                check()
                keep = np.asarray(provider(i))
                if keep.shape != (h, w) or not np.isfinite(keep).all():
                    raise ValueError(f"遮罩尺寸需要为 {w}×{h} 且数值为有限数")
                arr[i, :, :, 0] = keep >= 0.5
            arr.flush()
        finally:
            del arr
        commit_file(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return replace(scene, mask=out, original_path=path)
