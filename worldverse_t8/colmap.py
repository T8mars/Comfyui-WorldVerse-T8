"""Import undistorted COLMAP PINHOLE/SIMPLE_PINHOLE poses from an existing reconstruction.
No photogrammetry engine or camera fitting is performed. Paths are sorted by image name.
"""

from __future__ import annotations
from pathlib import Path
import struct, re
import numpy as np
from PIL import Image
from .camera import CameraPath, MAX_FRAMES
from .common import safe_child
from .scene import Scene


def _intrinsics(model, w, h, params):
    if model in ("PINHOLE", 1) and len(params) == 4:
        fx, fy, cx, cy = params
    elif model in ("SIMPLE_PINHOLE", 0) and len(params) == 3:
        fx, cx, cy = params
        fy = fx
    else:
        raise ValueError("需要去畸变的 PINHOLE 或 SIMPLE_PINHOLE 模型，请先在 COLMAP 执行 image_undistorter")
    return (w, h), np.asarray([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)


def _camera(q, t):
    q = np.asarray(q, dtype=float)
    if not np.isfinite(q).all() or np.linalg.norm(q) < 1e-7:
        raise ValueError("COLMAP 旋转四元数无效")
    w, x, y, z = q / np.linalg.norm(q)
    r = np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * x * x - 2 * z * z, 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * x * x - 2 * y * y],
        ]
    )
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = r.T
    pose[:3, 3] = -r.T @ np.asarray(t)
    return pose


def _text(root):
    cams = {}
    with safe_child(root, "cameras.txt").open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip() and not line.strip().startswith("#"):
                cid, kind, w, h, *params = line.split()
                cams[int(cid)] = _intrinsics(kind, int(w), int(h), list(map(float, params)))
    records = []
    with safe_child(root, "images.txt").open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip() and not line.strip().startswith("#"):
                fields = line.strip().split(maxsplit=9)
                if len(fields) != 10:
                    raise ValueError("images.txt 不是标准双行记录")
                matrix = _camera(list(map(float, fields[1:5])), list(map(float, fields[5:8])))
                records.append((fields[-1], matrix, cams[int(fields[8])]))
                if len(records) > MAX_FRAMES:
                    raise ValueError("标定图数量超出上限")
                next(f, None)
    return records


def _binary(root):
    def numbers(f, layout):
        fmt = "<" + layout
        payload = f.read(struct.calcsize(fmt))
        if len(payload) != struct.calcsize(fmt):
            raise ValueError("COLMAP 二进制文件长度异常")
        return struct.unpack(fmt, payload)

    cams = {}
    with safe_child(root, "cameras.bin").open("rb") as f:
        (count,) = numbers(f, "Q")
        if not 1 <= count <= 100000:
            raise ValueError("COLMAP 相机数量异常")
        for i in range(count):
            cid, kind, w, h = numbers(f, "IiQQ")
            if kind not in (0, 1):
                raise ValueError("请先导出去畸变后的 COLMAP 针孔模型")
            cams[cid] = _intrinsics(kind, w, h, numbers(f, "3d" if kind == 0 else "4d"))
    records = []
    path = safe_child(root, "images.bin")
    with path.open("rb") as f:
        (count,) = numbers(f, "Q")
        if not 1 <= count <= MAX_FRAMES:
            raise ValueError("标定图数量异常")
        for i in range(count):
            fields = numbers(f, "I7dI")
            name = bytearray()
            while len(name) <= 4096:
                ch = f.read(1)
                if ch == b"\0":
                    break
                if not ch:
                    raise ValueError("缺少图像名")
                name.extend(ch)
            else:
                raise ValueError("图像路径过长")
            records.append((name.decode("utf8"), _camera(fields[1:5], fields[5:8]), cams[fields[8]]))
            (points,) = numbers(f, "Q")
            if points * 24 > path.stat().st_size - f.tell():
                raise ValueError("无效的 COLMAP 特征点数量")
            f.seek(24 * points, 1)
    return records


def load_colmap(folder, references=4, check=lambda: None):
    root = Path(folder).resolve()
    if not 1 <= references <= 48:
        raise ValueError("参考图数量应为 1–48")
    photos = safe_child(root, "images")
    model = next(
        (
            p
            for p in (
                safe_child(root, "sparse/0", must_exist=False),
                safe_child(root, "sparse", must_exist=False),
                root,
            )
            if (p / "images.bin").is_file() or (p / "images.txt").is_file()
        ),
        None,
    )
    if not model:
        raise ValueError("请打开包含 images 图片和 sparse/0、sparse 或根目录相机文件的 COLMAP 工程")
    rec = _binary(model) if (model / "images.bin").exists() else _text(model)
    if not rec:
        raise ValueError("工程中没有注册的相机")
    rec.sort(
        key=lambda s: [(0, int(k)) if k.isdigit() else (1, k.casefold()) for k in re.split(r"(\d+)", s[0])]
    )
    size = rec[0][2][0]
    if any(m[2][0] != size for m in rec):
        raise ValueError("请导入等分辨率的已去畸变照片集")
    if min(size) < 16 or size[0] * size[1] > 80000000:
        raise ValueError("输入标定照片尺寸无效")
    selected = np.round(np.linspace(0, len(rec) - 1, min(len(rec), references))).astype(int)
    poses = np.stack([m[1] for m in rec])
    intr = np.stack([m[2][1] for m in rec])
    pics = []
    for idx in selected:
        check()
        file = safe_child(photos, rec[idx][0].replace("\\", "/"))
        with Image.open(file) as picture:
            if picture.size != size:
                raise ValueError(f"标定尺寸与图片不符 {file.name}")
            pics.append(picture.convert("RGB"))
    pos = poses[selected, :3, 3].astype(np.float64)
    p90 = float(np.quantile(np.linalg.norm(pos - np.median(pos, axis=0), axis=1), 0.9))
    path = CameraPath(poses, intr, "COLMAP · 按文件名")
    return Scene(
        tuple(pics),
        poses[selected],
        intr[selected],
        divisor=max(1e-6, p90) if p90 else 1.0,
        original_path=path,
        source=root,
    )
