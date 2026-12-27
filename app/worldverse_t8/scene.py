"""Host-neutral posed images, validated scene IO and exact camera calibration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import shutil
import zipfile

import numpy as np
from PIL import Image, ImageOps

from .camera import CameraPath, crop_transform, lens, make_path, validate
from .common import identity, read_json, safe_child, write_json


def open_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def image_hash(img):
    return identity(img.size, img.mode, img.tobytes())


def _immutable(arr):
    out = np.array(arr, copy=True, order="C", dtype=np.float32)
    out.flags.writeable = False
    return out


def _array(path, shape, dtype):
    value = np.load(path, mmap_mode="r", allow_pickle=False)
    if not isinstance(value, np.ndarray) or value.shape != tuple(shape) or value.dtype != dtype:
        raise ValueError(f"{Path(path).name} 需要 {np.dtype(dtype).name} 格式，尺寸 {shape}")
    return value


def _stamp(path):
    if path is None:
        return None
    st = Path(path).stat()
    return (st.st_size, st.st_mtime_ns)


@dataclass(frozen=True, eq=False)
class Scene:
    images: tuple[Image.Image, ...]
    poses: np.ndarray
    intrinsics: np.ndarray
    anchor: int = 0
    prompt: str = ""
    units: str = "arbitrary"
    divisor: float = 1.0
    original_path: CameraPath | None = None
    gaussian: Path | None = None
    render: Path | None = None
    mask: Path | None = None
    source: Path | None = None
    depth: np.ndarray | None = None
    depth_source: str = ""
    depth_params: tuple = ()

    def __post_init__(self):
        if (
            not self.images
            or not 0 <= self.anchor < len(self.images)
            or len(self.images) != len(self.poses)
            or any(img.size != self.images[0].size or img.mode != "RGB" for img in self.images)
        ):
            raise ValueError("参考图应为相同尺寸的 RGB 图，每张参考图必须对应一个标定相机")
        if (
            min(self.size) < 16
            or self.units not in ("meters", "arbitrary")
            or not isinstance(self.prompt, str)
        ):
            raise ValueError("检查素材尺寸、尺度单位与场景描述")
        if not np.isfinite(self.divisor) or self.divisor <= 0:
            raise ValueError("相机尺度 divisor 必须为正数")
        object.__setattr__(self, "poses", _immutable(self.poses))
        object.__setattr__(self, "intrinsics", _immutable(self.intrinsics))
        validate(self.poses, self.intrinsics)
        if self.render and self.gaussian:
            raise ValueError("geometry.spz 与 rendering.npy 只能选一种")
        if self.depth is not None:
            if self.render or self.gaussian or len(self.images) != 1:
                raise ValueError("单图深度不能与多参考、预渲染或 SPZ 并用")
            z = _immutable(self.depth)
            if z.shape != self.size[::-1] or not np.isfinite(z).all() or z.min() <= 0 or z.max() > 60000:
                raise ValueError("单图深度需要与首图相同宽高，且数值有限、为正并不超过 60000")
            object.__setattr__(self, "depth", z)
            object.__setattr__(self, "depth_id", identity(z.tobytes()))
        if self.mask and not (self.render or self.gaussian or self.depth is not None):
            raise ValueError("遮罩需要搭配预渲染文件或 SPZ 几何")
        if (self.mask or self.render) and self.original_path is None:
            raise ValueError("预渲染和遮罩必须绑定已标定的目标相机路径")
        if self.original_path is not None:
            self.validate_path(self.original_path)
        if self.gaussian and (self.gaussian.suffix.lower() != ".spz" or not self.gaussian.is_file()):
            raise ValueError("无效 SPZ 几何文件")
        object.__setattr__(self, "_stamps", tuple(_stamp(x) for x in (self.render, self.mask, self.gaussian)))
        object.__setattr__(self, "image_ids", tuple(image_hash(im) for im in self.images))

    @property
    def image(self):
        return self.images[self.anchor]

    @property
    def size(self):
        return self.images[0].size

    @property
    def kind(self):
        if self.depth is not None:
            return "rgbd"
        return "spz" if self.gaussian else ("prerendered" if self.render else "camera_only")

    @property
    def fingerprint(self):
        base = identity(
            self.image_ids,
            self.poses.tobytes(),
            self.intrinsics.tobytes(),
            self.anchor,
            self.divisor,
            self.kind,
            self._stamps,
        )
        return identity(base, self.depth_id) if self.depth is not None else base

    @classmethod
    def single(cls, img, fov=65.0, prompt="", source=None):
        img = ImageOps.exif_transpose(img).convert("RGB")
        return cls(
            (img,),
            np.eye(4, dtype=np.float32)[None],
            lens(*img.size, fov)[None],
            prompt=prompt,
            source=source,
        )

    def path(self, **kwargs):
        return make_path(self.poses[self.anchor], self.intrinsics[self.anchor], self.size, **kwargs)

    def without_guidance(self):
        return replace(
            self, render=None, mask=None, gaussian=None, depth=None, depth_source="", depth_params=()
        )

    def validate_path(self, path):
        if not np.allclose(path.poses[0], self.poses[self.anchor], atol=1e-5, rtol=0) or not np.allclose(
            path.intrinsics[0], self.intrinsics[self.anchor], atol=1e-5, rtol=0
        ):
            raise ValueError("目标第 0 帧的机位和内参必须与首张指定图相同")
        if self.render or self.mask:
            ref = self.original_path
            if (
                ref is None
                or len(path) > len(ref)
                or not np.array_equal(path.poses, ref.poses[: len(path)])
                or not np.array_equal(path.intrinsics, ref.intrinsics[: len(path)])
            ):
                raise ValueError("新轨迹与预渲染或遮罩不匹配。请重建引导、原速截取前缀或显式移除引导")

    def arrays(self, path):
        self.validate_path(path)
        if self._stamps != tuple(_stamp(x) for x in (self.render, self.mask, self.gaussian)):
            raise ValueError("引导文件已经更改，请重新加载场景")
        if not (self.render or self.mask):
            return None, None
        n = len(self.original_path)
        w, h = self.size
        ren = _array(self.render, (n, h, w, 5), np.float32) if self.render else None
        mask = _array(self.mask, (n, h, w, 1), np.uint8) if self.mask else None
        return (None if ren is None else ren[: len(path)], None if mask is None else mask[: len(path)])

    def validate_guidance(self, path, check=lambda: None):
        """Scan a single frame at a time to bound working set; return coverage per frame."""
        rend, mask = self.arrays(path)
        coverage = []
        if rend is None and mask is None:
            return coverage
        for i in range(len(path)):
            check()
            if mask is not None and mask[i].max() > 1:
                raise ValueError(f"第 {i} 帧的遮罩必须只含 0 或 1，1 为保留")
            if rend is not None:
                frame = rend[i]
                if (
                    not np.isfinite(frame).all()
                    or frame.min() < 0
                    or frame[:, :, :3].max() > 1
                    or frame[:, :, 4].max() > 1
                ):
                    raise ValueError(f"第 {i} 帧预渲染包含无效深度、颜色或透明度")
                coverage.append(float(((frame[:, :, 4] > 0.5) & (frame[:, :, 3] > 0)).mean()))
        return coverage

    def prepare(self, path: CameraPath, size, prompt=None):
        """Create upstream inputs without transcoding or a bridge directory."""
        from .worldverse.data import LoadedSceneInputs

        render, mask = self.arrays(path)
        if self.depth is not None:
            from .depth import Projection

            render = Projection(self, path, size)
        resized, box, transform = crop_transform(self.size, size)

        def rgb(i):
            return np.asarray(self.images[i].resize(resized, Image.Resampling.BILINEAR).crop(box)).copy()

        others = [i for i in range(len(self.images)) if i != self.anchor]
        return LoadedSceneInputs(
            width=int(size[0]),
            height=int(size[1]),
            prompt=self.prompt if prompt is None else prompt,
            camera_origin_divisor=self.divisor,
            first_frame_image=rgb(self.anchor),
            target_poses=path.poses.copy(),
            target_intrinsics=transform @ path.intrinsics,
            reference_images=np.stack([rgb(i) for i in others]) if others else None,
            reference_poses=self.poses[others].copy() if others else None,
            reference_intrinsics=transform @ self.intrinsics[others] if others else None,
            gaussian_path=self.gaussian,
            rendering=render,
            mask=mask,
        )

    def export(self, folder, path, *, prompt=None, include_guidance=True):
        """Write an official-format, portable project. Refuse overwriting any files."""
        folder = Path(folder)
        self.validate_path(path)
        folder.mkdir(exist_ok=True, parents=True)
        if any(folder.iterdir()):
            raise FileExistsError(f"请选择空目录以免覆盖素材 {folder}")
        refs = folder / "reference"
        refs.mkdir()
        for i, img in enumerate(self.images):
            img.save(refs / f"{i:04d}.png")
        np.savez(
            folder / "cameras.npz",
            reference_poses=self.poses,
            reference_intrinsics=self.intrinsics,
            target_poses=path.poses,
            target_intrinsics=path.intrinsics,
        )
        extended = {}
        if self.depth is not None:
            np.save(folder / "t8_depth.npy", self.depth, allow_pickle=False)
            extended.update(
                t8_depth="t8_depth.npy",
                t8_depth_source=self.depth_source,
                t8_depth_params=list(self.depth_params),
                t8_depth_hash=self.depth_id,
            )
        if include_guidance:
            ren, mask = self.arrays(path)
            if self.gaussian:
                shutil.copyfile(self.gaussian, folder / "geometry.spz")
            if ren is not None:
                np.save(folder / "rendering.npy", ren, allow_pickle=False)
            if mask is not None:
                np.save(folder / "mask.npy", mask, allow_pickle=False)
        write_json(
            folder / "meta.json",
            {
                "width": self.size[0],
                "height": self.size[1],
                "units": self.units,
                "divisor": self.divisor,
                "prompt": self.prompt if prompt is None else prompt,
                "first_frame": f"reference/{self.anchor:04d}.png",
                "t8_camera_hash": path.fingerprint,
                "t8_name": path.title,
                **extended,
            },
        )
        return folder


def load_scene(root, *, validate_values=False, check=lambda: None):
    root = Path(root).expanduser().resolve()
    meta = read_json(safe_child(root, "meta.json"))
    w, h = meta["width"], meta["height"]
    if type(w) != int or type(h) != int or w < 16 or h < 16 or w * h > 80_000_000:
        raise ValueError("场景元数据中的宽高无效")
    directory = safe_child(root, "reference")
    files = sorted(
        p.name for p in directory.iterdir() if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg")
    )
    names = [f"reference/{p}" for p in files]
    if not files or meta["first_frame"] not in names:
        raise ValueError("meta.json 中 first_frame 必须指向 reference 下的图片")
    anchor = names.index(meta["first_frame"])
    camera_file = safe_child(root, "cameras.npz")
    keys = ("reference_poses", "reference_intrinsics", "target_poses", "target_intrinsics")
    with zipfile.ZipFile(camera_file) as z:
        if len(z.infolist()) != 4 or sum(f.file_size for f in z.infolist()) > 16 * 1024**2:
            raise ValueError("无效的相机文件大小或数组数量")
    with np.load(camera_file, allow_pickle=False) as npz:
        if set(npz.files) != set(keys):
            raise ValueError("cameras.npz 缺少参考或目标的位姿和内参")
        rp, rk, tp, tk = [npz[k] for k in keys]
    if any(a.dtype != np.float32 for a in (rp, rk, tp, tk)):
        raise ValueError("相机矩阵需保存为 float32")
    if len(files) != len(rp):
        raise ValueError("参考图数量与标定相机数量不同")
    validate(rp, rk)
    target = CameraPath(tp, tk, str(meta.get("t8_name", root.name)))
    depth = None
    if "t8_depth" in meta:
        depth = _array(safe_child(root, meta["t8_depth"]), (h, w), np.float32)
        if identity(depth.tobytes()) != meta.get("t8_depth_hash"):
            raise ValueError("单图深度文件已改变，请重新估深或导入深度图")

    def optional(name):
        p = safe_child(root, name, must_exist=False)
        return p if p.exists() else None

    render, mask = optional("rendering.npy"), optional("mask.npy")
    if (render or mask) and meta.get("t8_camera_hash", target.fingerprint) != target.fingerprint:
        raise ValueError("轨迹与引导文件的相机标识不符")
    if "divisor" in meta:
        divisor = meta["divisor"]
        if type(divisor) not in (int, float):
            raise ValueError("divisor 必须为正数")
    elif meta["units"] == "meters":
        divisor = 5.0
    else:
        pos = rp[:, :3, 3].astype(float)
        p90 = np.quantile(np.linalg.norm(pos - np.median(pos, axis=0), axis=1), 0.9)
        divisor = max(float(p90), 1e-6) if p90 > 0 else 1.0
    imgs = []
    for name in names:
        check()
        with Image.open(safe_child(root, name)) as im:
            if im.size != (w, h):
                raise ValueError(f"{name} 尺寸 {im.size} 与元数据不同")
            imgs.append(im.convert("RGB"))
    sc = Scene(
        tuple(imgs),
        rp,
        rk,
        anchor,
        meta["prompt"],
        meta["units"],
        float(divisor),
        target,
        optional("geometry.spz"),
        render,
        mask,
        root,
        depth,
        str(meta.get("t8_depth_source", "")),
        tuple(meta.get("t8_depth_params", ())),
    )
    if validate_values:
        sc.validate_guidance(target, check)
    else:
        sc.arrays(target)
    return sc
