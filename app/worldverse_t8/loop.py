"""Make a new cyclic edit of a disk-backed clip. No sampling or movement estimation."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
from PIL import Image

from .camera import CameraPath, MAX_FRAMES
from .common import identity, new_dir, read_json, safe_child, write_json
from .media import Clip, FrameSink, encode_mp4


MODES = {
    "match": "同机位回环 · 渐进校色",
    "dissolve": "片尾与片头叠化",
    "pingpong": "往返 · 不重复端点",
}


def smooth(t):
    return t * t * (3 - 2 * t)


def aligned(clip):
    """Use the last delivered frame, never a future pose from an interrupted trajectory."""
    if not (clip.directory / "camera.json").is_file():
        return False
    cam = CameraPath.load(safe_child(clip.directory, "camera.json"))
    end = clip.count - 1
    return len(cam) == clip.count and all(
        np.allclose(values[0], values[end], atol=1e-5, rtol=0) for values in (cam.poses, cam.intrinsics)
    )


def difference(start, finish):
    def reduce(image):
        reduced = image.copy()
        reduced.thumbnail((256, 256), Image.Resampling.BOX)
        return np.float32(reduced.convert("RGB"))

    diff = reduce(start) - reduce(finish)
    bias = np.median(diff, axis=(0, 1))
    return float(np.abs(diff).mean()), bias


class Loop:
    def __init__(self, clip, mode="match", window=12, strength=1.0, trim=True):
        if mode not in MODES:
            raise ValueError("循环方式无效")
        if type(window) is not int or not 1 <= window <= 240:
            raise ValueError("过渡长度应为 1–240 帧")
        if type(strength) not in (int, float) or not 0 <= strength <= 1 or type(trim) is not bool:
            raise ValueError("请检查校色强度和去重设置")
        if clip.count < 3 or max(clip.size) > 16384 or min(clip.size) < 2 or any(x % 2 for x in clip.size):
            raise ValueError("循环需要至少 3 帧，画面宽高应当为 2 到 16384 的偶数")
        self.clip, self.size, self.mode = clip, clip.size, mode
        self.window, self.strength, self.trim = window, float(strength), trim
        self.count = clip.count
        self.delta = np.zeros(3, dtype=np.float32)
        if mode == "match":
            if not aligned(clip):
                raise ValueError(
                    "同机位回环要求完整的相机记录，并且首尾位置、朝向与内参相同。也可以选叠化或往返"
                )
            self.count -= int(trim)
        elif mode == "dissolve":
            if 2 * window >= clip.count:
                raise ValueError("叠化不能达到片长的一半。请缩短过渡，或改用往返")
            self.count -= window
        else:
            self.count = 2 * clip.count - 2
        if self.count > MAX_FRAMES:
            raise ValueError(f"循环后超过 {MAX_FRAMES} 帧，请先截取较短的片段")
        start, end = clip.load(0), clip.load(clip.count - 1)
        self.signature = identity(clip.count, clip.size, start.tobytes(), end.tobytes())
        self.gap, bias = difference(start, end)
        if mode == "match":
            self.delta = np.clip(bias, -12, 12) * self.strength
        # Effective window never consumes the opening frame or the discarded duplicate.
        self.span = min(window, self.count - 1) if mode == "match" else window

    def frame(self, i):
        if type(i) is not int or not 0 <= i < self.count:
            raise IndexError("超出循环范围")
        if self.mode == "pingpong":
            return self.clip.load(i if i < self.clip.count else self.count - i)
        if self.mode == "dissolve":
            # Start right after the consumed head. At the end blend the last
            # k frames progressively into head[0:k], then wrap to head[k].
            x = self.clip.load(i + self.window)
            j = i - (self.count - self.window)
            if j < 0:
                return x
            return Image.blend(x, self.clip.load(j), smooth((j + 1) / (self.window + 1)))
        x = self.clip.load(i)
        u = (i - (self.count - self.span - 1)) / self.span
        if u <= 0 or not self.delta.any():
            return x
        # Apply a global per-channel adjustment only. No blending across
        # different poses in this mode, so moving contours remain sharp.
        shift = np.rint(self.delta * smooth(u)).astype(np.int16)
        lut = (np.arange(256, dtype=np.int16)[None, :] + shift[:, None]).clip(0, 255)
        return x.point(lut.astype(np.uint8).reshape(-1).tolist())

    def recipe(self, fps):
        return dict(
            format="worldverse.loop/1",
            source=self.clip.directory.name,
            input_signature=self.signature,
            mode=self.mode,
            window=self.window,
            strength=self.strength,
            trim=self.trim,
            frames=self.count,
            size=list(self.size),
            fps=float(fps),
            rgb_shift=self.delta.tolist(),
            input_thumb_mae=round(self.gap, 4),
        )

    @classmethod
    def restore(cls, folder):
        root = Path(folder).resolve()
        data = read_json(safe_child(root, "loop.json"), mb=1)
        try:
            name = data["source"]
            fps = float(data["fps"])
            if not isinstance(name, str) or Path(name).name != name or not 1 <= fps <= 240:
                raise ValueError("无效的循环源文件名或帧率")
            clip = Clip.open(safe_child(root.parent, name))
            obj = cls(clip, data["mode"], data["window"], data["strength"], data["trim"])
            if obj.recipe(fps) != data:
                raise ValueError("循环源片或配方已变化，请从原片重新创建")
            return obj, fps
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("循环配方不完整") from exc

    def export(self, folder, fps=8, title="循环版", check=lambda: None, progress=lambda i, n: None):
        if not 1 <= float(fps) <= 240:
            raise ValueError("播放帧率须在 1 和 240 之间")
        check()
        title = title.strip() or "循环版"
        root = new_dir(Path(folder), title)
        recipe = self.recipe(fps)
        write_json(root / "loop.json", recipe)
        sink = FrameSink(root, self.size, self.count)

        def render():
            for i in range(self.count):
                check()
                frame = self.frame(i)
                sink.push(i, frame)
                progress(i + 1, self.count)
                yield frame

        encode_mp4(render(), root / "prediction.mp4", fps, check=check)
        write_json(
            root / "run_info.json",
            dict(
                title=title,
                created=time.strftime("%Y-%m-%d %H:%M:%S"),
                status="complete",
                kind="loop",
                conditioning="loop",
                input_images=0,
                prompt="",
                seed=None,
                fps=fps,
                trajectory=identity(recipe),
                size=list(self.size),
                frames=self.count,
                frame_count=self.count,
                loop=recipe,
            ),
        )
        return sink.finish("complete")
