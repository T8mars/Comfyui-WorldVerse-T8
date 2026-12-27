"""Frame-accurate, disk-backed editing of completed shots. Uses no model or GPU."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
import time

from PIL import Image, ImageOps

from .camera import MAX_FRAMES
from .common import identity, new_dir, read_json, safe_child, write_json
from .media import Clip, FrameSink, encode_mp4


@dataclass(frozen=True)
class Cut:
    clip: Clip
    start: int = 0
    stop: int = 0
    step: int = 1
    reverse: bool = False

    def indices(self):
        fields = (self.start, self.stop, self.step)
        if any(type(v) is not int for v in fields):
            raise ValueError("剪辑区间应为整数帧号")
        seq = self.clip.indices(*fields)
        return seq[::-1] if self.reverse else seq


class Timeline:
    """Overlap adjacent cuts only. Seek directly to any output frame."""

    def __init__(self, cuts, overlap=0, fit="pad"):
        self.cuts = tuple(cuts)
        if not 1 <= len(self.cuts) <= 64:
            raise ValueError("一次剪辑需要 1 到 64 段镜头")
        if type(overlap) is not int or not 0 <= overlap <= 240:
            raise ValueError("叠化长度应为 0 到 240 帧")
        if fit not in ("pad", "crop"):
            raise ValueError("适配应选择保留全图或居中裁切")
        self.fit = fit
        self.overlap = overlap if len(self.cuts) > 1 else 0
        self.offsets = []
        self.seqs = []
        self.size = self.cuts[0].clip.size
        if min(self.size) < 2 or max(self.size) > 16384 or any(x % 2 for x in self.size):
            raise ValueError("首镜头的宽高须为 2 到 16384 之间的偶数")
        self.count = 0
        for pos, cut in enumerate(self.cuts):
            seq = cut.indices()
            spans = int(pos > 0) + int(pos < len(self.cuts) - 1)
            # At least one untouched frame must survive in every shot.
            if len(seq) <= self.overlap * spans:
                raise ValueError(f"第 {pos + 1} 段只有 {len(seq)} 帧，请减小叠化长度或放宽区间")
            if pos:
                self.count -= self.overlap
            self.offsets.append(self.count)
            self.seqs.append(seq)
            self.count += len(seq)
        if self.count > MAX_FRAMES:
            raise ValueError(f"合成后超过 {MAX_FRAMES} 帧，请将长片分段输出")

    @classmethod
    def restore(cls, location):
        root = Path(location).resolve()
        recipe = read_json(safe_child(root, "edit.json"), mb=1)
        try:
            items = recipe["cuts"]
            fps = float(recipe["fps"])
            if recipe["format"] != "worldverse.edit/1" or not 1 <= len(items) <= 64 or not 1 <= fps <= 240:
                raise ValueError("剪辑单格式不符")
            cuts = []
            for row in items:
                name = row["source"]
                if not isinstance(name, str) or name != Path(name).name or type(row["reverse"]) is not bool:
                    raise ValueError("剪辑单中的镜头名或方向无效")
                clip = Clip.open(safe_child(root.parent, name))
                cuts.append(Cut(clip, row["start"], row["stop"], row["step"], row["reverse"]))
            obj = cls(cuts, recipe["overlap"], recipe["fit"])
            if obj.recipe(fps) != recipe:
                raise ValueError("原片的帧数或尺寸已发生变化")
            return obj, fps
        except (AttributeError, TypeError, KeyError) as exc:
            raise ValueError("剪辑单缺少必要信息") from exc

    def mapping(self, index):
        if not 0 <= index < self.count:
            raise IndexError("超出剪辑范围")
        i = bisect_right(self.offsets, index) - 1
        pos = index - self.offsets[i]
        current = (i, self.seqs[i][pos])
        if i and pos < self.overlap:
            previous = (i - 1, self.seqs[i - 1][pos - self.overlap])
            return previous, current, (pos + 1) / (self.overlap + 1)
        return current, None, 0.0

    def frame(self, index, preview_width=None):
        size = self.size
        if preview_width and size[0] > preview_width:
            size = (preview_width, max(1, round(size[1] * preview_width / size[0])))

        def sample(addr):
            i, number = addr
            img = self.cuts[i].clip.load(number)
            if img.size == size:
                return img
            if self.fit == "crop":
                return ImageOps.fit(img, size, method=Image.Resampling.LANCZOS)
            return ImageOps.pad(img, size, method=Image.Resampling.LANCZOS, color="black")

        a, b, alpha = self.mapping(index)
        left = sample(a)
        if b is None:
            return left
        return Image.blend(left, sample(b), alpha)

    def recipe(self, fps):
        return dict(
            format="worldverse.edit/1",
            size=list(self.size),
            frames=self.count,
            fps=fps,
            overlap=self.overlap,
            fit=self.fit,
            cuts=[
                dict(
                    source=c.clip.directory.name,
                    start=c.start,
                    stop=c.stop or c.clip.count,
                    step=c.step,
                    reverse=c.reverse,
                    at=self.offsets[i],
                    frames=len(self.seqs[i]),
                )
                for i, c in enumerate(self.cuts)
            ],
        )

    def export(self, folder, fps=8, title="剪辑", check=lambda: None, progress=lambda i, n: None):
        """Encode and commit new lossless frames in a single pass. Never touch source shots."""
        if not 1 <= float(fps) <= 240:
            raise ValueError("播放帧率须在 1 和 240 之间")
        check()
        title = title.strip() or "剪辑"
        root = new_dir(Path(folder), title)
        recipe = self.recipe(fps)
        write_json(root / "edit.json", recipe)
        sink = FrameSink(root, self.size, self.count)

        def stream():
            for i in range(self.count):
                check()
                img = self.frame(i)
                sink.push(i, img)
                progress(i + 1, self.count)
                yield img

        encode_mp4(stream(), root / "prediction.mp4", fps, check=check)
        report = dict(
            title=title,
            created=time.strftime("%Y-%m-%d %H:%M:%S"),
            status="complete",
            kind="edit",
            conditioning="edit",
            input_images=0,
            prompt="",
            seed=None,
            fps=fps,
            trajectory=identity(recipe),
            size=list(self.size),
            frames=self.count,
            frame_count=self.count,
            edit=recipe,
        )
        write_json(root / "run_info.json", report)
        return sink.finish("complete")
