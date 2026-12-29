"""Disk-backed clips, lossless frame selection, and video muxing independent of sampling."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import shutil
from typing import Iterable
from uuid import uuid4

import numpy as np
from PIL import Image, ImageOps

from .common import commit_file, read_json, safe_child, write_json, slug


def encode_mp4(images: Iterable[Image.Image], output, fps, check=lambda: None, crf=16):
    """Consume a bounded iterator. A failed encode never replaces a good video."""
    import av

    if not 1 <= float(fps) <= 240:
        raise ValueError("帧率应在 1–240 fps 之间")
    rate = Fraction(str(fps)).limit_denominator(100000)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(f".{output.stem}_{uuid4().hex[:6]}.tmp.mp4")
    count = 0
    stream = None
    try:
        with av.open(str(temp), mode="w", format="mp4", options={"movflags": "+faststart"}) as container:
            for img in images:
                check()
                if stream is None:
                    if img.width % 2 or img.height % 2:
                        raise ValueError("视频尺寸需为偶数")
                    codec = "libx264" if "libx264" in av.codecs_available else "mpeg4"
                    stream = container.add_stream(codec, rate=rate)
                    stream.width, stream.height = img.size
                    stream.pix_fmt = "yuv420p"
                    stream.thread_count = 4
                    if codec == "libx264":
                        stream.options = {"crf": str(crf), "preset": "veryfast"}
                    else:
                        stream.bit_rate = max(4_000_000, int(img.width * img.height * float(fps) * 0.5))
                if img.size != (stream.width, stream.height):
                    raise ValueError("同一镜头的所有帧必须尺寸一致")
                frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(img.convert("RGB")), format="rgb24")
                frame.pts = count
                frame.time_base = 1 / rate
                for packet in stream.encode(frame):
                    container.mux(packet)
                count += 1
            if not count:
                raise ValueError("没有可供编码的画面")
            for packet in stream.encode():
                container.mux(packet)
        commit_file(temp, output)
    finally:
        temp.unlink(missing_ok=True)
    return output


def contact_sheet(images, width=320, gap=4):
    images = list(images)
    if not images:
        raise ValueError("没有可用的对比帧")
    w = min(width, images[0].width)
    h = round(w * images[0].height / images[0].width)
    out = Image.new("RGB", (len(images) * w + (len(images) - 1) * gap, h), "#11171d")
    for i, img in enumerate(images):
        patch = ImageOps.pad(img, (w, h), Image.Resampling.LANCZOS, color="#11171d")
        out.paste(patch, (i * (w + gap), 0))
    return out


def compare(left, right, *, height=432):
    height = min(height, max(left.height, right.height))
    height = max(2, height - height % 2)
    w = max(2, round(height * left.width / left.height / 2) * 2)
    out = Image.new("RGB", (w * 2 + 4, height), "#17212c")
    for i, img in enumerate([left, right]):
        out.paste(ImageOps.pad(img, (w, height), color="#0d141c"), (i * (w + 4), 0))
    return out


@dataclass(frozen=True)
class Clip:
    directory: Path
    count: int
    size: tuple[int, int]

    @classmethod
    def open(cls, location):
        root = Path(location).resolve()
        obj = read_json(root / "clip.json")
        if obj.get("format") != "worldverse.clip/1" or not 1 <= obj["count"] <= 12000:
            raise ValueError("无效的镜头文件")
        clip = cls(root, obj["count"], tuple(obj["size"]))
        clip.path(0)
        clip.path(clip.count - 1)
        return clip

    def path(self, index):
        if not 0 <= index < self.count:
            raise IndexError(f"帧号范围为 0–{self.count - 1}")
        return safe_child(self.directory, f"frames/{index:06d}.png")

    def load(self, index):
        with Image.open(self.path(index)) as img:
            if img.size != self.size:
                raise ValueError("帧序列尺寸不一致")
            return img.convert("RGB")

    def indices(self, start=0, stop=0, step=1):
        stop = self.count if not stop else stop
        if step < 1 or not 0 <= start < stop <= self.count:
            raise ValueError(
                f"请选择有效半开区间 [起始帧, 结束帧)，总共 {self.count} 帧，结束帧为 0 表示到末尾"
            )
        return range(start, stop, step)

    def export(self, output, fps=8, start=0, stop=0, step=1, check=lambda: None):
        seq = self.indices(start, stop, step)
        return encode_mp4((self.load(i) for i in seq), output, fps, check=check)

    def preview(self, width=320):
        return contact_sheet([self.load(i) for i in sorted(set([0, self.count // 2, self.count - 1]))], width)

    def take(self, start=0, stop=0, step=1, *, max_mib=1024, check=lambda: None):
        seq = self.indices(start, stop, step)
        nbytes = len(seq) * self.size[0] * self.size[1] * 12
        if nbytes > max_mib * 2**20:
            raise ValueError(f"图像批次需 {nbytes / 2**20:.0f} MiB，请缩短区间、加大步长或直接导出视频")
        result = np.empty((len(seq), self.size[1], self.size[0], 3), dtype=np.float32)
        for j, i in enumerate(seq):
            check()
            np.divide(np.asarray(self.load(i)), 255.0, out=result[j], casting="unsafe")
        return result

    def export_frames(self, output, start=0, stop=0, step=1, check=lambda: None):
        out = Path(output)
        out.mkdir(parents=True, exist_ok=False)
        for i in self.indices(start, stop, step):
            check()
            shutil.copyfile(self.path(i), out / f"{i:06d}.png")
        return out


def compare_clips(left: Clip, right: Clip, dest, fps=8, check=lambda: None):
    n = max(left.count, right.count)

    def generate():
        for i in range(n):
            t = i / max(1, n - 1)
            yield compare(left.load(round(t * (left.count - 1))), right.load(round(t * (right.count - 1))))

    return encode_mp4(generate(), dest, fps, check=check)


class FrameSink:
    """Flush each completed frame before advertising it. No full-clip RGB queue."""

    def __init__(self, directory, size, expected, *, save_render=False, existing=0):
        self.root = Path(directory)
        self.folder = self.root / "frames"
        self.folder.mkdir(parents=True, exist_ok=bool(existing))
        self.size = tuple(size)
        self.expected = expected
        self.count = existing
        self.save_render = save_render
        if save_render:
            (self.root / "guidance").mkdir(exist_ok=bool(existing))
        estimate = self.size[0] * self.size[1] * 3 * (expected - existing) * (1 + int(save_render))
        if estimate + 64 * 2**20 > shutil.disk_usage(self.root).free:
            raise OSError(f"输出空间不足，建议至少预留 {estimate / 2**30 + 0.1:.2f} GiB")

    def _write(self, img, where):
        p = self.root / where / f"{self.count:06d}.png"
        scratch = p.with_suffix(".tmp")
        try:
            img.save(scratch, "PNG", compress_level=2)
            commit_file(scratch, p)
        finally:
            scratch.unlink(missing_ok=True)

    def push(self, index, img, render=None):
        if index != self.count or index >= self.expected or img.size != self.size:
            raise ValueError("输出帧的次序或尺寸不符")
        if self.save_render and render is not None:
            self._write(render, "guidance")
        self._write(img, "frames")
        if not self.count:
            img.save(self.root / "cover.png", compress_level=2)
        self.count += 1

    def checkpoint(self, status="rendering"):
        if self.count:
            write_json(
                self.root / "clip.json",
                {
                    "format": "worldverse.clip/1",
                    "count": self.count,
                    "expected": self.expected,
                    "size": self.size,
                    "status": status,
                    "guidance": self.save_render,
                },
            )
            return Clip(self.root, self.count, self.size)

    def finish(self, status, fps=None, check=lambda: None):
        if self.count == 0:
            return None
        if status == "complete" and self.count != self.expected:
            raise RuntimeError("实际输出帧数少于目标帧数")
        clip = self.checkpoint(status)
        clip.preview().save(self.root / "contact.png")
        if fps:
            clip.export(
                self.root / ("prediction.mp4" if status == "complete" else "partial.mp4"), fps, check=check
            )
            if self.save_render and (self.root / "guidance" / f"{self.count - 1:06d}.png").exists():

                def frames():
                    for i in range(self.count):
                        with Image.open(self.root / "guidance" / f"{i:06d}.png") as left:
                            yield compare(left.convert("RGB"), clip.load(i), height=self.size[1])

                encode_mp4(frames(), self.root / "rendering_vs_generation.mp4", fps, check=check)
        return clip


def extract_video(filename, directory, step=8, limit=48, check=lambda: None):
    import av

    if not 1 <= step <= 10000 or not 1 <= limit <= 1024:
        raise ValueError("视频抽帧间隔或数量无效")
    dest = Path(directory)
    dest.mkdir(parents=True, exist_ok=False)
    entries = []
    with av.open(str(Path(filename).resolve()), mode="r") as container:
        for i, frame in enumerate(container.decode(video=0)):
            check()
            if i % step:
                continue
            image = frame.to_image().convert("RGB")
            name = f"{slug(Path(filename).stem)}_{i:06d}.png"
            image.save(dest / name)
            entries.append({"file": name, "frame": i, "time": float(frame.time or 0)})
            if len(entries) >= limit:
                break
    if not entries:
        raise ValueError("视频中没有可读取的画面")
    write_json(dest / "frames.json", entries)
    return [dest / e["file"] for e in entries]
