"""Optional offline CPU motion compensation for an already generated clip.

Time is expressed in integer frame intervals. Keep originals exactly at their
own indices, preserve the entire duration, and do not extrapolate a new ending.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import numpy as np
from PIL import Image

from .media import Clip, encode_mp4
from .common import write_json


def inbetweens(clip: Clip, seq, factor=3, strength=1.0, *, check=lambda: None):
    if factor not in (2, 3, 4) or type(factor) != int or not 0 <= strength <= 1:
        raise ValueError("请选择 2、3、4 倍补帧，运动补偿强度范围 0–1")
    if len(seq) < 2:
        raise ValueError("补帧至少需要两张原始画面")
    if min(clip.size) < 32:
        raise ValueError("运动补偿需要宽高至少为 32 像素")
    import av

    if "minterpolate" not in av.filter.filters_available:
        raise RuntimeError("当前 PyAV 构建缺少 FFmpeg minterpolate，请改用普通导出")
    graph = av.filter.Graph()
    # Use an exact integer time base to avoid rounding at fractional playback rates.
    tick = Fraction(1, 8)
    src = graph.add_buffer(width=clip.size[0], height=clip.size[1], format="yuv444p", time_base=tick)
    op = graph.add("minterpolate", f"fps={factor * 8}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1")
    sink = graph.add("buffersink")
    src.link_to(op)
    op.link_to(sink)
    graph.configure()
    ring = {}
    index = 0
    target = len(seq) * factor
    for n in range(len(seq) + 2):
        check()
        im = clip.load(seq[n]) if n < len(seq) else ring[len(seq) - 1]
        ring[n] = im
        item = av.VideoFrame.from_ndarray(np.ascontiguousarray(im), format="rgb24").reformat(format="yuv444p")
        item.pts = n
        item.time_base = tick
        src.push(item)
        while True:
            check()
            try:
                f = sink.pull()
            except av.error.BlockingIOError:
                break
            if f.pts != index or f.time_base != Fraction(1, factor * 8):
                raise RuntimeError("视频滤镜返回了异常时间戳，已停止补帧")
            left, step = divmod(index, factor)
            if not step or left == len(seq) - 1:
                yield ring[left]
            else:
                novel = Image.fromarray(f.to_ndarray(format="rgb24"))
                if strength < 1.0:
                    linear = Image.blend(ring[left], ring[left + 1], step / factor)
                    novel = Image.blend(linear, novel, strength)
                yield novel
            index += 1
            if index == target:
                return
        for i in list(ring):
            if i < index // factor and i < len(seq) - 1:
                del ring[i]
    raise RuntimeError("补帧没有写出完整序列")


def export_motion(
    clip: Clip,
    output,
    fps=8,
    factor=3,
    strength=1.0,
    start=0,
    stop=0,
    step=1,
    *,
    check=lambda: None,
    progress=None,
):
    if not 1 <= fps <= 240 or not 1 <= fps * factor <= 240:
        raise ValueError("补帧后的帧率不能超过 240 fps")
    seq = clip.indices(start, stop, step)
    total = len(seq) * factor

    def frames():
        for idx, frame in enumerate(inbetweens(clip, seq, factor, strength, check=check)):
            if progress and idx % factor == 0:
                progress(idx, total)
            yield frame

    output = Path(output)
    encode_mp4(frames(), output, round(fps * factor, 6), check)
    write_json(
        output.with_suffix(".json"),
        dict(
            source=clip.directory.name,
            method="ffmpeg.minterpolate",
            source_fps=fps,
            playback_fps=round(fps * factor, 6),
            factor=factor,
            strength=strength,
            total=total,
            source_frames=len(seq),
            interval=[start, stop, step],
            duration=len(seq) / fps,
            tail="hold",
        ),
    )
    return output
