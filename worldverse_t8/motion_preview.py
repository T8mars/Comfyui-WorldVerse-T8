"""Explicit eight-view motion study. Inputs and final-frame AR mode are untouched."""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

import numpy as np
from PIL import Image

from .camera import CameraPath


def camera_indices(count):
    if not 1 <= count <= 32:
        raise ValueError("运镜快看支持 1–32 帧。长镜头请先截取一段或改用全帧加速")
    if count <= 8:
        return list(range(count))
    # Closest integer on the original timeline. Preserve the actual first/last poses.
    return [(i * (count - 1) + 3) // 7 for i in range(8)]


def verify(shot):
    indices = camera_indices(len(shot.path))
    if shot.resume or shot.stop_at:
        raise ValueError("运镜快看不支持断点。需要分段或续算时请使用全帧加速")
    if len(indices) < len(shot.path):
        if shot.scene.mask is not None or shot.scene.render is not None:
            raise ValueError("预渲染和遮罩需严格逐帧对齐，请改用全帧加速")
        import av

        if "minterpolate" not in av.filter.filters_available:
            raise RuntimeError("运镜快看需要带 minterpolate 的 PyAV。请用全帧加速或安装带该滤镜的 PyAV")
    return indices


def prepare(shot, report):
    if shot.options.profile != "motion8":
        return shot, None
    indices = verify(shot)
    count = len(shot.path)
    track = CameraPath(shot.path.poses[indices], shot.path.intrinsics[indices], shot.path.title)
    report["preview"] = {
        "mode": "motion8",
        "native_frames": len(indices),
        "native_indices": indices,
        "native_trajectory": track.fingerprint,
        "interpolated_frames": count - len(indices),
        "method": "ffmpeg.minterpolate" if count > len(indices) else "none",
        "checkpoints": False,
    }
    return replace(shot, path=track, checkpoints=False), indices if count > len(indices) else None


def interpolate(images, positions, check=lambda: None):
    """Integer timestamps avoid held tails. Every model frame is copied losslessly."""
    import av

    if not images or len(images) != len(positions) or positions[0] != 0 or any(
        b <= a for a, b in zip(positions, positions[1:])
    ):
        raise ValueError("无效关键帧时间轴")
    if len(images) == 1:
        yield images[0]
        return
    raw = dict(zip(positions, images))
    tick = Fraction(1, 8)
    graph = av.filter.Graph()
    graph.threads = 2
    src = graph.add_buffer(width=images[0].width, height=images[0].height, format="yuv444p", time_base=tick)
    op = graph.add("minterpolate", "fps=8:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1")
    sink = graph.add("buffersink")
    src.link_to(op)
    op.link_to(sink)
    graph.configure()
    cursor = 0
    end = positions[-1]
    for position in [*positions, end + 1, end + 2]:
        check()
        img = raw[min(end, position)]
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(img), format="rgb24")
        frame = frame.reformat(format="yuv444p")
        frame.pts, frame.time_base = position, tick
        src.push(frame)
        while True:
            check()
            try:
                next_frame = sink.pull()
            except av.error.BlockingIOError:
                break
            if next_frame.pts * next_frame.time_base != cursor * tick:
                raise RuntimeError("补间滤镜时间戳不连续，已中止")
            if cursor in raw:
                yield raw[cursor]
            else:
                yield Image.fromarray(next_frame.to_ndarray(format="rgb24"))
            cursor += 1
            if cursor > end:
                return
    raise RuntimeError("未能输出完整的运镜快看时间轴")


class MotionSink:
    """Buffer at most eight native frames and stream interpolated frames to FrameSink."""

    def __init__(self, target, indices, check):
        self.target = target
        self.indices = indices
        self.check = check
        self.save_render = target.save_render
        self.images = []
        self.guidance = []
        self.count = 0

    def push(self, index, img, render=None):
        if index != self.count or index >= len(self.indices) or img.size != self.target.size:
            raise ValueError("快看关键帧数或尺寸不匹配")
        self.images.append(img)
        if self.save_render:
            if render is None:
                raise ValueError("缺少快看引导图")
            self.guidance.append(render)
        self.count += 1

    def checkpoint(self):
        if self.count != len(self.indices):
            raise ValueError("快看未完成全部机位")
        extra = interpolate(self.guidance, self.indices, self.check) if self.save_render else None
        for i, image in enumerate(interpolate(self.images, self.indices, self.check)):
            self.target.push(i, image, next(extra) if extra is not None else None)
        self.images.clear()
        self.guidance.clear()
        return self.target.checkpoint()
