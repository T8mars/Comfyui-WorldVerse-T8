"""Batch jobs and diagnostics with the same code path as the desktop application."""

from __future__ import annotations
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

from worldverse_t8.camera import CameraPath, PRESETS, EASINGS, fit_size
from worldverse_t8.common import read_json, new_dir
from worldverse_t8.jobs import run, Shot
from worldverse_t8.media import Clip, extract_video
from worldverse_t8.models import inspect_model
from worldverse_t8.preview import path_board
from worldverse_t8.profiles import Options, PROFILES, PRECISIONS, KV_MODES, BACKENDS, DECODERS
from worldverse_t8.scene import Scene, load_scene, open_rgb
from .settings import Preferences


def show(event):
    print(time.strftime("%H:%M:%S"), f"{event.fraction:5.1%}", event.text, flush=True)


def cli():
    prefs = Preferences()
    p = argparse.ArgumentParser(prog="WorldVerse", description="本机推理与批处理。双击启动脚本进入图形界面。")
    p.add_argument(
        "action",
        choices=[
            "check",
            "preview",
            "render",
            "project",
            "export",
            "extract",
            "devices",
            "compact",
            "track",
            "edit",
            "loop",
        ],
    )
    p.add_argument("source", type=Path, nargs="?", help="图片、场景目录、shot.json 或结果目录")
    p.add_argument("--model", type=Path, default=prefs.model)
    p.add_argument("--lite", type=Path, default=prefs.lite)
    p.add_argument("--out", type=Path, default=prefs.output, help="输出父目录，每次自动新建子目录")
    p.add_argument("--full", action="store_true", help="校验全部模型 SHA-256")
    p.add_argument("--no-geometry", action="store_true")
    depth = p.add_mutually_exclusive_group()
    depth.add_argument("--depth", action="store_true", help="从单图离线估算深度并启用视差引导")
    depth.add_argument("--depth-map", type=Path, help="自备灰度深度图，默认白近黑远")
    p.add_argument("--depth-model", type=Path, help="本地 Depth Anything V2 Small HF 目录")
    p.add_argument("--depth-median", type=float, default=3.0)
    p.add_argument("--depth-strength", type=float, default=0.9)
    p.add_argument("--invert-depth", action="store_true")
    p.add_argument("--references", type=int, default=4, help="COLMAP 工程中等距取样的参考图数量")
    p.add_argument("--camera", type=Path, help="离线相机路径 JSON")
    p.add_argument("--keys", type=Path, help="自定义关键帧 JSON 数组")
    p.add_argument("--motion", choices=list(PRESETS) + ["original"])
    p.add_argument("--frames", type=int, help="已有轨迹默认截取相同帧数的前段，配合 --retime 可改变时长")
    p.add_argument("--retime", action="store_true")
    p.add_argument("--distance", type=float, default=0.65)
    p.add_argument("--degrees", type=float, default=9.0)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--focus", type=float, default=1.0)
    p.add_argument("--subject", type=float, nargs=2, default=(0.5, 0.5))
    p.add_argument("--ease", choices=list(EASINGS), default="smooth")
    p.add_argument("--fov", type=float, default=65.0)
    p.add_argument("--size", type=int, nargs=2, metavar=("W", "H"))
    p.add_argument("--prompt")
    p.add_argument("--seed", type=int)
    p.add_argument("--title")
    p.add_argument("--profile", choices=list(PROFILES))
    p.add_argument("--precision", choices=PRECISIONS)
    p.add_argument("--backend", choices=BACKENDS)
    p.add_argument("--decoder", choices=DECODERS)
    p.add_argument("--kv", choices=KV_MODES)
    p.add_argument("--vram-limit", type=float)
    p.add_argument("--group", choices=[1, 2, 4], type=int)
    for k in ("prefetch", "cache", "fused", "checkpoints", "compare"):
        p.add_argument("--" + k, action=argparse.BooleanOptionalAction)
    p.add_argument("--condition-files", action=argparse.BooleanOptionalAction,
                   help="将首图与提示词编码保存在输出目录，复用条件编码开启时有效，默认关闭")
    p.add_argument(
        "--disk-cache",
        action=argparse.BooleanOptionalAction,
        help="将转换后的权重缓存在输出目录，额外占用 10–33 GiB",
    )
    p.add_argument("--guidance", type=float)
    p.add_argument("--resume", type=Path, help="state 下保存的 .safetensors 断点")
    p.add_argument("--stop-at", type=int, default=0)
    p.add_argument("--fps", type=float, help="仅封装时调整播放速度")
    p.add_argument("--interpolate", type=int, choices=(2, 3, 4), help="export 时启用运动补帧并保持片长")
    p.add_argument("--motion-strength", type=float, default=1.0, help="运动补偿强度 0 到 1")
    p.add_argument("--append", type=Path, action="append", default=[], help="edit 依次追加的成片目录，可重复")
    p.add_argument(
        "--loop-mode", choices=("match", "dissolve", "pingpong"), help="循环方式，默认同机位回环 match"
    )
    p.add_argument("--window", type=int, help="循环校色或叠化过渡长度")
    p.add_argument("--color-strength", type=float, help="同机位回环校色强度 0–1")
    p.add_argument("--keep-end", action="store_true", help="同机位回环保留末帧")
    p.add_argument("--overlap", type=int, default=0, help="edit 叠化帧数，0 硬切")
    p.add_argument("--fit", choices=("pad", "crop"), default="pad", help="按第一段画幅保留全图或居中裁切")
    p.add_argument("--reverse-last", action="store_true", help="倒放剪辑的最后一段")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=0)
    p.add_argument("--step", type=int, default=1)
    a = p.parse_args()
    if a.action == "devices":
        import torch, psutil

        print(
            "PyTorch",
            torch.__version__,
            "CUDA",
            torch.version.cuda,
            "可用主存 GiB",
            round(psutil.virtual_memory().available / 2**30, 1),
        )
        for i in range(torch.cuda.device_count()):
            print(
                i,
                torch.cuda.get_device_name(i),
                torch.cuda.get_device_capability(i),
                [round(n / 2**30, 2) for n in torch.cuda.mem_get_info(i)],
            )
        return 0 if torch.cuda.is_available() else 2
    if a.action == "check":
        last = [-1]

        def progress(done, total):
            pct = int(done / total * 100)
            if pct != last[0]:
                print(f"{pct}%  {done / 2**30:.1f} / {total / 2**30:.1f} GiB", flush=True)
                last[0] = pct

        model = inspect_model(a.model, a.lite, full=a.full, progress=progress)
        from worldverse_t8.compact import architecture_check

        architecture_check(model)
        print(model.root, "\n", model.summary, "SHA-256 已校验" if model.verified else "快速结构检查通过")
        return
    if not a.source:
        p.error("此操作需要指定素材文件或目录")
    src = a.source.resolve()
    if a.action == "compact":
        from worldverse_t8.compact import export_compact

        mark = [-1]

        def progress(done, total):
            percent = int(done / total * 100)
            if percent != mark[0]:
                print(f"合并与校验   {percent}%   {done / 2**30:.2f} / {total / 2**30:.2f} GiB", flush=True)
                mark[0] = percent

        print(export_compact(inspect_model(a.model, a.lite), src, a.out, progress=progress))
        return
    if a.action == "track":
        from worldverse_t8.tracking import solve_motion, read_samples
        from worldverse_t8.depth import depth_file
        from worldverse_t8.common import write_json

        frames = read_samples(src, a.start, a.step, a.frames or 32)
        scene, report = solve_motion(
            frames,
            (a.depth_model, a.model, prefs.home / "models"),
            references=a.references,
            fov=a.fov,
            median=a.depth_median,
            strength=a.depth_strength,
            prompt=a.prompt or "",
            field=depth_file(a.depth_map) if a.depth_map else None,
            progress=lambda i: print("采样帧", i + 1, flush=True),
        )
        directory = new_dir(a.out, src.stem)
        scene.original_path.save(directory / "camera.json")
        scene.export(directory / "scene", scene.original_path, include_guidance=True)
        write_json(directory / "tracking.json", report)
        print(directory)
        return
    if a.action == "loop":
        from worldverse_t8.loop import Loop

        if src.name == "loop.json":
            if a.loop_mode or a.window is not None or a.color_strength is not None or a.keep_end:
                p.error("重放循环配方时请勿同时指定新参数")
            task, rate = Loop.restore(src.parent)
        else:
            task = Loop(
                Clip.open(src),
                a.loop_mode or "match",
                a.window if a.window is not None else 12,
                a.color_strength if a.color_strength is not None else 1.0,
                not a.keep_end,
            )
            rate = 8.0
        result = task.export(a.out, a.fps if a.fps is not None else rate, a.title or "循环版")
        print(result.directory / "prediction.mp4")
        return
    if a.action == "edit":
        from worldverse_t8.edit import Cut, Timeline

        if src.name == "edit.json":
            if a.append or a.reverse_last or a.overlap or a.start or a.stop or a.step != 1:
                p.error("重放剪辑单时请勿同时提供新的区间、方向或追加镜头")
            timeline, rate = Timeline.restore(src.parent)
        else:
            clips = [src, *a.append]
            timeline = Timeline(
                [
                    Cut(Clip.open(f), a.start, a.stop, a.step, a.reverse_last and i == len(clips) - 1)
                    for i, f in enumerate(clips)
                ],
                a.overlap,
                a.fit,
            )
            rate = 8.0
        result = timeline.export(a.out, a.fps if a.fps is not None else rate, a.title or "剪辑版")
        print(result.directory / "prediction.mp4")
        return
    if a.action == "export":
        clip = Clip.open(src)
        if a.interpolate:
            from worldverse_t8.interpolate import export_motion

            print(
                export_motion(
                    clip,
                    new_dir(a.out, "interpolated") / "smooth.mp4",
                    a.fps or 8,
                    a.interpolate,
                    a.motion_strength,
                    a.start,
                    a.stop,
                    a.step,
                )
            )
            return
        print(clip.export(new_dir(a.out, "export") / "video.mp4", a.fps or 8, a.start, a.stop, a.step))
        return
    if a.action == "extract":
        print(extract_video(src, new_dir(a.out, src.stem) / "stills", step=a.step, limit=a.frames or 48))
        return
    if src.name == "shot.json" or (src / "shot.json").exists():
        shot = Shot.load_project(src, a.model, a.out, lite=a.lite, allow_external=True)
        scene = shot.scene
    else:
        if src.is_dir() and (src / "images").is_dir() and not (src / "meta.json").exists():
            from worldverse_t8.colmap import load_colmap

            scene = load_colmap(src, a.references)
        else:
            scene = load_scene(src) if src.is_dir() else Scene.single(open_rgb(src), a.fov, source=src)
        shot = None
    if a.no_geometry:
        scene = scene.without_guidance()
    if a.depth or a.depth_map:
        from worldverse_t8.depth import depth_file, rgbd_scene

        scene = rgbd_scene(
            scene,
            (a.depth_model, a.model, prefs.home / "models"),
            field=depth_file(a.depth_map) if a.depth_map else None,
            median=a.depth_median,
            strength=a.depth_strength,
            invert=a.invert_depth,
        )
    if a.camera or (a.motion in (None, "original") and scene.original_path and not a.keys):
        path = (
            CameraPath.load(a.camera).rebase(
                scene.poses[scene.anchor], scene.intrinsics[scene.anchor], a.scale
            )
            if a.camera
            else scene.original_path
        )
        if a.frames is not None:
            path = path.retime(a.frames) if a.retime else path.prefix(a.frames)
    else:
        path = scene.path(
            preset="keyframes" if a.keys else a.motion or "push",
            frames=a.frames if a.frames is not None else 32,
            distance=a.distance,
            degrees=a.degrees,
            easing=a.ease,
            focus=a.focus,
            subject=a.subject,
            scale=a.scale,
            keys=read_json(a.keys) if a.keys else None,
        )
    if not shot:
        shot = Shot(
            a.model,
            scene,
            path,
            a.out,
            fit_size(scene.size, 512),
            title=src.stem + "_" + path.title,
            lite=a.lite,
        )
    options = replace(
        shot.options, **{k: getattr(a, k) for k in asdict(Options()) if getattr(a, k) is not None}
    )
    override = {
        k: getattr(a, k)
        for k in ("title", "seed", "prompt", "guidance", "compare", "checkpoints", "fps")
        if getattr(a, k) is not None
    }
    shot = replace(
        shot,
        scene=scene,
        path=path,
        options=options,
        size=tuple(a.size or shot.size),
        resume=a.resume,
        stop_at=a.stop_at,
        **override,
    )
    shot.validate()
    if a.action in ("preview", "project"):
        dest = new_dir(a.out, shot.title)
        if a.action == "project":
            shot.save_project(dest)
        path.save(dest / "camera.json")
        path_board(scene, path, shot.size, min(len(path) - 1, a.start)).save(dest / "path.png")
        if scene.depth is not None:
            from worldverse_t8.depth import depth_preview
            from worldverse_t8.guidance import overlay

            depth_preview(scene).save(dest / "depth.png")
            _, heat, coverage = overlay(scene, path, len(path) - 1, size=shot.size)
            heat.save(dest / "coverage.png")
            print(f"末帧深度覆盖 {coverage:.1%}")
        print(dest, json.dumps(path.metrics(scene.divisor), ensure_ascii=False))
        return
    result = run(shot, notify=show)
    print(result.directory)
    print(
        json.dumps(
            {
                k: result.report.get(k)
                for k in (
                    "status",
                    "frame_count",
                    "elapsed_seconds",
                    "first_block_seconds",
                    "peak_allocated_mib",
                    "peak_reserved_mib",
                    "generated_fps",
                    "plan",
                )
            },
            ensure_ascii=False,
        )
    )
