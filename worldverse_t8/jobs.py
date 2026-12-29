"""Local job contract for Studio, CLI and ComfyUI. No network or launching another app."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
import threading
import time

from . import __version__, ENGINE_REVISION, MODEL_REVISION, INFERENCE_REVISION
from .camera import CameraPath, size_ok
from .common import Cancelled, identity, new_dir, read_json, write_json, safe_child
from .media import Clip, FrameSink
from .models import inspect_model
from .profiles import MemoryLimitError, Options
from .scene import Scene, load_scene


def clip_checkpoint(output, clip: Clip, frame: str, total: int) -> Path:
    """Choose a saved boundary in an upstream clip without taking external file paths."""
    root = Path(output).resolve()
    base = clip.directory.resolve()
    if base == root or not base.is_relative_to(root):
        raise ValueError("上游镜头必须在当前输出目录中")
    frame = frame.strip()
    if frame and (not frame.isascii() or not frame.isdecimal() or len(frame) > 6):
        raise ValueError("已连接上游片段，断点栏只需填写保留帧数，如 16。留空取最后一个可用断点")
    end = int(frame) if frame else None
    if end is not None and (end < 8 or end % 8 or end > clip.count or end >= total):
        raise ValueError("保留帧数应为 8 的正倍数，不能超过源片长度，并需小于目标总长")
    limit = min(total - 1, clip.count)
    frames = (end,) if end else range(limit // 8 * 8, 0, -8)
    for n in frames:
        candidate = safe_child(base, f"state/after_{n:06d}.safetensors", must_exist=False)
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("源镜头未保留所需断点，请检查生成设置与历史目录。普通视频和剪辑版无法续算")


@dataclass(frozen=True)
class Shot:
    model: Path
    scene: Scene
    path: CameraPath
    destination: Path
    size: tuple[int, int]
    title: str = "镜头"
    prompt: str | None = None
    seed: int = 0
    options: Options = field(default_factory=Options)
    lite: Path | None = None
    fps: float | None = 8.0
    guidance: float = 1.0
    compare: bool = False
    checkpoints: bool = True
    resume: Path | None = None
    stop_at: int = 0

    def validate(self):
        self.scene.validate_path(self.path)
        if self.options.profile == "motion8":
            from .motion_preview import verify
            verify(self)
        size_ok(*self.size, self.scene.size)
        if not 0 <= self.seed < 2**63 or type(self.seed) != int:
            raise ValueError("种子必须为非负 63 位整数")
        if self.fps is not None and not 1 <= self.fps <= 240:
            raise ValueError("播放帧率必须在 1–240 之间")
        if not 0 <= self.guidance <= 3:
            raise ValueError("引导强度必须为 0–3")
        if self.prompt is not None and not isinstance(self.prompt, str):
            raise ValueError("描述必须为文本")
        if self.stop_at and (self.stop_at % 8 or not 0 < self.stop_at < len(self.path)):
            raise ValueError("暂停位置必须是最后一帧之前的 8 帧块边界")
        if self.stop_at and not self.checkpoints:
            raise ValueError("分段生成需要开启断点保存")
        if self.scene.kind == "camera_only" and self.guidance != 1.0:
            raise ValueError("纯相机路径使用默认引导强度 1")
        if not self.model:
            raise FileNotFoundError("请先指定模型目录")

    @property
    def text(self):
        return self.scene.prompt if self.prompt is None else self.prompt

    def metadata(self):
        return {
            "format": "worldverse.shot/1",
            "version": __version__,
            "source_revision": ENGINE_REVISION,
            "expected_model": MODEL_REVISION,
            "scene_id": self.scene.fingerprint,
            "trajectory": self.path.fingerprint,
            "title": self.title,
            "seed": self.seed,
            "prompt": self.text,
            "size": list(self.size),
            "fps": self.fps,
            "frames": len(self.path),
            "input_images": len(self.scene.images),
            "conditioning": self.scene.kind,
            "depth_source": self.scene.depth_source,
            "depth_params": list(self.scene.depth_params),
            "guidance": self.guidance,
            "compare": self.compare,
            "options": asdict(self.options),
            "checkpoints": self.checkpoints and self.options.profile != "motion8",
            "sampling": {"steps": 4, "cfg_scale": 1, "shift": 5, "chunk_size": 8},
            "camera_metrics": self.path.metrics(self.scene.divisor),
        }

    def signature(self, model_info, plan, end):
        return identity(
            INFERENCE_REVISION,
            model_info.fingerprint,
            self.scene.fingerprint,
            self.path.prefix(end).fingerprint,
            tuple(self.size),
            self.seed,
            self.text,
            self.guidance,
            plan.precision,
            plan.decoder,
            plan.backend,
            plan.kv,
            plan.fused,
            plan.ffn_rows,
        )

    def save_project(self, directory, *, portable=True):
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        if (root / "shot.json").exists() or (root / "scene").exists():
            raise FileExistsError(f"已有工程，另存到新目录 {root}")
        # For job history, keep reference frames lossless and reference large geometry separately.
        self.scene.export(root / "scene", self.path, prompt=self.text, include_guidance=portable)
        obj = self.metadata()
        if not portable and (self.scene.gaussian or self.scene.render or self.scene.mask):
            obj["guidance_sources"] = {
                key: str(getattr(self.scene, key))
                for key in ("gaussian", "render", "mask")
                if getattr(self.scene, key) is not None
            }
        return write_json(root / "shot.json", obj)

    @classmethod
    def load_project(cls, filename, model, destination, *, lite=None, allow_external=False):
        p = Path(filename)
        if p.is_dir():
            p = p / "shot.json"
        obj = read_json(p)
        if obj.get("format") != "worldverse.shot/1":
            raise ValueError("不支持的工程格式")
        scene = load_scene(p.parent / "scene")
        external = obj.get("guidance_sources")
        if external:
            if not allow_external:
                raise ValueError("该工程引用了外部几何素材，请打开原始场景或重新导出便携工程")
            paths = {key: Path(external[key]) for key in ("gaussian", "render", "mask") if key in external}
            scene = replace(scene, **paths)
            if scene.fingerprint != obj["scene_id"]:
                raise ValueError("引导素材已改变，请重新载入场景并校验")
        if scene.original_path.fingerprint != obj["trajectory"]:
            raise ValueError("工程中的相机文件已经改变")
        shot = cls(
            model,
            scene,
            scene.original_path,
            destination,
            tuple(obj["size"]),
            title=obj["title"],
            prompt=obj["prompt"],
            seed=obj["seed"],
            options=Options(**obj["options"]),
            lite=lite,
            fps=obj["fps"],
            guidance=obj["guidance"],
            compare=obj["compare"],
            checkpoints=obj["checkpoints"],
        )
        shot.validate()
        return shot


@dataclass
class Event:
    stage: str
    text: str
    fraction: float = 0
    directory: Path | None = None
    preview: object = None
    fields: dict = field(default_factory=dict)


@dataclass
class Result:
    clip: Clip
    report: dict

    @property
    def directory(self):
        return self.clip.directory


def preflight(shot, *, full=False, architecture=True, check=lambda: None):
    shot.validate()
    info = inspect_model(shot.model, shot.lite, full=full, check=check)
    if getattr(info, "compact", None) or shot.options.precision == "q4_k":
        from .compact import mode_options

        mode_options(shot.options, info)
    coverage = shot.scene.validate_guidance(shot.path, check)
    if architecture:
        from .compact import architecture_check

        architecture_check(info)
    return info, coverage


def _safe_destination(destination, info):
    destination = Path(destination).expanduser().resolve()
    if destination.is_relative_to(info.root) or (
        info.lite
        and destination.is_relative_to(info.lite.parent)
        and info.lite.parent.name.lower() == "lightvae"
    ):
        raise ValueError("请将输出目录设置在模型目录之外")
    return destination


_run_lock = threading.Lock()


class RenderBatch:
    """Short-lived private reuse across adjacent jobs with compatible conditions.

    The caller owns this object. No process-wide GPU model cache or host hooks.
    """

    def __init__(self):
        self.data = None

    def clear(self):
        if self.data:
            self.data = None
            import gc, torch

            gc.collect()
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.clear()


def pair_shots(template, path_b, seed_b, keep=0):
    """Validate both takes before allocating VRAM or producing the first clip."""
    if template.resume or template.stop_at:
        raise ValueError("双路线连拍从完整镜头开始。已有断点请使用 AR 生成。")
    left = replace(template, title=template.title + "_A")
    right = replace(template, title=template.title + "_B", path=path_b, seed=seed_b)
    left.validate()
    right.validate()
    if type(keep) is not int or keep < 0 or keep % 8 or keep >= min(len(left.path), len(right.path)):
        raise ValueError("保留帧数须为 0 或 8 的正倍数，且小于两条轨迹的总帧数")
    if keep:
        if not left.checkpoints or left.options.profile == "motion8":
            raise ValueError("沿用前段需要全帧生成和断点。运镜快看请把保留帧数设为 0。")
        if left.seed != right.seed or left.path.prefix(keep).fingerprint != right.path.prefix(keep).fingerprint:
            raise ValueError("保留前段时两条路线的种子和前段相机必须相同。独立生成请将保留帧数设为 0。")
    if left.seed == right.seed and left.path.fingerprint == right.path.fingerprint:
        raise ValueError("两条轨迹和种子完全相同，请改一条路线或修改 B 的种子。")
    return left, right


def run_pair(takes, keep, notify, check, device):
    """One private batch for two sequential renders. Never retain GPU data between node executions."""
    left, right = takes
    def relay(name, offset):
        def report(event):
            notify(replace(event, text=f"{name} · {event.text}", fraction=0.5 * (offset + event.fraction)))
        return report
    with RenderBatch() as batch:
        check()
        a = run(left, relay("A", 0), check, device, batch=batch)
        check()
        if keep:
            boundary = clip_checkpoint(left.destination, a.clip, str(keep), len(right.path))
            right = replace(right, resume=boundary)
        b = run(right, relay("B", 1), check, device, batch=batch)
        return a, b


def _attempt(shot, notify, check, device, batch, tracking, previous=None):
    check()
    notify(Event("check", "正在校验模型、参考图和相机"))
    info, coverage = preflight(shot, architecture=False, check=check)
    dest = _safe_destination(shot.destination, info)
    from .engine import Renderer

    root = new_dir(dest, shot.title)
    report = shot.metadata()
    report.update(
        {
            "status": "started",
            "model_id": info.fingerprint,
            "coverage": coverage,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "chunks": [],
            "attempts": [],
        }
    )
    tracking["directory"] = root
    tracking["report"] = report
    if previous is not None:
        report["recovered_from"] = previous
        report["attempts"].append(previous.get("plan"))
    shot.save_project(root, portable=False)
    shot.path.save(root / "camera.json")
    write_json(root / "run_info.json", report)

    def emit(stage, text, fraction=0, preview=None, **fields):
        notify(Event(stage, text, max(0.0, min(1.0, fraction)), root, preview, fields))

    started = time.perf_counter()
    sink = None
    renderer = None
    status = "failed"
    try:
        from .motion_preview import MotionSink, prepare
        active_shot, anchors = prepare(shot, report)
        renderer = Renderer(active_shot, info, report, root, emit, check, device, batch=batch)
        sink = FrameSink(
            root, shot.size, len(shot.path), save_render=shot.compare and shot.scene.kind != "camera_only"
        )
        if anchors:
            emit("preview", f"运镜快看 · 8 个原生机位 + {len(shot.path) - 8} 帧运动补间")
        renderer.render(MotionSink(sink, anchors, check) if anchors else sink)
        check()
        status = "paused" if shot.stop_at else "complete"
        emit("export", "正在封装成片", 0.982)
        clip = sink.finish(status, shot.fps, check=check)
        if not clip:
            raise RuntimeError("未收到任何输出帧")
        report["frame_count"] = clip.count
    except BaseException as exc:
        status = (
            "cancelled"
            if isinstance(exc, (Cancelled, KeyboardInterrupt)) or "Interrupt" in type(exc).__name__
            else "failed"
        )
        report["failed_phase"] = getattr(renderer, "phase", "setup")
        report["error_type"] = type(exc).__name__
        report["error"] = str(exc)[:2000]
        if sink and sink.count:
            report["frame_count"] = sink.count
            try:
                sink.finish(status, shot.fps)
            except Exception as export_err:
                report["partial_export_error"] = str(export_err)[:600]
        raise
    finally:
        if renderer:
            renderer.close(keep=status in ("complete", "paused"))
        report["elapsed_seconds"] = round(time.perf_counter() - started, 3)
        report["status"] = status
        write_json(root / "run_info.json", report)
    emit("done", "已保存断点" if status == "paused" else "渲染完成", 1, clip.preview())
    return Result(clip, report)


def _retry_options(shot, report):
    """Keep the lens, path, frames, precision, decoder, history and output size fixed."""
    plan = report.get("plan") or {}
    gpu = plan.get("gpu_budget", 0)
    if gpu < 6 or shot.resume is not None:
        return None
    budget = max(5.0, round(gpu - min(4.0, max(1.5, gpu * 0.18)), 1))
    return replace(
        shot.options,
        group=1,
        prefetch=False,
        vram_limit=budget,
        precision=plan["precision"],
        decoder=plan["decoder"],
        backend=plan["backend"],
        kv="cpu" if plan["kv"] == "hybrid" else plan["kv"],
    )


def _out_of_memory(error):
    return "OutOfMemory" in type(error).__name__ or "out of memory" in str(error).lower()


def run(shot: Shot, notify=lambda event: None, check=lambda: None, device=None, *, batch=None):
    """Run in the caller. Retry a CUDA allocation failure once in a fresh result directory."""
    if not _run_lock.acquire(blocking=False):
        raise RuntimeError("当前已有一个 WorldVerse 任务在使用设备，请等待该任务完成")
    try:
        tracking = {}
        try:
            return _attempt(shot, notify, check, device, batch, tracking)
        except RuntimeError as error:
            if not _out_of_memory(error):
                raise
            if "OutOfMemory" not in type(error).__name__ and "cuda" not in str(error).lower():
                raise
            if "cpu" in str(error).lower() and "cuda" not in str(error).lower():
                raise
            report = tracking.get("report", {})
            options = _retry_options(shot, report)
            if options is None:
                raise
            previous = {
                "directory": tracking["directory"].name,
                "phase": report.get("failed_phase"),
                "elapsed_seconds": report.get("elapsed_seconds", 0),
                "plan": report["plan"],
                "reason": "CUDA OOM",
                "requested": asdict(shot.options),
            }
        # Leave the exception handler before collecting memory. Python tracebacks can
        # otherwise retain an entire forward pass, including activations and KV.
        if batch is not None:
            batch.clear()
        from .engine import release_caches

        release_caches()
        check()
        notify(
            Event(
                "retry",
                f"显存不足，已保留上次记录。改用 {options.vram_limit:.1f} GiB 预算逐层加载，原尺寸重试一次",
            )
        )
        try:
            return _attempt(replace(shot, options=options), notify, check, device, None, {}, previous)
        except RuntimeError as error:
            if _out_of_memory(error):
                raise MemoryLimitError(
                    "逐层加载后显存仍不足，请关闭其他 GPU 任务或在高级选项中降低显存预算、调整精度。也可手动降低输出尺寸或参考数。"
                ) from error
            raise
    except (RuntimeError, MemoryError) as error:
        if isinstance(error, (MemoryError, MemoryLimitError)) or _out_of_memory(error):
            if batch is not None:
                batch.clear()
            notify(Event("memory_stop", "可用内存或显存不足，停止本次生成，暂缓后续镜头"))
        raise
    finally:
        _run_lock.release()
