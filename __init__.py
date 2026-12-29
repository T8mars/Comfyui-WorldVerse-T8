"""ComfyUI V3 extension. This folder contains the entire inference engine."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from PIL import Image
import numpy as np
import torch
from comfy_api.latest import ComfyExtension, io, ui, InputImpl
import comfy.model_management as mm
from comfy.utils import ProgressBar
import folder_paths

from .worldverse_t8.camera import PRESETS, EASINGS, DEFAULT_KEYS, MAX_FRAMES, CameraPath, fit_size
from .worldverse_t8.common import new_dir, safe_child, read_json
from .worldverse_t8.guidance import make_mask, overlay
from .worldverse_t8.jobs import Shot, run, clip_checkpoint, pair_shots, run_pair
from .worldverse_t8.media import Clip, compare_clips
from .worldverse_t8.models import model_choices, inspect_model
from .worldverse_t8.profiles import (
    Options,
    PROFILES,
    PRECISIONS,
    KV_MODES,
    BACKENDS,
    DECODERS,
    GIB,
    memory_budget,
)
from .worldverse_t8.scene import Scene, load_scene
from .worldverse_t8.preview import path_board
from .worldverse_t8.lessons import LESSONS, practice

folder_paths.add_model_folder_path("worldverse", str(Path(folder_paths.models_dir) / "worldverse"))

Model = io.Custom("WV_MODEL")
SceneIn = io.Custom("WV_SCENE")
Camera = io.Custom("WV_PATH")
Movie = io.Custom("WV_CLIP")
CAT = "T8/WorldVerse AR"
check = mm.throw_exception_if_processing_interrupted


def _folder():
    return safe_child(Path(folder_paths.get_output_directory()), "WorldVerse", must_exist=False)


def _input(name):
    return safe_child(Path(folder_paths.get_input_directory()), name.strip().replace("\\", "/"))


def _out(name):
    return safe_child(_folder(), name.strip().replace("\\", "/"))


def _image(pil):
    return torch.from_numpy(np.array(pil.convert("RGB"), np.float32) / 255.0)[None]


def _to_video(output, *extra):
    name = output.parent.relative_to(Path(folder_paths.get_output_directory()).resolve()).as_posix()
    return io.NodeOutput(
        InputImpl.VideoFromFile(str(output)),
        str(output),
        *extra,
        ui=ui.PreviewVideo([ui.SavedResult(output.name, name, io.FolderType.output)]),
    )


def _models():
    return model_choices(folder_paths.get_folder_paths("worldverse"))


def _choice(key, values, default, title, advanced=False, tip=None):
    return io.Combo.Input(
        key, options=list(values), default=default, display_name=title, advanced=advanced, tooltip=tip
    )


def _int(key, title, default=0, lo=0, hi=MAX_FRAMES, advanced=False, step=1):
    return io.Int.Input(
        key, display_name=title, default=default, min=lo, max=hi, step=step, advanced=advanced
    )


def _float(key, title, default=0.0, lo=0.0, hi=100.0, step=0.01, advanced=False):
    return io.Float.Input(
        key, display_name=title, default=default, min=lo, max=hi, step=step, advanced=advanced
    )


def _bool(key, title, default=False, advanced=False, tip=None):
    return io.Boolean.Input(key, display_name=title, default=default, advanced=advanced, tooltip=tip)


def _str(key, title, default="", multiline=False, advanced=False):
    return io.String.Input(
        key,
        display_name=title,
        default=default,
        multiline=multiline,
        dynamic_prompts=False,
        advanced=advanced,
    )


def _interval():
    return [
        _int("start", "起始帧 · 从 0 开始"),
        _int("stop", "结束帧 · 不包含，0 到末尾"),
        _int("step", "每隔 N 帧取 1 帧", 1, 1),
    ]


def _fps():
    return _float("fps", "播放帧率", 8, 1, 240, 0.1)


def _schema(node_id, label, inputs, outputs, tip="", category="", output=False):
    return io.Schema(
        node_id="T8WV" + node_id,
        display_name="WV · " + label,
        category=CAT + category,
        inputs=inputs,
        outputs=outputs,
        is_output_node=output,
        description=tip,
        search_aliases=["WorldVerse", label, "T8"],
    )


@dataclass(frozen=True)
class Descriptor:
    root: Path
    options: Options
    lite: Path | None = None


class SelectModel(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _schema(
            "Model",
            "模型与显存",
            [
                _choice(
                    "model_name",
                    ["auto", *_models()],
                    "auto",
                    "模型目录",
                    tip="扫描 models/worldverse 以及 extra_model_paths.yaml 中的 worldverse",
                ),
                _choice(
                    "profile",
                    PROFILES,
                    "auto",
                    "性能档",
                    tip="turbo 全帧加速，motion8 以 8 个原生机位和运动补间快速选镜（9–32 帧，不支持断点）。两档在支持的设备上可能使用 NVFP4 运算，细节会变化。saver8 / 12 / 16 按 7 / 12 / 16 GiB 规划。quality 用 BF16，nvfast 适用完整或 FP4 模型。",
                ),
                _choice("precision", PRECISIONS, "auto", "权重精度",
                        tip="选择 WorldVerse-AR-GGUF-Q4_K 模型时保留 auto 或选 q4_k，无须其他 GGUF 节点"),
                _choice("decoder", DECODERS, "auto", "解码器"),
                _float("vram_limit", "显存预算 GiB · 0 自动", 0, 0, 512, 0.5),
                _choice("kv", KV_MODES, "auto", "历史缓存", True),
                _choice("backend", BACKENDS, "auto", "注意力", True),
                _choice("group", ["1", "2", "4"], "1", "每组层数", True),
                _bool("prefetch", "预取下一组", True, True,
                      tip="小画幅 Q4_K 加速任务在主存充足时可临时锁定最多 3.5 GiB 系统内存。关闭预取可停用。"),
                _bool("cache", "复用条件编码", True, True),
                _bool("fused", "试用融合算子", False, True),
                _bool("full_check", "校验全部 SHA-256", False, True),
                _bool("disk_cache", "转换权重磁盘缓存 · 每档约 10–33 GiB", False, True),
                io.Boolean.Input(
                    "condition_files", display_name="跨启动复用首图和提示词编码", default=False,
                    advanced=True, optional=True,
                    tooltip="需同时启用复用条件编码。将编码后的素材保存在输出目录 _wv_cache/conditions，最多 512 MiB。共享机器请保持关闭。",
                ),
            ],
            [Model.Output("model"), io.String.Output("summary")],
            "只检查权重与记录参数。执行生成节点时才加载到显卡，原始权重保持只读。",
        )

    @classmethod
    def execute(
        cls,
        model_name,
        profile,
        precision,
        decoder,
        vram_limit,
        kv,
        backend,
        group,
        prefetch,
        cache,
        fused,
        full_check,
        disk_cache=False,
        condition_files=False,
    ):
        models = _models()
        if not models:
            raise FileNotFoundError(
                "请将完整的 WorldVerse-AR 放在 models/worldverse 下，或配置 extra_model_paths.yaml 的 worldverse"
            )
        if model_name == "auto" and len(models) > 1:
            raise ValueError("发现多个 WorldVerse-AR，请从列表明确选择模型")
        if model_name != "auto" and model_name not in models:
            raise FileNotFoundError("模型路径或名称已改变。请重新扫描模型目录，并在模型与显存节点重新选择。")
        root = next(iter(models.values())) if model_name == "auto" else models[model_name]
        prog = ProgressBar(1000) if full_check else None
        info = inspect_model(
            root, full=full_check, check=check, progress=lambda x, y: prog.update_absolute(int(x * 1000 / y))
        )
        opts = Options(
            profile,
            precision,
            kv,
            backend,
            decoder,
            vram_limit,
            int(group),
            prefetch,
            cache,
            fused,
            disk_cache,
            bool(condition_files),
        )
        from .worldverse_t8.compact import mode_options

        mode_options(opts, info)
        return io.NodeOutput(Descriptor(root, opts, info.lite), info.summary)


class ImageScene(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _schema(
            "ImageScene",
            "单图建场",
            [
                io.Image.Input("image"),
                _float("fov", "假定水平视场角", 65, 5, 160, 0.5),
                _str("prompt", "场景描述", "", True),
                _int("image_index", "批次选图 · -1 仅接受单张", -1, -1, 99999, True),
            ],
            [SceneIn.Output("scene")],
            "输入首图，单张素材会自动创建相机。批图需要明确选择索引。",
        )

    @classmethod
    def execute(cls, image, fov, prompt, image_index):
        if image.ndim != 4 or image.shape[-1] < 3 or len(image) == 0:
            raise ValueError("需要标准 IMAGE 格式 [B,H,W,3]")
        if (image_index < 0 and len(image) > 1) or image_index >= len(image):
            raise ValueError(f"输入有 {len(image)} 张图，请指定 0 至 {len(image) - 1} 之间的图片索引")
        frame = image[max(0, image_index), :, :, :3].detach().cpu().float()
        if not torch.isfinite(frame).all():
            raise ValueError("图像包含无效数值")
        rgb = Image.fromarray(frame.clamp(0, 1).mul(255).round_().byte().numpy())
        return io.NodeOutput(Scene.single(rgb, fov, prompt))


class Depth(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _schema(
            "Depth",
            "单图深度引导",
            [
                SceneIn.Input("scene"),
                _float("median", "场景中距", 3.0, 0.01, 10000, 0.1),
                _float("strength", "层次强度", 0.9, 0, 2, 0.05),
                _bool("invert", "输入深度图为黑近白远"),
                io.Image.Input("depth_map", optional=True, display_name="灰度深度图 · 可选"),
            ],
            [SceneIn.Output("scene"), io.Image.Output("relative_depth")],
            "不接深度图时在 CPU 上加载本地 Depth-Anything-V2-Small-hf。默认白近黑远。输出场景可接多条轨迹，每帧按位姿计算遮挡。",
            category="/几何",
        )

    @classmethod
    def execute(cls, scene, median, strength, invert, depth_map=None):
        from .worldverse_t8.depth import rgbd_scene, depth_preview

        field = None
        if depth_map is not None:
            if depth_map.ndim != 4 or len(depth_map) != 1 or depth_map.shape[-1] < 1:
                raise ValueError("请接入一张与首图对应的灰度深度图")
            field = depth_map[0, :, :, :3].detach().float().cpu().mean(dim=-1).numpy()
        out = rgbd_scene(
            scene,
            folder_paths.get_folder_paths("worldverse"),
            field=field,
            median=median,
            strength=strength,
            invert=invert,
            check=check,
        )
        return io.NodeOutput(out, _image(depth_preview(out)))


class PathNode(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _schema(
            "Path",
            "相机路径",
            [
                SceneIn.Input("scene"),
                _choice(
                    "motion", PRESETS, "push", "运镜", tip=" · ".join(f"{k} {v}" for k, v in PRESETS.items())
                ),
                _int("frames", "总帧数", 32, 1),
                _float("distance", "位移", 0.65, 0, 100, 0.005),
                _float("degrees", "转角 °", 9.0, 0, 360, 0.5),
                _choice("ease", EASINGS, "smooth", "缓动"),
                _float("scale", "位移倍率", 1.0, 0.001, 10000, 0.01),
                _float("subject_x", "弧绕中心 X", 0.5, 0, 1, 0.01, True),
                _float("subject_y", "弧绕中心 Y", 0.5, 0, 1, 0.01, True),
                _float("focus", "主体距离", 1.0, 0.001, 10000, 0.01, True),
                _str("keys", "自定义关键帧 JSON", json.dumps(DEFAULT_KEYS, ensure_ascii=False), True, True),
                _int("preview_frame", "预演帧 · 从 0 开始", 0, 0, MAX_FRAMES, True),
                _int("preview_width", "预演宽 · 0 自动", 0, 0, 16384, True, 16),
                _int("preview_height", "预演高 · 0 自动", 0, 0, 16384, True, 16),
            ],
            [Camera.Output("path"), io.Image.Output("diagram"), io.String.Output("metrics")],
            "无需模型即可预演。按素材坐标指定注视点，左上为 (0,0)。预演仅展示裁切与相机示意。",
        )

    @classmethod
    def execute(
        cls,
        scene,
        motion,
        frames,
        distance,
        degrees,
        ease,
        scale,
        subject_x,
        subject_y,
        focus,
        keys,
        preview_frame,
        preview_width,
        preview_height,
    ):
        path = scene.path(
            preset=motion,
            frames=frames,
            distance=distance,
            degrees=degrees,
            easing=ease,
            subject=(subject_x, subject_y),
            focus=focus,
            keys=json.loads(keys) if motion == "keyframes" else None,
            scale=scale,
        )
        scene.validate_path(path)
        size = (
            (preview_width, preview_height) if preview_width and preview_height else fit_size(scene.size, 512)
        )
        return io.NodeOutput(
            path,
            _image(path_board(scene, path, size, min(preview_frame, len(path) - 1))),
            json.dumps(path.metrics(scene.divisor), ensure_ascii=False),
        )


class Practice(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _schema(
            "Practice",
            "随包练习镜头",
            [_choice("name", LESSONS, next(iter(LESSONS)), "选择运镜")],
            [
                SceneIn.Output("scene"),
                Camera.Output("path"),
                Movie.Output("clip"),
                io.Image.Output("contact_sheet"),
                io.Image.Output("reference"),
            ],
            "将预生成的 32 帧样片和工程复制到当前输出目录。无需模型，可直接练习剪辑、对比或补帧。配置模型后可将场景和轨迹接入 AR 生成。",
            category="/素材",
        )

    @classmethod
    def execute(cls, name):
        scene, path, clip = practice(Path(__file__).resolve().parent / "examples", _folder(), name, check)
        return io.NodeOutput(scene, path, clip, _image(clip.preview()), _image(scene.image))


class ReadScene(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _schema(
            "ReadScene",
            "导入标定场景",
            [
                _str("directory", "相对于 input 的目录", "worldverse/scene"),
                _bool("ignore_geometry", "移除几何与遮罩"),
                _bool("validate", "检查所有深度与遮罩", True),
                _int("references", "COLMAP 选取参考张数", 4, 1, 48, True),
            ],
            [
                SceneIn.Output("scene"),
                Camera.Output("path"),
                io.Image.Output("reference"),
                io.String.Output("summary"),
            ],
            "官方格式、便携工程或去畸变的 COLMAP 针孔工程。只读取 ComfyUI/input 下的本地文件。",
            category="/素材",
        )

    @classmethod
    def fingerprint_inputs(cls, directory, **kwargs):
        root = _input(directory)
        files = [
            *root.glob("*"),
            *root.glob("reference/*"),
            *root.glob("scene/*"),
            *root.glob("scene/reference/*"),
            *root.glob("sparse/*"),
            *root.glob("sparse/0/*"),
            *root.glob("images/*"),
        ]
        return sorted((str(p.name), p.stat().st_size, p.stat().st_mtime_ns) for p in files if p.is_file())

    @classmethod
    def execute(cls, directory, ignore_geometry, validate, references=4):
        root = _input(directory)
        if (root / "scene" / "meta.json").exists():
            root = safe_child(root, "scene")
        if (root / "images").is_dir() and not (root / "meta.json").is_file():
            from .worldverse_t8.colmap import load_colmap

            scene = load_colmap(root, references, check)
        else:
            scene = load_scene(root, validate_values=validate and not ignore_geometry, check=check)
        if ignore_geometry:
            scene = scene.without_guidance()
        path = scene.original_path
        msg = {
            "reference_count": len(scene.images),
            "size": scene.size,
            "kind": scene.kind,
            "frames": len(path),
            "prompt": scene.prompt,
            "units": scene.units,
            "divisor": scene.divisor,
            **path.metrics(scene.divisor),
        }
        return io.NodeOutput(scene, path, _image(scene.image), json.dumps(msg, ensure_ascii=False))


class ImportPath(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _schema(
            "ImportPath",
            "复用相机轨迹",
            [
                SceneIn.Input("scene"),
                _str("filename", "相对于 input 的路径", "worldverse/camera.json"),
                _bool("align", "对齐新首图", True),
                _float("scale", "位移倍率", 1.0, 0.001, 10000, 0.01),
            ],
            [Camera.Output("path"), io.Image.Output("diagram")],
            "载入本地 camera.json，保留原始帧数。",
            category="/素材",
        )

    @classmethod
    def fingerprint_inputs(cls, filename, **kwargs):
        return _input(filename).stat().st_mtime_ns

    @classmethod
    def execute(cls, scene, filename, align, scale):
        path = CameraPath.load(_input(filename))
        if align:
            path = path.rebase(scene.poses[scene.anchor], scene.intrinsics[scene.anchor], scale)
        scene.validate_path(path)
        return io.NodeOutput(path, _image(path_board(scene, path, fit_size(scene.size, 512))))


class TrimPath(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _schema(
            "TrimPath",
            "截取或重排时间",
            [
                Camera.Input("path"),
                _int("frames", "目标帧数", 16, 1),
                _choice("mode", ["prefix", "retime"], "prefix", "处理方式"),
                _choice("ease", EASINGS, "linear", "缩时曲线"),
            ],
            [Camera.Output("path")],
            "prefix 保留原速截取开头。retime 重采样整段轨迹，预渲染和遮罩需要重建。",
        )

    @classmethod
    def execute(cls, path, frames, mode, ease):
        return io.NodeOutput(path.prefix(frames) if mode == "prefix" else path.retime(frames, ease))


class JoinPath(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _schema(
            "Join",
            "接续运镜",
            [
                Camera.Input("first"),
                Camera.Input("second"),
                _int("hold", "连接处停留帧数", 0),
                _float("scale", "后段位移倍率", 1.0, 0.001, 10000, 0.01),
            ],
            [Camera.Output("path"), io.Image.Output("diagram"), io.Int.Output("frames")],
            "将第二条轨迹对齐到第一段末帧，保留全部前段并去掉重复机位。接续的帧数为两段之和减一，再加停留。",
        )

    @classmethod
    def execute(cls, first, second, hold, scale):
        from .worldverse_t8.preview import motion_plot

        path = first.append(second, hold, scale)
        return io.NodeOutput(path, _image(motion_plot(path, len(first) - 1, 832, 420)), len(path))


class SaveScene(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _schema(
            "SaveScene",
            "另存轨迹与场景",
            [
                SceneIn.Input("scene"),
                Camera.Input("path"),
                _str("name", "名称", "镜头设计"),
                _bool("include_scene", "附带首图、参考图和几何", True),
            ],
            [io.String.Output("directory"), io.Image.Output("diagram")],
            "无需加载生成模型。写入 output/WorldVerse/projects 下的新目录，几何场景可能较大。",
            category="/素材",
            output=True,
        )

    @classmethod
    def execute(cls, scene, path, name, include_scene):
        check()
        scene.validate_path(path)
        folder = new_dir(_folder() / "projects", name)
        if include_scene:
            scene.export(folder / "scene", path, include_guidance=True)
        check()
        path.save(folder / "camera.json")
        board = path_board(scene, path, fit_size(scene.size, 512), len(path) - 1)
        board.save(folder / "path.png")
        return io.NodeOutput(str(folder), _image(board), ui=ui.PreviewText(str(folder)))


def _render_in_host(model, shots, keep=0):
    device = mm.get_torch_device()
    if device.type != "cuda":
        raise ValueError("AR 生成需要 NVIDIA CUDA。路径预演可在 CPU 完成")
    pbar = ProgressBar(1000)

    def notify(e):
        check()
        preview = ("JPEG", e.preview, 768) if e.preview is not None else None
        pbar.update_absolute(max(1, int(e.fraction * 1000)), 1000, preview)

    with torch.cuda.device(device):
        requested = int(memory_budget(model.options, mm.get_total_memory(device) / GIB) * GIB)
        if mm.get_free_memory(device) < requested:
            mm.free_memory(requested, device)
        mm.soft_empty_cache()
        try:
            if len(shots) == 1:
                return run(shots[0], notify, check, device)
            return run_pair(shots, keep, notify, check, device)
        finally:
            mm.soft_empty_cache()


class Render(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _schema(
            "Render",
            "AR 生成",
            [
                Model.Input("model"),
                SceneIn.Input("scene"),
                Camera.Input("path"),
                _str("title", "镜头名", "镜头 A"),
                _int("width", "宽 · 0 自适应", 0, 0, 16384, False, 16),
                _int("height", "高 · 0 自适应", 0, 0, 16384, False, 16),
                io.Int.Input(
                    "seed",
                    display_name="固定种子",
                    default=42,
                    min=0,
                    max=0x1FFFFFFFFFFFFF,
                    control_after_generate=False,
                ),
                _str("prompt", "留空使用建场描述", "", True),
                _float("guidance", "几何引导强度", 1.0, 0.0, 3.0, 0.05, True),
                _bool("compare", "保存引导帧", False, True),
                _bool("checkpoints", "保存断点", True, True),
                _int("stop_at", "暂停位置 · 8 的倍数", 0, 0, MAX_FRAMES, True, 8),
                _str("resume", "断点相对路径 · 接片段时填保留帧数", "", False, True),
                Movie.Input("continue_from", optional=True, display_name="沿用前段 · 可选"),
            ],
            [Movie.Output("clip"), io.Image.Output("contact_sheet"), io.String.Output("run_info")],
            "本机 AR 生成。宽高都为 0 时适配 512 长边。沿用前段可接生成或历史片段，断点栏填保留帧数，留空取末个可用断点。未接片段时可填 output/WorldVerse 下的断点相对路径。",
        )

    @classmethod
    def execute(
        cls,
        model,
        scene,
        path,
        title,
        width,
        height,
        seed,
        prompt,
        guidance,
        compare,
        checkpoints,
        stop_at,
        resume,
        continue_from=None,
    ):
        check()
        if bool(width) != bool(height):
            raise ValueError("自适应时宽高都设为 0。指定尺寸时两项都必须是 16 的正倍数")
        size = (width, height) if width else fit_size(scene.size, 512)
        if continue_from is not None:
            source = clip_checkpoint(_folder(), continue_from, resume, len(path))
        else:
            source = _out(resume) if resume.strip() else None
        shot = Shot(
            model.root,
            scene,
            path,
            _folder(),
            size,
            title=title,
            prompt=prompt or None,
            seed=seed,
            options=model.options,
            lite=model.lite,
            fps=None,
            guidance=guidance,
            compare=compare,
            checkpoints=checkpoints,
            resume=source,
            stop_at=stop_at,
        )
        shot.validate()
        result = _render_in_host(model, (shot,))
        data = dict(result.report, folder=result.directory.name)
        return io.NodeOutput(
            result.clip, _image(result.clip.preview()), json.dumps(data, ensure_ascii=False, indent=2)
        )


class RenderPair(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _schema(
            "RenderPair",
            "双路线连拍",
            [
                Model.Input("model"), SceneIn.Input("scene"),
                Camera.Input("path_a", display_name="相机 A"), Camera.Input("path_b", display_name="相机 B"),
                _str("title", "镜头名", "双路线"),
                _int("width", "宽 · 0 自适应", 416, 0, 16384, False, 16),
                _int("height", "高 · 0 自适应", 240, 0, 16384, False, 16),
                io.Int.Input("seed_a", display_name="种子 A", default=42, min=0, max=0x1FFFFFFFFFFFFF,
                             control_after_generate=False),
                io.Int.Input("seed_b", display_name="种子 B", default=42, min=0, max=0x1FFFFFFFFFFFFF,
                             control_after_generate=False),
                _int("keep", "B 沿用 A 前几帧 · 0 独立", 0, 0, MAX_FRAMES, False, 8),
                _str("prompt", "留空使用建场描述", "", True),
                _float("guidance", "几何引导强度", 1.0, 0.0, 3.0, 0.05, True),
            ],
            [Movie.Output("clip_a"), Movie.Output("clip_b"), io.Image.Output("contact_sheets"),
             io.String.Output("run_info")],
            "同一首图顺序生成 A、B，条件兼容时复用权重，退出即释放。保留前段需相同种子和机位，"
            "按 8 帧对齐。换种子或使用运镜快看时设为 0。改动任一输入会重跑两条。",
        )

    @classmethod
    def execute(cls, model, scene, path_a, path_b, title, width, height, seed_a, seed_b, keep, prompt, guidance):
        check()
        if bool(width) != bool(height):
            raise ValueError("请同时设置宽高，或同时设为 0 以自适应")
        size = (width, height) if width else fit_size(scene.size, 512)
        shot = Shot(model.root, scene, path_a, _folder(), size, title=title, prompt=prompt or None,
                    seed=seed_a, options=model.options, lite=model.lite, fps=None, guidance=guidance,
                    checkpoints=model.options.profile != "motion8")
        pair = pair_shots(shot, path_b, seed_b, keep)
        a, b = _render_in_host(model, pair, keep)
        data = {key: dict(r.report, folder=r.directory.name) for key, r in (("A", a), ("B", b))}
        # Contact sheets for one- and two-frame clips can have different widths.
        images = [r.clip.preview() for r in (a, b)]
        w, h = max(i.width for i in images), max(i.height for i in images)
        previews = []
        for image in images:
            canvas = Image.new("RGB", (w, h), "#15191c")
            canvas.paste(image, ((w - image.width) // 2, 0))
            previews.append(_image(canvas))
        return io.NodeOutput(a.clip, b.clip, torch.cat(previews, dim=0),
                             json.dumps(data, ensure_ascii=False, indent=2))


class LoadClip(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _schema(
            "LoadClip",
            "读取历史片段",
            [_str("directory", "output/WorldVerse 下的目录", "")],
            [Movie.Output("clip"), io.Image.Output("contact_sheet"), io.String.Output("run_info")],
            "从历史片段直接选帧、调速和导出。",
            category="/后期",
        )

    @classmethod
    def fingerprint_inputs(cls, directory, **kwargs):
        return safe_child(_out(directory), "clip.json").stat().st_mtime_ns

    @classmethod
    def execute(cls, directory):
        root = _out(directory)
        clip = Clip.open(root)
        report = read_json(safe_child(root, "run_info.json"))
        return io.NodeOutput(clip, _image(clip.preview()), json.dumps(report, ensure_ascii=False, indent=2))


class GetFrames(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _schema(
            "Frames",
            "选帧为 IMAGE",
            [Movie.Input("clip"), *_interval(), _int("max_mib", "批次内存上限 MiB", 1024, 16, 16384)],
            [io.Image.Output("images")],
            "将指定帧段转换为标准浮点 RGB 批次。长片建议分段取帧。",
            category="/后期",
        )

    @classmethod
    def execute(cls, clip, start, stop, step, max_mib):
        return io.NodeOutput(torch.from_numpy(clip.take(start, stop, step, max_mib=max_mib, check=check)))


class SaveVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _schema(
            "Export",
            "导出视频与帧序列",
            [Movie.Input("clip"), _fps(), *_interval(), _bool("png", "另存选段 PNG 序列")],
            [io.Video.Output("video"), io.String.Output("file")],
            "调整播放帧率只需重新封装。完整 PNG 始终随原片保留。",
            category="/后期",
            output=True,
        )

    @classmethod
    def execute(cls, clip, fps, start, stop, step, png):
        clip.indices(start, stop, step)
        dest = new_dir(_folder() / "exports", f"{clip.directory.name}_{fps:g}fps")
        file = clip.export(dest / "video.mp4", fps, start, stop, step, check=check)
        if png:
            clip.export_frames(dest / "frames", start, stop, step, check=check)
        return _to_video(file)


class Smooth(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _schema(
            "Smooth",
            "运动补帧导出",
            [
                Movie.Input("clip"),
                _fps(),
                _choice("factor", ["2", "3", "4"], "3", "补帧倍率"),
                _float("strength", "运动补偿强度", 1.0, 0, 1, 0.05),
                *_interval(),
            ],
            [io.Video.Output("video"), io.String.Output("file")],
            "在 CPU 上补帧。原 8 fps 选 3 倍后为 24 fps，时长不变。强度 0 线性混合，1 运动补偿。",
            category="/后期",
            output=True,
        )

    @classmethod
    def execute(cls, clip, fps, factor, strength, start, stop, step):
        from .worldverse_t8.interpolate import export_motion

        target = new_dir(_folder() / "exports", f"motion_{factor}x") / "smooth.mp4"
        prog = ProgressBar(1000)
        result = export_motion(
            clip,
            target,
            fps,
            int(factor),
            strength,
            start,
            stop,
            step,
            check=check,
            progress=lambda n, total: prog.update_absolute(int(1000 * n / total)),
        )
        return _to_video(result)


class Edit(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        cuts = []
        for tag, label in (("a", "A"), ("b", "B")):
            cuts.extend(
                [
                    _int(tag + "_start", label + " 起始帧"),
                    _int(tag + "_stop", label + " 结束帧 · 0 到末尾"),
                    _bool(tag + "_reverse", label + " 倒放"),
                    _int(tag + "_step", label + " 步长", 1, 1, MAX_FRAMES, True),
                ]
            )
        return _schema(
            "Edit",
            "剪辑与叠化",
            [
                Movie.Input("first", display_name="镜头 A"),
                Movie.Input("second", display_name="镜头 B"),
                *cuts,
                _int("overlap", "叠化帧数 · 0 硬切", 0, 0, 240),
                _fps(),
                _choice("fit", ["pad", "crop"], "pad", "按首段画幅适配"),
                _str("title", "剪辑版本名", "剪辑版"),
            ],
            [io.Video.Output("video"), io.String.Output("file"), Movie.Output("clip")],
            "对已有帧做选段、倒放、硬切或叠化。结束帧不包含。将第三个输出连接到下一组剪辑可以继续加段。",
            category="/后期",
            output=True,
        )

    @classmethod
    def execute(
        cls,
        first,
        second,
        a_start,
        a_stop,
        a_reverse,
        a_step,
        b_start,
        b_stop,
        b_reverse,
        b_step,
        overlap,
        fps,
        fit,
        title,
    ):
        from .worldverse_t8.edit import Cut, Timeline

        timeline = Timeline(
            [Cut(first, a_start, a_stop, a_step, a_reverse), Cut(second, b_start, b_stop, b_step, b_reverse)],
            overlap,
            fit,
        )
        prog = ProgressBar(timeline.count)
        clip = timeline.export(_folder(), fps, title, check, lambda i, n: prog.update_absolute(i))
        return _to_video(clip.directory / "prediction.mp4", clip)


class LoopEdit(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _schema(
            "Loop",
            "循环收尾",
            [
                Movie.Input("clip", display_name="已有镜头"),
                _choice(
                    "mode",
                    ["match", "dissolve", "pingpong"],
                    "pingpong",
                    "循环方式",
                    tip="match 为同机位回环校色，dissolve 为首尾叠化，pingpong 为去掉重复端点的往返。",
                ),
                _int("window", "校色过渡或叠化帧数", 12, 1, 240),
                _float("strength", "回环校色强度", 1.0, 0, 1),
                _bool("trim", "同机位回环去掉末帧", True),
                _fps(),
                _str("title", "新版本名", "循环版"),
            ],
            [
                io.Video.Output("video"),
                io.String.Output("file"),
                Movie.Output("clip"),
                io.String.Output("report"),
            ],
            "直接处理原有帧。只有 match 需要首尾相同的完整相机记录。叠化长度须小于片长的一半。往返会倒放运动。源片始终保留。",
            category="/后期",
            output=True,
        )

    @classmethod
    def execute(cls, clip, mode, window, strength, trim, fps, title):
        from .worldverse_t8.loop import Loop

        task = Loop(clip, mode, window, strength, trim)
        progress = ProgressBar(task.count)
        result = task.export(_folder(), fps, title, check, lambda i, n: progress.update_absolute(i))
        return _to_video(
            result.directory / "prediction.mp4", result, json.dumps(task.recipe(fps), ensure_ascii=False)
        )


class Compare(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _schema(
            "Compare",
            "同步对比 A / B",
            [Movie.Input("left"), Movie.Input("right"), _fps()],
            [io.Video.Output("video"), io.String.Output("file")],
            "按相同百分比进度并排播放，便于门窗、主体和边缘漂移对比。",
            category="/后期",
            output=True,
        )

    @classmethod
    def execute(cls, left, right, fps):
        video = compare_clips(
            left, right, new_dir(_folder() / "exports", "AB") / "comparison.mp4", fps, check
        )
        return _to_video(video)


class Coverage(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _schema(
            "Coverage",
            "几何覆盖预览",
            [
                SceneIn.Input("scene"),
                Camera.Input("path"),
                _int("frame", "检查帧", 0),
                io.Boolean.Input(
                    "cpu_preview",
                    display_name="SPZ 使用 CPU 预览",
                    optional=True,
                    default=False,
                    advanced=True,
                ),
            ],
            [
                io.Image.Output("rendering"),
                io.Image.Output("heatmap"),
                io.Mask.Output("opacity"),
                io.Float.Output("coverage"),
            ],
            "橙色表示缺少覆盖，绿色表示遮罩保留区域。SPZ 可用 CPU 单帧预览，生成仍需 NVIDIA 显卡。",
            category="/几何",
        )

    @classmethod
    def execute(cls, scene, path, frame, cpu_preview=False):
        device = "cpu" if cpu_preview else mm.get_torch_device()
        data, heat, value = overlay(scene, path, frame, device=device, check=check)
        return io.NodeOutput(
            torch.from_numpy(data[None, :, :, :3].copy()),
            _image(heat),
            torch.from_numpy(data[None, :, :, 4].copy()),
            value,
        )


class MaskScene(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _schema(
            "Mask",
            "编辑几何遮罩",
            [
                SceneIn.Input("scene"),
                Camera.Input("path"),
                io.Mask.Input("mask"),
                _bool("invert", "白色区域重新生成", True),
                _float("threshold", "二值阈值", 0.5, 0, 1, 0.01),
            ],
            [SceneIn.Output("scene"), io.Mask.Output("keep_mask")],
            "支持一张遮罩应用到整片，或每帧一张。输出首帧白色代表保留。自动最近邻缩放至素材尺寸。",
            category="/几何",
        )

    @classmethod
    def execute(cls, scene, path, mask, invert, threshold):
        if mask.ndim == 2:
            mask = mask[None]
        if mask.ndim != 3 or len(mask) not in (1, len(path)):
            raise ValueError("遮罩批次数量应为 1 或与轨迹帧数一致")

        def provider(i):
            img = mask[0 if len(mask) == 1 else i].detach().float().cpu()
            arr = (
                torch.nn.functional.interpolate(img[None, None], size=scene.size[::-1], mode="nearest")[
                    0, 0
                ].numpy()
                >= threshold
            )
            return ~arr if invert else arr

        modified = make_mask(
            scene, path, new_dir(_folder() / "masks", "keep") / "mask.npy", provider, check=check
        )
        return io.NodeOutput(modified, torch.from_numpy(provider(0).astype(np.float32))[None])


class SolveMotion(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        from .worldverse_t8.tracking import MAX_TRACK

        return _schema(
            "SolveMotion",
            "提取视频运镜",
            [
                _int("first", "起始帧 · 从 0 开始", 0, 0, 1000000),
                _int("stride", "帧间隔", 1, 1, 10000),
                _int("limit", "最多取样帧数", 32, 2, MAX_TRACK),
                _float("fov", "原视频水平视角", 65, 5, 160, 0.5),
                _int("smoothing", "平滑半径", 2, 0, 8),
                _int("references", "新场景参考图数", 1, 1, 12),
                _float("median", "场景中距", 3.0, 0.01, 10000, 0.1, True),
                _float("strength", "深度层次", 0.9, 0, 2, 0.05, True),
                io.Video.Input("video", optional=True, display_name="原始视频"),
                io.Image.Input("frames", optional=True, display_name="连续帧 · 与视频二选一"),
                io.Image.Input("depth_map", optional=True, display_name="首帧深度 · 可选"),
            ],
            [
                SceneIn.Output("scene"),
                Camera.Output("path"),
                io.Image.Output("diagram"),
                io.String.Output("tracking"),
            ],
            "在 CPU 跟踪静景，拟合相对机位。需要 OpenCV 和首帧深度。单张参考时保留视差引导。",
            category="/素材",
        )

    @classmethod
    def execute(
        cls,
        first,
        stride,
        limit,
        fov,
        smoothing,
        references,
        median,
        strength,
        video=None,
        frames=None,
        depth_map=None,
    ):
        import io as streams
        from .worldverse_t8.tracking import read_samples, solve_motion

        if (video is None) == (frames is None):
            raise ValueError("原始视频和连续 IMAGE 帧请只接入一项")
        if video is not None:
            window = getattr(video, "get_active_trim_window", lambda: (0, 0))()
            crop = getattr(video, "get_active_crop_rect", lambda: None)()
            if any(window) or crop:
                raise ValueError("已在上游裁切或截取的视频，请用视频分解节点输出的 IMAGE 批次，避免读到原片")
            filename = video.get_stream_source()
            if not isinstance(filename, streams.BytesIO):
                if (
                    not isinstance(filename, (str, Path))
                    or "://" in str(filename)
                    or not Path(filename).is_file()
                ):
                    raise ValueError("请连接本地原始视频，或输入连续 IMAGE 帧")
            samples = read_samples(filename, first, stride, limit, check)
        else:
            if frames.ndim != 4 or frames.shape[3] < 3:
                raise ValueError("需要 RGB 连续 IMAGE 批次")

            def convert():
                for i in range(first, min(len(frames), first + limit * stride), stride):
                    check()
                    item = frames[i, :, :, :3].detach().cpu().float()
                    if not torch.isfinite(item).all():
                        raise ValueError(f"第 {i + 1} 帧含无效数值")
                    yield Image.fromarray(item.clamp(0, 1).mul(255).round_().byte().numpy())

            samples = convert()
        field = None
        if depth_map is not None:
            if depth_map.ndim != 4 or len(depth_map) != 1:
                raise ValueError("首帧深度需为单张白近黑远灰度图")
            field = depth_map[0, :, :, :3].detach().float().cpu().mean(dim=-1).numpy()
        bar = ProgressBar(limit)
        scene, report = solve_motion(
            samples,
            folder_paths.get_folder_paths("worldverse"),
            fov=fov,
            references=references,
            median=median,
            strength=strength,
            smoothing=smoothing,
            field=field,
            check=check,
            progress=lambda i: bar.update_absolute(i, limit),
        )
        bar.update_absolute(limit, limit)
        path = scene.original_path
        board = path_board(scene, path, fit_size(scene.size, 512), len(path) - 1)
        report.update(first=first, stride=stride)
        return io.NodeOutput(scene, path, _image(board), json.dumps(report, ensure_ascii=False, indent=2))


class Transfer(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _schema(
            "Transfer",
            "转移相机运镜",
            [
                SceneIn.Input("scene"),
                Camera.Input("path"),
                _float("scale", "位移倍率", 1.0, 0.001, 10000, 0.01),
                _int("frames", "新帧数 · 0 保持原时序", 0),
            ],
            [Camera.Output("path"), io.Image.Output("diagram")],
            "将相对运动套到目标素材，用目标首机位和内参重新对齐。",
        )

    @classmethod
    def execute(cls, scene, path, scale, frames):
        from .worldverse_t8.tracking import transfer

        out = transfer(path, scene, scale, frames)
        return io.NodeOutput(out, _image(path_board(scene, out, fit_size(scene.size, 512), len(out) - 1)))


class WorldVerseExtension(ComfyExtension):
    async def get_node_list(self):
        return [
            SelectModel,
            ImageScene,
            Depth,
            PathNode,
            Practice,
            ReadScene,
            ImportPath,
            TrimPath,
            JoinPath,
            SaveScene,
            Render,
            RenderPair,
            LoadClip,
            GetFrames,
            SaveVideo,
            Smooth,
            Compare,
            Edit,
            LoopEdit,
            Coverage,
            MaskScene,
            SolveMotion,
            Transfer,
        ]


async def comfy_entrypoint():
    return WorldVerseExtension()
