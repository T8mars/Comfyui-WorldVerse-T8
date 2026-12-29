"""One-shot GPU runtime. No server, no subprocess, no mutation of ComfyUI's torch install."""

from __future__ import annotations

import gc
import os
import platform
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
import shutil
import time
import weakref

import psutil
from PIL import Image
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .common import commit_file, identity, write_json
from .cuda_runtime import memory_info
from .compact import manifest_for, mode_options
from .lite import LiteDecoder
from .media import Clip
from .packing import fp8_probe, probe_quant
from .profiles import FAST_MODES, GIB, SAVER_MODES, plan_for
from .streaming import LayerPager, PrefixBudget, load_layers
from .weight_cache import WeightCache, CompactReader
from .worldverse.core.loader import load_model
from .worldverse.data import scene_to_pipeline_kwargs
from .worldverse.models import wan_dit
from .worldverse.models.wan_image_encoder import WanImageEncoder
from .worldverse.models.wan_text_encoder import HuggingfaceTokenizer, WanTextEncoder
from .worldverse.models.wan_vae import WanVideoVAE
from .worldverse.pipelines.checkpoint import _vae_state_dict_converter
from .worldverse.pipelines.worldverse_pipeline import WorldVersePipeline


class EncodingCache:
    """Small CPU-only LRU for identical input conditions. Never caches generated history."""

    def __init__(self, limit=384 * 1024**2):
        self.limit = limit
        self.entries = OrderedDict()
        self.total = 0

    def clear(self):
        self.entries.clear()
        self.total = 0

    def get(self, key, device):
        if key not in self.entries:
            return None
        self.entries.move_to_end(key)
        data = self.entries[key][0]
        if isinstance(data, dict):
            return {k: v.to(device) for k, v in data.items()}
        return data.to(device)

    def put(self, key, value):
        items = list(value.values()) if isinstance(value, dict) else [value]
        total = sum(v.nbytes for v in items)
        if total > self.limit:
            return
        if key in self.entries:
            self.total -= self.entries.pop(key)[1]
        while self.entries and self.total + total > self.limit:
            self.total -= self.entries.popitem(last=False)[1][1]
        cpu = (
            {k: v.detach().cpu() for k, v in value.items()}
            if isinstance(value, dict)
            else value.detach().cpu()
        )
        self.entries[key] = (cpu, total)
        self.total += total


class HostEmbedding(torch.nn.Module):
    """Gather the requested UMT5 rows on CPU instead of uploading a 2 GiB vocabulary."""

    def __init__(self, table):
        super().__init__()
        self.table = table

    def forward(self, ids):
        return self.table(ids.cpu()).to(ids.device)


_CACHE = EncodingCache()


def release_caches():
    _CACHE.clear()
    gc.collect()
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def _select_backend(request, device, notes, fast=False):
    dtype = torch.bfloat16
    if request == "sdpa":
        return "sdpa"
    try:
        backend = request if request == "cudnn" else wan_dit.resolve_attention_backend(request, device, dtype)
        # Common Windows builds have no bundled FlashAttention. Prefer a local
        # cuDNN call after testing both WorldVerse head widths against SDPA.
        if (request == "auto" and fast and backend == "sdpa" and os.name == "nt"
                and torch.cuda.get_device_capability(device)[0] >= 9):
            backend = "cudnn"
        if backend == "cudnn":
            for width in (64, 128):
                x = torch.arange(192 * 2 * width, device=device, dtype=torch.float32).view(1, 192, -1)
                k, v = (x / 17).sin().to(dtype), (x / 31).cos().to(dtype)
                q = k[:, :128]
                out = wan_dit.cudnn_attention(q, k, v, 2)
                ref = wan_dit.sdpa_attention(q, k, v, 2)
                if not torch.allclose(out, ref, atol=0.02, rtol=0.02):
                    raise ValueError("cuDNN 注意力数值校验失败")
            notes.append("cuDNN 注意力数值自检通过，不支持的形状会自动切回 SDPA。")
            return backend
        if backend == "sdpa":
            return backend
        # Probe both head widths, with unequal query and prefix lengths.
        for width in (64, 128):
            q = torch.ones((1, 64, 2 * width), device=device, dtype=dtype)
            k = torch.cat([q, q], 1)
            if backend == "sage":
                out = wan_dit.sage_attention(q, k, k, 2)
            else:
                out = wan_dit._flash_attention(q, k, k, 2, backend)
            if not torch.allclose(out, q, atol=0.04, rtol=0.04):
                raise ValueError("小张量数值校验失败")
        return backend
    except (OSError, ImportError, RuntimeError, ValueError, AttributeError, TypeError) as exc:
        notes.append(f"{request} 暂不可用，使用 PyTorch SDPA ({type(exc).__name__})")
        return "sdpa"


def _probe_fused(device, notes):
    from .fused import rotary

    for name in ("nvrtc", "triton"):
        try:
            if name == "nvrtc":
                op = rotary
            else:
                from .worldverse.models.kernels import fused_norm_rope as op
            for dim, heads in ((1024, 16), (5120, 40)):
                x = torch.linspace(-2.0, 1.0, 32 * dim, device=device).sin().view(1, 32, dim).bfloat16()
                norm = wan_dit.RMSNorm(dim).to(device=device, dtype=x.dtype)
                phase = torch.linspace(-3.0, 2.0, 32 * dim // heads // 2, device=device).reshape(32, 1, -1)
                freqs = torch.polar(torch.ones_like(phase), phase)
                expected = wan_dit.rope_apply(norm(x), freqs, heads)
                test = op(x, norm, freqs, heads)
                if not torch.allclose(test, expected, atol=0.02, rtol=0.02):
                    raise ValueError("融合旋转数值不符")
            return name, op
        except (ImportError, RuntimeError, AttributeError, ValueError, TypeError, OSError) as exc:
            notes.append(f"{name} 融合检测未通过 ({type(exc).__name__})")
    notes.append("使用原生 RMSNorm / RoPE")
    return None, None


def _free_cuda(device):
    free, total = memory_info(device)
    # Driver free excludes unused pytorch cache. Treat reserved inactive pages as reusable.
    return (
        min(total, free + max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)))
        / GIB
    )


class Renderer:
    def __init__(self, shot, info, report, root, emit, check, device=None, *, batch=None):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "生成需要 NVIDIA CUDA 显卡，请确认驱动和 CUDA 版 PyTorch。相机预演和工程保存仍可用"
            )
        self.shot, self.info, self.report, self.root = shot, info, report, root
        self.emit, self.check = emit, check
        self.device = torch.device(device if device is not None else "cuda")
        if self.device.type != "cuda" or torch.version.hip:
            raise RuntimeError("该版本的推理需要 NVIDIA CUDA。请确认 ComfyUI 设备设置")
        self.active = shot.path.prefix(shot.stop_at) if shot.stop_at else shot.path
        self.handles = []
        self.pager = self.text_pager = self.pipe = None
        self.config, self.paths, self.index, self.groups = manifest_for(info)
        self.owner = psutil.Process()
        self.loaded = False
        self.condition_files = None
        self.defer_vae = False
        self.transcode_q4 = False
        self.started = time.perf_counter()
        self.chunk_start = self.started
        self.chunk_count = 0
        self.step_start = []
        self.phase = "startup"
        self.is_studio = device is None
        # Single host renders pass None. Paired takes own one short-lived batch.
        self.batch = batch
        self.reuse = None
        self.warm_key = identity(
            info.fingerprint,
            shot.scene.fingerprint,
            shot.text,
            shot.size,
            shot.options,
            len(shot.path),
            str(self.device),
            str(torch.__version__),
        )
        self.report.update(
            {
                "torch": str(torch.__version__),
                "cuda": torch.version.cuda,
                "python": platform.python_version(),
                "cache_hits": [],
                "samples": 0,
                "sampled_peak_mib": {},
                "stage_peaks_mib": {},
            }
        )
        self.last_sample = 0
        self.low_ram_samples = 0
        self.low_gpu_samples = 0
        self.pressure_reclaimed = False
        self.window_start = self.started
        self.gpu_times = []

    def seconds(self):
        return round(time.perf_counter() - self.started, 4)

    def stats(self):
        free, total = memory_info(self.device)
        mem = self.owner.memory_info()
        info = {
            "allocated_mib": round(torch.cuda.memory_allocated(self.device) / 2**20),
            "reserved_mib": round(torch.cuda.memory_reserved(self.device) / 2**20),
            "device_free_mib": free // 2**20,
            "device_used_mib": round((total - free) / 2**20),
            "process_rss_mib": round(mem.rss / 2**20),
            "host_available_mib": round(psutil.virtual_memory().available / 2**20),
        }
        if hasattr(mem, "private"):
            info["process_commit_mib"] = round(mem.private / 2**20)
        if os.name == "nt":
            import ctypes

            # MEMORYSTATUSEX, including ullTotalPageFile and ullAvailPageFile.
            stat = (ctypes.c_ulonglong * 8)()
            stat[0] = ctypes.sizeof(stat)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                info["system_commit_mib"] = round((stat[3] - stat[4]) / 2**20)
        self.report["samples"] += 1
        for series in (
            self.report["sampled_peak_mib"],
            self.report["stage_peaks_mib"].setdefault(self.phase, {}),
        ):
            for key, value in info.items():
                if key in ("host_available_mib", "device_free_mib"):
                    name = "least_free_ram" if key == "host_available_mib" else "least_free_vram"
                    series[name] = min(series.get(name, value), value)
                else:
                    name = key.removesuffix("_mib")
                    series[name] = max(series.get(name, 0), value)
        self.last_sample = time.perf_counter()
        return info

    def sample(self):
        if time.perf_counter() - self.last_sample <= 0.7:
            return
        info = self.stats()
        available = info["host_available_mib"]
        # The planner cannot predict other programs opening during a long shot.
        # Stop before repeated page faults consume the Windows desktop. Only
        # check at safe layer boundaries, never interrupt final frame export.
        if self.phase not in ("weights", "prefill", "denoising"):
            self.low_ram_samples = self.low_gpu_samples = 0
            return
        floor = min(4096, max(2048, round(psutil.virtual_memory().total / (16 * 2**20))))
        self.low_ram_samples = self.low_ram_samples + 1 if available < floor else 0
        if self.low_ram_samples >= 2 or available < floor // 2:
            self.report["host_memory_stop_mib"] = available
            self.emit("memory_stop", "系统主存不足，正在停止本镜头并释放模型")
            raise RuntimeError(
                f"系统主存保护已停止当前镜头，可用内存仅 {available} MiB。"
                "已有画帧和断点将保留。请关闭占用内存的程序，或缩小画幅后再试。"
            )

        if os.name == "nt":
            self._guard_vram(info)

    def _guard_vram(self, info):
        # WDDM may page VRAM into system RAM long before a CUDA OOM is raised.
        # Try returning unused PyTorch segments once per low-memory episode.
        free = info["device_free_mib"]
        if free < 768 and not self.pressure_reclaimed and info["reserved_mib"] - info["allocated_mib"] >= 256:
            self.pressure_reclaimed = True
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()
            free = self.stats()["device_free_mib"]
        if free >= 1024:
            self.pressure_reclaimed = False
        self.low_gpu_samples = self.low_gpu_samples + 1 if free < 768 else 0
        if self.low_gpu_samples >= 2 or free < 384:
            self.report["device_memory_stop_mib"] = free
            self.emit("memory_stop", "显存余量不足，正在停止本镜头并释放模型")
            raise RuntimeError(
                f"显存保护已停止当前镜头，可用显存仅 {free} MiB。"
                "已写入的画帧和断点将保留。请调低显存预算或等其他 GPU 任务结束后再试。"
            )

    def mark(self):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.gpu_times.append(event)

    def begin_window(self):
        self.check()
        self.phase = "conditioning"
        self.window_start = time.perf_counter()
        self.sample()

    def begin_decode(self):
        self.check()
        self.phase = "decode"
        self.mark()
        self.sample()

    def plan_device(self):
        device = self.device
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("此版本需要支持 BF16 的 NVIDIA GPU")
        major, minor = torch.cuda.get_device_capability(device)
        if self.batch and self.batch.data:
            entries = (
                self._cache_key(field) in _CACHE.entries for field in ("context", "clip_feature", "vae")
            )
            if self.batch.data["key"] != self.warm_key or not self.shot.options.cache or not all(entries):
                self.batch.clear()
            else:
                self.reuse = self.batch.data
                self.batch.data = None
        free = _free_cuda(device)
        if self.reuse:
            free += self.reuse["gpu_bytes"] / GIB
        ram = psutil.virtual_memory()
        host_available = ram.available / GIB + (self.reuse["cpu_bytes"] / GIB if self.reuse else 0)
        active_options = mode_options(self.shot.options, self.info)
        self.plan = plan_for(
            active_options,
            self.shot.size,
            len(self.shot.path),
            len(self.shot.scene.images) - 1,
            gpu_gib=free,
            ram_gib=host_available,
            has_lite=bool(self.info.lite),
            capability=major * 10 + minor,
            geometry=self.shot.scene.kind == "spz",
        )
        if self.info.compact:
            self.report["compact_model"] = self.info.compact
            self.plan.notes.append(
                "直接加载 T8 " + self.info.compact.upper() + " 精简模型，无需转换或写入权重缓存"
            )
        self.gemm = self.plan.precision == "fp8" and fp8_probe(device)
        storage_mode = "fp4" if self.plan.precision == "nvfp4" else self.plan.precision
        self.quant_kernel = probe_quant(device, storage_mode, self.gemm, self.plan.notes)
        if self.plan.precision == "q4_k":
            self.report["gguf_backend"] = "nvrtc" if self.quant_kernel else "torch_tiled"
        if self.plan.precision == "q4_k" and self.plan.profile in FAST_MODES:
            self.report["matrix_backend"] = "bf16"
            if major >= 10 and self.quant_kernel is not None:
                from . import nvfp4
                try:
                    self.report["nvfp4_error"] = nvfp4.check(device, self.quant_kernel)
                    self.transcode_q4 = True
                    self.report["matrix_backend"] = "q4_k_to_nvfp4"
                    self.plan.notes.append("NVFP4 矩阵自检通过，Q4_K 在加载时逐矩阵转换，磁盘模型保持原样。")
                    if self.plan.resident < 40:
                        self.plan.notes.append("已开启按层加载。主存保存其余四位矩阵，速度取决于传输带宽。")
                except (AttributeError, ImportError, TypeError, RuntimeError, ValueError, OSError) as exc:
                    self.plan.notes.append(f"NVFP4 矩阵自检未通过，继续使用 Q4_K 和 BF16 ({str(exc)[:96]})")
            else:
                self.plan.notes.append("本机使用原有 Q4_K 解码与 BF16 乘法。")
        if self.plan.precision == "nvfp4":
            from . import nvfp4

            try:
                self.report["nvfp4_error"] = nvfp4.check(device, self.quant_kernel)
                self.report["nvfp4_backend"] = "scaled_mm"
            except (AttributeError, ImportError, TypeError, RuntimeError, ValueError, OSError) as exc:
                self.plan.precision = "fp4"
                self.report["nvfp4_backend"] = "weight_only"
                self.plan.notes.append(f"NVFP4 检测未通过，使用 FP4 权重和 BF16 运算 ({str(exc)[:118]})")
        if self.reuse and (
            self.plan.resident != self.reuse["resident"] or self.plan.precision != self.reuse["mode"]
            or self.transcode_q4 != self.reuse.get("transcode_q4", False)
        ):
            self.reuse = None
            gc.collect()
            torch.cuda.empty_cache()
        self.plan.backend = _select_backend(
            self.plan.backend, device, self.plan.notes, self.plan.profile in FAST_MODES
        )
        if self.plan.backend == "cudnn":
            self.report["sdpa_fallbacks"] = []
        self.norm_rotary = None
        if self.plan.fused:
            kind, self.norm_rotary = _probe_fused(device, self.plan.notes)
            self.report["rotary_backend"] = kind
            self.plan.fused = bool(kind)
        self.affine = None
        if self.plan.profile in FAST_MODES and self.plan.fused and self.quant_kernel is not None:
            from .fused import probe_affine
            self.affine = probe_affine(device, self.quant_kernel, self.plan.notes)
            self.report["fused_affine"] = self.affine is not None
        self.report["packed_cuda"] = bool(self.quant_kernel)
        if self.gemm == "post":
            self.plan.notes.append("本机使用 FP8 矩阵乘法，逐行和逐列缩放在乘法后执行")
        elif self.plan.precision == "fp8" and not self.gemm:
            self.plan.notes.append("本机逐行 FP8 矩阵乘法未通过检测，保留 FP8 权重，使用 BF16 运算")
        self.report.update(
            {
                "gpu": torch.cuda.get_device_name(device),
                "capability": f"{major}.{minor}",
                "ram_gib": round(ram.total / GIB, 2),
                "fp8_gemm": bool(self.gemm),
                "fp8_backend": self.gemm,
                "plan": self.plan.as_dict(),
                "before": self.stats(),
            }
        )
        history_kernel = None
        if self.plan.kv == "int8":
            from .history import probe_history

            history_kernel = probe_history(device, self.plan.notes)
            self.report["history_backend"] = "nvrtc" if history_kernel is not None else "torch_tiled"
            self.report["plan"] = self.plan.as_dict()
        if self.shot.options.cache and self.shot.options.condition_files:
            from .condition_files import ConditionFiles
            from . import INFERENCE_REVISION
            from importlib.metadata import PackageNotFoundError, version

            try:
                deps = [version(name) for name in ("transformers", "tokenizers", "ftfy")]
            except PackageNotFoundError:
                deps = []
            self.condition_files = ConditionFiles(
                self.root.parent, self.shot.size, len(self.shot.scene.images) - 1,
                self.shot.scene.kind == "camera_only",
                (INFERENCE_REVISION, self.report["gpu"], self.report["cuda"], *deps),
            )
        self.budget = PrefixBudget(self.plan, history_kernel)
        self.emit("plan", self.plan.label(), 0.01, plan=self.plan.as_dict())

    def _cache_key(self, field):
        scene = self.shot.scene
        inputs = (
            self.shot.text
            if field == "context"
            else (
                (scene.image_ids[scene.anchor], self.shot.size)
                if field == "clip_feature"
                else (scene.image_ids, scene.anchor, self.shot.size, scene.kind)
            )
        )
        return identity(field, self.info.fingerprint, inputs, str(self.device), self.report["torch"])

    def cached(self, field):
        if not self.shot.options.cache:
            return None
        key = self._cache_key(field)
        data = _CACHE.get(key, self.device)
        if data is None and self.condition_files:
            try:
                cpu = self.condition_files.read(key, field)
            except Exception as exc:
                self.report.setdefault("condition_warnings", []).append(f"{field}: {type(exc).__name__}")
                cpu = None
            if cpu is not None:
                _CACHE.put(key, cpu)
                data = _CACHE.get(key, self.device)
                self.report.setdefault("condition_reads", []).append(field)
        if data is not None:
            self.report["cache_hits"].append(field)
            self.emit("encode", f"复用条件编码 · {field}", 0.05)
        return data

    def cache_condition(self, field, data):
        if self.shot.options.cache:
            key = self._cache_key(field)
            _CACHE.put(key, data)
            if self.condition_files and key in _CACHE.entries:
                try:
                    saved = self.condition_files.write(key, field, _CACHE.entries[key][0])
                    record = "condition_writes" if saved else "condition_skipped"
                    self.report.setdefault(record, []).append(field)
                except Exception as exc:
                    self.report.setdefault("condition_warnings", []).append(f"{field}: {type(exc).__name__}")

    def release_encoder(self, field):
        self.stats()
        if field == "context":
            if self.text_pager:
                self.text_pager.close()
                self.text_pager = None
            self.pipe.text_encoder = None
            self.pipe.tokenizer = None
        else:
            self.pipe.image_encoder = None
        self.check()

    def _load_vae(self):
        return load_model(
            WanVideoVAE,
            self.paths["vae"],
            torch_dtype=torch.bfloat16,
            device="cpu",
            state_dict_converter=_vae_state_dict_converter,
        ).eval().requires_grad_(False)

    def stage(self, names):
        self.check()
        pipe = self.pipe
        if "text_encoder" in names and pipe.text_encoder is None:
            self.phase = "text"
            self.emit("encode", "编码场景描述 · UMT5", 0.025)
            pipe.tokenizer = HuggingfaceTokenizer(
                str(self.paths["tokenizer"]), seq_len=self.config["text_len"], clean="whitespace"
            )
            mapped = (
                self.plan.profile in SAVER_MODES
                or psutil.virtual_memory().available < 20 * GIB
                or os.getenv("WORLDVERSE_IO") == "mmap"
            )
            self.report["text_load"] = "mmap" if mapped else "sequential"
            module = load_model(
                WanTextEncoder,
                self.paths["text_encoder"],
                torch_dtype=torch.bfloat16,
                device="cpu",
                mmap=mapped,
            )
            module.eval().requires_grad_(False)
            pipe.text_encoder = module
            module.token_embedding = HostEmbedding(module.token_embedding)
            lazy = min(self.plan.gpu_budget, _free_cuda(self.device)) < 12
            for name, part in module.named_children():
                self.check()
                if name != "token_embedding" and (not lazy or name != "blocks"):
                    part.to(self.device)
            if lazy:
                self.text_pager = LayerPager(list(module.blocks), self.device, check=self.check)
        if "image_encoder" in names and pipe.image_encoder is None:
            self.phase = "image"
            self.emit("encode", "分析首图 · CLIP", 0.055)
            from .tensor_io import fast_read

            mapped = self.plan.profile not in FAST_MODES or not fast_read(self.device, spare=14)
            self.report["clip_load"] = "mmap" if mapped else "sequential"
            pipe.image_encoder = (
                load_model(
                    WanImageEncoder,
                    self.paths["image_encoder"],
                    mmap=mapped,
                    state_dict_converter=lambda state: {"model." + k: v for k, v in state.items()},
                    torch_dtype=torch.bfloat16,
                    device="cpu",
                )
                .eval()
                .requires_grad_(False)
                .to(self.device)
            )
        if "vae" in names:
            self.phase = "vae"
            if self.defer_vae:
                pipe.vae = self._load_vae()
                self.defer_vae = False
            pipe.vae.to(self.device)
        if "light_decoder" in names:
            pipe.light_decoder.to(self.device)
        if "dit" in names and not self.loaded:
            self.load_backbone()

    def load_backbone(self):
        pipe = self.pipe
        self.phase = "weights"
        self.emit("weights", "分片读取去噪器与相机控制分支", 0.08)
        torch.cuda.empty_cache()
        native = self.plan.precision == "nvfp4"
        storage = replace(self.plan, precision="fp4") if native else self.plan
        cache = None
        if self.info.compact:
            cache = CompactReader(self.info, storage, self.quant_kernel)
            cache.transcode_q4 = self.transcode_q4
        elif self.shot.options.disk_cache:
            cache = WeightCache(
                self.root.parent, self.info.fingerprint, storage, self.quant_kernel, self.plan.notes
            )

        def progress(done, total):
            self.sample()
            label = "复用缓存" if cache and cache.status == "hit" else "加载"
            self.emit(
                "weights",
                f"{label} {self.plan.precision.upper()} 权重   {done:,} / {total:,}",
                0.08 + 0.19 * done / total,
            )

        def writing(done, total):
            self.emit("weights", f"首次写入转换缓存   {done:,} / {total:,}", 0.27 + 0.03 * done / total)

        if self.reuse is not None:
            pipe.dit, pipe.control_branch = self.reuse["modules"]
            packed = self.reuse["packed"]
            self.reuse = None
            self.report["cache_hits"].append("denoiser")
            self.report["weight_cache"] = {"status": "batch"}
            self.emit("weights", "相邻镜头复用已加载的权重", 0.28)
        else:
            packed = load_layers(
                pipe,
                self.index,
                self.groups,
                self.device,
                storage,
                fp8_gemm=self.gemm,
                quant_kernel=self.quant_kernel,
                cache=cache,
                write_progress=writing,
                progress=progress,
                check=self.check,
            )
            if native:
                from .nvfp4 import configure

                configure(pipe.dit)
        if cache is not None and "weight_cache" not in self.report:
            self.report["weight_cache"] = {
                "status": cache.status,
                "bytes": cache.bytes,
                "key": cache.folder.name,
                "dense_reads": cache.dense_reads,
            }
            self.report["plan"] = self.plan.as_dict()
        self.report["denoiser_bytes"] = packed
        self.loaded = True
        for module in (pipe.dit, pipe.control_branch):
            wan_dit.enable_self_attention_backend(module, self.plan.backend)
            for child in module.modules():
                if isinstance(child, wan_dit.SelfAttention):
                    child.t8_norm_rotary = self.norm_rotary
                    child.t8_sdpa_fallbacks = self.report.get("sdpa_fallbacks")
                if isinstance(child, wan_dit.DiTBlock):
                    child.t8_ffn_rows = self.plan.ffn_rows
                    child.t8_affine = self.affine
                    if getattr(child, "camera_qk_proj", None) is not None:
                        child.camera_qk_proj.t8_no_cache = True
        pipe.dit.t8_history_slot = self.budget.slot
        pipe.control_branch.t8_stream_hints = True
        tail = list(pipe.dit.blocks)[self.plan.resident :]
        transfer = bool(tail and self.transcode_q4 and psutil.virtual_memory().available > 6 * GIB)
        self.pager = LayerPager(tail, self.device, self.plan.group, self.plan.prefetch, self.check,
                                coalesce=transfer)
        self.report["coalesced_groups"] = sum(g.slab is not None for g in self.pager.groups)
        # Bound both the copy queue and temporary RAM for small Q4 camera shots.
        if (transfer and self.plan.prefetch and self.plan.kv == "int8"
                and self.plan.group == 1 and self.plan.gpu_budget >= 7
                and self.shot.size[0] * self.shot.size[1] <= 416 * 240
                and self.shot.scene.kind == "camera_only" and len(self.shot.scene.images) == 1):
            self.pager.enable_staging(self.budget, self.report)

        def on_block(*_):
            self.check()
            self.sample()

        for block in pipe.dit.blocks:
            self.handles.append(block.register_forward_pre_hook(on_block))
        self.report["setup_seconds"] = self.seconds()
        self.report["after_load"] = self.stats()
        self.emit("weights", self.plan.label(), 0.30)

    def begin_chunk(self, start, count):
        self.check()
        self.phase = "prefill"
        # At 8→16 and 16→24 frames the prompt changes shape. Recycle unused
        # allocator blocks first, before attention needs bigger contiguous buffers.
        if start in (8, 16) and self.plan.estimated_prefix_gib >= 16:
            inactive = torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
            if inactive >= 2 * GIB:
                torch.cuda.empty_cache()
                self.report.setdefault("recycled_before_frames", []).append(start + 1)
        self.chunk_start = time.perf_counter()
        self.condition_seconds = round(self.chunk_start - self.window_start, 4)
        self.gpu_times = []
        self.mark()
        self.step_start = []
        self.chunk_count = count
        self.budget.reset()
        self.emit(
            "prefill",
            f"准备第 {start + 1}–{start + count} 帧的历史与相机",
            0.30 + 0.67 * start / len(self.active),
        )

    def denoising_step(self, start, step):
        self.check()
        self.phase = "denoising"
        self.mark()
        self.step_start.append(time.perf_counter() - self.chunk_start)
        portion = (start + self.chunk_count * (step + 0.3) / 4.5) / len(self.active)
        self.emit(
            "denoise",
            f"第 {start + 1}–{start + self.chunk_count} 帧   ·   第 {step + 1}/4 步",
            0.30 + 0.67 * portion,
            step=step + 1,
            start=start,
        )

    def output_chunk(self, start, rgb, render):
        self.mark()
        self.sample()
        self.phase = "write"
        write_start = time.perf_counter()
        # The pipeline delivers [1,F,C,H,W]. Move only this one chunk to host memory.
        array = (
            rgb[0].movedim(1, -1).mul(255).round_().clamp_(0, 255).to(device="cpu", dtype=torch.uint8).numpy()
        )
        left = None
        if self.sink.save_render:
            left = (
                render[0].float().mul(255).round_().clamp_(0, 255).to(device="cpu", dtype=torch.uint8).numpy()
            )
        for j, pixels in enumerate(array):
            self.sink.push(
                start + j, Image.fromarray(pixels), Image.fromarray(left[j]) if left is not None else None
            )
        self.sink.checkpoint()
        end = start + len(array)
        elapsed = self.seconds()
        current = self.stats()
        if len(self.gpu_times) == 7:
            # Prefill, four denoising steps, decoder. The CPU copy above has
            # already synchronized the stream, so no extra per-step waits.
            timings = [
                round(a.elapsed_time(b) * 0.001, 5) for a, b in zip(self.gpu_times, self.gpu_times[1:])
            ]
            current.update(
                prefill_seconds=timings[0], denoise_seconds=timings[1:5], decode_seconds=timings[5]
            )
        current["transfer_write_seconds"] = round(time.perf_counter() - write_start, 4)
        current["window_setup_seconds"] = self.condition_seconds
        if not self.report["chunks"]:
            self.report["first_block_seconds"] = elapsed
        current.update(
            {
                "start": start,
                "stop": end,
                "elapsed_seconds": elapsed,
                "compute_and_write_seconds": round(time.perf_counter() - self.chunk_start, 3),
                "step_offsets": [round(x, 4) for x in self.step_start],
                "prefix_cpu_mib": round(self.budget.host_bytes / 2**20),
                "prefix_gpu_mib": round(self.budget.gpu_bytes / 2**20),
            }
        )
        self.report["chunks"].append(current)
        write_json(self.root / "run_info.json", self.report)
        label = f"已写出 {end} / {len(self.active)} 帧"
        if self.report.get("preview", {}).get("interpolated_frames"):
            extra = self.report["preview"]["interpolated_frames"]
            label = f"快看已写出 {end + extra} 帧   ·   原生 {end} + 补间 {extra}"
        self.emit(
            "chunk",
            f"{label}   ·   {elapsed:.1f} 秒",
            0.30 + 0.67 * end / len(self.active),
            Image.fromarray(array[-1].copy()),
            **current,
        )

    def resume_state(self, rng):
        if self.shot.resume is None:
            return None
        checkpoint = Path(self.shot.resume).resolve()
        if checkpoint.suffix != ".safetensors" or checkpoint.stat().st_size > 1024**3:
            raise ValueError("请选择本工具产生的块断点文件")
        with safe_open(str(checkpoint), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            end = int(meta.get("end", 0))
            if meta.get("format") != "worldverse.state/1" or not 0 < end < len(self.active) or end % 8:
                raise ValueError("断点需位于目标结束前的完整块边界")
            if (
                self.shot.signature(self.info, self.plan, end) != meta["signature"]
                or str(self.gemm) != meta["fp8_gemm"]
                or meta.get("transcode_q4", "False") != str(self.transcode_q4)
            ):
                raise ValueError("断点与当前模型、素材、精度、种子或前段轨迹不一致")
            state = {name: f.get_tensor(name) for name in ("first", "last", "rng")}
            w, h = self.shot.size
            for key in ("first", "last"):
                if (
                    tuple(state[key].shape) != (1, 16, 8, h // 8, w // 8)
                    or state[key].dtype != torch.bfloat16
                ):
                    raise ValueError("断点历史形状或精度不符")
            rng.set_state(state["rng"])
        source = Clip.open(checkpoint.parent.parent)
        if source.count < end or source.size != tuple(self.shot.size):
            raise ValueError("断点源片段缺少前段序列")
        self.emit("resume", f"恢复 {end} 帧历史", 0.07)
        for i in range(end):
            self.check()
            shutil.copyfile(source.path(i), self.sink.folder / f"{i:06d}.png")
            if self.sink.save_render:
                src = source.directory / "guidance" / f"{i:06d}.png"
                if not src.exists():
                    raise ValueError("原始片段未保存引导帧，请关闭引导对比再续算")
                shutil.copyfile(src, self.root / "guidance" / src.name)
        shutil.copyfile(source.path(0), self.root / "cover.png")
        self.sink.count = end
        self.sink.checkpoint()
        self.report["resumed_frames"] = end
        return {**state, "end": end}

    def save_state(self, end, first, last, rng):
        if not self.shot.checkpoints or end % 8 or end >= len(self.shot.path):
            return
        directory = self.root / "state"
        directory.mkdir(exist_ok=True)
        target = directory / f"after_{end:06d}.safetensors"
        tmp = target.with_suffix(".tmp")
        meta = {
            "format": "worldverse.state/1",
            "signature": self.shot.signature(self.info, self.plan, end),
            "end": str(end),
            "fp8_gemm": str(self.gemm),
            "transcode_q4": str(self.transcode_q4),
        }
        save_file(
            {
                "first": first.cpu().contiguous(),
                "last": last.cpu().clone().contiguous(),
                "rng": rng.get_state().contiguous(),
            },
            str(tmp),
            metadata=meta,
        )
        commit_file(tmp, target)

    @torch.no_grad()
    def render(self, sink):
        self.sink = sink
        with torch.cuda.device(self.device):
            if self.is_studio:
                torch.cuda.reset_peak_memory_stats(self.device)
            self.plan_device()
            self.phase = "initialize"
            self.pipe = pipe = WorldVersePipeline._build_denoiser(
                self.config,
                self.index["weight_map"],
                mode="ar",
                device=self.device,
                torch_dtype=torch.bfloat16,
                vae_frame_batch_size=1,
            )
            # Camera-only LightVAE shots with cached input latents need only the VAE dimensions.
            self.defer_vae = (self.shot.options.cache and self.plan.decoder == "lite"
                              and self.shot.scene.kind == "camera_only")
            if self.defer_vae:
                pipe.vae = torch.nn.Module()
                pipe.vae.z_dim = self.config["dit"]["out_dim"]
                pipe.vae.upsampling_factor = 8
            else:
                pipe.vae = self._load_vae()
            if self.plan.decoder == "lite":
                pipe.light_decoder = (
                    LiteDecoder(self.info.lite, self.plan.lite_batch).to(dtype=torch.bfloat16).eval()
                )
            pipe.eval().requires_grad_(False)
            pipe.load_models_to_device = self.stage
            pipe.t8_runner = weakref.proxy(self)
            pipe.inference_optimizations = {"kv_cache": True, "condition_cache": self.plan.condition_cache}
            bundle = self.shot.scene.prepare(self.active, self.shot.size, self.shot.text)
            kwargs = scene_to_pipeline_kwargs(bundle, self.device, torch.bfloat16)
            kwargs.pop("num_frames", None)
            self.check()
            pipe(
                **kwargs,
                num_inference_steps=4,
                cfg_scale=1.0,
                shift=5.0,
                seed=self.shot.seed,
                control_scale=self.shot.guidance,
                stream_output=self.output_chunk,
            )
            torch.cuda.synchronize(self.device)
            self.report["skipped_vae_load"] = self.defer_vae
            self.report["infer_and_load_seconds"] = self.seconds()
            self.report["generated_fps"] = round(
                (sink.count - self.report.get("resumed_frames", 0)) / max(0.001, self.seconds()), 4
            )
            self.report["attempts"].append(self.plan.as_dict())

    def close(self, keep=False):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        if self.pager:
            groups = self.pager.groups
            if any(g.transferred_bytes for g in groups):
                self.report["paged_weight_bytes"] = sum(g.transferred_bytes for g in groups)
                self.report["cached_projection_bytes_saved"] = sum(g.skipped_bytes for g in groups)
            self.pager.close()
        if self.text_pager:
            self.text_pager.close()
        if self.is_studio:
            self.report["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated(self.device) / 2**20)
            self.report["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved(self.device) / 2**20)
        if self.pipe is not None:
            self.pipe.load_models_to_device = None
            self.pipe.t8_runner = None
            if keep and self.batch and self.loaded and self.shot.options.cache:
                self.pipe.dit.t8_history_slot = None
                mods = (self.pipe.dit, self.pipe.control_branch)
                sizes = {"cpu": 0, "cuda": 0}
                for mod in mods:
                    for tensor in list(mod.parameters()) + list(mod.buffers()):
                        if tensor.device.type in sizes:
                            sizes[tensor.device.type] += tensor.nbytes
                self.batch.data = {
                    "key": self.warm_key,
                    "modules": mods,
                    "mode": self.plan.precision,
                    "transcode_q4": self.transcode_q4,
                    "resident": self.plan.resident,
                    "packed": self.report["denoiser_bytes"],
                    "gpu_bytes": sizes["cuda"],
                    "cpu_bytes": sizes["cpu"],
                }
                self.report["held_for_batch_mib"] = round(sizes["cuda"] / 2**20)
            self.pipe = None
        self.pager = self.text_pager = None
        self.reuse = None
        self.phase = "released"
        gc.collect()
        torch.cuda.empty_cache()
        self.report["after_release"] = self.stats()
