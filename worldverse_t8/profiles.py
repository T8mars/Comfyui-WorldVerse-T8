"""Plan weights and the clean AR prefix together. Memory values here are estimates."""

from __future__ import annotations

from dataclasses import dataclass, asdict

GIB = 2**30
# Named starting points for available VRAM, not hard allocator guarantees.
SAVER_CAPS = {"saver8": 7.0, "saver12": 12.0, "saver16": 16.0}
SAVER_MODES = frozenset(("saver", *SAVER_CAPS))
FAST_MODES = frozenset(("turbo", "motion8"))
PROFILES = {
    "auto": "自动",
    "turbo": "全帧加速 · Turbo",
    "motion8": "运镜快看 · 8 个机位",
    "saver": "省显存",
    "balanced": "均衡",
    "draft": "极速试拍",
    "hd": "高分辨率试拍",
    "quality": "画质对照",
    "nvfast": "NVFP4 试拍",
    "saver8": "省显存 · 8G 级",
    "saver12": "省显存 · 12G 级",
    "saver16": "省显存 · 16G 级",
}
PRECISIONS = ("auto", "bf16", "fp8", "int8", "int4", "fp4", "nvfp4", "q4_k")
KV_MODES = ("auto", "hybrid", "cpu", "recompute", "int8")
BACKENDS = ("auto", "sdpa", "cudnn", "sage", "fa2", "fa3")
DECODERS = ("auto", "wan", "lite")


class MemoryLimitError(RuntimeError):
    """The current RAM or VRAM budget cannot safely accommodate a job."""


@dataclass(frozen=True)
class Options:
    profile: str = "auto"
    precision: str = "auto"
    kv: str = "auto"
    backend: str = "auto"
    decoder: str = "auto"
    vram_limit: float = 0
    group: int = 1
    prefetch: bool = True
    cache: bool = True
    fused: bool = False
    disk_cache: bool = False
    condition_files: bool = False

    def __post_init__(self):
        for key, values in (
            ("profile", PROFILES),
            ("precision", PRECISIONS),
            ("kv", KV_MODES),
            ("backend", BACKENDS),
            ("decoder", DECODERS),
        ):
            if getattr(self, key) not in values:
                raise ValueError(f"无效选项 {key}")
        if self.group not in (1, 2, 4) or not 0 <= self.vram_limit <= 512:
            raise ValueError("分组须为 1、2 或 4，显存限制须为 0–512 GiB")


@dataclass
class Plan:
    profile: str
    precision: str
    kv: str
    backend: str
    decoder: str
    gpu_budget: float
    free_host: float
    resident: int
    group: int
    prefetch: bool
    kv_gpu_gib: float
    estimated_prefix_gib: float
    estimate_weights_gib: float
    ffn_rows: int
    condition_cache: bool
    fused: bool
    lite_batch: int
    notes: list[str]

    def as_dict(self):
        return asdict(self)

    def label(self):
        return (
            f"{PROFILES[self.profile]} · {self.precision.upper()} · {self.backend.upper()} · "
            f"{self.resident}/40 层驻留 · KV {self.kv} · {self.decoder}"
        )


def memory_estimate(size, frames, references):
    """Weight-independent estimates for the largest actual clean prefix."""
    n = size[0] * size[1] // 256
    clean = min(16, max(0, (frames - 1) // 8) * 8)
    target = min(8, frames)
    # Backbone has all clean refs. The 20-layer control branch has no extra refs.
    prefix = n * ((clean + references) * 40 * 5120 + clean * 20 * 1024) * 4 / GIB
    joint = prefix + (n * target * (40 * 5120 + 20 * 1024) * 4 / GIB if clean + references else 0)
    return dict(tokens=n, history=clean, active=target, prefix=prefix, joint=joint)


def memory_budget(options: Options, available_gib: float) -> float:
    """Use the same upper bound for host memory requests and layer scheduling."""
    return min(
        available_gib, options.vram_limit or available_gib, SAVER_CAPS.get(options.profile, available_gib)
    )


def plan_for(options, size, frames, references, *, gpu_gib, ram_gib, has_lite, capability=0, geometry=False):
    notes = []
    if min(size) <= 0 or frames < 1 or references < 0:
        raise ValueError("尺寸、帧数或参考图数量无效")
    cap = SAVER_CAPS.get(options.profile)
    gpu = memory_budget(options, gpu_gib)
    if cap:
        notes.append(
            f"{PROFILES[options.profile]}以 {cap:g} GiB 为规划上限，另受当前可用显存和手动预算限制。"
            "仅作试拍起点，实际用量随画幅和参考图数变化。"
        )
    if gpu < 5:
        raise MemoryLimitError(f"当前只有 {gpu:.1f} GiB 可用显存。请先卸载其他模型或提高预算上限")
    quality = options.profile == "quality"
    saver = options.profile in SAVER_MODES
    fast = options.profile in FAST_MODES
    native_preview = options.profile == "nvfast" or (
        fast and capability >= 100 and options.precision == "fp4"
    )
    high_res = options.profile == "hd"
    draft = options.profile == "draft" or native_preview or high_res or fast
    precision = options.precision
    if quality:
        precision = "bf16"
    elif native_preview:
        precision = "nvfp4"
        notes.append("NVFP4 试拍优先采用四位矩阵乘法和融合旋转编码。细节与运动幅度可能改变，请对照 FP8。")
    elif precision == "auto" and options.profile == "saver8":
        precision = "int4"
        notes.append("原始模型按 INT4 权重分层加载。细节可能变化，可与精简 FP4 对照。")
    elif precision == "auto":
        precision = "bf16" if gpu >= 47 and not draft else ("fp8" if capability >= 89 else "int8")
    backend = options.backend if not quality else "sdpa"
    decoder = options.decoder
    if quality:
        decoder = "wan"
    if decoder == "auto" and options.profile in ("saver8", "saver12"):
        decoder = "lite"
    if decoder == "auto":
        decoder = "lite" if has_lite and draft else "wan"
    if decoder == "lite" and not has_lite:
        decoder = "wan"
        notes.append("缺少轻量解码器，使用随模型提供的 Wan VAE")
    if options.profile == "motion8":
        from .motion_preview import camera_indices

        frames = len(camera_indices(frames))
    params = memory_estimate(size, frames, references)
    prefix = params["prefix"]
    kv = options.kv
    if quality and kv == "int8":
        kv = "hybrid"
        notes.append("画质对照使用未量化历史")
    if fast and kv == "auto" and prefix >= 2 and gpu < 25:
        kv = "int8"
        notes.append("加速档将历史以 INT8 存放，减少窗口传输。需要原精度时请手动选择混合历史。")
    if precision == "q4_k" and kv == "auto" and prefix >= 8:
        kv = "int8"
        notes.append("GGUF 自动为较大的历史窗口使用 INT8，可能有少量画面差异。手选混合或主存历史可保留 BF16。")
    if high_res and kv == "auto":
        kv = "int8"
        notes.append("高分辨率试拍优先使用 INT8 历史和分块计算，不改变尺寸或帧数。运动和纹理会有差异。")
    if kv == "auto":
        kv = "cpu" if saver else "hybrid"
    # Keep the control path, time embedding, image/text projections and PDD head at BF16.
    weights = {
        "bf16": 32.20, "fp8": 16.95, "int8": 16.95, "int4": 10.0,
        "fp4": 10.85, "nvfp4": 10.85, "q4_k": 10.85,
    }[precision]
    if precision == "q4_k":
        if fast:
            notes.append("读取 GGUF Q4_K。通过原生 NVFP4 检测后在内存重新量化，纹理可能变化。")
        else:
            notes.append("GGUF Q4_K 按层解码为 BF16 运算，节省权重空间。历史缓存另计，速度取决于硬件。")
    if options.profile == "motion8":
        notes.append("运镜快看每条用至多 8 个原生机位，额外画面用运动补偿生成。用于选镜，不保存续算断点。")
    per_block = (weights - 1.65) / 40
    group = options.group if not saver else 1
    compact_prefetch = fast and precision == "q4_k" and capability >= 100 and group == 1 and gpu >= 7
    pref = bool(options.prefetch and not saver and (gpu > 15 or compact_prefetch))
    rows = params["tokens"] * max(params["active"], params["history"] + references)
    if kv == "recompute":
        rows = params["tokens"] * (params["active"] + params["history"] + references)
    # Reserve VAE, transient activations, tiled attention scratch and a clean margin.
    margin = 3.65 + min(14.0, rows * 0.000135) + (1.2 if geometry else 0) + (1.0 if saver else 0)
    # Large windows can bring allocator reservation several GiB beyond
    # live tensors. On WDDM this may spill into shared system memory.
    large_window = params["tokens"] >= 1400 and rows >= 19000
    if large_window:
        reserve = min(5.0, rows * 0.000145)
        margin += reserve
        notes.append(f"大画幅为历史激活和分配器额外预留 {reserve:.1f} GiB，前馈按 4096 行分块")
    if gpu < 14:
        margin = max(3.2, margin - 0.8)
    prefix_size = prefix * (0.52 if kv == "int8" else 1.0)
    if kv == "recompute":
        prefix_size = 0.0

    def allocate(margin, pref):
        room = max(0.0, gpu - margin)
        if room > weights + 0.4:
            resident = 40
        else:
            windows = 2 if pref else 1
            resident = max(0, min(39, int((room - 1.65) / per_block) - group * windows))
        penalty = group * per_block * (2 if pref else 1) if resident < 40 else 0
        left = max(0.0, room - (1.65 + resident * per_block) - penalty)
        return resident, left

    resident, left = allocate(margin, pref)
    if saver:
        resident = min(resident, round(0.48 * gpu / per_block))
    kv_limit = min(left, prefix_size) if kv in ("hybrid", "int8") else 0.0
    host_weights = per_block * (40 - resident)
    host_history = max(0.0, prefix_size - kv_limit)
    minimum = host_history + host_weights + 3.5
    # A full 720p window with 25 GiB of host history also needs space for
    # paged weights, CUDA staging and the OS. On the test laptop only 265 MiB
    # remained free despite satisfying the tensor-only estimate. Scale the
    # extra room with the offloaded prefix, leaving small previews unchanged.
    margin_host = min(7.5, max(0.0, (host_history - 12.0) * 0.6)) if large_window else 0.0
    preferred = minimum + margin_host
    protect = options.kv == "auto" and ram_gib < preferred
    if kv != "recompute" and (ram_gib < minimum or protect):
        kv = "recompute"
        kv_limit = 0.0
        margin += params["tokens"] * params["active"] * 0.000135
        # Keep normal prefetch when only the extra system headroom is missing.
        pref = pref and ram_gib >= minimum
        resident, left = allocate(margin, pref)
        if ram_gib < minimum:
            notes.append("主存无法容纳完整历史缓存，逐步重算干净前缀并保留所有历史机位")
        else:
            notes.append(
                f"主存保护已启用，当前可用 {ram_gib:.1f} GiB，建议保留 {preferred:.1f} GiB 可用主存。"
                "自动改为重算历史，耗时会增加。可先释放主存或缩小试拍画幅。"
            )
    elif kv != "recompute" and margin_host:
        notes.append(
            f"预计主存中的历史约 {host_history:.1f} GiB，建议启动时可用主存至少 {preferred:.1f} GiB。"
            + (
                "当前余量较小，手动历史设置可能导致系统分页。建议改用自动或重算。"
                if ram_gib < preferred
                else ""
            )
        )
    if pref and resident < 40 and group > 1:
        notes.append("多层预取会增加显存保留和主存开销。显存紧张时建议每组 1 层或关闭预取。")
    if per_block * (40 - resident) + 1.5 > ram_gib:
        raise MemoryLimitError(f"可用主存只有 {ram_gib:.1f} GiB，请释放内存或改用更低位宽的权重")
    return Plan(
        options.profile,
        precision,
        kv,
        backend,
        decoder,
        round(gpu, 2),
        round(ram_gib, 2),
        resident,
        group,
        pref and resident < 40,
        round(kv_limit, 3),
        round(prefix, 3),
        weights,
        4096 if saver or gpu < 16 or large_window else 12288,
        bool(options.cache and not saver),
        bool((options.fused or native_preview or high_res or fast) and not quality),
        1 if saver or gpu < 14 else 4,
        notes,
    )
