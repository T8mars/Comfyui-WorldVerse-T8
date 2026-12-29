"""Layer-local weight and history placement for one WorldVerse-AR task."""

from __future__ import annotations

from contextlib import nullcontext
import mmap
import weakref

import psutil
import torch
from torch import nn
from safetensors import safe_open

from .packing import PackedLinear, eligible
from .history import compress, expand_into
from .profiles import GIB
from .tensor_io import fast_read, source_tensors
from .worldverse.utils.inference_cache import cached_cross_kv


_MIB = 1 << 20


class _TransferWindow:
    """Two reusable buffers. CPU writes wait for DMA, GPU writes wait for the last layer."""

    def __init__(self, host, device):
        self.host = host
        self.gpu = torch.empty(host.numel(), dtype=torch.uint8, device=device)
        self.uploaded = None
        # Pair the allocator's original stream with a possible side-stream
        # first write. Recycled GPU storage may still have outstanding work.
        self.finished = torch.cuda.current_stream(device).record_event()

    def upload(self, source):
        if self.uploaded is not None:
            self.uploaded.synchronize()
        size = source.numel()
        staging = self.host[:size]
        staging.copy_(source)
        stream = torch.cuda.current_stream(self.gpu.device)
        if self.finished is not None:
            stream.wait_event(self.finished)
        target = self.gpu[:size]
        target.copy_(staging, non_blocking=True)
        self.uploaded = stream.record_event()
        return target

    def release(self):
        self.finished = torch.cuda.current_stream(self.gpu.device).record_event()


class _HostPages:
    """Task-owned CPU pages. Never leave GiBs of pinned cache in a shared host."""

    LIMIT = 3584 * _MIB
    PAGE = 128 * _MIB

    def __init__(self, device, report):
        self.device = device
        self.report = report
        self.pages = []
        self.history = []
        self.bytes = 0
        self.stopped = False
        self.stream = torch.cuda.current_stream(device)
        self.reset_history()

    def reset_history(self):
        # Chunks are serialized on this stream and output is flushed to CPU
        # before the next window. The last prefix is no longer referenced.
        self.index = self.offset = 0

    def reserve(self, size):
        if self.stopped or size <= 0 or self.bytes + size > self.LIMIT:
            return None
        if psutil.virtual_memory().available < 18 * GIB:
            self.stopped = True
            return None
        try:
            runtime = torch.cuda.cudart()
            if not all(hasattr(runtime, name) for name in ("cudaHostRegister", "cudaHostUnregister")):
                return None
            # Own a page-aligned anonymous mapping per slab. frombuffer keeps
            # the mapping alive until the very last view goes away. Returning
            # large pages to the OS avoids a high-water mark in host allocators.
            page = torch.frombuffer(mmap.mmap(-1, size), dtype=torch.uint8)
            if page.data_ptr() % 4096:
                self.stopped = True
                return None
            result = int(runtime.cudaHostRegister(page.data_ptr(), size, 0))
        except (OSError, RuntimeError, TypeError, AttributeError, MemoryError, ValueError):
            self.stopped = True
            return None
        if result:
            self.stopped = True
            self.report["host_registration_fallback"] = result
            return None
        self.pages.append(page)
        self.bytes += size
        self.report["staging_mib"] = round(self.bytes / _MIB, 2)
        return page

    def save(self, packed, scales):
        size = packed.nbytes + scales.nbytes
        if self.stopped or size > self.PAGE or torch.cuda.current_stream(self.device) != self.stream:
            return None
        if self.offset + size > self.PAGE:
            self.index += 1
            self.offset = 0
        if self.index >= len(self.history):
            page = self.reserve(self.PAGE)
            if page is None:
                self.stopped = True
                return None
            self.history.append(page)
        part = self.history[self.index][self.offset : self.offset + size]
        self.offset += (size + 255) // 256 * 256
        data = part[:packed.nbytes].view(packed.dtype).view_as(packed)
        factors = part[packed.nbytes:].view(scales.dtype).view_as(scales)
        data.copy_(packed, non_blocking=True)
        factors.copy_(scales, non_blocking=True)
        return data, factors

    def close(self):
        if not self.pages:
            return
        self.stopped = True
        try:
            self.stream.synchronize()
        finally:
            errors = []
            with torch.cuda.device(self.device):
                runtime = torch.cuda.cudart()
                for page in reversed(self.pages):
                    result = int(runtime.cudaHostUnregister(page.data_ptr()))
                    if result:
                        errors.append(result)
            self.history.clear()
            self.pages.clear()
            self.report["staging_released"] = not errors
            if errors:
                self.report["staging_release_errors"] = errors


class PrefixBudget:
    """Only the clean prefix is retained. The suffix is never stored per layer."""

    def __init__(self, plan, fast=None):
        self.plan = plan
        self.fast = fast
        self.pages = None
        self.reset()

    def reset(self):
        self.gpu_bytes = 0
        self.host_bytes = 0
        if self.pages is not None:
            self.pages.reset_history()

    def slot(self):
        return PrefixSlot(self)


class PrefixSlot:
    def __init__(self, budget):
        self.budget = budget
        self.filled = False
        self.storage = []

    def store(self, key, value):
        if self.filled or key.shape != value.shape:
            raise ValueError("历史 K/V 形状或状态不符")
        self.filled = True
        self.compressed = self.budget.plan.kv == "int8"
        for data in (key, value):
            if self.compressed:
                packed, scales = compress(data, self.budget.fast)
            else:
                packed, scales = data, None
            nbytes = packed.nbytes + (scales.nbytes if scales is not None else 0)
            if self.budget.gpu_bytes + nbytes <= self.budget.plan.kv_gpu_gib * GIB:
                # k may be a view into a larger activation. Keep only the prefix.
                saved = packed.contiguous() if packed._base is None else packed.clone()
                self.budget.gpu_bytes += nbytes
            else:
                pages = self.budget.pages
                result = pages.save(packed, scales) if pages is not None and scales is not None else None
                if result is not None:
                    saved, scales = result
                else:
                    saved = packed.to(device="cpu", copy=True).contiguous()
                    if scales is not None:
                        scales = scales.cpu()
                self.budget.host_bytes += nbytes
            self.storage.append((saved, scales))

    def combine(self, saved, tail):
        prefix, scales = saved
        n = prefix.shape[1]
        out = tail.new_empty(tail.shape[0], n + tail.shape[1], tail.shape[2])
        if scales is None:
            out[:, :n].copy_(prefix, non_blocking=True)
        else:
            expand_into(out[:, :n], prefix, scales, self.budget.fast)
        out[:, n:].copy_(tail)
        return out

    def append_target(self, key, value):
        return self.combine(self.storage[0], key), self.combine(self.storage[1], value)


class _Group:
    """Temporary CUDA copies are discarded, never copied back over CPU master weights."""

    def __init__(self, blocks, device, *, coalesce=False):
        self.device = device
        self.parts = []
        self.slab = self.active = self.window = None
        self.spans = []
        self.ready = None
        self.live = False
        self.cross = []
        self.skipped_bytes = self.transferred_bytes = 0
        optional = []
        for block in blocks:
            # Store only cross-attention K/V modules at the end of the slab.
            # Self-attention, query, output, and camera projections are always needed.
            cross = getattr(block, "cross_attn", None)
            optional_modules = set()
            if coalesce and cross is not None and hasattr(cross, "_text_kv"):
                self.cross.append(cross)
                for key in ("k", "v", "norm_k", "k_img", "v_img", "norm_k_img"):
                    sub = getattr(cross, key, None)
                    if sub is not None:
                        optional_modules.update(sub.modules())
            for module in block.modules():
                parts = optional if module in optional_modules else self.parts
                for mapping in (module._parameters, module._buffers):
                    for name, tensor in mapping.items():
                        if tensor is not None and tensor.device.type == "cpu":
                            parts.append((mapping, name, tensor))
        self.hot_count = len(self.parts)
        self.parts.extend(optional)
        if coalesce and self.parts:
            self._coalesce(blocks[0])

    def _coalesce(self, block):
        """One copy per paged group. Keep CPU storage pageable and only one copy at rest."""
        total = 0
        for _, _, item in self.parts:
            if not item.is_contiguous() or item.requires_grad or not item.numel():
                return
            self.spans.append((total, total + item.nbytes))
            total += (item.nbytes + 255) // 256 * 256
        if total > 512 * 2**20 or len(self.parts) < 2:
            return
        old = getattr(block, "t8_transfer", None)
        if old is not None and old.numel() == total and all(
            item.data_ptr() == old.data_ptr() + start
            for (_, _, item), (start, _) in zip(self.parts, self.spans)
        ):
            self.slab = old
            return
        buf = torch.empty(total, dtype=torch.uint8, device="cpu")
        # Only modules owned by this renderer opt in, never the host's models.
        for i, ((mapping, name, item), (a, b)) in enumerate(zip(self.parts, self.spans)):
            view = buf[a:b].view(item.dtype).view_as(item)
            view.copy_(item)
            if isinstance(item, nn.Parameter):
                view = nn.Parameter(view, requires_grad=False)
            mapping[name] = view
            self.parts[i] = mapping, name, view
        block.t8_transfer = self.slab = buf

    def stage(self, stream):
        if self.live:
            return
        self.live = True
        with torch.cuda.stream(stream) if stream is not None else nullcontext():
            if self.slab is not None:
                count, size = len(self.parts), self.slab.numel()
                if 0 < self.hot_count < count and self.cross and all(cached_cross_kv(c) for c in self.cross):
                    count = self.hot_count
                    size = self.spans[count][0]
                    self.skipped_bytes += self.slab.numel() - size
                self.transferred_bytes += size
                if self.window is not None:
                    self.active = self.window.upload(self.slab[:size])
                else:
                    self.active = self.slab[:size].to(device=self.device, non_blocking=True)
                for i in range(count):
                    mapping, name, tensor = self.parts[i]
                    a, b = self.spans[i]
                    mapping[name] = self.active[a:b].view(tensor.dtype).view_as(tensor)
            else:
                for mapping, name, tensor in self.parts:
                    mapping[name] = tensor.to(device=self.device, non_blocking=True)
            if stream is not None:
                self.ready = stream.record_event()

    def enter(self):
        if self.ready is not None:
            current = torch.cuda.current_stream(self.device)
            current.wait_event(self.ready)
            if self.active is not None:
                self.active.record_stream(current)
            else:
                for mapping, name, _ in self.parts:
                    mapping[name].record_stream(current)
            self.ready = None

    def restore(self):
        if self.live:
            if self.window is not None:
                self.window.release()
            for mapping, name, source in self.parts:
                mapping[name] = source
            self.active = None
            self.ready = None
            self.live = False


class LayerPager:
    """Install reversible hooks on this pipeline only."""

    def __init__(self, blocks, device, group_size=1, prefetch=False, check=lambda: None, *, coalesce=False):
        self.device = device
        self.handles = []
        self.groups = []
        self.pages = None
        self.stream = torch.cuda.Stream(device=device) if prefetch and len(blocks) > group_size else None
        self.check = check
        self_ref = weakref.ref(self)
        for start in range(0, len(blocks), group_size):
            members = blocks[start : start + group_size]
            if coalesce:
                check()
            group = _Group(members, device, coalesce=coalesce)
            index = len(self.groups)
            self.groups.append(group)

            def begin(module, args, i=index):
                pager = self_ref()
                if pager is None:
                    return
                pager.check()
                current = pager.groups[i]
                current.stage(None)
                current.enter()
                if pager.stream is not None and i + 1 < len(pager.groups):
                    pager.groups[i + 1].stage(pager.stream)

            def end(module, args, result, i=index):
                pager = self_ref()
                if pager is not None:
                    pager.groups[i].restore()

            self.handles.append(members[0].register_forward_pre_hook(begin))
            self.handles.append(members[-1].register_forward_hook(end, always_call=True))

    def enable_staging(self, budget, report):
        if (self.stream is None or len(self.groups) < 3
                or any(group.slab is None for group in self.groups)):
            return
        memory = psutil.virtual_memory()
        # Restrict page locking to machines with headroom. Small-memory
        # desktops keep the original pageable path, as does prefetch off.
        if memory.total < 48 * GIB or memory.available < 18 * GIB + _HostPages.LIMIT:
            return
        size = max(group.slab.numel() for group in self.groups)
        if size > 256 * _MIB:
            return
        size = (size + 4095) // 4096 * 4096
        self.pages = _HostPages(self.device, report)
        pair = [self.pages.reserve(size) for _ in range(2)]
        if any(buf is None for buf in pair):
            self.pages.close()
            return
        try:
            windows = [_TransferWindow(buf, self.device) for buf in pair]
        except torch.cuda.OutOfMemoryError:
            self.pages.close()
            # Return to normal layer-by-layer allocations, including the
            # existing lower-budget retry if the task itself cannot fit.
            report["staging_skipped"] = "gpu_memory"
            return
        for i, group in enumerate(self.groups):
            group.window = windows[i % 2]
        budget.pages = self.pages

    def close(self):
        try:
            if self.stream is not None:
                self.stream.synchronize()
            for group in self.groups:
                group.restore()
        finally:
            for handle in self.handles:
                handle.remove()
            self.groups.clear()
            self.handles.clear()
            if self.pages is not None:
                self.pages.close()


def load_layers(
    pipe,
    index,
    groups,
    device,
    plan,
    *,
    fp8_gemm=False,
    quant_kernel=None,
    cache=None,
    write_progress=lambda i, n: None,
    progress=lambda i, n: None,
    check=lambda: None,
):
    """Validate expected tensor shapes then materialize only one file tensor at a time."""
    params = {k: p.shape for k, p in pipe.named_parameters() if k.startswith(("dit.", "control_branch."))}
    if set(params) != set(index["weight_map"]):
        raise ValueError("模型索引缺少参数或模型结构与当前版本不同")
    if cache is not None:
        cached = cache.inspect(params, check)
        if cached:
            return cache.load(pipe, params, cached, device, fp8_gemm, progress, check)
    total = len(params)
    loaded = 0
    packed_bytes = 0
    for path, keys in groups.items():
        check()
        with safe_open(str(path), framework="pt", device="cpu") as shard:
            if set(shard.keys()) != set(keys):
                raise ValueError(f"权重索引与分片内容不符 {path.name}")
            for key, source in source_tensors(path, shard, sequential=fast_read(device)):
                if loaded % 16 == 0:
                    check()
                    progress(loaded, total)
                item = shard.get_slice(key)
                if tuple(item.get_shape()) != tuple(params[key]) or item.get_dtype() != "F32":
                    raise ValueError(f"权重格式不符 {key}")
                module_path, attr = key.rsplit(".", 1)
                module = pipe.get_submodule(module_path)
                offload = key.startswith("dit.blocks.") and int(key.split(".")[2]) >= plan.resident
                target = "cpu" if offload else device
                if plan.precision != "bf16" and eligible(key, params[key]):
                    if not isinstance(module, nn.Linear):
                        raise ValueError(f"未识别的线性层 {module_path}")
                    weight = source.to(device=device, dtype=torch.bfloat16)
                    linear = PackedLinear(weight, module.bias, plan.precision, fp8_gemm, quant_kernel)
                    # A bias could be in a later shard and still be a meta tensor.
                    for field, tensor in linear._buffers.items():
                        if tensor is not None:
                            linear._buffers[field] = tensor.to(target)
                            packed_bytes += tensor.nbytes
                    parent, child = module_path.rsplit(".", 1)
                    setattr(pipe.get_submodule(parent), child, linear)
                    del linear, weight
                else:
                    # Convert on CPU first for host layers. On GPU avoid staging a full F32 copy.
                    value = source.to(device=target, dtype=torch.bfloat16)
                    setattr(module, attr, nn.Parameter(value, requires_grad=False))
                    packed_bytes += value.nbytes
                    del value
                loaded += 1
                del module, source
    for mod in (pipe.dit, pipe.control_branch):
        mod.eval().requires_grad_(False)
        if any(p.is_meta for p in mod.parameters()):
            raise RuntimeError("有参数未从磁盘载入")
    progress(loaded, total)
    pipe.loaded_tensors = loaded
    if cache is not None:
        cache.save(pipe, params, write_progress, check)
    return packed_bytes
