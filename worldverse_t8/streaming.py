"""Layer-local weight and history placement for one WorldVerse-AR task."""

from __future__ import annotations

from contextlib import nullcontext
import weakref

import torch
from torch import nn
from safetensors import safe_open

from .packing import PackedLinear, eligible
from .history import compress, expand_into
from .profiles import GIB
from .tensor_io import fast_read, source_tensors


class PrefixBudget:
    """Only the clean prefix is retained. The suffix is never stored per layer."""

    def __init__(self, plan, fast=None):
        self.plan = plan
        self.fast = fast
        self.reset()

    def reset(self):
        self.gpu_bytes = 0
        self.host_bytes = 0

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
        self.slab = self.active = None
        self.spans = []
        self.ready = None
        self.live = False
        for block in blocks:
            for module in block.modules():
                for mapping in (module._parameters, module._buffers):
                    for name, tensor in mapping.items():
                        if tensor is not None and tensor.device.type == "cpu":
                            self.parts.append((mapping, name, tensor))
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
                self.active = self.slab.to(device=self.device, non_blocking=True)
                for (mapping, name, tensor), (a, b) in zip(self.parts, self.spans):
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

    def close(self):
        if self.stream is not None:
            self.stream.synchronize()
        for group in self.groups:
            group.restore()
        for handle in self.handles:
            handle.remove()
        self.groups.clear()
        self.handles.clear()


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
