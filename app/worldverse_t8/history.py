"""Per-group compression of clean AR history, bounded temporary buffers in both directions."""

from __future__ import annotations

import torch

# Each temporary fp32 tile holds at most 16 MiB, irrespective of shot length or size.
TILE_GROUPS = 65536


def compress(data, fast=None):
    if data.ndim != 3 or not data.shape[-1] or data.shape[-1] % 64:
        raise ValueError("INT8 历史需要 [批量, 序列, 通道] 且每组 64 个通道")
    count = data.numel() // 64
    q = torch.empty(data.shape, device=data.device, dtype=torch.int8)
    scales = torch.empty((count, 1), device=data.device, dtype=torch.bfloat16)
    if fast is not None and data.is_cuda and data.dtype == torch.bfloat16 and data.numel() < 2**31:
        fast.run("pack_history", count * 32, data.contiguous(), q, scales, count)
    else:
        groups = data.reshape(-1, 64)
        dest = q.view(-1, 64)
        for i in range(0, count, TILE_GROUPS):
            tile = groups[i : i + TILE_GROUPS]
            s = scales[i : i + TILE_GROUPS]
            s.copy_(tile.abs().amax(1, keepdim=True).float().clamp_min_(1e-7).div_(127))
            codes = (tile.float() / s.float()).round_().clamp_(-127, 127)
            dest[i : i + TILE_GROUPS].copy_(codes)
    return q, scales


def expand_into(dest, q, scales, fast=None):
    """Copy the compressed payload once. The dequantized result goes directly into dest."""
    if (
        dest.ndim != 3
        or q.shape != dest.shape
        or q.dtype != torch.int8
        or scales.dtype != torch.bfloat16
        or q.shape[2] % 64
        or scales.numel() * 64 != q.numel()
        or scales.device != q.device
    ):
        raise ValueError("INT8 历史形状或精度不匹配")
    q = q.to(dest.device, non_blocking=True)
    scales = scales.to(dest.device, non_blocking=True)
    if (
        fast is not None
        and dest.is_cuda
        and dest.dtype == torch.bfloat16
        and dest.is_contiguous()
        and q.is_contiguous()
        and scales.is_contiguous()
        and q.numel() < 2**31
    ):
        fast.run("unpack_history", q.numel(), q, scales, dest, q.numel())
        return
    # Batch is usually one. For larger batches each clean slice has a stride
    # across the suffix, so flatten one example at a time.
    groups_per_item = q.shape[1] * q.shape[2] // 64
    for batch in range(q.shape[0]):
        if not dest[batch].is_contiguous():
            raise ValueError("单个历史输出切片须连续")
        view = q[batch].reshape(-1, 64)
        target = dest[batch].view(-1, 64)
        start = batch * groups_per_item
        scale = scales.reshape(-1, 1)[start : start + groups_per_item]
        for i in range(0, groups_per_item, TILE_GROUPS):
            fragment = view[i : i + TILE_GROUPS].to(dest.dtype)
            fragment.mul_(scale[i : i + TILE_GROUPS])
            target[i : i + TILE_GROUPS].copy_(fragment)


def probe_history(device, notes):
    if torch.device(device).type != "cuda":
        return None
    try:
        from .cuda_runtime import kernel

        fast = kernel("history", device)
        x = torch.linspace(-2, 2, 259 * 128, device=device).bfloat16().reshape(1, 259, 128)
        x[:, 0].zero_()
        baseline = compress(x)
        coded = compress(x, fast)
        if not all(torch.equal(a, b) for a, b in zip(baseline, coded)):
            raise ValueError("压缩结果不同")
        ref = torch.zeros((1, 261, 128), dtype=x.dtype, device=x.device)
        actual = torch.zeros_like(ref)
        expand_into(ref[:, :259], *baseline)
        expand_into(actual[:, :259], *coded, fast)
        if not torch.equal(ref, actual):
            raise ValueError("还原结果不同")
        return fast
    except (OSError, RuntimeError, ImportError, ValueError, AttributeError, TypeError) as exc:
        notes.append("INT8 历史融合检测未通过，使用分块算子 · " + str(exc)[:96])
        return None
