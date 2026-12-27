"""Optional Blackwell NVFP4 matrix multiplication, with explicit numerical verification.

The persisted format stays ordinary E2M1 weights plus row-major E4M3 block scales.
Reorder scales only when binding the active in-memory layers to a supported device.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F


def blocked(scales, rows, cols):
    """cuBLAS 1D scaling layout: 128 matrix rows by four adjacent scale groups."""
    if cols % 64 or scales.numel() != rows * (cols // 16):
        raise ValueError("NVFP4 block scales require a multiple of 64 channels")
    group = cols // 16
    data = scales.view(torch.uint8).reshape(rows, group)
    rest = (-rows) % 128
    if rest:
        data = F.pad(data, (0, 0, 0, rest))
    return (
        data.reshape(-1, 4, 32, group // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(-1)
        .view(torch.float8_e4m3fn)
    )


def prepare_operand(x, kernel):
    x = x.contiguous()
    rows, cols = x.shape
    if x.dtype != torch.bfloat16 or cols % 64 or not x.is_cuda or x.numel() >= 2**31:
        raise ValueError("NVFP4 需要 CUDA BF16，通道数须为 64 的倍数")
    if rows % 16:
        x = F.pad(x, (0, 0, 0, (-rows) % 16))
        rows = x.shape[0]
    groups = rows * (cols // 16)
    codes = torch.empty((rows, cols // 2), dtype=torch.uint8, device=x.device)
    scales = torch.zeros(
        ((rows + 127) // 128 * 128 * cols // 16,), dtype=torch.float8_e4m3fn, device=x.device
    )
    if x.data_ptr() % 16:
        x = x.clone()
    peak = torch.zeros(1, dtype=torch.float32, device=x.device)
    vectors = x.numel() // 8
    kernel.run("peak_bf", min(vectors, 2048 * 256), x, peak, vectors)
    multiplier = peak.clamp_min_(1.0e-8).div_(6 * 448)
    kernel.run("pack_fp4", groups, x, codes, scales, multiplier, cols, groups)
    return codes, scales, multiplier


def scaled_product(a, b, sa, sb, ga, gb, bias=None, kernel=None):
    packed = torch.float4_e2m1fn_x2
    v = torch._scaled_mm(
        a.view(packed),
        b.view(packed).t(),
        scale_a=sa,
        scale_b=sb,
        out_dtype=torch.bfloat16,
        use_fast_accum=False,
    )
    out = v[0] if isinstance(v, tuple) else v
    if (
        kernel is not None and out.is_contiguous() and out.shape[1] % 8 == 0
        and out.data_ptr() % 16 == 0 and ga.dtype == gb.dtype == torch.float32
        and (bias is None or (bias.dtype == torch.bfloat16 and bias.is_contiguous()
                              and bias.numel() == out.shape[1] and bias.data_ptr() % 16 == 0))
    ):
        n = out.numel() // 8
        kernel.run("post_fp4", n, out, ga, gb, out if bias is None else bias, out.shape[1] // 8, n, bias is not None)
        return out
    out.mul_(ga * gb)
    if bias is not None:
        out.add_(bias)
    return out


def project_many(x, *layers):
    """Share one activation packing pass for projections with identical input."""
    flat = x.reshape(-1, layers[0].in_features).to(torch.bfloat16)
    a, scales, global_scale = prepare_operand(flat, layers[0].fast)
    outputs = []
    for layer in layers:
        result = scaled_product(
            a, layer.packed, scales, layer.scale, global_scale, layer.global_scale, layer.bias, layer.fast
        )
        outputs.append(result[: len(flat)].view(*x.shape[:-1], layer.out_features))
    return outputs


def forward(x, layer):
    return project_many(x, layer)[0]


def transcode(layer, device):
    """Repack one GGML matrix at load time. Preserve the layer pager's storage device."""
    if layer.mode != "q4_k" or layer.out_features % 128 or torch.device(device).type != "cuda":
        raise ValueError("NVFP4 重排需要 CUDA 和 128 对齐输出的 Q4_K 矩阵")
    storage = layer.packed.device
    layer.packed = layer.packed.to(device)
    weight = layer.unpack(torch.bfloat16)
    # Scales are already in cuBLAS block order. A paged layer only occupies
    # transient GPU storage during conversion and while its group executes.
    codes, scales, multiplier = prepare_operand(weight, layer.fast)
    layer.packed = codes.to(storage)
    layer.scale = scales.to(storage)
    layer.global_scale = multiplier.to(storage)
    layer.mode = "nvfp4"


def configure(blocks):
    from .packing import PackedLinear

    for mod in blocks.modules():
        if isinstance(mod, PackedLinear) and mod.mode == "fp4":
            # A contiguous tensor can still be a misaligned byte slice into
            # a safetensors buffer. The SM120 kernel may silently read
            # incorrect data in that case. Keep a separate aligned allocation.
            if mod.packed.storage_offset() or not mod.packed.is_contiguous() or mod.packed.data_ptr() % 16:
                mod.packed = mod.packed.clone(memory_format=torch.contiguous_format)
            if mod.packed.data_ptr() % 16:
                raise RuntimeError("NVFP4 权重未按 16 字节对齐")
            mod.scale = blocked(mod.scale, mod.out_features, mod.in_features)
            mod.mode = "nvfp4"
            mod.lut = None


def check(device, kernel):
    if (
        not kernel
        or not hasattr(torch, "float4_e2m1fn_x2")
        or torch.cuda.get_device_capability(device)[0] < 10
    ):
        raise RuntimeError("本机 GPU、PyTorch 或 NVRTC 暂不具备 NVFP4 矩阵运算条件")
    from .packing import PackedLinear

    gen = torch.Generator(device=device).manual_seed(28)
    a = torch.randn((259, 512), generator=gen, device=device, dtype=torch.bfloat16)
    b = torch.randn((256, 512), generator=gen, device=device, dtype=a.dtype)
    ref = PackedLinear(a, None, "fp4", False, kernel).unpack(torch.bfloat16)
    layer = PackedLinear(b, None, "fp4", False, kernel)
    expected = layer(ref)
    # Reproduce a real FP4 shard with a four-byte scalar before a matrix.
    # .contiguous() would be a no-op on this offset view.
    mixed = torch.empty(layer.packed.numel() + 4, device=device, dtype=torch.uint8)
    offset = mixed[4:].view_as(layer.packed)
    offset.copy_(layer.packed)
    layer.packed = offset
    configure(layer)
    result = layer(a.float())
    delta = (result - expected).float().norm() / expected.float().norm()
    if not torch.isfinite(result).all() or delta > 0.035:
        raise RuntimeError(f"NVFP4 内核对照误差 {float(delta):.4f}")
    return float(delta)
