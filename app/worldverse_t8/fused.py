"""Portable fused Q/K transform backed by the CUDA runtime already used by Torch."""

from __future__ import annotations
import torch

from .cuda_runtime import kernel
from .worldverse.utils.inference_cache import project_phase


def _phase(freqs):
    return torch.view_as_real(freqs.to(torch.complex64)).contiguous()


def rotary(x, norm, freqs, heads):
    b, n, d = x.shape
    phase = project_phase(freqs, _phase)
    width = d // heads
    if (
        d % heads
        or width % 2
        or phase.numel() != n * width
        or x.numel() >= 2**31
        or norm.weight.numel() != d
        or norm.weight.dtype != torch.bfloat16
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not x.is_cuda
        or norm.use_torch_norm
    ):
        from .worldverse.models.wan_dit import rope_apply

        return rope_apply(norm(x), freqs, heads)
    output = torch.empty_like(x)
    kernel("quant", x.device).run(
        "rms_rotary", b * n * 256, x, norm.weight, phase, output, d, width, n, float(norm.eps)
    )
    return output
