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


class BlockAffine:
    """Handle full single-segment AR blocks. All multi-segment work stays on the reference path."""

    def __init__(self, fast):
        self.fast = fast

    def __call__(self, x, slope, base, gate=False):
        if (
            self.fast is not None and x.is_cuda and x.ndim == 3 and x.shape[0] == 1 and x.shape[2] % 8 == 0
            and 0 < x.numel() < 2**31 and slope.shape == (1, 1, x.shape[2])
            and base.shape == (x.shape if gate else slope.shape)
            and all(t.dtype == torch.bfloat16 and t.device == x.device and t.is_contiguous()
                    and t.data_ptr() % 16 == 0 for t in (x, slope, base))
        ):
            out = torch.empty_like(x)
            n = x.numel() // 8
            self.fast.run("ar_mix", n, x, slope, base, out, x.shape[2] // 8, n, int(gate))
            return out
        return base + x * slope if gate else x * (1 + slope) + base


def probe_affine(device, fast, notes):
    if fast is None:
        return None
    op = BlockAffine(fast)
    try:
        for width in (1024, 5120):
            x = torch.arange(19 * width, device=device, dtype=torch.float32).reshape(1, 19, width)
            values = (x / 11).sin().bfloat16()
            slope, shift = (x[:, :1] / 33).cos().bfloat16(), (x[:, :1] / 17).sin().bfloat16()
            for gate, base in ((False, shift), (True, values.roll(1, 1))):
                expected = base + values * slope if gate else values * (1 + slope) + base
                if not torch.equal(op(values, slope, base, gate), expected):
                    raise ValueError("BF16 结果不一致")
        return op
    except torch.cuda.OutOfMemoryError:
        raise
    except (OSError, RuntimeError, ValueError, AttributeError, TypeError) as exc:
        notes.append(f"逐元素融合自检未通过，使用常规运算 ({type(exc).__name__})")
        return None
