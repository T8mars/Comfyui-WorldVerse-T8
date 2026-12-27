"""In-memory DiT weight packing. Never changes files in the checkpoint.
FP8 uses a real scaled GEMM when the installed torch build passes the device probe.
INT8, INT4, GGUF Q4_K and E2M1 FP4 are weight-only representations with BF16 evaluation.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _scaled(a, b, sa, sb, kind="native", one=None, fast=None, bias=None):
    """On SM120, move the separable per-row scales after a tensorwise FP8 GEMM."""
    row = kind == "native"
    y = torch._scaled_mm(
        a,
        b.t(),
        scale_a=sa if row else one,
        scale_b=sb.t() if row else one,
        out_dtype=torch.bfloat16,
        use_fast_accum=False,
    )
    out = y[0] if isinstance(y, tuple) else y
    if fast is not None and not row:
        out = out.contiguous()
        fast.run(
            "post_rows",
            out.numel(),
            out,
            sa,
            sb,
            bias if bias is not None else out,
            b.size(0),
            out.numel(),
            bias is not None,
        )
        return out
    if not row:
        out.mul_(sa)
        out.mul_(sb.t())
    return out if bias is None else out + bias


def fp8_probe(device):
    """Check the actual build, transpose and rowwise scaling convention."""
    if (
        not hasattr(torch, "_scaled_mm")
        or not torch.cuda.is_available()
        or torch.device(device).type != "cuda"
    ):
        return False
    if torch.cuda.get_device_capability(device) < (8, 9):
        return False
    for kind in ("native", "post"):
        try:
            t = torch.ones((64, 128), device=device, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
            scales = torch.linspace(0.25, 1, 64, device=device).view(-1, 1)
            result = _scaled(t, t, scales, scales, kind, torch.ones(1, device=device))
            if torch.allclose(result.float(), 128 * (scales @ scales.t()), atol=0.25, rtol=0.015):
                return kind
        except (TypeError, ValueError, AttributeError, NotImplementedError, RuntimeError):
            continue
    return False


def row_pack(tensor, kind, fast=None):
    if fast is not None and tensor.dtype == torch.bfloat16 and tensor.is_cuda and tensor.is_contiguous():
        rows, cols = tensor.shape
        q = torch.empty_like(tensor, dtype=torch.float8_e4m3fn if kind == "fp8" else torch.int8)
        s = torch.empty((rows, 1), device=tensor.device, dtype=torch.float32)
        fast.run("pack_rows", rows * 256, tensor, q, s, cols, kind == "fp8")
        return q, s
    limit = 448.0 if kind == "fp8" else 127.0
    scale = tensor.abs().amax(dim=1, keepdim=True).float().clamp_min_(1e-8) / limit
    scaled = tensor.float() / scale
    if kind == "fp8":
        return scaled.clamp_(-448, 448).to(torch.float8_e4m3fn), scale
    return scaled.round_().clamp_(-127, 127).to(torch.int8), scale


def encode_nibbles(x, mode):
    """Groupwise signed INT4 (64) or E2M1 (16) with E4M3 block scales."""
    n = 16 if mode == "fp4" else 64
    groups = x.reshape(-1, n).float()
    peaks = groups.abs().amax(1, keepdim=True).clamp_min_(1e-8)
    if mode == "int4":
        scales = (peaks / 7).clamp_min_(1e-7).half()
        codes = (groups / scales.float()).round_().clamp_(-7, 7).to(torch.int8).add_(8).to(torch.uint8)
        global_scale = None
    else:
        global_scale = peaks.max().div(6 * 448).reshape(1)
        scales = (peaks / (6 * global_scale)).clamp_(1 / 512.0, 448.0).to(torch.float8_e4m3fn)
        values = groups / (scales.float() * global_scale)
        # E2M1 magnitudes: 0, 0.5, 1, 1.5, 2, 3, 4, 6.
        edges = x.new_tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32)
        codes = torch.bucketize(values.abs(), edges, out_int32=True).to(torch.uint8)
        codes.bitwise_or_((values < 0).to(torch.uint8) << 3)
    packed = (codes[:, ::2] | (codes[:, 1::2] << 4)).view(x.shape[0], -1)
    return packed, scales, global_scale


class PackedLinear(nn.Module):
    def __init__(self, tensor, bias, mode, gemm=False, fast=None):
        super().__init__()
        self.fast = fast
        self.in_features = tensor.shape[1]
        self.out_features = tensor.shape[0]
        self.mode = mode
        self.gemm = gemm if mode == "fp8" else False
        if self.gemm is True:
            self.gemm = "native"
        self.register_buffer("one", torch.ones(1, device=tensor.device) if self.gemm == "post" else None)
        self.bias = bias
        global_scale = None
        if mode in ("fp8", "int8"):
            packed, scale = row_pack(tensor, mode, fast)
        elif mode in ("fp4", "int4"):
            packed, scale, global_scale = encode_nibbles(tensor, mode)
        else:
            raise ValueError(mode)
        self.register_buffer("packed", packed)
        self.register_buffer("scale", scale)
        self.register_buffer("global_scale", global_scale)
        if mode == "fp4":
            self.register_buffer(
                "lut", tensor.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
            )

    @classmethod
    def restore(cls, dims, bias, mode, gemm, fast, packed, scale, global_scale=None):
        layer = cls.__new__(cls)
        nn.Module.__init__(layer)
        layer.out_features, layer.in_features = dims
        layer.mode = mode
        layer.gemm = gemm if mode == "fp8" else False
        layer.fast = fast
        layer.bias = bias
        layer.register_buffer("one", torch.ones(1, device=packed.device) if layer.gemm == "post" else None)
        layer.register_buffer("packed", packed)
        layer.register_buffer("scale", scale)
        layer.register_buffer("global_scale", global_scale)
        if mode == "fp4":
            layer.register_buffer(
                "lut",
                torch.tensor(
                    [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
                    device=packed.device,
                    dtype=torch.bfloat16,
                ),
            )
        return layer

    def unpack(self, dtype):
        if self.mode == "q4_k":
            return unpack_q4_k(self.packed, (self.out_features, self.in_features), dtype, self.fast)
        if self.fast is not None and dtype == torch.bfloat16 and self.packed.is_cuda:
            y = torch.empty((self.out_features, self.in_features), device=self.packed.device, dtype=dtype)
            if self.mode in ("fp8", "int8"):
                self.fast.run(
                    "unpack_rows",
                    y.numel(),
                    self.packed,
                    self.scale,
                    y,
                    y.numel(),
                    self.in_features,
                    self.mode == "fp8",
                )
            else:
                self.fast.run(
                    "unpack_pairs",
                    self.packed.numel(),
                    self.packed,
                    self.scale,
                    self.global_scale if self.global_scale is not None else y,
                    y,
                    self.packed.numel(),
                    self.mode == "fp4",
                )
            return y
        if self.mode in ("fp8", "int8"):
            return self.packed.to(dtype) * self.scale.to(dtype)
        bits = torch.stack((self.packed & 15, self.packed >> 4), dim=-1)
        if self.mode == "fp4":
            values = self.lut[bits.to(torch.int32)].reshape(-1, 16)
            scales = self.scale.float() * self.global_scale
        else:
            values = bits.to(dtype).sub_(8).reshape(-1, 64)
            scales = self.scale
        return (values * scales.to(dtype)).reshape(self.out_features, self.in_features)

    def paired(self, x, other):
        from .nvfp4 import project_many
        return project_many(x, self, other)

    def forward(self, x):
        if self.mode == "nvfp4":
            from .nvfp4 import forward

            return forward(x, self)
        if self.gemm:
            flat = x.reshape(-1, self.in_features)
            if flat.size(0) % 16:
                flat = F.pad(flat, (0, 0, 0, 16 - flat.size(0) % 16))
            values, scale = row_pack(flat.contiguous(), "fp8", self.fast)
            out = _scaled(values, self.packed, scale, self.scale, self.gemm, self.one, self.fast, self.bias)
            out = out[: x.numel() // self.in_features].reshape(*x.shape[:-1], self.out_features)
            return out
        return F.linear(x, self.unpack(x.dtype), self.bias)


def unpack_q4_k(packed, shape, dtype, fast=None):
    """GGML Q4_K, 144 bytes per 256 weights. Never expand the whole network."""
    rows, cols = shape
    if cols % 256 or packed.dtype != torch.uint8 or packed.shape != (rows, cols // 256 * 144):
        raise ValueError("GGUF Q4_K 行跨度不符")
    out = torch.empty(shape, dtype=dtype, device=packed.device)
    if fast is not None and dtype == torch.bfloat16 and packed.is_cuda:
        fast.run("unpack_q4_k", out.numel() // 2, packed, out, out.numel() // 2)
        return out

    # Keep intermediate float32 volumes bounded even for the 13824 x 5120 FFN.
    blocks = packed.view(-1, 144)
    dst = out.view(-1, 8, 32)
    for start in range(0, blocks.size(0), 8192):
        data = blocks[start : start + 8192]
        d = data[:, :4].view(torch.float16).float()
        low, mins, high = data[:, 4:16].split(4, dim=1)
        sc = torch.cat((low & 63, (high & 15) | ((low >> 6) << 4)), dim=1)
        mc = torch.cat((mins & 63, (high >> 4) | ((mins >> 6) << 4)), dim=1)
        factor = (d[:, :1] * sc).unsqueeze(-1)
        offset = (d[:, 1:] * mc).unsqueeze(-1)
        pairs = data[:, 16:].view(-1, 4, 32)
        values = torch.stack((pairs & 15, pairs >> 4), dim=2).view(-1, 8, 32)
        dst[start : start + len(data)].copy_(values.float().mul_(factor).sub_(offset))
    return out


def _probe_q4(device, compiled):
    # Run once at inference startup, with known scales and all 8 sub-blocks.
    data = (torch.arange(4 * 144, device=device, dtype=torch.int32) * 79 + 31).to(torch.uint8)
    data = data.view(4, 144)
    data[:, :4] = torch.tensor([0, 20, 0, 24], device=device, dtype=torch.uint8)
    ref = unpack_q4_k(data, (4, 256), torch.bfloat16)
    out = unpack_q4_k(data, (4, 256), torch.bfloat16, compiled)
    if not torch.equal(ref, out):
        raise RuntimeError("Q4_K 解码与 PyTorch 路径不一致")
    return compiled


def eligible(key, shape):
    # Preserve geometry projections and the tiny control, embedding and output heads.
    return (
        key.startswith("dit.blocks.")
        and key.endswith(".weight")
        and len(shape) == 2
        and shape[1] % 64 == 0
        and shape[0] % 16 == 0
        and any(s in key for s in (".self_attn.", ".cross_attn.", ".ffn."))
    )


def probe_quant(device, mode, gemm, notes):
    if mode == "bf16":
        return None
    try:
        from .cuda_runtime import kernel

        compiled = kernel("quant", device)
        if mode == "q4_k":
            return _probe_q4(device, compiled)
        x = (
            torch.linspace(-1.0, 1.0, 65 * 128, device=device, dtype=torch.float32)
            .to(torch.bfloat16)
            .view(65, 128)
        )
        bias = nn.Parameter(x[1, :64].contiguous(), requires_grad=False)
        layer = PackedLinear(x[:64], bias, mode, gemm)
        baseline = layer(x)
        layer.fast = compiled
        test = layer(x)
        rel = (test.float() - baseline.float()).norm() / baseline.float().norm().clamp_min(1e-7)
        if torch.isfinite(test).all() and rel.item() < 0.01:
            return compiled
        notes.append(f"紧凑权重内核校验偏差 {rel.item():.4f}，改用原生算子")
    except Exception as exc:
        notes.append(f"紧凑权重内核不可用，使用 PyTorch {type(exc).__name__}: {str(exc)[:90]}")
    return None
