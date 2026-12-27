"""Single-frame spatial specialization of the Wan2.1 LightVAE Lite v1 weights.

AR latents represent independent still cameras. Every frame starts with an empty
temporal history, so only the zero-history part of the compact filters is needed.
"""

from __future__ import annotations

from safetensors.torch import load_file
import torch
from torch import nn
from torch.nn import functional as F


class LiteDecoder(nn.Module):
    def __init__(self, path, batch=4):
        super().__init__()
        self.batch = batch
        state = load_file(str(path), device="cpu")
        self.register_buffer("mean", state["latents_mean"].float().view(1, 16, 1, 1))
        self.register_buffer("std", state["latents_std"].float().view(1, 16, 1, 1))
        self.convs = nn.ModuleDict()
        for name, tensor in state.items():
            if "time_conv" in name or ".up.weight" in name:
                continue
            if name.endswith(".gamma"):
                self.register_buffer(self._id(name[:-6]), tensor.float().view(1, -1, 1, 1))
                continue
            if not name.endswith(".weight"):
                continue
            if name.endswith(".down.weight"):
                prefix = name.removesuffix(".down.weight")
                co = state[prefix + ".bias"].numel()
                w = tensor[:co].float().clone()
                factors = tensor[co:].float()
                if len(factors):
                    a, b = factors.chunk(2)
                    u = state[prefix + ".up.weight"].float().flatten(1)
                    w.sub_(torch.einsum("ij,jchw->ichw", u, a + b))
            else:
                prefix = name.removesuffix(".weight")
                w = tensor.float()
                if w.ndim == 5:
                    w = w.squeeze(2)
            co, ci, h, k = w.shape
            with torch.device("meta"):
                conv = nn.Conv2d(ci, co, (h, k), padding=h // 2, bias=True)
            conv.weight = nn.Parameter(w.contiguous(memory_format=torch.channels_last), requires_grad=False)
            conv.bias = nn.Parameter(state[prefix + ".bias"].float(), requires_grad=False)
            self.convs[self._id(prefix)] = conv
        if len(self.convs) != 19:
            raise ValueError("LightVAE 权重结构不匹配，请选择 Wan2.1 Lite v1 解码器")

    @staticmethod
    def _id(key):
        return key.removeprefix("decoder.").replace(".", "_")

    def conv(self, key, x):
        return self.convs[self._id(key)](x)

    def norm(self, key, x):
        gamma = getattr(self, self._id(key))
        v = F.normalize(x.float(), dim=1).to(x.dtype)
        return (v * (x.shape[1] ** 0.5)) * gamma

    def residual(self, key, x):
        skip = self._id(key + ".shortcut")
        y = self.convs[skip](x) if skip in self.convs else x
        for a, b in ((0, 2), (3, 6)):
            x = F.silu(self.norm(f"{key}.residual.{a}", x))
            x = self.conv(f"{key}.residual.{b}", x)
        return y + x

    def spatial(self, z):
        x = z / self.std.reciprocal() + self.mean
        x = self.conv("conv2", x.contiguous(memory_format=torch.channels_last))
        x = self.residual("middle.0", self.conv("conv1", x))
        b, c, h, w = x.shape
        qkv = self.conv("middle.1.to_qkv", self.norm("middle.1.norm", x))
        q, k, v = qkv.flatten(2).transpose(1, 2).unsqueeze(1).contiguous().chunk(3, -1)
        mix = F.scaled_dot_product_attention(q, k, v)
        x = x + self.conv("middle.1.proj", mix.squeeze(1).transpose(1, 2).reshape(b, c, h, w))
        x = self.residual("upsamples.0", x)
        for stage in (3, 7, 11):
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            x = self.conv(f"upsamples.{stage}.resample.1", x)
            x = self.residual(f"upsamples.{stage + 1}", x)
        return self.conv("head.2", F.silu(self.norm("head.0", x)))

    def forward(self, latent):
        if latent.ndim != 5 or latent.shape[1:3] != (16, 1):
            raise ValueError("轻量解码器需要单帧的 16 通道 latent")
        return torch.cat([self.spatial(z) for z in latent[:, :, 0].split(self.batch)], dim=0).unsqueeze(2)
