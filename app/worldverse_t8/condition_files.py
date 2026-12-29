"""Optional cross-launch local condition reuse. Never store generated frames or prompts."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import tempfile

import torch
from safetensors.torch import load, save

from .common import commit_file, identity, safe_child

MAGIC = b"WVCONDITION1\n"
MAX_ENTRY = 32 * 1024**2
MAX_TOTAL = 512 * 1024**2


def expected(field, size, references, camera_only):
    if field == "context":
        return {"context": (1, 512, 4096)}
    if field == "clip_feature":
        return {"clip_feature": (1, 257, 1280)}
    if field != "vae":
        raise ValueError("未知条件类型")
    width, height = size
    frame = (1, 16, 1, height // 8, width // 8)
    shapes = {"first_frame_latents": frame, "blank_latents": frame}
    if references:
        shapes["reference_latents"] = (1, 16, references, *frame[-2:])
    if camera_only:
        shapes["black_latents"] = frame
    return shapes


class ConditionFiles:
    """Only bounded, fixed-shape, finite BF16 safetensors are accepted."""

    def __init__(self, destination, size, references, camera_only, implementation):
        self.destination = Path(destination)
        self.signature = (size, references, camera_only)
        self.implementation = implementation

    def location(self, key, field):
        name = identity("wv-conditions/1", key, field, self.implementation)
        path = safe_child(self.destination, "_wv_cache/conditions/" + name + ".wvcond", must_exist=False)
        if path.name != name + ".wvcond":
            raise ValueError("条件缓存路径异常")
        return path

    def valid(self, field, tensors):
        shapes = expected(field, *self.signature)
        return tensors.keys() == shapes.keys() and all(
            tuple(item.shape) == shapes[k] and item.dtype == torch.bfloat16 and item.device.type == "cpu"
            and torch.isfinite(item).all().item() for k, item in tensors.items()
        )

    def read(self, key, field):
        path = self.location(key, field)
        if not path.is_file():
            return None
        with path.open("rb") as handle:
            buf = handle.read(MAX_ENTRY + 1)
        prefix = MAGIC + bytes.fromhex(path.stem)
        if len(buf) > MAX_ENTRY or not buf.startswith(prefix):
            return None
        data = buf[len(prefix) + 32:]
        if hashlib.sha256(prefix + data).digest() != buf[len(prefix):len(prefix) + 32]:
            return None
        tensors = load(data)
        if not self.valid(field, tensors):
            return None
        return tensors if field == "vae" else tensors[field]

    def write(self, key, field, value):
        path = self.location(key, field)
        items = value if isinstance(value, dict) else {field: value}
        if sum(t.nbytes for t in items.values()) >= MAX_ENTRY:
            return False
        cpu = {k: t.detach().cpu().contiguous() for k, t in items.items()}
        if not self.valid(field, cpu):
            return False
        data = save(cpu)
        prefix = MAGIC + bytes.fromhex(path.stem)
        buf = prefix + hashlib.sha256(prefix + data).digest() + data
        if len(buf) > MAX_ENTRY:
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        used = 0
        for other in path.parent.glob("*.wvcond"):
            if other != path and re.fullmatch(r"[0-9a-f]{64}", other.stem):
                used += other.stat().st_size
                if used + len(buf) > MAX_TOTAL:
                    return False
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".part") as f:
            temp = Path(f.name)
            try:
                f.write(buf)
                f.close()
                commit_file(temp, path)
            finally:
                f.close()
                temp.unlink(missing_ok=True)
        return True
