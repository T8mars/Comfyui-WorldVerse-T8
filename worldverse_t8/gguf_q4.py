"""WorldVerse-AR native Q4_K layout. The two hosts need no GGUF/llama.cpp install.

Construct the canonical v3 header from the pinned source tensor table. Validate
the whole directory of descriptors before taking a view of any payload bytes.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import struct

from .models import MANIFEST

MODE = "q4_k"
FORMAT = "worldverse-t8.gguf/1"
NAME = "WorldVerse-AR-Q4_K.gguf"
FOLDER = "WorldVerse-AR-GGUF-Q4_K"
Q4_K, BF16 = 12, 30
SHAPES_SHA256 = "c16b7cca796aa4ce24cdfabb8954fb783e065b571c8643e1ada58eac643073d4"


def quantizable(name, shape):
    return (
        name.startswith("dit.blocks.") and name.endswith(".weight")
        and len(shape) == 2 and shape[1] % 256 == 0
        and any(x in name for x in (".self_attn.", ".cross_attn.", ".ffn."))
    )


def _str(value):
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _field(key, value):
    if isinstance(value, str):
        item = struct.pack("<I", 8) + _str(value)
    elif isinstance(value, int):
        item = struct.pack("<II", 4, value)
    else:
        # The three 5D patch embeddings require an original-shape extension.
        item = struct.pack("<IIQ", 9, 5, len(value)) + struct.pack("<5i", *value)
    return _str(key) + item


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple[int, ...]
    kind: int
    start: int
    size: int

    @property
    def storage_shape(self):
        if self.kind == Q4_K:
            return (self.shape[0], self.shape[1] // 256 * 144)
        return self.shape


def layout(shapes):
    # Insertion order is the physical sequence of the official seven source shards.
    if not isinstance(shapes, dict) or len(shapes) != 2059:
        raise ValueError("WorldVerse-AR GGUF 的参数表不完整")
    if not all(isinstance(s, (list, tuple)) and 1 <= len(s) <= 5 and
               all(type(n) is int and n > 0 for n in s) for s in shapes.values()):
        raise ValueError("GGUF 形状表损坏")
    canonical = json.dumps(shapes, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != SHAPES_SHA256:
        raise ValueError("GGUF 形状、名称或顺序与 WorldVerse-AR v1 不符")
    metadata = {
        "general.architecture": "worldversear",
        "general.name": "WorldVerse-AR Q4_K",
        "general.type": "model",
        "general.file_type": 14,  # MOSTLY_Q4_K_S, not a Q4_K_M layer recipe
        "general.quantization_version": 2,
        "general.alignment": 32,
        "general.license": "apache-2.0",
        "general.source.huggingface.repository": "https://huggingface.co/Yuppie1204/WorldVerse-AR",
        "worldversear.source_revision": MANIFEST["revision"],
        "worldversear.model_type": "worldverse_ar",
        "worldversear.format": FORMAT,
        "worldversear.block_count": 40,
        "worldversear.embedding_length": 5120,
        "worldversear.feed_forward_length": 13824,
        "worldversear.attention.head_count": 40,
        "worldversear.control_block_count": 20,
        "worldversear.quantization": "Q4_K DiT attention/FFN, BF16 geometry/control/heads/remainder",
    }
    desc = bytearray()
    entries = []
    offset = 0
    for key, dims in shapes.items():
        shape = tuple(dims)
        quant = quantizable(key, shape)
        kind = Q4_K if quant else BF16
        size = math.prod(shape) // 256 * 144 if quant else math.prod(shape) * 2
        entries.append(Tensor(key, shape, kind, offset, size))
        if len(shape) == 5:
            metadata["comfy.gguf.orig_shape." + key] = shape
            shape = shape[:2] + shape[3:]  # temporal kernel size = 1
        packed = struct.pack("<I" + "Q" * len(shape) + "IQ", len(shape), *reversed(shape), kind, offset)
        desc.extend(_str(key) + packed)
        offset += size
        if offset % 32:
            raise ValueError("GGUF 数据未对齐")
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(entries), len(metadata))
    header += b"".join(_field(k, v) for k, v in metadata.items()) + desc
    header += bytes(-len(header) % 32)
    return header, entries


def inspect_layout(path, spec):
    if (spec.get("format") != FORMAT or spec.get("precision") != MODE
            or spec.get("revision") != MANIFEST["revision"] or spec.get("file") != NAME):
        raise ValueError("请选择本项目从 WorldVerse-AR 导出的 Q4_K 目录")
    header, entries = layout(spec.get("shapes"))
    expected = len(header) + entries[-1].start + entries[-1].size
    if path.stat().st_size != expected or spec.get("bytes") != expected:
        raise ValueError("GGUF 权重长度异常，请确认文件完整")
    with path.open("rb") as f:
        if f.read(len(header)) != header:
            raise ValueError("GGUF 文件头、量化类型或张量位置与 WorldVerse-AR Q4_K 不符")
    return len(header), entries
