"""Bounded sequential reads for validated safetensors.

On Windows, uploading a large mmap can trigger a storm of small page faults.
Read a contiguous range at once. The PyTorch views own the backing storage.
This is a local accelerator only. safetensors still validates each header.
"""

from __future__ import annotations

import os
import torch
import psutil

from .models import _shard_header

MIB = 2**20
DTYPES = {
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F8_E4M3": torch.float8_e4m3fn,
    "U8": torch.uint8,
    "I8": torch.int8,
}


def fast_read(device, spare=6):
    return (
        torch.device(device).type == "cuda"
        and os.getenv("WORLDVERSE_IO") != "mmap"
        and psutil.virtual_memory().available > spare * 2**30
    )


def read_storage(handle, start, nbytes, *, pin=False):
    handle.seek(start)
    buf = torch.empty(nbytes, dtype=torch.uint8, pin_memory=pin)
    view = memoryview(buf.numpy())
    offset = 0
    while offset < nbytes:
        read = handle.readinto(view[offset:])
        if not read:
            raise OSError("读取权重时遇到文件结尾，请检查磁盘或重新校验分片")
        offset += read
    return buf


def inspected_layout(path, reader):
    """Reject any disagreement between the validated header and the read layout."""
    header, meta = _shard_header(path)
    if set(meta) != set(reader.keys()):
        raise ValueError(f"读取过程中分片内容发生变化 {path.name}")
    prev = 0
    result = []
    for key, entry in sorted(meta.items(), key=lambda kv: kv[1]["data_offsets"][0]):
        official = reader.get_slice(key)
        kind = official.get_dtype()
        dims = tuple(official.get_shape())
        if kind != entry["dtype"] or dims != tuple(entry["shape"]) or kind not in DTYPES:
            raise ValueError(f"不支持的张量格式 {key}")
        dt = DTYPES[kind]
        a, b = entry["data_offsets"]
        if a != prev or b - a != dt.itemsize * torch.Size(dims).numel() or a % dt.itemsize != 0:
            raise ValueError(f"权重张量范围或对齐错误 {key}")
        result.append((key, a, b, dt, dims))
        prev = b
    if header + prev != path.stat().st_size:
        raise ValueError("分片长度不符，请重新校验权重")
    return header, result


def dense_shard(path, reader, device):
    """Read a small converted shard directly to its final device in one transfer."""
    if path.stat().st_size > 768 * MIB:
        return None
    head, layout = inspected_layout(path, reader)
    if not layout:
        return None
    with path.open("rb", buffering=0) as f:
        buf = read_storage(f, head, layout[-1][2], pin=False)
    if torch.device(device).type != "cpu":
        buf = buf.to(device)
    return {name: buf[a:b].view(dt).view(dims) for name, a, b, dt, dims in layout}


def source_tensors(path, reader, *, sequential):
    """Original shards may be 10 GB. Keep only one bounded read-ahead block on CPU."""
    if not sequential:
        for key in reader.keys():
            yield key, reader.get_tensor(key)
        return
    head, layout = inspected_layout(path, reader)
    if any(b - a > 512 * MIB for _, a, b, _, _ in layout):
        yield from source_tensors(path, reader, sequential=False)
        return
    with path.open("rb", buffering=0) as f:
        pos = 0
        while pos < len(layout):
            first = layout[pos][1]
            end = pos + 1
            while end < len(layout) and layout[end][2] - first <= 256 * MIB:
                end += 1
            buf = read_storage(f, head + first, layout[end - 1][2] - first)
            for key, a, b, dt, dims in layout[pos:end]:
                yield key, buf[a - first : b - first].view(dt).view(dims)
            pos = end
            del buf
