"""Opt-in, local-only derived weights. Portable original checkpoints remain read-only."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import math
import os, shutil
from pathlib import Path
from uuid import uuid4

from torch import nn
from safetensors.torch import save_file
from safetensors import safe_open, SafetensorError

from .common import identity, write_json, read_json, safe_child
from .packing import PackedLinear, eligible
from .profiles import GIB
from .tensor_io import dense_shard, fast_read

from .compact import CACHE_FORMAT as FORMAT


def _parts(key, dims, mode):
    if mode == "q4_k":
        from .gguf_q4 import quantizable

        if quantizable(key, dims):
            return [(key, (dims[0], dims[1] // 256 * 144), "U8")]
        return [(key, tuple(dims), "BF16")]
    if mode == "bf16" or not eligible(key, dims):
        return [(key, tuple(dims), "BF16")]
    out, cols = dims
    n = out * cols
    if mode in ("fp8", "int8"):
        return [
            (key + ".packed", (out, cols), "F8_E4M3" if mode == "fp8" else "I8"),
            (key + ".scale", (out, 1), "F32"),
        ]
    rows = n // (16 if mode == "fp4" else 64)
    spec = [
        (key + ".packed", (out, cols // 2), "U8"),
        (key + ".scale", (rows, 1), "F8_E4M3" if mode == "fp4" else "F16"),
    ]
    if mode == "fp4":
        spec.append((key + ".global_scale", (1,), "F32"))
    return spec


class WeightCache:
    def __init__(self, destination, model_id, plan, kernel, notes):
        self.root = safe_child(Path(destination), "_wv_cache", must_exist=False)
        self.mode = plan.precision
        self.kernel = kernel
        self.digest = identity(FORMAT, model_id, self.mode, bool(kernel))
        self.folder = safe_child(self.root, f"{self.mode}-{self.digest[:24]}", must_exist=False)
        self.plan = plan
        self.notes = notes
        self.status = "miss"
        self.bytes = 0
        self.dense_reads = 0

    def inspect(self, params, check):
        if not self.folder.is_dir():
            return None
        try:
            manifest = read_json(safe_child(self.folder, "weights.json"))
            if manifest.get("format") != FORMAT or manifest["id"] != self.digest:
                raise ValueError("wrong cache version")
            expected = set(params)
            parts = manifest["shards"]
            if not 1 <= len(parts) <= 1024:
                raise ValueError("invalid shard count")
            groups = []
            for entry in parts:
                check()
                path = safe_child(self.folder, entry["file"])
                if path.stat().st_size != entry["bytes"] or path.suffix != ".safetensors":
                    raise ValueError("truncated cached weight")
                keys = entry["keys"]
                with safe_open(str(path), framework="pt", device="cpu") as f:
                    actual = set(f.keys())
                    for key in keys:
                        expected.remove(key)
                        for name, shape, dtype in _parts(key, params[key], self.mode):
                            actual.remove(name)
                            v = f.get_slice(name)
                            if tuple(v.get_shape()) != shape or v.get_dtype() != dtype:
                                raise ValueError(f"unexpected cached tensor {key}")
                    if actual:
                        raise ValueError("unexpected cache fields")
                groups.append((path, keys))
            if expected:
                raise ValueError("incomplete layer set")
        except (ValueError, KeyError, TypeError, AttributeError, OSError, SafetensorError) as exc:
            self.status = "invalid"
            self.notes.append(f"忽略无效权重缓存 {self.folder.name} ({str(exc)[:100]})")
            return None
        self.status = "hit"
        return groups

    def load(self, pipe, params, groups, device, gemm, progress, check):
        loaded = 0
        for path, keys in groups:
            check()
            with safe_open(str(path), framework="pt", device="cpu") as f:
                dense = None
                if fast_read(device):
                    targets = {
                        "cpu"
                        if key.startswith("dit.blocks.") and int(key.split(".")[2]) >= self.plan.resident
                        else device
                        for key in keys
                    }
                    if len(targets) == 1:
                        # Dense FP4 shard offsets include four-byte scalar scales.
                        # Upload tensors separately so the CUDA allocator aligns
                        # the matrix starts without retaining duplicate GPU slabs.
                        dst = "cpu" if self.mode == "fp4" else next(iter(targets))
                        dense = dense_shard(path, f, dst)
                        self.dense_reads += int(dense is not None)
                for key in keys:
                    if loaded % 16 == 0:
                        check()
                        progress(loaded, len(params))
                    offload = key.startswith("dit.blocks.") and int(key.split(".")[2]) >= self.plan.resident
                    target = "cpu" if offload else device
                    module, attr = key.rsplit(".", 1)
                    obj = pipe.get_submodule(module)
                    fields = []
                    for name, _, _ in _parts(key, params[key], self.mode):
                        v = dense[name] if dense is not None else f.get_tensor(name)
                        self.bytes += v.nbytes
                        fields.append(v.to(device=target))
                    if len(fields) == 1:
                        setattr(obj, attr, nn.Parameter(fields[0], requires_grad=False))
                    else:
                        parent, child = module.rsplit(".", 1)
                        layer = PackedLinear.restore(
                            params[key], obj.bias, self.mode, gemm, self.kernel, *fields
                        )
                        setattr(pipe.get_submodule(parent), child, layer)
                    del obj, fields, v
                    loaded += 1
                del dense
        if loaded != len(params) or any(
            v.is_meta for part in (pipe.dit, pipe.control_branch) for v in part.parameters()
        ):
            raise ValueError("转换缓存未提供完整模型")
        pipe.loaded_tensors = loaded
        progress(loaded, loaded)
        return self.bytes

    def save(self, pipe, params, notify, check):
        if self.folder.exists():
            return
        temp = self.root / ("partial-" + uuid4().hex)
        try:
            self.root.mkdir(exist_ok=True, parents=True)
            if shutil.disk_usage(self.root).free < (self.plan.estimate_weights_gib + 3) * GIB:
                self.notes.append("输出磁盘剩余空间不足，已跳过写入转换权重")
                self.status = "no-space"
                return
            temp.mkdir()
            shards = []
            tensors = {}
            keys = []

            def flush():
                filename = f"weights-{len(shards):04d}.safetensors"
                target = temp / filename
                save_file(tensors, str(target))
                length = target.stat().st_size
                self.bytes += length
                shards.append({"file": filename, "bytes": length, "keys": keys.copy()})
                tensors.clear()
                keys.clear()

            used = 0
            for i, (key, shape) in enumerate(params.items()):
                if i % 8 == 0:
                    check()
                    notify(i, len(params))
                mod, field = key.rsplit(".", 1)
                obj = pipe.get_submodule(mod)
                for name, _, _ in _parts(key, shape, self.mode):
                    value = getattr(obj, field if name == key else name.rsplit(".", 1)[1])
                    tensors[name] = value.detach().cpu().contiguous()
                    used += value.nbytes
                keys.append(key)
                if used >= 320 * 2**20:
                    flush()
                    used = 0
            if tensors:
                flush()
            check()
            write_json(
                temp / "weights.json",
                {"format": FORMAT, "id": self.digest, "mode": self.mode, "shards": shards},
            )
            if not self.folder.exists():
                os.rename(temp, self.folder)
            self.status = "created"
        except (OSError, SafetensorError, ValueError) as exc:
            self.status = "write-error"
            self.notes.append("跳过转换权重缓存，继续原始推理 · " + str(exc)[:160])
        finally:
            # Only files created by this attempt may be removed, never any existing cache.
            if temp.exists() and temp.resolve().parent == self.root and temp.name.startswith("partial-"):
                for p in temp.iterdir():
                    if p.is_file() and p.suffix in (".json", ".safetensors"):
                        p.unlink(missing_ok=True)
                try:
                    temp.rmdir()
                except OSError:
                    pass


def _gguf_segments(path, spec, params, check):
    """Reuse the bounded transfer path while keeping Q4_K super-blocks intact."""
    from .gguf_q4 import inspect_layout
    from .tensor_io import DTYPES

    header, entries = inspect_layout(path, spec)
    if set(params) != set(spec["shapes"]):
        raise ValueError("GGUF 缺少参数或有未知张量")
    segments = []
    items = []
    keys = []
    for entry in entries:
        key = entry.name
        if tuple(params[key]) != entry.shape:
            raise ValueError("GGUF 与当前网络形状不一致 " + key)
        end = entry.start + entry.size
        if items and end - items[0][1] > 64 * 2**20:
            check()
            segments.append((keys, items))
            keys, items = [], []
        _, storage, dtype = _parts(key, params[key], "q4_k")[0]
        if storage != entry.storage_shape or DTYPES[dtype].itemsize * math.prod(storage) != entry.size:
            raise ValueError("GGUF 存储形状异常 " + key)
        keys.append(key)
        items.append((key, entry.start, end, DTYPES[dtype], storage))
    if items:
        segments.append((keys, items))
    return path, header, segments


class CompactReader:
    """Check once, then read consecutive data regions rather than mapping the whole model."""

    def __init__(self, info, plan, kernel):
        self.mode = info.compact
        self.transcode_q4 = False
        self.folder = info.root
        self.plan = plan
        self.kernel = kernel
        self.bytes = 0
        self.dense_reads = 0
        self.status = "compact"
        if plan and plan.precision != info.compact:
            raise ValueError("精简模型与运行精度不匹配")

    def inspect(self, params, check):
        from .compact import MARKER
        from .tensor_io import inspected_layout

        spec = read_json(safe_child(self.folder, MARKER), mb=2)
        path = safe_child(self.folder, spec["file"])
        if self.mode == "q4_k":
            return _gguf_segments(path, spec, params, check)
        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            if meta.get("t8_precision") != self.mode:
                raise ValueError("精简模型精度标识不符")
            header, layout = inspected_layout(path, f)
        segments = []
        used = set()
        offset = 0
        for keys in spec["groups"]:
            check()
            wanted = {}
            for key in keys:
                if key in used or key not in params:
                    raise ValueError("精简权重层重复或未知 " + key)
                used.add(key)
                for name, shape, dtype in _parts(key, params[key], self.mode):
                    wanted[name] = (shape, dtype)
            items = layout[offset : offset + len(wanted)]
            offset += len(wanted)
            from .tensor_io import DTYPES

            for name, _, _, dt, dims in items:
                if name not in wanted:
                    raise ValueError("精简权重顺序或布局不匹配 " + name)
                shape, dtype = wanted.pop(name)
                if shape != dims or DTYPES[dtype] != dt:
                    raise ValueError("精简权重形状或类型不符 " + name)
            if wanted or not items or items[-1][2] - items[0][1] > 768 * 2**20:
                raise ValueError("精简权重数据块长度异常或不完整")
            segments.append((keys, items))
        if offset != len(layout) or used != set(params):
            raise ValueError("精简权重不完整，或与模型配置不一致")
        return path, header, segments

    def load(self, pipe, params, groups, device, gemm, progress, check):
        from .tensor_io import DTYPES, read_storage

        path, head, segments = groups
        plan = self.plan

        def target(key):
            return (
                "cpu" if key.startswith("dit.blocks.") and int(key.split(".")[2]) >= plan.resident else device
            )

        loaded = 0
        # One bounded read ahead while the current Q4 segment is repacked on the GPU.
        ahead = self.transcode_q4 and fast_read(device, spare=12)
        loader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wv-read") if ahead else nullcontext()
        with path.open("rb", buffering=0) as stream, loader as worker:
            def read(items):
                start = items[0][1]
                return read_storage(stream, head + start, items[-1][2] - start)

            pending = None
            for i, (keys, items) in enumerate(segments):
                check()
                start = items[0][1]
                size = items[-1][2] - start
                chunk = pending.result() if pending is not None else read(items)
                pending = None
                if ahead and i + 1 < len(segments):
                    pending = worker.submit(read, segments[i + 1][1])
                targets = {target(key) for key in keys}
                if len(targets) == 1 and self.mode != "fp4":
                    chunk = chunk.to(next(iter(targets)))
                self.dense_reads += 1
                self.bytes += size
                table = {
                    k: chunk[l - start : r - start].view(dtype).view(shape) for k, l, r, dtype, shape in items
                }
                for key in keys:
                    if loaded % 16 == 0:
                        check()
                        progress(loaded, len(params))
                    dev = target(key)
                    vals = [table.pop(name).to(dev) for name, _, _ in _parts(key, params[key], self.mode)]
                    module, attr = key.rsplit(".", 1)
                    obj = pipe.get_submodule(module)
                    if self.mode == "q4_k" and vals[0].dtype == DTYPES["U8"]:
                        # Scale and minimum are embedded in each GGML super-block.
                        vals.append(None)
                    if len(vals) == 1:
                        # A bias view must never pin the original Q4 storage after repacking.
                        value = vals[0].clone() if self.transcode_q4 else vals[0]
                        setattr(obj, attr, nn.Parameter(value, requires_grad=False))
                    else:
                        parent, child = module.rsplit(".", 1)
                        layer = PackedLinear.restore(
                            params[key], obj.bias, self.mode, gemm, self.kernel, *vals
                        )
                        if self.transcode_q4:
                            from .nvfp4 import transcode
                            transcode(layer, device)
                        setattr(pipe.get_submodule(parent), child, layer)
                    del obj, vals
                    loaded += 1
                del table, chunk
        if loaded != len(params) or any(
            v.is_meta for part in (pipe.dit, pipe.control_branch) for v in part.parameters()
        ):
            raise ValueError("精简模型未提供全部参数")
        pipe.loaded_tensors = loaded
        progress(loaded, loaded)
        return self.bytes
