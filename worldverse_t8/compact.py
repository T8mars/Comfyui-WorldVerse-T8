"""Export and open a portable, pre-converted WorldVerse denoiser.

A portable directory contains one safetensors or GGUF file for the denoiser
and control weights, the unchanged architecture/index and the encoder assets.
The source checkpoint, byte caches and any user settings are never edited.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import struct
import tempfile

from .common import identity, read_json, safe_child, sha256, write_json
from .models import MANIFEST, ModelInfo, _shard_header, LITE_FILE

MARKER = "t8_compact.json"
FORMAT = "worldverse-t8.compact/1"
CACHE_FORMAT = "worldverse-weights/2"
MODES = ("fp8", "fp4", "int8", "int4", "bf16")
BLOCK = 8 * 2**20


def mode_options(options, info):
    mode = info.compact
    if not mode:
        if options.precision == "q4_k":
            raise ValueError("请先选择 WorldVerse-AR-GGUF-Q4_K 文件夹。原始分片不会在推理时转换为 GGUF")
        return options
    if options.profile == "quality" and mode != "bf16":
        raise ValueError("画质对照需要原始模型或 BF16 精简模型，请先在模型设置中切换")
    if options.profile == "nvfast":
        if mode != "fp4":
            raise ValueError("NVFP4 试拍需要原始模型或 FP4 精简模型，请切换模型或选择普通试拍档")
        return replace(options, precision="nvfp4", fused=True, disk_cache=False)
    chosen = mode if options.precision == "auto" else options.precision
    if chosen != mode and not (mode == "fp4" and chosen == "nvfp4"):
        raise ValueError(f"当前精简模型固定为 {mode.upper()}。请选择自动精度或切换到原始模型")
    return replace(options, precision=chosen, disk_cache=False)


def assets():
    return {
        key: spec
        for key, spec in MANIFEST["files"].items()
        if not key.startswith("diffusion_pytorch_model-")
        and key not in (".gitattributes", "README.md", "LICENSE", "NOTICE")
    }


def manifest_for(info):
    if not info.compact:
        from .worldverse.pipelines.checkpoint import read_manifest

        return read_manifest(info.root)
    root = info.root
    config = read_json(safe_child(root, "config.json"))
    cmp = config["components"]
    index = read_json(safe_child(root, cmp["denoiser_index"]))
    paths = {k: safe_child(root, cmp[k]) for k in ("text_encoder", "image_encoder", "vae", "tokenizer")}
    return config, paths, index, {}


def architecture_check(info):
    if not info.compact:
        from .worldverse.pipelines.loader import inspect_checkpoint

        return inspect_checkpoint(info.root)
    from .worldverse.pipelines.worldverse_pipeline import WorldVersePipeline
    from .weight_cache import CompactReader

    cfg, _, index, _ = manifest_for(info)
    pipe = WorldVersePipeline._build_denoiser(cfg, index["weight_map"], device="cpu", mode="ar")
    params = {k: p.shape for k, p in pipe.named_parameters() if k.startswith(("dit.", "control_branch."))}
    if set(params) != set(index["weight_map"]):
        raise ValueError("精简模型的网络结构或参数表不符")
    CompactReader(info, None, None).inspect(params, lambda: None)
    return {"mode": "ar", "denoiser_tensors": len(params)}


def inspect_packed(root, lightweight, *, full, progress, check):
    index_file = safe_child(root, MARKER)
    spec = read_json(index_file, mb=2)
    mode = spec["precision"]
    from . import gguf_q4

    if mode == gguf_q4.MODE:
        name = gguf_q4.NAME
    else:
        if spec.get("format") != FORMAT or mode not in MODES or spec.get("revision") != MANIFEST["revision"]:
            raise ValueError("精简模型版本或精度不支持，请重新导出")
        name = f"WorldVerse-AR-{mode.upper()}.safetensors"
    merged = safe_child(root, name)
    if (
        spec["file"] != name
        or merged.stat().st_size != spec["bytes"]
        or not isinstance(spec["sha256"], str)
        or len(spec["sha256"]) != 64
    ):
        raise ValueError("精简权重文件长度或清单不符")
    expected = assets()
    expected[name] = {"size": spec["bytes"], "sha256": spec["sha256"]}
    paths = {n: safe_child(root, n) for n in expected}
    for key, p in paths.items():
        check()
        if p.stat().st_size != expected[key]["size"]:
            raise ValueError(f"精简模型组件长度不符 {key}")
        if key in ("config.json", "diffusion_pytorch_model.safetensors.index.json"):
            if sha256(p) != expected[key]["sha256"]:
                raise ValueError(f"精简模型原始配置或索引不符 {key}")
    cfg = read_json(paths["config.json"])
    idx = read_json(safe_child(root, cfg["components"]["denoiser_index"]))
    if mode == gguf_q4.MODE:
        _, tensors = gguf_q4.inspect_layout(merged, spec)
        keys = [t.name for t in tensors]
        if set(keys) != set(idx["weight_map"]):
            raise ValueError("GGUF 模型与 AR 架构索引不匹配")
    else:
        keys = _inspect_safetensors(merged, spec, idx)
    return _inspect_components(root, lightweight, paths, spec, expected, index_file, len(keys),
                               full=full, progress=progress, check=check)


def _inspect_safetensors(merged, spec, idx):
    header, entries = _shard_header(merged)
    keysets = spec["groups"]
    if not (
        isinstance(keysets, list)
        and 1 <= len(keysets) <= 1024
        and all(isinstance(g, list) and 1 <= len(g) <= 10000 for g in keysets)
    ):
        raise ValueError("精简模型分段记录无效")
    keys = [k for g in keysets for k in g]
    if len(keys) != len(set(keys)) or set(keys) != set(idx["weight_map"]):
        raise ValueError("精简权重参数列表与原始架构不匹配")
    actual = {
        k.removesuffix(".packed")
        for k in entries
        if not k.endswith((".weight.scale", ".weight.global_scale"))
    }
    if actual != set(keys):
        raise ValueError("精简权重不完整")
    offset = 0
    for entry in sorted(entries.values(), key=lambda s: s["data_offsets"][0]):
        start, end = entry["data_offsets"]
        if start != offset or end <= start:
            raise ValueError("精简权重张量范围无效")
        offset = end
    if offset + header != spec["bytes"]:
        raise ValueError("精简权重文件长度无效")
    return keys


def _inspect_components(root, lightweight, paths, spec, expected, index_file, tensor_count,
                        *, full, progress, check):
    mode = spec["precision"]
    size = sum(p.stat().st_size for p in paths.values())
    stamp = [spec["sha256"], sha256(index_file)]
    if lightweight:
        _shard_header(lightweight)
        paths["lite"] = lightweight
        expected["lite"] = {"sha256": MANIFEST["lite_sha256"]}
    total = size + (lightweight.stat().st_size if lightweight else 0)
    complete = 0

    def advance(n):
        nonlocal complete
        check()
        complete += n
        if progress:
            progress(complete, total)

    for key, p in paths.items():
        stamp.extend((key, p.stat().st_size, p.stat().st_mtime_ns))
        if full and sha256(p, advance) != expected[key]["sha256"]:
            raise ValueError(f"精简权重或组件 SHA-256 不符 {key}")
    return ModelInfo(root, identity(*stamp), size, spec["bytes"], 1, tensor_count, lightweight, full, mode)


def available(info, cache_root):
    if info.compact:
        return []
    result = []
    for mode in MODES:
        for native in (True, False):
            key = identity(CACHE_FORMAT, info.fingerprint, mode, native)
            directory = safe_child(Path(cache_root), mode + "-" + key[:24], must_exist=False)
            if (directory / "weights.json").is_file():
                result.append((mode, native, directory))
    return result


def _stream(reader, writer, size, h, advance):
    while size:
        block = reader.read(min(BLOCK, size))
        if not block:
            raise OSError("文件长度在导出时发生变化")
        h.update(block)
        writer.write(block)
        advance(len(block))
        size -= len(block)


def _join(files, dest, mode, advance):
    """Join *data sections*, preserving FP8/packed bytes and the original tensor dtypes."""
    head = {
        "__metadata__": {
            "format": "pt",
            "t8_format": FORMAT,
            "t8_precision": mode,
            "source": MANIFEST["revision"],
        }
    }
    offset = 0
    parts = []
    for path in files:
        start, table = _shard_header(path)
        data = 0
        for key, d in sorted(table.items(), key=lambda row: row[1]["data_offsets"][0]):
            a, b = d["data_offsets"]
            if key in head or a != data or b <= a:
                raise ValueError(f"重复键或张量范围错误 {key}")
            head[key] = dict(d, data_offsets=[offset + a, offset + b])
            data = b
        if data + start != path.stat().st_size or data > 768 * 2**20 or offset % 4:
            raise ValueError("来源分片大小或对齐异常")
        parts.append((path, start, data))
        offset += data
    body = json.dumps(head, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    body += b" " * ((-len(body)) % 8)
    header = struct.pack("<Q", len(body)) + body
    h = hashlib.sha256(header)
    with dest.open("xb") as out:
        out.write(header)
        for file, start, length in parts:
            with file.open("rb") as stream:
                stream.seek(start)
                _stream(stream, out, length, h, advance)
    return h.hexdigest()


def export_compact(info, cache, output, *, check=lambda: None, progress=lambda done, total: None):
    """Create a new model only, avoiding any partial folders visible to model scanning."""
    from .weight_cache import FORMAT as cache_format
    from .models import inspect_model
    from .depth import DEPTH_DIR, DEPTH_FILES

    cache = Path(cache).resolve()
    item = next((x for x in available(info, cache.parent) if x[-1] == cache), None)
    if item is None:
        raise ValueError("需要与当前完整模型匹配的转换缓存，请先开启磁盘缓存并完成一次生成")
    mode, kernel, _ = item
    record = read_json(safe_child(cache, "weights.json"))
    if (
        record.get("format") != cache_format
        or record.get("mode") != mode
        or record.get("id") != identity(cache_format, info.fingerprint, mode, kernel)
    ):
        raise ValueError("缓存清单不匹配")
    groups = record["shards"]
    if not 1 <= len(groups) <= 1024:
        raise ValueError("转换缓存分片数异常")
    files = []
    for entry in groups:
        file = safe_child(cache, entry["file"])
        if file.stat().st_size != entry["bytes"] or file.suffix != ".safetensors":
            raise ValueError(f"转换缓存已损坏 {file.name}")
        files.append(file)
    target = Path(output).expanduser().resolve() / ("WorldVerse-AR-" + mode.upper())
    if target.is_relative_to(info.root) or target.is_relative_to(cache.parent):
        raise ValueError("请选择原始权重与转换缓存以外的位置")
    if target.exists():
        raise FileExistsError(f"已有同名精简模型，请换一个父目录 {target}")
    check()
    target.parent.mkdir(parents=True, exist_ok=True)
    extras = {n: (safe_child(info.root, n), e["sha256"]) for n, e in assets().items()}
    for name in ("README.md", "LICENSE"):
        if (info.root / name).is_file():
            extras[name] = (safe_child(info.root, name), MANIFEST["files"][name]["sha256"])
    if info.lite:
        extras["LightVAE/" + LITE_FILE] = (info.lite, MANIFEST["lite_sha256"])
    folder = info.root.parent / DEPTH_DIR
    if all((folder / n).is_file() for n in DEPTH_FILES if n != "README.md"):
        for n, digest in DEPTH_FILES.items():
            if (folder / n).is_file():
                extras[DEPTH_DIR + "/" + n] = (safe_child(folder, n), digest)
    total = sum(f.stat().st_size for f in files) + sum(f.stat().st_size for f, _ in extras.values())
    if shutil.disk_usage(target.parent).free < total + 2**30:
        raise OSError(f"精简模型需要约 {total / 2**30:.1f} GiB。请留出额外 1 GiB 可用空间")
    done = 0

    def advance(n):
        nonlocal done
        check()
        done += n
        progress(done, total)

    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".wv-export-") as tmp:
        root = Path(tmp) / target.name
        root.mkdir()
        dest = root / (target.name + ".safetensors")
        digest = _join(files, dest, mode, advance)
        for name, (src, expected) in extras.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256()
            with src.open("rb") as stream, path.open("xb") as out:
                _stream(stream, out, src.stat().st_size, h, advance)
            if h.hexdigest() != expected:
                raise ValueError("组件与官方版本不匹配 " + name)
        spec = dict(
            format=FORMAT,
            revision=MANIFEST["revision"],
            precision=mode,
            file=dest.name,
            bytes=dest.stat().st_size,
            sha256=digest,
            groups=[x["keys"] for x in groups],
        )
        write_json(root / MARKER, spec)
        (root / "精简模型说明.txt").write_text(
            f"WorldVerse-AR T8 精简模型   {mode.upper()}\n"
            "由原始 WorldVerse-AR 转换，含去噪器和控制分支的单一 safetensors 文件与独立编码器等组件。\n"
            "用于 WorldVerse Studio 和 ComfyUI-WorldVerse-AR-T8。请选择整个文件夹，保留全部文件。\n"
            "原始 config 和索引保留架构定义。加载时按 t8_compact.json 读取精简权重，无需七个原始分片。\n"
            "原始模型与衍生权重沿用 Apache-2.0，原始 README 描述上游完整模型。请保留其署名和许可。\n"
            "https://huggingface.co/Yuppie1204/WorldVerse-AR\n"
            "https://huggingface.co/lightx2v/LightVAE\n"
            "https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf\n",
            encoding="utf-8",
        )
        architecture_check(inspect_model(root))
        check()
        if target.exists():
            raise FileExistsError(target)
        root.rename(target)
    progress(total, total)
    return target
