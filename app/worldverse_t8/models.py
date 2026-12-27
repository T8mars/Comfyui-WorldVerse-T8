"""Resolve read-only model directories, verify official files and report issues early."""

from __future__ import annotations

from collections import defaultdict, Counter
from dataclasses import dataclass
import json
from pathlib import Path
import struct

from .common import identity, read_json, safe_child, sha256

LITE_FILE = "lightvae-lite-wan21-decoder.safetensors"
MANIFEST = read_json(Path(__file__).parent / "data" / "manifest.json")


def discover(roots):
    """Return direct checkpoints or children, deduplicated without recursive disk scans."""
    found = []
    for entry in roots:
        if not entry:
            continue
        try:
            base = Path(entry).expanduser().resolve()
            if not base.is_dir():
                continue
            children = sorted(x for x in base.iterdir() if x.is_dir())
        except OSError:
            # An offline network share must not prevent other libraries from loading.
            continue
        for root in [base] + children:
            try:
                config = read_json(root / "config.json", mb=1)
            except (OSError, ValueError):
                continue
            if (
                isinstance(config, dict)
                and config.get("model_type") == "worldverse_ar"
                and root.resolve() not in found
            ):
                found.append(root.resolve())
    return found


def model_choices(roots):
    """Keep normal filenames portable. Only disambiguate collisions using the last folder and local root tag."""
    found = discover(roots)
    names = Counter(p.name.casefold() for p in found)
    menu = {}
    for path in found:
        plain = path.name
        if names[plain.casefold()] > 1 or plain.casefold() == "auto":
            suffix = path.parent.name or path.drive or "root"
            tag = identity(str(path.parent).casefold())[:6]
            plain = f"{plain} ({suffix} · {tag})"
        key = plain
        i = 2
        while key in menu:
            key = f"{plain} ({i})"
            i += 1
        menu[key] = path
    return menu


def resolve_root(location):
    if not location:
        raise ValueError("请先选择 WorldVerse-AR 模型目录")
    root = Path(location).expanduser().resolve()
    if root.suffix.lower() == ".gguf" and root.is_file():
        from .gguf_q4 import NAME
        if root.name != NAME or not (root.parent / "t8_compact.json").is_file():
            raise ValueError("请选择配套的 WorldVerse-AR Q4_K 模型文件夹，含 t8_compact.json 和编码器")
        if read_json(root.parent / "t8_compact.json", mb=2).get("file") != NAME:
            raise ValueError("所选 GGUF 与当前目录中的模型清单不匹配")
        root = root.parent
    if (root / "config.json").is_file():
        return root
    candidates = discover([root])
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise ValueError("目录中有多个模型，请指定含 config.json 的具体目录")
    raise FileNotFoundError(f"未找到 WorldVerse-AR 的 config.json，请检查模型目录\n{root}")


def resolve_lite(root, override=None):
    if override:
        path = Path(override).expanduser().resolve()
        if path.is_dir():
            path = path / LITE_FILE
        if not path.is_file():
            raise FileNotFoundError(f"未找到选定的 LightVAE 文件 {path}")
        return path
    for base in (root.parent / "LightVAE", root / "LightVAE", root, root.parent):
        path = base / LITE_FILE
        if path.is_file():
            return path.resolve()
    return None


@dataclass(frozen=True)
class ModelInfo:
    root: Path
    fingerprint: str
    size: int
    denoiser_bytes: int
    shards: int
    tensor_count: int
    lite: Path | None
    verified: bool = False
    compact: str | None = None

    @property
    def summary(self):
        storage = f"T8 {self.compact.upper()} 精简" if self.compact else f"{self.shards} 分片"
        if self.compact == "q4_k":
            storage = "GGUF Q4_K + BF16"
        return (
            f"WorldVerse-AR   ·   {storage}   ·   {self.size / 2**30:.2f} GiB\n"
            f"{self.tensor_count:,} 个去噪器张量   ·   "
            f"{'含 LightVAE Lite' if self.lite else '使用原版 Wan VAE'}\n"
            f"{'SHA-256 已校验' if self.verified else '快速检查通过'}   ·   {self.fingerprint[:12]}"
        )


def _shard_header(file):
    with file.open("rb") as f:
        b = f.read(8)
        if len(b) != 8:
            raise ValueError(f"模型文件头不完整 {file.name}")
        (n,) = struct.unpack("<Q", b)
        if n < 2 or n > 64 * 1024**2:
            raise ValueError(f"无效的 safetensors 文件 {file.name}，请确认已下载实际权重")
        obj = json.loads(f.read(n))
    obj.pop("__metadata__", None)
    return n + 8, obj


def inspect_model(location, lite=None, *, full=False, progress=None, check=lambda: None):
    root = resolve_root(location)
    config = read_json(root / "config.json", mb=1)
    if (
        config.get("model_type") != "worldverse_ar"
        or config.get("_class_name") != "WorldVersePipeline"
        or config.get("format_version") != 1
        or config.get("denoiser_dtype") != "float32"
    ):
        raise ValueError("请选择 WorldVerse-AR 官方 v1 模型目录，不能使用双向 WorldVerse 或普通 Wan 权重")
    components = config["components"]
    index_path = safe_child(root, components["denoiser_index"])
    index = read_json(index_path)
    mapping = index["weight_map"]
    if "dit.head.pdd_head.weight" not in mapping or "pdd_output_head" not in config:
        raise ValueError("缺少 AR 蒸馏输出头 PDD，请检查模型版本")
    if config.get("ar") != {"chunk_size": 8, "sink_chunks": 1, "tail_chunks": 1}:
        raise ValueError("当前运行时支持官方的 8 帧块、1 首块和 1 近块设置")
    if (root / "t8_compact.json").is_file():
        from .compact import inspect_packed

        return inspect_packed(root, resolve_lite(root, lite), full=full, progress=progress, check=check)
    grouped = defaultdict(set)
    for name, part in mapping.items():
        grouped[part].add(name)
    names = set(grouped) | {"config.json", components["denoiser_index"]}
    for key in ("vae", "image_encoder", "text_encoder"):
        names.add(components[key])
    for name in ("spiece.model", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        names.add(components["tokenizer"].rstrip("/") + "/" + name)
    paths = {n: safe_child(root, n, must_exist=False) for n in sorted(names)}
    missing = [n for n, p in paths.items() if not p.is_file() or not p.stat().st_size]
    if missing:
        raise FileNotFoundError("模型缺少以下文件\n" + "\n".join(missing))
    total = 0
    for name, keys in grouped.items():
        check()
        path = paths[name]
        first, header = _shard_header(path)
        if keys != set(header):
            raise ValueError(f"权重索引与分片内容不符 {name}")
        offsets = []
        for key, tensor in header.items():
            start, end = tensor["data_offsets"]
            count = 1
            for dim in tensor["shape"]:
                if not isinstance(dim, int) or dim < 1:
                    raise ValueError(f"无效形状 {key}")
                count *= dim
            if tensor["dtype"] != "F32" or end - start != count * 4:
                raise ValueError(f"权重类型或形状不符 {key}")
            offsets.append((start, end))
        previous = 0
        for a, b in sorted(offsets):
            if a != previous:
                raise ValueError(f"分片内部张量范围无效 {name}")
            previous = b
        if previous + first != path.stat().st_size:
            raise ValueError(f"分片未下载完整或长度无效 {name}")
        total += previous
    if total != index["metadata"]["total_size"]:
        raise ValueError("权重总大小与索引不一致")
    lightweight = resolve_lite(root, lite)
    stamp = [sha256(root / "config.json"), sha256(index_path)]
    for name, file in paths.items():
        st = file.stat()
        stamp.extend((name, st.st_size, st.st_mtime_ns))
        entry = MANIFEST["files"].get(name)
        if entry and st.st_size != entry["size"] and (name.endswith(".pth") or name.endswith(".safetensors")):
            raise ValueError(f"模型文件长度与官方版本不同 {name}")
    if lightweight:
        _shard_header(lightweight)
        stamp.extend((lightweight.stat().st_size, lightweight.stat().st_mtime_ns))
    size = sum(p.stat().st_size for p in paths.values())
    if full:
        complete = 0
        limit = size + (lightweight.stat().st_size if lightweight else 0)

        def advance(n):
            nonlocal complete
            check()
            complete += n
            if progress:
                progress(complete, limit)

        for name, file in paths.items():
            expected = MANIFEST["files"].get(name, {})
            if expected.get("sha256") != sha256(file, advance):
                raise ValueError(f"文件与官方固定版本 SHA-256 不符 {name}")
        if lightweight and sha256(lightweight, advance) != MANIFEST["lite_sha256"]:
            raise ValueError("LightVAE 与官方 Lite v1 版本不一致")
    return ModelInfo(root, identity(*stamp), size, total, len(grouped), len(mapping), lightweight, full)
