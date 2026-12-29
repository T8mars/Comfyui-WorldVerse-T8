"""Small IO primitives shared by both front ends. No Qt, torch or host imports."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any
from uuid import uuid4


class Cancelled(Exception):
    """Raised at a safe boundary by the Studio's cancellation token."""


def safe_child(root: Path, name: str, *, must_exist=True) -> Path:
    """Resolve an untrusted relative reference, rejecting traversal and drive paths."""
    root = Path(root).resolve()
    if not isinstance(name, str) or not name or "\\" in name or ":" in name or ".." in Path(name).parts:
        raise ValueError(f"无效相对路径 {name!r}")
    path = (root / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(root) or root == path:
        raise ValueError(f"文件超出指定目录 {name!r}")
    if must_exist and not path.exists():
        raise FileNotFoundError(f"找不到文件 {path}")
    return path


def read_json(path, *, mb=16):
    path = Path(path)
    if path.stat().st_size > mb * 1024**2:
        raise ValueError(f"JSON 文件过大 {path.name}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def commit_file(source, target):
    """Windows readers may briefly deny rename of a progress file. Never truncate it."""
    for delay in (0.01, 0.02, 0.04, 0.08, 0.15, 0.25, 0.4, 0.5, None):
        try:
            os.replace(source, target)
            return
        except OSError as exc:
            if delay is None or getattr(exc, "winerror", None) not in (5, 32, 33):
                raise
            time.sleep(delay)


def write_json(path, value: Any):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_name(f".{path.name}.{uuid4().hex[:8]}.tmp")
    try:
        scratch.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        commit_file(scratch, path)
    finally:
        scratch.unlink(missing_ok=True)
    return path


def slug(name, fallback="shot"):
    name = re.sub(r"[\x00-\x1f<>:\"/\\|?*]+", "_", str(name)).strip(" ._")[:58].rstrip(" .")
    if re.fullmatch(r"(?:nul|con|aux|prn|com[1-9]|lpt[1-9])(?:\..*)?", name, re.I):
        name = "_" + name
    return name or fallback


def new_dir(parent, label):
    root = Path(parent).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / (time.strftime("%Y%m%d_%H%M%S_") + slug(label) + "_" + uuid4().hex[:6])
    path.mkdir()
    return path


def sha256(path, progress=None):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        while data := f.read(4 * 1024**2):
            digest.update(data)
            if progress:
                progress(len(data))
    return digest.hexdigest()


def identity(*parts):
    digest = hashlib.sha256()
    for part in parts:
        if isinstance(part, (bytes, memoryview)):
            data = part
        else:
            data = str(part).encode("utf8")
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)
    return digest.hexdigest()
