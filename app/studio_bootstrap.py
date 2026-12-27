"""WorldVerse Studio update channel. Standard library only. Never imported by the node."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import threading
import time
from urllib.parse import urlsplit
import urllib.request
import uuid
import zipfile

REPOSITORY = "T8mars/Comfyui-WorldVerse-T8"
API = f"https://api.github.com/repos/{REPOSITORY}/releases/latest"
RELEASES = f"https://github.com/{REPOSITORY}/releases"
HOSTS = {"api.github.com", "github.com", "objects.githubusercontent.com",
         "release-assets.githubusercontent.com", "github-releases.githubusercontent.com"}
LIMIT = 96 * 1024**2
CHANNEL = "cp312-cu128-1"
MUTEX = threading.RLock()
VERSION = r"(?:0|[1-9]\d{0,5})\.(?:0|[1-9]\d{0,5})\.(?:0|[1-9]\d{0,5})"
HEX = r"[a-f0-9]{64}"


def number(version):
    if not isinstance(version, str) or not re.fullmatch(VERSION, version, re.ASCII):
        raise ValueError("更新版本号无效")
    return tuple(int(n) for n in version.split("."))


def release_info(app):
    metadata = app / "release.json"
    if metadata.stat().st_size > 4096:
        raise ValueError("版本文件过大")
    doc = json.loads(metadata.read_text(encoding="utf-8-sig"))
    number(doc["version"])
    if doc.get("runtime") != CHANNEL or doc.get("format") != 1 or doc.get("product") != "WorldVerse Studio":
        raise ValueError("此版本需要安装新版运行环境，请查看 GitHub Release")
    source = (app / "worldverse_t8/__init__.py").read_text(encoding="utf-8-sig")
    if f'__version__ = "{doc["version"]}"' not in source.splitlines():
        raise ValueError("程序版本与更新清单不一致")
    return doc["version"]


def safe_url(url):
    p = urlsplit(url)
    if p.scheme != "https" or p.hostname not in HOSTS or p.port not in (None, 443) or p.username or p.password:
        raise ValueError("仅允许官方 GitHub HTTPS 下载地址")
    return url


class Redirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return super().redirect_request(req, fp, code, msg, headers, safe_url(newurl))


def fetch(url, maximum):
    request = urllib.request.Request(safe_url(url), headers={"User-Agent": "WorldVerse-Studio-Updater/1"})
    start = time.monotonic()
    with urllib.request.build_opener(Redirects()).open(request, timeout=15) as response:
        safe_url(response.url)
        if response.status != 200 or int(response.headers.get("Content-Length", "0")) > maximum:
            raise ValueError("下载响应异常或文件过大")
        data = bytearray()
        while block := response.read(256 * 1024):
            if time.monotonic() - start > 240 or len(data) + len(block) > maximum:
                raise ValueError("下载超时或文件过大")
            data.extend(block)
    return bytes(data)


def candidate(doc, current):
    tag = doc.get("tag_name", "")
    if doc.get("draft", True) or doc.get("prerelease", True) or not tag.startswith("v"):
        return None
    version = tag[1:]
    if number(version) <= number(current):
        return None
    name = f"WorldVerse-Studio-{tag}-Windows-App.zip"
    url = f"{RELEASES}/download/{tag}/{name}"
    matches = [a for a in doc["assets"] if a.get("name") == name]
    if not matches:
        return None  # A node-only release is also a valid release.
    if len(matches) != 1 or matches[0].get("browser_download_url") != url:
        raise ValueError("下载地址与发行版本不符")
    item = matches[0]
    digest = item.get("digest") or ""
    if not re.fullmatch("sha256:" + HEX, digest) or not 0 < item["size"] <= LIMIT:
        raise ValueError("GitHub 没有提供有效的 SHA-256 或文件大小")
    return dict(version=version, url=url, sha=digest[7:], size=item["size"])


def workspace(home):
    root = Path(home).resolve() / ".wv-updates"
    if root.resolve() != root or root.is_symlink():
        raise ValueError("更新目录不允许使用链接")
    return root


def status(home):
    path = workspace(home) / "state.json"
    if not path.exists():
        return {}
    if path.is_symlink() or path.stat().st_size > 65536:
        raise ValueError("更新记录异常")
    state = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(state, dict):
        raise ValueError("更新记录无效")
    return state


@contextmanager
def changes(home):
    root = workspace(home)
    root.mkdir(parents=True, exist_ok=True)
    with MUTEX, (root / "state.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        state = status(home)
        yield state
        tmp = root / (uuid.uuid4().hex + ".tmp")
        try:
            tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, root / "state.json")
        finally:
            tmp.unlink(missing_ok=True)


def safe_entry(info, seen):
    name = info.filename
    parts = name.split("/")
    key = name.casefold()
    if (not name or len(name) > 215 or "\\" in name or ":" in name or name != info.orig_filename
            or key in seen or info.flag_bits & 1 or info.is_dir()
            or stat.S_IFMT(info.external_attr >> 16) not in (0, stat.S_IFREG)):
        raise ValueError("更新包内文件名异常")
    for part in parts:
        if (part in ("", ".", "..") or part.endswith((" ", ".")) or any(ord(c) < 32 for c in part)
                or re.fullmatch(r"CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9]", part.split(".")[0], re.I)):
            raise ValueError("更新包内含不安全路径")
    seen.add(key)
    if parts[0] == "app":
        if not re.fullmatch(r"[a-zA-Z0-9_./-]+", name):
            raise ValueError("程序文件名无效")
        source = len(parts) >= 3 and parts[1] in {"studio", "worldverse_t8"}
        if source and (Path(name).suffix.lower() in {".py", ".cu", ".svg", ".json", ".yaml"}
                       or parts[-1] in {"LICENSE", "NOTICE"}):
            return True
        if name in {"app/main.py", "app/studio_bootstrap.py", "app/release.json"}:
            return True
        raise ValueError("程序文件类型异常")
    # Docs, practice clips and launchers ship with the manual ZIP only.
    if parts[0] not in {"docs", "examples", "extras", "licenses"} and not (
            len(parts) == 1 and (name in {"LICENSE", "NOTICE"} or Path(name).suffix.lower() in {".cmd", ".md", ".txt"})):
        raise ValueError("发现程序目录以外的未知文件")
    return False


def fingerprint(app):
    if app.resolve() != app or app.is_symlink():
        raise ValueError("程序路径异常")
    tree = hashlib.sha256()
    total = 0
    for path in sorted(app.rglob("*")):
        if path.is_symlink() or path.resolve() != path:
            raise ValueError("程序目录内不允许链接")
        if path.is_file():
            total += path.stat().st_size
            if total > 16 * 1024**2:
                raise ValueError("程序目录过大")
            name = path.relative_to(app).as_posix().encode("utf-8")
            tree.update(name + b"\x00" + hashlib.sha256(path.read_bytes()).digest())
    return tree.hexdigest()


def install(home, item, data):
    number(item["version"])
    if len(data) != item["size"] or len(data) > LIMIT or hashlib.sha256(data).hexdigest() != item["sha"]:
        raise ValueError("下载文件大小或 SHA-256 不符，保留当前版本")
    root = workspace(home)
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root, prefix="incoming-") as folder:
        tmp = Path(folder)
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = archive.infolist()
            if len(entries) > 2048 or sum(i.file_size for i in entries) > LIMIT * 2:
                raise ValueError("更新包超出限制")
            seen = set()
            total = 0
            for entry in entries:
                if not safe_entry(entry, seen):
                    continue
                total += entry.file_size
                if total > 16 * 1024**2:
                    raise ValueError("更新程序体积异常")
                dest = tmp.joinpath(*entry.filename.split("/"))
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open("xb") as f:
                    f.write(archive.read(entry))
        app = tmp / "app"
        if release_info(app) != item["version"] or not all(
            (app / filename).is_file() for filename in (
                "main.py", "studio_bootstrap.py", "studio/__init__.py", "studio/window.py",
                "worldverse_t8/__init__.py", "worldverse_t8/engine.py",
            )
        ):
            raise ValueError("版本或主程序不完整")
        ref = dict(version=item["version"], tree=fingerprint(app), id=uuid.uuid4().hex, sha=item["sha"])
        app.rename(root / ref["id"])
    return ref


def verified(home, ref):
    if not isinstance(ref, dict) or not re.fullmatch(r"[0-9a-f]{32}", ref.get("id", "")):
        raise ValueError("找不到更新目录")
    path = workspace(home) / ref["id"]
    if (not path.is_dir() or fingerprint(path) != ref["tree"]
            or release_info(path) != ref["version"]):
        raise ValueError("更新目录校验失败")
    return path


def set_auto(home, enabled):
    with changes(home) as state:
        state["auto"] = bool(enabled)


def check(home, current, *, manual=False, download=fetch):
    state = status(home)
    now = time.time()
    if "pending" in state:
        pending = state["pending"]
        return "已准备切换到 " + ("v" + pending["version"] if pending else "随包版本") + "，重启后生效"
    if not manual and (not state.get("auto", True) or 0 <= now - state.get("last", 0) < 12 * 3600):
        return ""
    if release_info(Path(home) / "app") != current and not state.get("active"):
        raise ValueError("安装版本已变化，请重启后重试")
    doc = json.loads(download(API, 2 * 1024**2))
    item = candidate(doc, current)
    ref = install(home, item, download(item["url"], item["size"])) if item else None
    with changes(home) as state:
        state["last"] = int(now)
        if ref and (manual or state.get("auto", True)) and "pending" not in state:
            state["pending"] = ref
            return f"v{ref['version']} 已下载并校验，关闭后下次启动生效"
    return "目前没有适用的新版本" if manual else ""


def rollback(home):
    with changes(home) as state:
        if "trial" in state:
            raise ValueError("正在验证首次启动，暂时无法回退")
        if "pending" in state:
            del state["pending"]
            state["auto"] = False
            return "已取消版本切换，自动更新已暂停"
        if "previous" not in state:
            raise ValueError("没有可回退的版本")
        previous = state["previous"]
        if previous:
            verified(home, previous)
        state["pending"] = previous
        state["auto"] = False
    return "下次启动将回退，自动更新已暂停"


def launch(home, gui):
    """First GUI launch is a trial. CLI and running renders stay on the confirmed version."""
    base = Path(home).resolve() / "app"
    if not (base / "release.json").is_file() or not (workspace(home) / "state.json").is_file():
        return base, ""
    bundled = release_info(base)
    with changes(home) as state:
        if gui and "trial" in state:
            state.pop("trial")
            state.pop("pending", None)
            state.update(auto=False, notice="上次更新未完成启动，已恢复已知可用版本。")
        active = state.get("active")
        if active and number(active["version"]) <= number(bundled):
            state.pop("previous", None)
            state.pop("active", None)
            active = None
        if gui and "pending" in state:
            target = state["pending"]
            try:
                if target and number(target["version"]) <= number(bundled):
                    raise ValueError("随包版本更新")
                path = verified(home, target) if target else base
                state["trial"] = uuid.uuid4().hex
                return path, state["trial"]
            except (ValueError, OSError, KeyError, TypeError):
                state.pop("pending", None)
                state.update(auto=False, notice="待安装版本未通过检查，仍使用原版本。")
        if active:
            try:
                return verified(home, active), ""
            except (ValueError, OSError, KeyError, TypeError):
                state.clear()
                state.update(auto=False, notice="更新文件校验失败，已切换到随包版本。")
    return base, ""


def ready(home, trial):
    if not trial and not (workspace(home) / "state.json").exists():
        return ""
    with changes(home) as state:
        if trial and trial == state.get("trial"):
            state["previous"] = state.get("active")
            state["active"] = state.pop("pending")
            del state["trial"]
            return "已切换版本，可从「更新」回退"
        return state.pop("notice", "")
