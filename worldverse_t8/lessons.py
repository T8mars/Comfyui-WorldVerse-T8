"""Unpack authored local practice shots, without a checkpoint, network or live renderer."""

from __future__ import annotations

from pathlib import Path
import time
import shutil

from .common import new_dir, safe_child, write_json, read_json, sha256
from .media import Clip
from .scene import load_scene

LESSONS = {"工作台 · 侧移": "Truck", "工作台 · 弧绕": "Orbit"}
PROJECT_FILES = (
    "shot.json",
    "camera.json",
    "prediction.mp4",
    "scene/cameras.npz",
    "scene/meta.json",
    "scene/reference/0000.png",
    "scene/t8_depth.npy",
    "clip.json",
)
FILES = (*PROJECT_FILES, *(f"frames/{n:06d}.png" for n in range(32)))


def practice(examples, output, name, check=lambda: None):
    if name not in LESSONS:
        raise ValueError("请选择随包的侧移或弧绕练习")
    source = safe_child(Path(examples), "Practice/" + LESSONS[name])
    assets = read_json(safe_child(source, "assets.json"), mb=1)
    if set(assets) != set(FILES):
        raise ValueError("练习文件清单不完整，请重新解压示例目录")
    root = Path(output).expanduser().resolve()
    if root.is_relative_to(Path(examples).resolve()):
        raise ValueError("请选择示例目录之外的输出位置")
    data = read_json(safe_child(source, "shot.json"))
    # A new copy keeps bookmarks and edits local, and allows two clips to be restored by relative name.
    target = new_dir(root, "练习_" + LESSONS[name])
    for key in FILES:
        check()
        src = safe_child(source, key)
        if sha256(src) != assets[key]:
            raise ValueError(f"练习素材已更改，请检查随包文件 {key}")
        dst = safe_child(target, key, must_exist=False)
        dst.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src, dst)
    clip = Clip.open(target)
    scene = load_scene(target / "scene")
    path = scene.original_path
    if (
        scene.fingerprint != data["scene_id"]
        or path.fingerprint != data["trajectory"]
        or clip.count != len(path)
    ):
        raise ValueError("练习相机、首图或帧序列与清单不符")
    write_json(
        target / "run_info.json",
        dict(
            data,
            title="练习 · " + name.split("·")[-1].strip(),
            status="complete",
            frame_count=clip.count,
            created=time.strftime("%Y-%m-%d %H:%M:%S"),
            origin="bundled_example",
            preset=name,
        ),
    )
    return scene, path, clip
