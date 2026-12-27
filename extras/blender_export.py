"""In Blender's Scripting editor, open this file and choose Run Script.
Writes a new scene package from the active, perspective camera. No .blend changes are saved.
Set FIRST_FRAME below to an existing PNG/JPEG if the first view was already rendered.
"""

from __future__ import annotations

from pathlib import Path
from datetime import datetime
import json
import bpy
from mathutils import Matrix
import numpy as np

OUTPUT = "//WorldVerse"
FIRST_FRAME = ""
PROMPT = ""
STEP = 1


def matrices(scene, view, width, height):
    deps = bpy.context.evaluated_depsgraph_get()
    obj = view.evaluated_get(deps)
    if obj.type != "CAMERA" or obj.data.type != "PERSP":
        raise ValueError("WorldVerse export needs a perspective camera")
    c2w = obj.matrix_world.normalized() @ Matrix.Diagonal((1.0, -1.0, -1.0, 1.0))
    proj = obj.calc_matrix_camera(
        deps, x=width, y=height, scale_x=scene.render.pixel_aspect_x, scale_y=scene.render.pixel_aspect_y
    )
    k = [
        [width * proj[0][0] / 2.0, 0.0, width * (1.0 - proj[0][2]) / 2.0],
        [0.0, height * proj[1][1] / 2.0, height * (1.0 + proj[1][2]) / 2.0],
        [0.0, 0.0, 1.0],
    ]
    out = np.array(c2w, dtype=np.float32)
    out[:3, 3] *= scene.unit_settings.scale_length
    if not np.allclose(out[:3, :3].T @ out[:3, :3], np.eye(3), atol=1e-4) or np.linalg.det(out[:3, :3]) < 0:
        raise ValueError("Camera with shear or mirrored scale is not supported")
    return out, np.array(k, np.float32)


def export(scene, folder, first_frame=None, prompt="", step=1):
    import shutil

    root = Path(folder).resolve()
    if step < 1 or not scene.camera:
        raise ValueError("Choose a camera and a positive frame step")
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("Choose an empty destination folder")
    render = scene.render
    w, h = [int(v * render.resolution_percentage / 100) for v in (render.resolution_x, render.resolution_y)]
    if render.use_border or scene.render.use_multiview or min(w, h) < 16:
        raise ValueError("Use a full, single camera frame with no render border")
    prev = (
        scene.frame_current,
        render.filepath,
        render.image_settings.file_format,
        render.use_file_extension,
    )
    poses = []
    intr = []
    try:
        for frame in range(scene.frame_start, scene.frame_end + 1, step):
            scene.frame_set(frame)
            p, k = matrices(scene, scene.camera, w, h)
            poses.append(p)
            intr.append(k)
        if len(poses) > 12000:
            raise ValueError("The target camera path is too long")
        scene.frame_set(scene.frame_start)
        refs = root / "reference"
        refs.mkdir(parents=True, exist_ok=True)
        ref = refs / "000.png"
        if first_frame:
            src = Path(first_frame)
            if src.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                raise ValueError("Please supply a PNG or JPEG file")
            ref = ref.with_suffix(src.suffix.lower())
            shutil.copyfile(src, ref)
        else:
            render.filepath = str(ref)
            render.image_settings.file_format = "PNG"
            render.use_file_extension = True
            bpy.ops.render.render(write_still=True)
        poses = np.stack(poses)
        intr = np.stack(intr)
        meta = {
            "prompt": prompt,
            "units": "meters",
            "width": w,
            "height": h,
            "first_frame": "reference/" + ref.name,
        }
        np.savez(
            root / "cameras.npz",
            reference_poses=poses[:1],
            reference_intrinsics=intr[:1],
            target_poses=poses,
            target_intrinsics=intr,
        )
        (root / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print("WorldVerse package saved to", root)
    finally:
        frame, render.filepath, render.image_settings.file_format, render.use_file_extension = prev
        scene.frame_set(frame)


if __name__ == "__main__":
    folder = Path(bpy.path.abspath(OUTPUT)) / datetime.now().strftime("shot-%Y%m%d-%H%M%S")
    export(bpy.context.scene, folder, bpy.path.abspath(FIRST_FRAME) if FIRST_FRAME else None, PROMPT, STEP)
