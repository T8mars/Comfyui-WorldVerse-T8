"""Offline, headless installation diagnostics. Do not download, convert or modify any weights."""

from __future__ import annotations
import os, sys, traceback, tempfile
from pathlib import Path
from worldverse_t8.common import write_json
from worldverse_t8 import __version__


def check(home):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    data = {
        "version": __version__,
        "python": sys.version,
        "runtime": str(Path(sys.executable).resolve()),
        "status": "incomplete",
    }
    result = home / "settings" / "self-test.json"
    try:
        from .window import make_app, Window
        from .settings import Preferences
        from worldverse_t8.media import FrameSink
        from worldverse_t8.models import inspect_model
        from worldverse_t8.scene import load_scene
        from PySide6 import __version__ as qtversion
        import av
        import cv2

        data["opencv"] = cv2.__version__
        app = make_app()
        prefs = Preferences(home)
        win = Window(prefs)
        win.left.show()
        win.resize(1336, 846)
        win.show()
        app.processEvents()
        sc = load_scene(home / "examples" / "Atelier")
        win.set_source(sc, "Atelier", False)
        win.rebuild()
        app.processEvents()
        shot = win.current_shot()
        assert len(shot.path) == 48 and shot.path.fingerprint == sc.original_path.fingerprint
        data["desktop"] = qtversion
        data["studio_camera_frames"] = len(shot.path)
        data["av"] = av.__version__
        from worldverse_t8.lessons import LESSONS, practice

        # Check the shipped material without adding samples to the artist's history.
        with tempfile.TemporaryDirectory(dir=home / "settings") as practice_dir:
            data["practice_frames"] = {}
            for key in LESSONS:
                scene, path, sample = practice(home / "examples", practice_dir, key)
                assert scene.kind == "rgbd" and len(path) == sample.count == 32
                sample.load(16)
                data["practice_frames"][key] = sample.count
        win.close()
        with tempfile.TemporaryDirectory(dir=home / "settings") as folder:
            sink = FrameSink(Path(folder), (320, 176), 2)
            for i in range(2):
                sink.push(i, sc.image.resize((320, 176)))
            clip = sink.finish("complete", 8)
            with av.open(str(clip.directory / "prediction.mp4")) as movie:
                data["decoded_frames"] = sum(1 for f in movie.decode(video=0))
                assert data["decoded_frames"] == 2
        import torch
        from worldverse_t8.engine import Renderer
        from worldverse_t8.compact import architecture_check

        data["torch"] = str(torch.__version__)
        data["cuda"] = str(torch.version.cuda)
        data["device"] = torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU"
        data["torch_path"] = torch.__file__
        data["inference_path"] = sys.modules[Renderer.__module__].__file__
        data["has_comfy_dependency"] = "comfy" in sys.modules
        try:
            model = inspect_model(prefs.model, prefs.lite)
            architecture_check(model)
            data["model"] = model.summary
            data["model_dir"] = str(model.root)
        except FileNotFoundError:
            data["model"] = "not configured"
        data["status"] = "ok"
        print(data)
        return 0
    except BaseException as exc:
        data.update(status="error", error=str(exc), log=traceback.format_exc())
        traceback.print_exc()
        return 1
    finally:
        write_json(result, data)
