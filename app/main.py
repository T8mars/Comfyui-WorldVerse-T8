"""Portable launcher. Use the CLI for batch work, or no arguments for Studio."""

from __future__ import annotations
import os
import sys
from pathlib import Path
import traceback


def boot():
    home = Path(__file__).resolve().parent.parent
    for key, value in [
        ("HF_HUB_OFFLINE", "1"),
        ("TRANSFORMERS_OFFLINE", "1"),
        ("HF_HUB_DISABLE_TELEMETRY", "1"),
        ("TOKENIZERS_PARALLELISM", "false"),
        ("OMP_NUM_THREADS", "8"),
        ("MKL_NUM_THREADS", "8"),
        ("HF_HOME", str(home / "settings" / "cache" / "hf")),
        ("CUDA_CACHE_PATH", str(home / "settings" / "cache" / "cuda")),
    ]:
        os.environ.setdefault(key, value)
    (home / "settings").mkdir(parents=True, exist_ok=True)
    if not sys.stderr or not sys.stdout:
        log = (home / "settings" / "studio.log").open("a", encoding="utf-8", buffering=1)
        sys.stderr = sys.stdout = log
    sys.dont_write_bytecode = True
    base = Path(__file__).resolve().parent
    sys._worldverse_home = home
    sys.path.insert(0, str(base))
    gui = len(sys.argv) < 2 or sys.argv[1] == "gui"
    if base.name == "app":
        import studio_bootstrap

        try:
            app, sys._worldverse_trial = studio_bootstrap.launch(home, gui)
            if app != base:
                sys.path.insert(0, str(app))
        except Exception:
            traceback.print_exc()
            sys._worldverse_warning = "更新记录异常，已使用随包版本。"
    if not gui:
        if sys.argv[1] == "self-test":
            from studio.self_test import check

            return check(home)
        from studio.cli import cli

        return cli()
    try:
        from studio.window import start

        return start()
    except Exception as exc:
        traceback.print_exc()
        if sys.platform == "win32":
            import ctypes

            ctypes.windll.user32.MessageBoxW(
                None, f"{exc}\n\n请查看 settings/studio.log 或运行诊断启动脚本。", "WorldVerse Studio", 16
            )
        return 1


if __name__ == "__main__":
    try:
        sys.exit(boot() or 0)
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception:
        traceback.print_exc()
        sys.exit(1)
