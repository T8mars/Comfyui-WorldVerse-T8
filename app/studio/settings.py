"""Portable settings. Paths inside the package are stored relative to the launch directory."""

from __future__ import annotations
from pathlib import Path
from dataclasses import asdict
from worldverse_t8.profiles import Options
import os
import sys
from worldverse_t8.common import read_json, write_json
from worldverse_t8.models import discover, model_choices

HOME = Path(getattr(sys, "_worldverse_home", Path(__file__).resolve().parents[2]))


class Preferences:
    def __init__(self, home=HOME):
        self.home = Path(home).resolve()
        self.file = self.home / "settings" / "studio.json"
        self.values = {}
        self.warning = ""
        if self.file.is_file():
            try:
                data = read_json(self.file, mb=1)
                if not isinstance(data, dict):
                    raise ValueError("设置格式异常")
                self.values = data
            except Exception as exc:
                self.warning = f"无法读取偏好设置 · {exc}"
        self.model = self.get("model", os.getenv("WORLDVERSE_MODEL", ""))
        if not self.model:
            self.model = self.default_model()
        self.lite = self.get("lite", "")
        self.output = self.get("output", "outputs")

    def libraries(self):
        roots = [self.home / "models"]
        if self.home.parent.name.casefold() == "dist":
            roots.append(self.home.parent.parent / "models")
        return roots

    def default_model(self):
        for root in self.libraries():
            found = discover([root])
            if found:
                # Defer ambiguous choices to the user instead of picking one precision.
                return found[0] if len(found) == 1 else root
        return self.home / "models" / "WorldVerse-AR"

    def portable(self, path):
        if not path:
            return ""
        path = Path(path).resolve()
        return str(path.relative_to(self.home) if path.is_relative_to(self.home) else path)

    def remember(self, root):
        value = self.portable(root)
        recent = self.values.get("recent_models", [])
        if not isinstance(recent, list):
            recent = []
        self.values["recent_models"] = [value] + [
            r for r in recent if isinstance(r, str) and r and r.casefold() != value.casefold()
        ][:5]

    def models(self, current=None):
        roots = self.libraries()
        if self.home.parent.name.casefold() == "dist":
            roots.append(self.home.parent)
        for selected in (self.model, current):
            if not selected:
                continue
            path = Path(selected).expanduser().resolve()
            roots.append(path)
            if (path / "config.json").is_file() and path.parent != path.parent.parent:
                roots.append(path.parent)
        recent = self.values.get("recent_models")
        if isinstance(recent, list):
            roots.extend(self.home / r for r in recent[:6] if r and isinstance(r, str))
        return model_choices(dict.fromkeys(roots))

    def get(self, key, fallback):
        val = self.values.get(key, fallback)
        if not val or not isinstance(val, str):
            return None
        return (self.home / Path(val).expanduser()).resolve()

    def saved_performance(self):
        values = self.values.get("performance")
        if values is None:
            return None
        if not isinstance(values, dict):
            raise ValueError("已保存的性能选项格式错误")
        try:
            options = Options(**values)
            for k, v in asdict(Options()).items():
                if isinstance(v, bool) and not isinstance(getattr(options, k), bool):
                    raise ValueError(k)
            return options
        except (TypeError, ValueError) as exc:
            raise ValueError("无法读取常用性能设置，已使用自动。请重新保存常用设置") from exc

    def remember_performance(self, options):
        before = self.values.copy()
        if options is None:
            self.values.pop("performance", None)
        else:
            self.values["performance"] = asdict(options)
        try:
            self.save()
        except Exception:
            self.values = before
            raise

    def save(self):
        self.values.update(
            model=self.portable(self.model), lite=self.portable(self.lite), output=self.portable(self.output)
        )
        write_json(self.file, self.values)
