from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from PIL import Image, ImageDraw

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QDialog,
    QSlider,
    QCheckBox,
    QFileDialog,
    QLineEdit,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QPlainTextEdit,
    QApplication,
)

from worldverse_t8.camera import DEFAULT_KEYS, fit_size, PRESETS, EASINGS, MAX_FRAMES
from worldverse_t8.common import read_json, write_json
from worldverse_t8.models import inspect_model
from worldverse_t8.profiles import Options, BACKENDS, PROFILES, SAVER_MODES
from .widgets import spin, combo, choose, caption, button, row, label, line, box, guarded, Viewer


class Dialog(QDialog):
    def __init__(self, parent, title, width=520):
        super().__init__(parent)
        self.setWindowTitle(title + "  ·  WorldVerse")
        self.setMinimumWidth(width)
        self.body = box(self, margins=20, gap=12)
        self.body.addWidget(label(title, "heading"))

    def actions(self, ok="确定", extra=None):
        self.confirm = button(ok, self.accept, "primary")
        self.body.addWidget(line())
        self.body.addWidget(
            row(*([extra] if extra else []), None, button("取消", self.reject, "ghost"), self.confirm)
        )


def check(text, value):
    c = QCheckBox(text)
    c.setChecked(value)
    return c


class DepthSetup(Dialog):
    def __init__(self, parent, scene):
        super().__init__(parent, "单图深度引导", 510)
        distance, strength, invert = scene.depth_params if len(scene.depth_params) == 3 else (3.0, 0.9, False)
        self.body.addWidget(
            label(
                "用首图估算前后景关系，按每帧的真实机位生成遮挡和视差引导。估深为相对值，无法预知物体背面。",
                "hint",
                True,
            )
        )
        self.source = combo(
            {"local": "本地估深   ·   Depth Anything V2 Small", "file": "导入灰度图   ·   默认白近黑远"}
        )
        self.body.addWidget(self.source)
        self.field = QLineEdit()
        self.field.setPlaceholderText("16 位或 8 位灰度图，与首图构图一致")
        self.pick = row(self.field, button("浏览", self.browse, "soft"))
        self.body.addWidget(self.pick)
        self.pick.hide()
        self.distance = spin(0.01, 10000, float(distance), 0.1, 2)
        self.strength = spin(0, 2, float(strength), 0.05, 2)
        self.body.addWidget(row(caption("场景中距", self.distance), caption("层次强度", self.strength)))
        self.invert = check("反转深度图   ·   黑近白远", bool(invert))
        self.body.addWidget(self.invert)
        self.invert.setVisible(False)
        self.source.currentIndexChanged.connect(self.changed)
        self.body.addWidget(
            label(
                "先试中距 3、侧移 0.25。中距越大，平移时画面移动越少。建立后可在「几何」中检查覆盖范围，或取消勾选来比较纯相机结果。",
                "hint",
                True,
            )
        )
        self.actions("建立引导")

    def changed(self):
        manual = self.source.currentData() == "file"
        self.pick.setVisible(manual)
        self.invert.setVisible(manual)

    def browse(self):
        f = QFileDialog.getOpenFileName(
            self, "选择灰度深度图", "", "深度图 (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp)"
        )[0]
        if f:
            self.field.setText(f)

    def values(self):
        manual = self.source.currentData() == "file"
        if manual and not self.field.text().strip():
            raise ValueError("请选择灰度深度图")
        return (
            Path(self.field.text()) if manual else None,
            self.distance.value(),
            self.strength.value(),
            manual and self.invert.isChecked(),
        )


def description(owner, title, text, html=False):
    d = Dialog(owner, title, 560)
    field = QPlainTextEdit()
    field.setReadOnly(True)
    field.setPlainText(text)
    d.body.addWidget(field, 1)
    d.body.addWidget(
        row(
            button("复制", lambda: QApplication.clipboard().setText(text), "ghost"),
            None,
            button("关闭", d.accept, "soft"),
        )
    )
    d.resize(680, 490)
    d.exec()


class CaptureMotion(Dialog):
    def __init__(self, owner, can_apply=True):
        from worldverse_t8.tracking import MAX_TRACK

        super().__init__(owner, "提取视频运镜", 560)
        self.body.addWidget(
            label(
                "选择一条连续镜头。首帧估深后跟踪背景特征，恢复相对机位。适合有纹理的静景和缓慢运镜，请避开剪辑、强变焦与大面积运动主体。",
                "hint",
                True,
            )
        )
        modes = {"build": "从视频新建场景"}
        if can_apply:
            modes = {"apply": "沿用当前素材，借用视频中的运镜", **modes}
        self.mode = combo(modes)
        self.body.addWidget(self.mode)
        self.start = spin(0, 1000000, 0)
        self.step = spin(1, 10000, 1)
        self.limit = spin(2, MAX_TRACK, 32)
        self.angle = spin(5, 160, 65.0, 0.5, 1, "°")
        self.median = spin(0.01, 10000, 3.0, 0.1, 2)
        self.strength = spin(0, 2, 0.9, 0.05, 2)
        self.smooth = spin(0, 8, 2)
        self.factor = spin(0.001, 1000, 1.0, 0.05, 3)
        self.refs = spin(1, 12, 1)
        self.body.addWidget(
            row(
                caption("起始帧 · 从 0 开始", self.start),
                caption("取样间隔", self.step),
                caption("最多取样帧数", self.limit),
            )
        )
        self.body.addWidget(
            row(
                caption("视频水平视角", self.angle),
                caption("场景中距", self.median),
                caption("深度层次", self.strength),
            )
        )
        self.body.addWidget(
            row(
                caption("平滑半径", self.smooth),
                caption("转移位移倍率", self.factor),
                caption("新场景参考数", self.refs),
            )
        )
        self.hint = label("", "sub", True)
        self.body.addWidget(self.hint)
        self.mode.currentIndexChanged.connect(self.refresh)
        self.refresh()
        self.actions("开始求解")

    def refresh(self, *_):
        apply = self.mode.currentData() == "apply"
        self.factor.setEnabled(apply)
        self.refs.setEnabled(not apply)
        self.hint.setText(
            "保留当前图像与内参。只转移相对轨迹，可调整帧数或收藏后用于其他图片。"
            if apply
            else "单张参考保留首图估深，可预演视差。多张参考按采样顺序选取，按估算机位建场。"
        )

    def values(self):
        apply = self.mode.currentData() == "apply"
        return dict(
            apply=apply,
            first=self.start.value(),
            stride=self.step.value(),
            limit=self.limit.value(),
            fov=self.angle.value(),
            median=self.median.value(),
            strength=self.strength.value(),
            smoothing=self.smooth.value(),
            references=1 if apply else self.refs.value(),
            scale=self.factor.value() if apply else 1.0,
        )


class ContinueMotion(Dialog):
    """Append a motion or re-shoot only the part following a saved latent state."""

    def __init__(self, owner, shot, states=None):
        super().__init__(owner, "从断点改拍后段" if states else "接续当前运镜", 520)
        self.shot = shot
        self.states = states or {}
        self.keep = combo(
            {n: f"保留前 {n} 帧" for n in self.states}
            if states
            else {len(shot.path): f"完整保留 {len(shot.path)} 帧"}
        )
        self.keep.setEnabled(bool(states))
        self.move = combo({k: v for k, v in PRESETS.items() if k != "keyframes"}, "pan_right")
        self.curve = combo(EASINGS, "smooth")
        self.count = spin(1, MAX_FRAMES - 1, 16)
        self.hold = spin(0, MAX_FRAMES - 1, 0)
        self.distance = spin(0, 100, 0.25 if shot.scene.depth is not None else 0.65, 0.01, 3)
        self.angle = spin(0, 360, 8.0, 0.5, 1, "°")
        self.focus = spin(0.001, 10000, 3.0 if shot.scene.depth is not None else 1.0, 0.1, 3)
        self.body.addWidget(
            label("从前段最后一帧的机位出发。位移使用该机位的局部坐标，弧绕以画面中心为注视点。", "sub", True)
        )
        self.body.addWidget(row(caption("保留范围", self.keep), caption("连接处停留帧数", self.hold)))
        self.body.addWidget(
            row(
                caption("接续运镜", self.move),
                caption("速度曲线", self.curve),
                caption("新增帧数", self.count),
            )
        )
        self.body.addWidget(
            row(caption("位移", self.distance), caption("转角", self.angle), caption("主体距离", self.focus))
        )
        self.summary = label("", "mint", True)
        self.body.addWidget(self.summary)
        if states:
            self.body.addWidget(
                label(
                    "沿用原模型、种子、描述和画质设置。直接复制断点之前的原始帧，新镜头另存。", "hint", True
                )
            )
        self.actions("加入续拍队列" if states else "应用组合轨迹")
        for c in (self.keep, self.move, self.curve):
            c.currentIndexChanged.connect(self.refresh)
        for c in (self.count, self.hold, self.distance, self.angle, self.focus):
            c.valueChanged.connect(self.refresh)
        self.refresh()

    def refresh(self, *_):
        p = self.move.currentData()
        orbit = p in ("orbit_left", "orbit_right", "arc_return")
        self.focus.setEnabled(orbit)
        self.angle.setEnabled(orbit or p.startswith(("pan", "tilt")))
        self.distance.setEnabled(p in ("push", "pull", "truck_left", "truck_right", "rise", "drop", "return"))
        try:
            first = self.shot.path.prefix(self.keep.currentData())
            local = self.shot.scene.path(
                preset=p,
                frames=self.count.value() + 1,
                distance=self.distance.value(),
                degrees=self.angle.value(),
                focus=self.focus.value(),
                easing=self.curve.currentData(),
            )
            path = first.append(local, self.hold.value())
            self.shot.scene.validate_path(path)
            self.result_shot = replace(
                self.shot,
                path=path,
                stop_at=0,
                resume=self.states.get(len(first)),
                title=self.shot.title + " · " + PRESETS[p],
            )
            metrics = path.metrics(self.shot.scene.divisor)
            self.summary.setText(
                f"{len(path)} 帧    ·    {len(path) / (self.shot.fps or 8):.2f} 秒    ·    路程 {metrics['distance']:.2f}"
                + ("\n" + "  ·  ".join(metrics["warnings"]) if metrics["warnings"] else "")
            )
            self.confirm.setEnabled(True)
        except Exception as exc:
            self.summary.setText(str(exc))
            self.confirm.setEnabled(False)


class Settings(Dialog):
    def __init__(self, parent, prefs):
        super().__init__(parent, "模型与输出位置", 630)
        self.prefs = prefs
        self.home = prefs.home
        self.verify = False
        self.body.addWidget(
            label("整合包可直接使用已有的模型。选择包含 config.json 的目录，或它的上一级目录。", "sub", True)
        )
        self.available = combo([])
        self.available.setToolTip("可选择原始模型、GGUF Q4_K、精简模型或最近使用的模型。悬停列表项可查看完整路径。")
        self.body.addWidget(
            row(
                self.available,
                button("重新扫描", self.rescan),
                button("恢复默认", self.reset_model),
                stretch=0,
            )
        )
        self.model = self.directory("WorldVerse-AR  权重目录", prefs.model)
        self.lite = self.directory("LightVAE Lite  解码器文件 · 可选", prefs.lite, True)
        self.lite.setPlaceholderText("留空时从模型旁边的 LightVAE 目录查找")
        self.output = self.directory("成片与历史目录", prefs.output)
        self.cpu_preview = check(
            "SPZ 几何预览使用 CPU  ·  节省显存，逐帧预览较慢", prefs.values.get("cpu_preview") is True
        )
        self.body.addWidget(self.cpu_preview)
        self.info = label("", "mint", True)
        self.info.setMinimumHeight(60)
        self.body.addWidget(self.info)
        self.body.addWidget(row(button("快速检查", self.quick), button("完整校验 SHA-256", self.full), None))
        self.actions("保存路径")
        self.available.activated.connect(self.select_model)
        self.model.textEdited.connect(lambda: self.available.setCurrentIndex(0))
        self.rescan()

    def rescan(self):
        self.available.clear()
        self.available.addItem("选择本机模型，或在下方填写目录", "")
        try:
            for title, path in self.prefs.models(self.model.text().strip()).items():
                marker = path / "t8_compact.json"
                kind = "原始分片"
                if marker.is_file():
                    try:
                        mode = str(read_json(marker, mb=2)["precision"]).upper()
                        kind = "GGUF Q4_K" if mode == "Q4_K" else "精简 " + mode
                    except (ValueError, OSError, KeyError, TypeError):
                        kind = "待检查"
                self.available.addItem(f"{kind}   ·   {title}", str(path))
                self.available.setItemData(self.available.count() - 1, str(path), Qt.ToolTipRole)
        except (OSError, ValueError, RuntimeError):
            # An inaccessible external library should not lock the settings dialog.
            pass
        self.quick()

    def select_model(self, index):
        target = self.available.itemData(index)
        if target:
            self.model.setText(target)
            self.quick()

    def reset_model(self):
        self.lite.clear()
        self.model.setText(str(self.prefs.default_model()))
        self.rescan()

    def refresh_field(self, field):
        if field is self.model:
            self.rescan()
            return
        self.quick()

    def directory(self, title, value, file=False):
        field = QLineEdit(str(value or ""))
        field.setClearButtonEnabled(True)

        def pick():
            start = Path(field.text() or self.home)
            if not start.is_dir():
                start = start.parent
            if file:
                selected = QFileDialog.getOpenFileName(self, title, str(start), "模型 (*.safetensors)")[0]
            else:
                selected = QFileDialog.getExistingDirectory(self, title, str(start))
            if selected:
                field.setText(selected)
                self.refresh_field(field)

        self.body.addWidget(caption(title, row(field, button("浏览…", pick), stretch=0)))
        return field

    def quick(self):
        self.available.setCurrentIndex(0)
        try:
            info = inspect_model(self.model.text().strip(), self.lite.text().strip() or None)
            from worldverse_t8.depth import depth_location

            try:
                depth_location((info.root, self.home / "models"))
                details = "单图估深可用"
            except OSError:
                details = "无本地估深，可导入灰度图"
            choose(self.available, str(info.root))
            self.info.setText(info.summary + "   ·   " + details)
            self.info.setToolTip(str(info.root))
            self.info.setStyleSheet("color:#8CE5CD")
            return info
        except Exception as exc:
            self.info.setStyleSheet("color:#F5B77B")
            self.info.setToolTip(str(exc))
            self.info.setText(str(exc)[:400])
            return None

    def full(self):
        if self.quick() is not None:
            self.verify = True
            self.accept()

    @guarded
    def accept(self):
        if not self.output.text().strip():
            raise ValueError("请指定输出目录")
        values = [
            Path(f.text().strip()).expanduser().resolve() if f.text().strip() else None
            for f in (self.model, self.lite, self.output)
        ]
        if values[0] and values[2].is_relative_to(values[0]):
            raise ValueError("请把输出目录放在模型目录以外")
        self.prefs.model = values[0] or self.prefs.default_model()
        self.prefs.lite, self.prefs.output = values[1:]
        self.prefs.values["cpu_preview"] = self.cpu_preview.isChecked()
        selected = self.quick()
        if selected:
            self.prefs.remember(selected.root)
        self.prefs.save()
        super().accept()


PREC = {
    "auto": "自动选择",
    "bf16": "BF16 原精度",
    "fp8": "FP8 E4M3",
    "int8": "INT8 权重量化",
    "int4": "INT4 · 实验",
    "fp4": "FP4 E2M1 · 实验",
    "nvfp4": "NVFP4 Tensor Core · 实验",
    "q4_k": "GGUF Q4_K · 专用模型",
}
KVS = {
    "auto": "自动",
    "hybrid": "显存 + 内存",
    "cpu": "内存保存",
    "recompute": "重算完整历史",
    "int8": "INT8 历史 · 实验",
}
DECS = {"auto": "跟随性能档", "lite": "LightVAE Lite", "wan": "Wan 2.1 原版"}


class Advanced(Dialog):
    def __init__(self, owner, opt, checkpoints, compare, stop_at, guidance):
        super().__init__(owner, "性能与分段生成", 530)
        self.prec = combo(PREC, opt.precision)
        self.kv = combo(KVS, opt.kv)
        self.attn = combo(BACKENDS, opt.backend)
        self.dec = combo(DECS, opt.decoder)
        self.limit = spin(0, 512, opt.vram_limit, 0.5, 1, " GiB")
        self.group = combo([1, 2, 4], opt.group)
        self.prefetch = check("预取下一组权重", opt.prefetch)
        self.prefetch.setToolTip("小画幅 Q4_K 加速任务在主存充足时可临时锁定最多 3.5 GiB 系统内存。关闭预取可停用。")
        self.cache = check("复用条件编码", opt.cache)
        self.fused = check("试用融合内核", opt.fused)
        self.conditions = check("跨启动复用  ·  在输出目录保存提示词和首图编码，最多 512 MiB", opt.condition_files)
        self.conditions.setToolTip("包含可还原部分素材的编码。共享设备请关闭。清理输出目录的 _wv_cache/conditions 即可移除。")
        self.conditions.setEnabled(opt.cache)
        self.cache.toggled.connect(self.conditions.setEnabled)
        self.disk = check("下次快速加载  ·  在输出目录缓存转换权重，每档约 10–33 GiB", opt.disk_cache)
        self.keep = check("每 8 帧保存可续算断点", checkpoints)
        self.compare = check("保存几何引导与结果对比", compare)
        self.stop = spin(0, 11992, stop_at, 8, 0, " 帧")
        self.control = spin(0, 3, guidance, 0.05, 2)
        self.body.addWidget(
            label("画质对照档固定使用 BF16、SDPA 和原版解码。硬件不兼容的加速项会记录回退原因。", "sub", True)
        )
        self.body.addWidget(row(caption("权重精度", self.prec), caption("历史缓存", self.kv)))
        self.body.addWidget(row(caption("注意力后端", self.attn), caption("解码器", self.dec)))
        self.body.addWidget(
            row(caption("显存预算 · 0 自动", self.limit), caption("卸载分组 · 层", self.group))
        )
        self.body.addWidget(row(self.prefetch, self.cache, self.fused, None))
        self.body.addWidget(self.conditions)
        self.body.addWidget(self.disk)
        self.body.addWidget(line())
        self.body.addWidget(
            row(caption("暂停位置 · 0 不暂停", self.stop), caption("几何引导强度", self.control))
        )
        self.body.addWidget(row(self.keep, self.compare, None))
        self.body.addWidget(
            label(
                "显存预算用于安排驻留层数，实际用量还受输入尺寸和运行库影响。调低精度或解码开销可能损失细节，建议同种子对照。",
                "hint",
                True,
            )
        )
        self.actions("应用设置", button("恢复自动", self.reset, "ghost"))

    def reset(self):
        for c in (self.prec, self.kv, self.attn, self.dec):
            choose(c, "auto")
        choose(self.group, 1)
        self.limit.setValue(0)
        for v in (self.prefetch, self.cache, self.keep):
            v.setChecked(True)
        for v in (self.fused, self.compare, self.disk, self.conditions):
            v.setChecked(False)
        self.stop.setValue(0)
        self.control.setValue(1.0)

    def values(self, profile):
        return (
            Options(
                profile,
                self.prec.currentData(),
                self.kv.currentData(),
                self.attn.currentData(),
                self.dec.currentData(),
                self.limit.value(),
                self.group.currentData(),
                self.prefetch.isChecked(),
                self.cache.isChecked(),
                self.fused.isChecked(),
                self.disk.isChecked(),
                self.conditions.isChecked() and self.cache.isChecked(),
            ),
            self.keep.isChecked(),
            self.compare.isChecked(),
            self.stop.value(),
            self.control.value(),
        )


class LoopDialog(Dialog):
    """Play a short wrap-around interval and compare with the original without writing files."""

    def __init__(self, owner, clip, fps, previous=None):
        from worldverse_t8.loop import MODES, aligned

        super().__init__(owner, "循环收尾与接缝预览", 650)
        if clip.count < 3:
            raise ValueError("需要至少 3 帧才能制作循环")
        self.source = clip
        self.timeline = None
        self.clock = QTimer(self)
        self.clock.timeout.connect(self.step)
        self.finished.connect(lambda *_: self.clock.stop())
        self.mode = combo(MODES, previous.mode if previous else ("match" if aligned(clip) else "pingpong"))
        self.title = QLineEdit("循环版")
        self.fps = spin(1, 240, fps, 1, 2)
        self.body.addWidget(
            row(
                caption("循环方式", self.mode), caption("新版本名", self.title), caption("播放 fps", self.fps)
            )
        )
        self.view = Viewer()
        self.view.setMinimumHeight(160)
        self.view.setMaximumHeight(276)
        self.body.addWidget(self.view, 1)
        self.play = button("播放接缝", self.toggle, "soft")
        self.raw = check("看原片", False)
        self.position = label("", "mint")
        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(self.paint_preview)
        self.body.addWidget(row(self.play, self.slider, self.position, self.raw, stretch=1))
        self.window = spin(1, 240, previous.window if previous else min(12, (clip.count - 1) // 2))
        self.strength = spin(0, 1, previous.strength if previous else 1.0, 0.05, 2)
        self.trim = check("去掉重合末帧", previous.trim if previous else True)
        self.body.addWidget(
            row(caption("过渡帧数", self.window), caption("校色强度", self.strength), self.trim)
        )
        self.note = label("", "sub", True)
        self.body.addWidget(self.note)
        self.summary = label("", "mint", True)
        self.body.addWidget(self.summary)
        self.actions("另存循环版")
        self.mode.currentIndexChanged.connect(self.rebuild)
        for field in (self.fps, self.strength, self.window):
            field.valueChanged.connect(self.rebuild)
        self.trim.toggled.connect(self.rebuild)
        self.raw.toggled.connect(self.reset_range)
        self.rebuild()

    def rebuild(self, *_):
        from worldverse_t8.loop import Loop

        mode = self.mode.currentData()
        self.window.setEnabled(mode != "pingpong")
        self.strength.setEnabled(mode == "match")
        self.trim.setEnabled(mode == "match")
        self.clock.stop()
        self.play.setText("播放接缝")
        self.note.setText(
            {
                "match": "首尾相机重合。按首尾画面估算色偏，在尾段渐进校正各通道，最多调整 12 级。结构差异和遮挡仍需检查。",
                "dissolve": "将结尾与开头的画面交叉叠化，时长相应缩短。运动很快或构图差异大时可能出现重影。",
                "pingpong": "前进播放后再倒放，中间转向和循环处都不重复端点。适合静物与环境运镜。人物和水流也会反向运动。",
            }[mode]
        )
        try:
            task = Loop(self.source, mode, self.window.value(), self.strength.value(), self.trim.isChecked())
        except Exception as exc:
            self.timeline = None
            self.summary.setText(str(exc))
            self.summary.setStyleSheet("color:#FFBF83")
            self.confirm.setEnabled(False)
            self.play.setEnabled(False)
            self.raw.setEnabled(False)
            self.slider.setEnabled(False)
            self.view.set_image(self.source.load(0))
            self.position.setText("首帧")
            return
        self.timeline = task
        self.confirm.setEnabled(True)
        self.play.setEnabled(True)
        self.raw.setEnabled(True)
        self.slider.setEnabled(True)
        self.summary.setStyleSheet("")
        details = (
            f"    ·    尾段 RGB 校正  {', '.join(f'{x:+.1f}' for x in task.delta)}" if mode == "match" else ""
        )
        self.summary.setText(
            f"原片 {self.source.count} 帧    →    {task.count} 帧    ·    {task.count / self.fps.value():.2f} 秒"
            + details
        )
        self.reset_range()

    def reset_range(self, *_):
        if self.timeline is None:
            return
        n = self.source.count if self.raw.isChecked() else self.timeline.count
        # Negative positions address the end. Zero is the first frame after the seam.
        self.tail = min(n // 2, max(2, round(self.fps.value() * 1.5)))
        self.slider.blockSignals(True)
        self.slider.setRange(-self.tail, min(n - self.tail, self.tail) - 1)
        self.slider.setValue(-1)
        self.slider.blockSignals(False)
        self.paint_preview()

    def paint_preview(self, *_):
        if self.timeline is None:
            return
        raw = self.raw.isChecked()
        n = self.source.count if raw else self.timeline.count
        i = self.slider.value() % n
        try:
            self.view.set_image(self.source.load(i) if raw else self.timeline.frame(i))
            self.position.setText(f"{i + 1:03d} / {n:03d}")
        except Exception as exc:
            self.clock.stop()
            self.play.setText("播放接缝")
            self.summary.setText(str(exc))
            self.confirm.setEnabled(False)

    def step(self):
        value = self.slider.value() + 1
        self.slider.setValue(self.slider.minimum() if value > self.slider.maximum() else value)

    def toggle(self):
        if self.clock.isActive():
            self.clock.stop()
            self.play.setText("播放接缝")
        else:
            self.clock.start(max(4, round(1000 / self.fps.value())))
            self.play.setText("暂停预览")


class KeyEditor(Dialog):
    fields = ("t", "x", "up", "z", "yaw", "pitch", "roll")

    def __init__(self, owner, scene, keys):
        super().__init__(owner, "相机关键帧", 735)
        self.scene = scene
        self.body.addWidget(
            label(
                "时间 0–1。第一行保持为零，之后按时间递增。向右、向上、前进为正，角度使用度数。复制相同姿态可添加停留。",
                "sub",
                True,
            )
        )
        self.table = QTableWidget(0, 7)
        self.table.setAlternatingRowColors(True)
        self.table.setHorizontalHeaderLabels(
            ["时间 t", "横移 X", "升降 Y", "推拉 Z", "水平 °", "俯仰 °", "滚转 °"]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setDefaultSectionSize(34)
        self.table.setMinimumHeight(240)
        self.body.addWidget(self.table, 1)
        self.fill(keys)
        self.body.addWidget(
            row(
                button("＋ 插入", self.insert),
                button("移除行", self.remove),
                button("末帧回位", self.loop),
                None,
                button("导入 JSON", self.load, "ghost"),
                button("另存", self.save, "ghost"),
            )
        )
        self.actions("应用轨迹", button("示例关键帧", lambda: self.fill(DEFAULT_KEYS), "ghost"))
        self.resize(785, 486)

    def fill(self, keys):
        if not isinstance(keys, list) or not 2 <= len(keys) <= 2000:
            raise ValueError("关键帧需要 2–2000 行")
        self.table.setRowCount(len(keys))
        for r, key in enumerate(keys):
            for i, f in enumerate(self.fields):
                self.table.setItem(r, i, QTableWidgetItem(str(float(key.get(f, 0)))))
        self.table.setCurrentCell(1, 0)

    def values(self):
        return [
            {k: float(self.table.item(i, j).text()) for j, k in enumerate(self.fields)}
            for i in range(self.table.rowCount())
        ]

    @guarded
    def insert(self):
        rows = self.values()
        i = max(1, self.table.currentRow())
        rows.insert(i, {k: round((rows[i - 1][k] + rows[i][k]) * 0.5, 6) for k in self.fields})
        self.fill(rows)
        self.table.setCurrentCell(i, 0)

    def remove(self):
        if 0 < self.table.currentRow() < self.table.rowCount() - 1:
            self.table.removeRow(self.table.currentRow())

    def loop(self):
        for i in range(1, len(self.fields)):
            self.table.item(self.table.rowCount() - 1, i).setText("0")

    @guarded
    def load(self):
        f = QFileDialog.getOpenFileName(self, "打开关键帧", "", "JSON (*.json)")[0]
        if f:
            keys = read_json(f)
            self.scene.path(preset="keyframes", keys=keys)
            self.fill(keys)

    @guarded
    def save(self):
        f = QFileDialog.getSaveFileName(self, "另存关键帧", "keys.json", "JSON (*.json)")[0]
        if f:
            keys = self.values()
            self.scene.path(preset="keyframes", keys=keys)
            write_json(f, keys)

    @guarded
    def accept(self):
        self.keys = self.values()
        self.scene.path(preset="keyframes", keys=self.keys)
        super().accept()


class Draft(Dialog):
    def __init__(self, owner, shot):
        super().__init__(owner, "低清试拍")
        self.frames = spin(1, len(shot.path), min(16, len(shot.path)))
        self.longedge = combo([320, 416, 512, 640, 832], 416)
        self.mode = combo({"prefix": "原速截取开头", "retime": "缩时预览整条路径"})
        self.body.addWidget(
            label("只改变本次试拍。定稿使用原工程的路径和尺寸，分辨率变化需要重新生成。", "sub", True)
        )
        self.body.addWidget(row(caption("最长边", self.longedge), caption("试拍帧数", self.frames)))
        self.body.addWidget(caption("时长处理", self.mode))
        self.info = label("", "mint", True)
        self.body.addWidget(self.info)
        self.shot = shot
        self.actions("加入试拍")
        self.longedge.currentIndexChanged.connect(self.update_info)
        self.frames.valueChanged.connect(self.update_info)
        self.mode.currentIndexChanged.connect(self.update_info)
        self.update_info()

    def update_info(self, *_):
        s = self.shot
        length = min(self.longedge.currentData(), max(s.size))
        self.target = fit_size(s.scene.size, length, s.size[0] / s.size[1])
        self.shot_profile = s.options.profile if s.options.profile in ("turbo", "motion8", "nvfast", *SAVER_MODES) else "draft"
        self.info.setText(
            f"{self.target[0]} × {self.target[1]}    ·    {self.frames.value() / s.fps:.2f} 秒    ·    {PROFILES[self.shot_profile]}档"
        )

    @guarded
    def accept(self):
        n = self.frames.value()
        s = self.shot
        path = s.path.prefix(n) if self.mode.currentData() == "prefix" else s.path.retime(n)
        self.result = replace(
            s,
            title=s.title + " · 试拍",
            path=path,
            size=self.target,
            resume=None,
            stop_at=0,
            options=replace(s.options, profile=self.shot_profile, decoder="lite"),
        )
        self.result.validate()
        super().accept()


class Export(Dialog):
    def __init__(self, parent, clip, fps, other):
        super().__init__(parent, "导出已有画面")
        self.fps = spin(1, 240, fps, 1, 3, " fps")
        self.start = spin(0, clip.count - 1, 0)
        self.stop = spin(1, clip.count, clip.count)
        self.step = spin(1, clip.count, 1)
        formats = {
            "video": "MP4 · H.264",
            "smooth": "MP4 · 运动补帧",
            "frames": "PNG · 原始序列",
            "both": "MP4 + PNG",
            "still": "当前帧 PNG",
            "sheet": "首中尾对照图",
        }
        if other:
            formats["ab"] = "A / B 同步视频 · 完整长度"
        self.kind = combo(formats)
        self.body.addWidget(
            label(f"{clip.size[0]} × {clip.size[1]}   ·   {clip.count} 帧   ·   导出无需推理", "mint")
        )
        self.body.addWidget(row(caption("格式", self.kind), caption("播放帧率", self.fps), stretch=0))
        self.body.addWidget(
            row(
                caption("第一帧 · 从 0 计", self.start),
                caption("结束帧 · 不含", self.stop),
                caption("步长", self.step),
            )
        )
        self.factor = combo({2: "2 倍", 3: "3 倍", 4: "4 倍"}, 3)
        self.strength = spin(0, 1, 1.0, 0.05, 2)
        self.motion = row(caption("补帧倍率", self.factor), caption("运动补偿强度", self.strength))
        self.body.addWidget(self.motion)
        self.note = label(
            "以原播放帧率为基准，增加中间帧并保持时长。末帧停留至片尾。强度 1 用运动补偿，0 使用线性混合。遮挡可能出现重影。",
            "hint",
            True,
        )
        self.body.addWidget(self.note)
        self.info = label("", "sub")
        self.body.addWidget(self.info)
        self.actions("另存到输出目录")

        def update(*_):
            count = max(0, len(range(self.start.value(), self.stop.value(), self.step.value())))
            smooth = self.kind.currentData() == "smooth"
            self.motion.setVisible(smooth)
            self.note.setVisible(smooth)
            factor = self.factor.currentData() if smooth else 1
            self.info.setText(
                f"选段 {count} 帧    ·    {count / self.fps.value():.3f} 秒"
                + (f"    →    {count * factor} 帧   {self.fps.value() * factor:g} fps" if smooth else "")
            )
            for w in (self.start, self.stop, self.step):
                w.setEnabled(self.kind.currentData() in ("video", "frames", "both", "smooth"))
            self.fps.setEnabled(self.kind.currentData() in ("video", "both", "ab", "smooth"))

        for w in (self.fps, self.start, self.stop, self.step):
            w.valueChanged.connect(update)
        self.kind.currentIndexChanged.connect(update)
        self.factor.currentIndexChanged.connect(update)
        update()

    @guarded
    def accept(self):
        if self.start.isEnabled() and self.stop.value() <= self.start.value():
            raise ValueError("结束帧应大于起始帧")
        if self.kind.currentData() == "smooth":
            if (
                self.fps.value() * self.factor.currentData() > 240
                or self.stop.value() - self.start.value() <= self.step.value()
            ):
                raise ValueError("至少需要两张源画面且补帧后不能超过 240 fps")
        self.values = (
            self.kind.currentData(),
            self.fps.value(),
            self.start.value(),
            self.stop.value(),
            self.step.value(),
            self.factor.currentData(),
            self.strength.value(),
        )
        super().accept()


class MaskCanvas(Viewer):
    def __init__(self, base):
        super().__init__()
        self.original = base
        self.radius = 34
        self.keep = False
        self.last = None
        self.undo = []
        self.mask = Image.new("L", base.size, 255)
        self.setMinimumSize(480, 270)
        self.refresh()
        self.setCursor(Qt.CrossCursor)

    def refresh(self):
        green = Image.blend(self.original, Image.new("RGB", self.original.size, "#4CFBAA"), 0.20)
        red = Image.blend(self.original, Image.new("RGB", self.original.size, "#F44727"), 0.48)
        self.set_image(Image.composite(green, red, self.mask))

    def stroke(self, p):
        r = self.rect_img
        a = self.mask.width / max(1, r.width())
        x, y = round((p.x() - r.x()) * a), round((p.y() - r.y()) * a)
        d = ImageDraw.Draw(self.mask)
        radius = round(self.radius * a / 2)
        color = 255 if self.keep else 0
        if self.last:
            d.line([self.last, (x, y)], fill=color, width=max(1, radius * 2))
        d.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
        self.last = x, y
        self.refresh()

    def remember(self):
        self.undo.append(self.mask.copy())
        self.undo = self.undo[-12:]

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.remember()
            self.stroke(e.position())

    def mouseMoveEvent(self, e):
        if e.buttons() & Qt.LeftButton:
            self.stroke(e.position())

    def mouseReleaseEvent(self, e):
        self.last = None


class MaskEdit(Dialog):
    def __init__(self, parent, base, mask):
        super().__init__(parent, "编辑几何遮罩", 680)
        self.body.addWidget(
            label(
                "浅绿保留几何，橙色区域交给模型补画。画笔作用于下面选定的范围，原场景文件不会改变。",
                "sub",
                True,
            )
        )
        self.canvas = MaskCanvas(base)
        if mask is not None:
            self.canvas.mask = Image.fromarray(mask[:, :, 0] * 255).resize(
                base.size, Image.Resampling.NEAREST
            )
            self.canvas.refresh()
        self.body.addWidget(self.canvas, 1)
        self.mode = combo({0: "补画", 1: "保留"})
        self.mode.currentIndexChanged.connect(lambda i: setattr(self.canvas, "keep", bool(i)))
        radius = spin(2, 300, 34, 2, 0, " px")
        radius.valueChanged.connect(lambda n: setattr(self.canvas, "radius", n))
        self.range = combo({"one": "只修改当前帧", "all": "将这张遮罩应用到全片"})
        self.body.addWidget(
            row(self.mode, radius, button("撤销", self.undo), button("反转", self.invert), self.range)
        )
        self.actions("应用到副本")
        self.resize(820, 615)

    def undo(self):
        if self.canvas.undo:
            self.canvas.mask = self.canvas.undo.pop()
            self.canvas.refresh()

    def invert(self):
        self.canvas.remember()
        self.canvas.mask = self.canvas.mask.point(lambda x: 255 - x)
        self.canvas.refresh()
