"""Chinese Windows editor for independent local WorldVerse-AR sessions."""

from __future__ import annotations
import sys, secrets
from statistics import median
from pathlib import Path
from dataclasses import replace

import numpy as np
from PIL import Image
from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QFont, QIcon
from PySide6.QtWidgets import QApplication, QMainWindow, QDialog, QFileDialog, QInputDialog

from worldverse_t8 import __version__
from worldverse_t8.camera import DEFAULT_KEYS, CameraPath, fit_size, crop_transform, lens, size_ok
from worldverse_t8.scene import Scene, load_scene, open_rgb
from worldverse_t8.guidance import overlay, make_mask
from worldverse_t8.preview import composition, motion_plot
from worldverse_t8.media import compare, extract_video
from worldverse_t8.models import inspect_model
from worldverse_t8.common import write_json, new_dir, slug
from worldverse_t8.jobs import Shot, Event
from worldverse_t8.profiles import Options, memory_estimate
from .settings import Preferences
from .widgets import guarded, choose, style, logo
from .dialogs import Settings, description, Advanced, KeyEditor, MaskEdit, DepthSetup
from .layout import Desk
from .work import Work

PICTURES = "图片 (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff)"
HELP = """WorldVerse Studio   ·   本地创作指南

第一次打开可选「导入 → 导入练习镜头」。两条工作台样片会复制到输出目录，无需模型即可比较、剪辑和导出。双击任一条历史镜头即可还原参考图、深度和原始轨迹。

1   打开一张室内、街景或产品图。无相机标定时，先试默认的水平视场角。画面显示中央裁切与安全框。
2   选择推近、侧移或弧绕。弧绕可在构图中点击主体，主体距离采用场景单位。轨迹视图显示路径与每帧速度，青色为平移，橙色为转动。这是机位示意，生成后才能看到遮挡背后的实际内容。
3   先用 416 长边试拍。点击复制，改变一项运镜参数，保持种子和其他设置相同。镜头按顺序排队，可取消并保留完成的帧。
4   在镜头历史中按 Ctrl 选中两项，点击对比。通过「更多 → 还原工程」恢复已有镜头，或双击队列项回到原始草稿。定稿时提高尺寸，重新生成。
5   Ctrl+E 导出片段，帧率只改变播放速度。成片仍有独立 PNG 序列、轨迹、工程与运行信息。输出目录不会自动清空。

几何场景
使用单图时，可点击「单图估深 / 导入深度」建立视差引导。先试向右横移 0.25，检查「几何」中橙色的缺口。深度来自估计，玻璃和细小边缘可能出错。取消场景引导即可比较纯相机版本。
从「导入」打开官方格式的场景目录。预渲染和遮罩必须与原相机逐帧对齐。要换路线，请重新渲染引导或取消启用场景引导。使用 SPZ 可按新相机在线投影。

快捷键
Ctrl+O 打开首图   ·   Ctrl+S 另存工程   ·   Ctrl+Enter 生成
Ctrl+1 构图   ·   Ctrl+2 轨迹   ·   Ctrl+3 成片   ·   Alt+空格 播放
Ctrl+L 模型与输出   ·   Ctrl+E 导出   ·   F1 帮助

处理在本机运行。静态环境的小幅运镜通常更稳定，大角度绕行建议使用多参考图和几何约束。首次启动推理和加载权重可能需要较长时间。"""


class Window(QMainWindow, Desk, Work):
    closeEvent = Work.closeEvent

    def __init__(self, prefs=None):
        super().__init__()
        self.prefs = prefs or Preferences()
        self.updating = True
        self.source = None
        self.scene = None
        self.custom = None
        self.locked = None
        self.path = None
        self.mode = "compose"
        self.live_view = False
        self.subject = (0.5, 0.5)
        self.keys = DEFAULT_KEYS
        self.options = Options()
        self.keep, self.compare_guide, self.stop_at, self.guidance = True, False, 0, 1.0
        self.geometry_cache = None
        self.last_saved = None
        self.single = True
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.paint_later = QTimer(self)
        self.paint_later.setSingleShot(True)
        self.paint_later.timeout.connect(self.rebuild)
        from .updates import Updates

        self.updates = Updates(self)
        self.setup_ui()
        self.init_work()
        self.connect_controls()
        self.updating = False
        self.resize_for_screen()
        self.model_status()
        self.use_performance(startup=True)
        self.rebuild()
        if self.prefs.warning:
            self.notice(self.prefs.warning)
        self.welcome()

    @guarded
    def updates_dialog(self):
        self.updates.show()

    def welcome(self):
        if self.prefs.values.get("last_fps"):
            try:
                self.fps.setValue(float(self.prefs.values["last_fps"]))
            except (TypeError, ValueError):
                pass

    def resize_for_screen(self):
        available = self.screen().availableGeometry()
        w, h = min(1480, available.width() - 48), min(940, available.height() - 76)
        if available.width() < 1100:
            self.left.hide()
            self.setMinimumWidth(756)
        self.resize(max(754, w), max(640, h))
        self.split.setSizes([249, max(369, w - 574), 278])
        if available.height() >= 1020:
            self.resize(w, min(1020, available.height() - 70))

    def connect_controls(self):
        self.seek.valueChanged.connect(self.refresh_view)
        self.fps.valueChanged.connect(self.change_fps)
        for c in (self.motion, self.ease, self.profile):
            c.currentIndexChanged.connect(self.schedule)
        for c in (self.ratio, self.size_preset):
            c.currentIndexChanged.connect(self.fit)
        for c in (self.ow, self.oh):
            c.valueChanged.connect(self.custom_size)
        for w in (
            self.fov,
            self.distance,
            self.angle,
            self.focus,
            self.subject_x,
            self.subject_y,
            self.scale,
            self.frames,
        ):
            w.valueChanged.connect(self.schedule)
        self.geometry.toggled.connect(self.schedule)
        self.history.currentItemChanged.connect(self.history_current)

    def history_current(self, cur, prev):
        if cur and cur.data(Qt.UserRole) in self.history_data:
            self.clip = self.history_data[cur.data(Qt.UserRole)]

    def collapse_source(self):
        self.left.setVisible(self.left.isHidden())

    def help(self):
        description(self, f"使用帮助    v{__version__}", HELP)

    def model_status(self):
        self.model_info = None
        try:
            info = inspect_model(self.prefs.model, self.prefs.lite)
            self.model_info = info
            kind = "AR " + info.compact.upper() if info.compact else "AR"
            self.check_label.setText(f"●  {kind} 已就绪" + ("   ·   Lite" if info.lite else ""))
            self.check_label.setToolTip(str(info.root) + "\n" + info.summary)
            self.check_label.setStyleSheet("color:#83DFCA")
            return True
        except Exception as e:
            self.check_label.setText("○  配置模型")
            self.check_label.setToolTip(str(e))
            self.check_label.setStyleSheet("color:#E7B473")
            return False

    @guarded
    def settings_dialog(self):
        dlg = Settings(self, self.prefs)
        if dlg.exec() != QDialog.Accepted:
            return
        self.geometry_cache = None
        self.model_status()
        self.rebuild()
        self.scan_history()
        self.notice("路径设置已保存")
        if dlg.verify:
            model, lite = self.prefs.model, self.prefs.lite

            def verify(cb, check):
                last = [-1]

                def report(current, total):
                    pct = int(current / total * 1000)
                    if pct != last[0]:
                        last[0] = pct
                        cb(Event("weights", f"校验模型 SHA-256    {pct / 10:.1f}%", current / total))

                return inspect_model(model, lite, full=True, check=check, progress=report)

            self.launch(verify, lambda info: self.notice(info.summary))

    def selected_performance(self):
        return replace(self.options, profile=self.profile.currentData())

    def option_conflict(self):
        if self.model_info is not None:
            from worldverse_t8.compact import mode_options

            try:
                mode_options(self.selected_performance(), self.model_info)
            except ValueError as exc:
                return str(exc)
        return ""

    def match_precision(self):
        if not self.option_conflict():
            return
        current = self.selected_performance()
        if current.profile in ("quality", "nvfast"):
            current = replace(current, profile="auto")
        self.options = replace(current, precision="auto")
        choose(self.profile, self.options.profile)
        self.rebuild()
        self.notice("已匹配当前模型，保留显存预算与队列中的原有设置")

    @guarded
    def save_performance(self):
        conflict = self.option_conflict()
        if conflict:
            raise ValueError(conflict)
        self.prefs.remember_performance(self.selected_performance())
        self.notice("已保存性能档和高级性能参数，下次启动时生效。镜头参数与暂停位置保持独立")

    @guarded
    def use_performance(self, startup=False):
        try:
            options = self.prefs.saved_performance()
        except ValueError as exc:
            self.notice(str(exc))
            return
        if options is None:
            if not startup:
                self.notice("尚未保存常用性能设置")
            return
        self.options = options
        choose(self.profile, options.profile)
        if not startup:
            self.rebuild()
            self.notice(self.option_conflict() or "已应用常用性能设置")

    @guarded
    def clear_performance(self):
        self.prefs.remember_performance(None)
        self.notice("下次启动恢复自动。当前镜头和已排队任务保持原设置")

    def advanced(self):
        dlg = Advanced(
            self,
            self.selected_performance(),
            self.keep,
            self.compare_guide,
            self.stop_at,
            self.guidance,
        )
        if dlg.exec() == QDialog.Accepted:
            self.options, self.keep, self.compare_guide, self.stop_at, self.guidance = dlg.values(
                self.profile.currentData()
            )
            self.rebuild()

    @guarded
    def export_compact(self):
        from worldverse_t8.compact import available, export_compact

        if self.worker:
            self.notice("请在当前任务结束后再导出模型")
            return
        info = inspect_model(self.prefs.model, self.prefs.lite)
        if info.compact:
            self.notice("当前已经使用精简模型。转换其他精度时请先切回完整模型")
            return
        choices = available(info, self.prefs.output / "_wv_cache")
        if not choices:
            self.notice("请先在「高级」中开启下次快速加载，并用目标精度完成一次生成")
            return
        options = {f"{mode.upper()}   ·   {p.name}": p for mode, _, p in choices}
        which, ok = QInputDialog.getItem(
            self,
            "导出精简模型",
            "选择已完成的转换缓存。导出的模型还将包含编码器和 VAE。",
            list(options),
            0,
            False,
        )
        if not ok:
            return
        dest = QFileDialog.getExistingDirectory(self, "选择新模型的上级目录", str(self.prefs.home))
        if not dest:
            return

        def work(cb, check):
            last = [-1]

            def progress(done, total):
                percent = int(1000 * done / total)
                if percent != last[0]:
                    cb(
                        Event(
                            "weights",
                            f"合并精简模型   ·   {done / 2**30:.1f} / {total / 2**30:.1f} GiB",
                            done / total,
                        )
                    )
                    last[0] = percent

            return export_compact(info, options[which], dest, check=check, progress=progress)

        self.launch(work, self.saved)

    @guarded
    def open_cache(self):
        root = self.prefs.output / "_wv_cache"
        if not root.is_dir():
            self.notice("尚无转换缓存。可以在「高级」中启用下次快速加载")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(root)))

    @guarded
    def release_session(self):
        if self.worker:
            self.notice("请等当前任务结束后再释放缓存")
            return
        self.warm.clear()
        if "worldverse_t8.engine" in sys.modules:
            sys.modules["worldverse_t8.engine"].release_caches()
        self.notice("已释放工作室的模型和内存缓存，保留磁盘缓存和所有工程")

    @guarded
    def performance(self):
        shot = self.current_shot()
        history = list(
            self.speed_data.get(
                (shot.size, len(shot.path), len(shot.scene.images), shot.scene.kind, shot.options.profile), []
            )
        )

        def inspect(cb, check):
            import shutil

            cb(Event("check", "检查本机资源与模型，不加载生成权重", 0.16))
            from worldverse_t8.profiles import plan_for
            import torch, psutil

            if not torch.cuda.is_available():
                raise ValueError("此环境没有可用的 NVIDIA CUDA 显卡")
            from worldverse_t8.cuda_runtime import memory_info

            free, total = memory_info(torch.device("cuda"))
            ram = psutil.virtual_memory()
            major, minor = torch.cuda.get_device_capability()
            name = torch.cuda.get_device_name()
            info = inspect_model(shot.model, shot.lite, check=check)
            from worldverse_t8.compact import mode_options

            plan = plan_for(
                mode_options(shot.options, info),
                shot.size,
                len(shot.path),
                len(shot.scene.images) - 1,
                gpu_gib=free / 2**30,
                ram_gib=ram.available / 2**30,
                capability=major * 10 + minor,
                geometry=shot.scene.kind == "spz",
                has_lite=info.lite is not None,
            )
            drive = next(d for d in (shot.destination, *shot.destination.parents) if d.exists())
            disk = shutil.disk_usage(drive)
            times = [
                t
                for t, gpu, prec, dec, cache in history
                if gpu == name and prec == plan.precision and dec == plan.decoder
            ][:9]
            cost = (
                f"本机最近 {len(times)} 条同规格记录，中位耗时 {median(times):.1f} 秒，范围 {min(times):.1f}–{max(times):.1f} 秒。"
                if times
                else "暂无本机同规格记录，耗时待测。"
            )
            approx = (
                shot.size[0]
                * shot.size[1]
                * len(shot.path)
                * 3
                * (1 + int(shot.compare and shot.scene.kind != "camera_only"))
                / 2**20
            )
            return "\n".join(
                [
                    name,
                    f"可用显存 {free / 2**30:.1f} / {total / 2**30:.1f} GiB    可用主存 {ram.available / 2**30:.1f} GiB",
                    f"输出盘可用 {disk.free / 2**30:.1f} GiB    帧序列未压缩约 {approx:.0f} MiB",
                    "",
                    f"{shot.size[0]} × {shot.size[1]}   ·   {len(shot.path)} 帧   ·   {len(shot.scene.images)} 张参考图",
                    plan.label(),
                    f"权重估计 {plan.estimate_weights_gib:.2f} GiB    显存规划上限 {plan.gpu_budget:.1f} GiB",
                    f"满窗未压缩前缀 {plan.estimated_prefix_gib:.2f} GiB    计划在显卡保留至多 {plan.kv_gpu_gib:.2f} GiB",
                    "",
                    " · ".join(plan.notes),
                    cost,
                    "不同缓存、显卡负载和首轮转换会影响耗时。实际后端和峰值请查看生成参数。",
                    "如资源紧张，可试 416 长边、每组 1 层和省显存档。磁盘转换缓存首次写入需要额外空间。",
                ]
            )

        self.launch(inspect, lambda summary: description(self, "本机生成预算", summary))

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() and any(u.isLocalFile() for u in e.mimeData().urls()):
            e.acceptProposedAction()

    @guarded
    def dropEvent(self, e):
        files = [Path(u.toLocalFile()) for u in e.mimeData().urls() if u.isLocalFile()]
        if files:
            e.acceptProposedAction()
            self.open_source(files[0])

    @guarded
    def pick_image(self):
        f = QFileDialog.getOpenFileName(self, "选择镜头首图", "", PICTURES)[0]
        if f:
            self.open_source(Path(f))

    @guarded
    def pick_scene(self):
        f = QFileDialog.getExistingDirectory(self, "选择含 meta.json 或 shot.json 的目录")
        if f:
            self.open_source(Path(f))

    @guarded
    def import_practice(self):
        from worldverse_t8.lessons import LESSONS, practice

        home = self.prefs.home / "examples"
        output = self.prefs.output.resolve()
        model = self.prefs.model
        if model and output.is_relative_to(Path(model).resolve()):
            raise ValueError("请先把输出路径设在模型目录之外")

        def copy(cb, check):
            clips = []
            for index, label in enumerate(LESSONS):
                cb(Event("examples", "正在导入练习镜头   " + label, index / 2))
                clips.append(practice(home, output, label, check)[2])
            return clips

        def ready(clips):
            if output != self.prefs.output.resolve():
                self.notice("已保存两条练习镜头到 " + str(output))
                return
            self.scan_history()
            self.pair = dict(zip(("A", "B"), clips))
            shot = self.read_shot(clips[0].directory)
            self.apply_shot(replace(shot, options=replace(self.options, profile=self.profile.currentData())))
            self.show_clip(clips[0])
            for index in range(self.history.count()):
                item = self.history.item(index)
                item.setSelected(Path(item.data(Qt.UserRole)) in (clips[0].directory, clips[1].directory))
            self.switch("ab")
            self.seek.setValue(clips[0].count // 2)
            self.notice("练习已导入   ·   左侧是横移，右侧是弧绕。已选中两条镜头，可直接点「剪辑」。")

        self.launch(copy, ready)

    @guarded
    def demo(self):
        root = self.prefs.home / "examples" / "Atelier"
        if (root / "meta.json").exists():
            self.open_source(root)
        else:
            f = self.prefs.home / "examples" / "Atelier.png"
            if not f.exists():
                raise FileNotFoundError("未找到示例图片，请在素材栏添加自己的场景")
            self.open_source(f)

    def open_source(self, f):
        f = Path(f)
        if f.name == "shot.json" or (f / "shot.json").is_file():
            self.apply_shot(self.read_shot(f))
            return
        if f.is_dir() or f.name == "meta.json":
            root = f if f.is_dir() else f.parent
            if (root / "images").is_dir() and not (root / "meta.json").exists():
                from worldverse_t8.colmap import load_colmap

                count, ok = QInputDialog.getInt(
                    self, "COLMAP 已标定工程", "按文件名排序，等间距选取的参考图数量", 4, 1, 48
                )
                if ok:
                    self.launch(
                        lambda cb, check: load_colmap(root, count, check),
                        lambda sc: self.set_source(sc, root.name, False),
                    )
                return
            sc = load_scene(root)
            self.set_source(sc, root.name, False)
            return
        if f.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm", ".avi"):
            self.extract(f)
            return
        if f.suffix.lower() == ".json":
            self.use_path(f)
            return
        sc = Scene.single(open_rgb(f), self.fov.value(), source=f)
        self.set_source(sc, f.name, True)

    def set_source(self, sc, name, single):
        self.updating = True
        try:
            self.source = sc
            self.scene = sc
            if self.size_preset.currentData() == "custom" and any(
                n > limit for n, limit in zip(self.target_size, sc.size)
            ):
                choose(self.size_preset, "mid")
                choose(self.ratio, "original")
            self.keys = DEFAULT_KEYS
            self.single = single
            self.geometry_cache = None
            self.custom = sc.original_path
            self.locked = None
            self.path_lock.setChecked(False)
            self.path_lock.setText("锁定轨迹")
            self.stop_at = 0
            self.guidance = 1.0
            self.fov.setEnabled(single)
            angle = np.degrees(2 * np.arctan(sc.size[0] / (2 * sc.intrinsics[sc.anchor, 0, 0])))
            self.fov.setValue(float(angle))
            self.prompt.setPlainText(sc.prompt)
            self.thumb.set_image(sc.image)
            self.source_name.setText(name)
            self.source_name.setToolTip(str(sc.source or name))
            self.source_info.setText(
                f"{sc.size[0]} × {sc.size[1]}   ·   {len(sc.images)} 张   ·   "
                + ("假定内参" if single else "标定相机")
            )
            self.geometry.setEnabled(sc.kind != "camera_only")
            self.depth_button.setEnabled(
                len(sc.images) == 1 and not sc.mask and sc.kind in ("camera_only", "rgbd")
            )
            self.geometry.setChecked(sc.kind != "camera_only")
            self.guide_help.setText(
                {
                    "camera_only": "当前仅使用相机与参考图。",
                    "spz": "SPZ  ·  可重投影到新机位。",
                    "rgbd": "单图深度  ·  可更换运镜。",
                    "prerendered": "预渲染  ·  改轨迹需要重建引导。",
                }[sc.kind]
                + ("  已绑定遮罩" if sc.mask else "")
            )
            index = self.motion.findData("import")
            if index >= 0:
                self.motion.removeItem(index)
            if self.custom:
                self.motion.addItem("原始轨迹", "import")
                choose(self.motion, "import")
                self.frames.setValue(len(self.custom))
            else:
                choose(self.motion, "push")
                self.frames.setValue(32)
            self.subject_x.setValue(0.5)
            self.subject_y.setValue(0.5)
            self.scale.setValue(1)
            self.seek.setValue(0)
        finally:
            self.updating = False
        self.fit()
        self.rebuild()
        self.switch("compose")
        self.notice(f"已打开   ·   {name}   ·   {self.source_info.text()}")

    def apply_shot(self, shot):
        self.set_source(shot.scene, shot.title, False)
        self.updating = True
        try:
            self.custom = shot.path
            if self.motion.findData("import") == -1:
                self.motion.addItem("原始轨迹", "import")
            choose(self.motion, "import")
            self.title_field.setText(shot.title)
            self.prompt.setPlainText(shot.text)
            self.seed.setText(str(shot.seed))
            self.frames.setValue(len(shot.path))
            self.fps.setValue(shot.fps or 8)
            self.options = shot.options
            choose(self.profile, shot.options.profile)
            self.keep, self.compare_guide, self.stop_at, self.guidance = (
                shot.checkpoints,
                shot.compare,
                shot.stop_at,
                shot.guidance,
            )
            choose(self.size_preset, "custom")
            self.ow.setValue(shot.size[0])
            self.oh.setValue(shot.size[1])
            self.tab(0)
        finally:
            self.updating = False
        self.rebuild()
        self.notice("已恢复参数和逐帧相机，可以锁定路线后调整画质")

    @guarded
    def setup_depth(self):
        if not self.source:
            return
        dlg = DepthSetup(self, self.source)
        if dlg.exec() == QDialog.Accepted:
            self.build_depth(*dlg.values())

    def build_depth(self, filename=None, median=3.0, strength=0.9, invert=False):
        from worldverse_t8.depth import rgbd_scene, depth_file

        sc = self.source
        roots = (self.prefs.model, self.prefs.home / "models")

        def work(cb, check):
            cb(
                Event(
                    "depth",
                    "读取灰度深度图" if filename else "在本机估算首图深度，首次加载可能需要几十秒",
                    0.15,
                )
            )
            return rgbd_scene(
                sc,
                roots,
                field=depth_file(filename) if filename else None,
                median=median,
                strength=strength,
                invert=invert,
                check=check,
            )

        def ready(result):
            if self.source is not sc:
                self.notice("首图或内参已变化，请重新估深")
                return
            self.source = self.scene = result
            self.geometry_cache = None
            self.geometry.setEnabled(True)
            self.geometry.setChecked(True)
            self.guide_help.setText(f"单图深度  ·  中距 {median:g}  ·  强度 {strength:g}。可更换运镜。")
            self.rebuild()
            if self.path:
                self.switch("guide")
                self.seek.setValue(len(self.path) - 1)
            self.notice("已建立视差引导。橙色为遮挡或画面外的缺口，请检查运动幅度")

        self.launch(work, ready)

    @guarded
    def extract(self, source=None):
        f = (
            source
            or QFileDialog.getOpenFileName(self, "选择视频", "", "视频 (*.mp4 *.mkv *.mov *.avi *.webm)")[0]
        )
        if not f:
            return
        step, ok = QInputDialog.getInt(self, "从视频提取静帧", "每隔多少帧取一张，最多取 48 张", 8, 1, 10000)
        if not ok:
            return
        root = self.prefs.output / "stills"

        def target(cb, check):
            cb(Event("extract", "正在抽取原始静帧", 0.1))
            return extract_video(f, new_dir(root, Path(f).stem) / "frames", step=step, check=check)

        def done(files):
            self.open_source(files[0])
            self.notice(f"已提取 {len(files)} 帧，当前用第 1 张建场。全部静帧保存在 {files[0].parent}")
            self.pick_still(files)

        self.launch(target, done)

    def pick_still(self, files):
        f = QFileDialog.getOpenFileName(self, "从抽取结果中选择首图", str(files[0].parent), PICTURES)[0]
        if f:
            self.open_source(Path(f))

    def schedule(self, *_):
        if not self.updating:
            self.paint_later.start(65)

    def custom_size(self, *_):
        if not self.updating:
            choose(self.size_preset, "custom")
            self.schedule()

    def fit(self, *_):
        if self.updating:
            return
        key = self.size_preset.currentData()
        if key != "custom" and self.source:
            spec = self.ratio.currentData()
            ratio = None
            if spec != "original":
                a, b = map(float, spec.split(":"))
                ratio = a / b
            length = {"small": 416, "mid": 512, "wide": 832, "large": 1024, "hd": 1280}[key]
            try:
                w, h = fit_size(self.source.size, length, ratio)
                self.updating = True
                self.ow.setValue(w)
                self.oh.setValue(h)
            finally:
                self.updating = False
        self.schedule()

    @property
    def target_size(self):
        return self.ow.value(), self.oh.value()

    def _path(self):
        if self.locked:
            return self.locked
        preset = self.motion.currentData()
        n = self.frames.value()
        if preset == "import":
            if not self.custom:
                raise ValueError("请先导入轨迹")
            if self.scene.render or self.scene.mask:
                return self.custom.prefix(n)
            return self.custom.retime(n)
        return self.scene.path(
            preset=preset,
            frames=n,
            distance=self.distance.value(),
            degrees=self.angle.value(),
            easing=self.ease.currentData(),
            subject=(self.subject_x.value(), self.subject_y.value()),
            focus=self.focus.value(),
            scale=self.scale.value(),
            keys=self.keys,
        )

    def rebuild(self):
        self.paint_later.stop()
        if self.updating:
            return
        p = self.motion.currentData()
        adjustable = not self.locked
        orbit = p in ("orbit_left", "orbit_right", "arc_return")
        self.subject_row.setVisible(orbit)
        self.subject_row.setEnabled(adjustable)
        self.angle.setEnabled(adjustable and (orbit or p.startswith(("pan", "tilt"))))
        self.distance.setEnabled(
            adjustable and p in ("push", "pull", "truck_right", "truck_left", "rise", "drop", "return")
        )
        self.motion.setEnabled(adjustable)
        self.ease.setEnabled(adjustable and p != "import")
        self.frames.setEnabled(adjustable)
        self.scale.setEnabled(adjustable and p != "import")
        self.fov.setEnabled(adjustable and self.single)
        self.ratio.setEnabled(self.size_preset.currentData() != "custom")
        self.path = None
        self.canvas.clickable = self.mode == "compose" and adjustable
        self.update_timing()
        conflict = self.option_conflict()
        self.fix_precision.setVisible(bool(conflict))
        self.fix_precision.setToolTip(conflict or "按当前模型匹配性能档和精度")
        self.estimate.setStyleSheet("color:#FFBF83" if conflict else "")
        if not self.source:
            self.estimate.setText(conflict or "自动评估显存与推理精度")
            self.diagram.setVisible(False)
            self.run_button.setEnabled(False)
            self.draft_button.setEnabled(False)
            return
        self.diagram.setVisible(True)
        try:
            sc = self.source
            if self.single and not np.allclose(
                lens(*sc.size, self.fov.value()), sc.intrinsics[0], atol=0.0001
            ):
                if sc.mask:
                    raise ValueError("遮罩已绑定原相机，请恢复视场角或重新载入首图")
                sc = replace(sc, intrinsics=lens(*sc.size, self.fov.value())[None], original_path=None)
                self.source = sc
            if not self.geometry.isChecked() and sc.kind != "camera_only":
                sc = sc.without_guidance()
            self.scene = sc
            if self.mode == "guide" and sc.kind == "camera_only":
                self.mode = "compose"
                self.guides.setVisible(True)
                self.modes["compose"].setChecked(True)
            size_ok(*self.target_size, sc.size)
            path = self._path()
            sc.validate_path(path)
            self.path = path
            self.update_timing()
            metrics = path.metrics(sc.divisor)
            warnings = metrics["warnings"]
            if (
                sc.kind == "camera_only"
                and len(sc.images) == 1
                and p in ("truck_right", "truck_left", "rise", "drop")
                and metrics["distance"] < 0.85
                and not self.locked
            ):
                warnings.insert(0, "单图平移可能不明显，可启用单图估深")
            if sc.kind == "camera_only" and len(sc.images) == 1 and p == "return" and len(path) >= 64:
                warnings.insert(0, "单图慢速往返可能接近静止，建议启用单图估深")
            if warnings:
                self.warning.setText("  ·  ".join(warnings))
                self.warning.setStyleSheet("color:#FFBF83")
            else:
                self.warning.setText(
                    f"路程 {metrics['distance']:.3f}    ·    峰值转角 {metrics['peak_turn']:.2f}°/帧"
                )
                self.warning.setStyleSheet("color:#9EB5BF")
            self.warning.setToolTip(
                f"回位误差   {metrics['loop_gap']:.4f}   /   {metrics['loop_degrees']:.2f}°"
            )
            if self.profile.currentData() == "motion8":
                native = min(len(path), 8)
                if len(path) > 32:
                    conflict = conflict or "快看支持 1–32 帧，长镜头请改用全帧加速"
                elif self.stop_at:
                    conflict = conflict or "快看请关闭分段暂停，或改用全帧加速"
                elif len(path) > 8 and (sc.mask is not None or sc.render is not None):
                    conflict = conflict or "预渲染或遮罩请改用全帧加速"
                estimate = f"原生 {native} 帧  ·  补间 {len(path) - native} 帧  ·  无断点"
            else:
                n = memory_estimate(self.target_size, len(path), len(sc.images) - 1)
                estimate = f"满窗历史约 {n['prefix']:.2f} GiB  ·  可分配到内存"
                if self.stop_at:
                    estimate += f"\n暂停在第 {self.stop_at} 帧"
            self.estimate.setText(conflict or estimate)
            _, crop, _ = crop_transform(sc.size, self.target_size)
            self.sizing.setText(
                "中心裁切   ·   对齐 16 像素" if crop[0] or crop[1] else "全画幅   ·   对齐 16 像素"
            )
        except Exception as e:
            self.warning.setText(str(e))
            self.warning.setStyleSheet("color:#FFB680")
            self.path = None
        self.run_button.setEnabled(self.path is not None and not conflict)
        self.draft_button.setEnabled(self.path is not None and not conflict)
        self.refresh_view()

    def update_timing(self):
        n = self.frames.value()
        if self.mode == "clip" and self.clip:
            n = self.clip.count
        elif self.mode == "ab" and all(self.pair.values()):
            n = max(x.count for x in self.pair.values())
        self.seek.setRange(0, max(0, n - 1))
        self.duration.setText(f"{n / self.fps.value():.2f} s")
        self.index.setText(f"{self.seek.value() + 1:02d} / {n:02d}")

    def change_fps(self, *_):
        self.update_timing()
        if self.timer.isActive():
            self.timer.setInterval(max(4, round(1000 / self.fps.value())))

    def toggle_play(self):
        if self.timer.isActive():
            self.timer.stop()
            self.play.setText("▶")
        else:
            if self.mode == "guide" and self.scene and self.scene.kind == "spz":
                self.notice("SPZ 预览按帧投影。选择帧后再点击「几何」更新")
                return
            self.play.setText("Ⅱ")
            self.timer.start(max(4, round(1000 / self.fps.value())))

    def tick(self):
        self.seek.setValue((self.seek.value() + 1) % (self.seek.maximum() + 1))

    def switch(self, view):
        if self.timer.isActive():
            self.toggle_play()
        if view == "ab" and not all(self.pair.values()):
            self.modes[self.mode].setChecked(True)
            self.auto_pair()
            return
        if view == "clip" and not self.clip:
            self.notice("还没有成片。先试拍一个镜头或从导入菜单打开已有成片")
            self.modes[self.mode].setChecked(True)
            return
        if view == "guide" and (not self.scene or self.scene.kind == "camera_only"):
            self.notice("请先建立单图深度或打开带几何的标定场景，并启用场景引导")
            self.modes[self.mode].setChecked(True)
            return
        self.mode = view
        self.live_view = False
        self.modes[view].setChecked(True)
        self.guides.setVisible(view == "compose")
        self.wipe.setVisible(view == "ab")
        self.update_timing()
        self.refresh_view()
        if view == "guide" and self.scene.kind == "spz" and self.path:
            self.request_overlay()

    def refresh_view(self, *_):
        if self.updating:
            return
        i = self.seek.value()
        self.index.setText(f"{i + 1:02d} / {self.seek.maximum() + 1:02d}")
        self.canvas.clickable = self.mode == "compose" and not self.locked
        self.canvas.setCursor(
            Qt.CrossCursor
            if self.canvas.clickable and self.scene
            else Qt.PointingHandCursor
            if not self.scene
            else Qt.ArrowCursor
        )
        try:
            if self.path:
                self.diagram.set_image(motion_plot(self.path, min(i, len(self.path) - 1), 400, 210))
            if self.live_view and self.worker:
                return
            if self.mode == "clip" and self.clip:
                clip = self.clip
                self.canvas.set_image(clip.load(i))
                self.visual_hint.setText("成片   ·   " + clip.directory.name)
                self.visual_info.setText(f"{clip.size[0]} × {clip.size[1]}")
                return
            if self.mode == "ab" and all(self.pair.values()):
                a, b = self.pair["A"], self.pair["B"]
                t = i / max(1, self.seek.maximum())
                left, right = a.load(round(t * (a.count - 1))), b.load(round(t * (b.count - 1)))
                if self.wipe.isChecked():
                    self.canvas.set_wipe(left, right)
                else:
                    self.canvas.set_image(compare(left, right, height=480))
                title_a = self.clip_titles.get(a.directory, a.directory.name)
                title_b = self.clip_titles.get(b.directory, b.directory.name)
                labels = f"A  {title_a}     /     B  {title_b}"
                self.visual_hint.setText(labels + ("    ·    左右拖动对比" if self.wipe.isChecked() else ""))
                self.visual_hint.setToolTip(labels)
                self.visual_info.setText(f"{t:.0%}")
                return
            if not self.path:
                self.canvas.set_image(None)
                self.visual_hint.setText(self.warning.text() if self.source else "构图预演  ·  无需加载权重")
                self.visual_info.setText("")
                return
            i = min(i, len(self.path) - 1)
            sc = self.scene
            self.visual_info.setText(f"{self.ow.value()} × {self.oh.value()}")
            if self.mode == "compose":
                orbit = self.motion.currentData() in ("orbit_right", "orbit_left", "arc_return")
                point = (self.subject_x.value(), self.subject_y.value()) if orbit else None
                self.canvas.set_image(
                    composition(sc.image, self.target_size, subject=point, safe=self.guides.isChecked())
                )
                self.visual_hint.setText(
                    "首图裁切   ·   点击选取弧绕主体"
                    if not self.locked
                    else "已锁定相机   ·   预演仅显示首图裁切"
                )
            elif self.mode == "motion":
                self.canvas.set_image(
                    motion_plot(self.path, i, max(520, self.canvas.width()), max(290, self.canvas.height()))
                )
                self.visual_hint.setText("相机示意   ·   青色位移   /   橙色转动")
            elif self.mode == "guide":
                if sc.kind == "spz":
                    if not self.geometry_cache or self.geometry_cache[0] != self.guide_id(i):
                        self.visual_hint.setText("选中帧后点击「几何」重新投影")
                        self.canvas.set_image(None)
                        return
                    _, heat, cov = self.geometry_cache[1]
                else:
                    size = fit_size(self.target_size, 512) if sc.depth is not None else None
                    _, heat, cov = overlay(sc, self.path, i, size=size)
                self.canvas.set_image(heat)
                self.visual_hint.setText("橙色缺少几何  ·  浅绿遮罩保留")
                self.visual_info.setText(f"覆盖 {cov:.1%}")
        except Exception as e:
            self.visual_hint.setText(str(e))
            self.visual_hint.setToolTip(str(e))

    def guide_id(self, i):
        return self.scene.fingerprint, self.path.fingerprint, i, self.target_size

    @guarded
    def request_overlay(self, after=None):
        sc, path, i, size = self.scene, self.path, self.seek.value(), self.target_size
        cpu = self.prefs.values.get("cpu_preview") is True and sc.kind == "spz"
        key = self.guide_id(i)
        if self.geometry_cache and self.geometry_cache[0] == key:
            if after:
                after(self.geometry_cache[1][0])
            return

        def target(cb, check):
            cb(Event("geometry", "正在用 CPU 预览 SPZ" if cpu else "正在投影几何", 0.2))
            check()
            result = overlay(sc, path, i, device="cpu" if cpu else None, size=size, check=check)
            check()
            return result

        def done(result):
            self.geometry_cache = key, result
            self.refresh_view()
            self.notice(f"第 {i + 1} 帧有效覆盖 {result[2]:.1%}")
            if after and self.path and self.guide_id(self.seek.value()) == key:
                QTimer.singleShot(50, lambda: after(result[0]))

        self.launch(target, done)

    @guarded
    def edit_mask(self):
        if not self.scene or not self.path or self.scene.kind == "camera_only":
            raise ValueError("请先载入带几何引导的场景，并选定相匹配的相机轨迹")
        if self.mode != "guide":
            self.mode = "guide"
            self.modes["guide"].setChecked(True)
            self.update_timing()
        self.request_overlay(self.paint_mask)

    @guarded
    def paint_mask(self, frame):
        scene, path = self.scene, self.path
        i = self.seek.value()
        arr = (frame[:, :, :3].clip(0, 1) * 255).astype("uint8")
        image = Image.fromarray(arr)
        w, h = scene.size
        if image.size != scene.size:
            self.notice("遮罩编辑已切换到源画幅，以保持内参与像素对齐")
            self.geometry_cache = None

            def render(cb, check):
                cb(Event("geometry", "渲染原始画幅", 0.2))
                return overlay(scene, path, i)[0]

            self.launch(render, lambda data: QTimer.singleShot(80, lambda: self.paint_mask(data)))
            return
        mask = scene.arrays(path)[1]
        dlg = MaskEdit(self, image, mask[i] if mask is not None else None)
        if dlg.exec() == QDialog.Accepted:
            current = np.array(dlg.canvas.mask.resize((w, h), Image.Resampling.NEAREST)) > 127
            all_frames = dlg.range.currentData() == "all"
            fill = np.ones((h, w), np.uint8)

            def provider(j):
                if all_frames or j == i:
                    return current
                return mask[j, :, :, 0] if mask is not None else fill

            dest = self.prefs.output / "masks"

            def make(cb, check):
                cb(Event("mask", "正在保存新的保留遮罩", 0.2))
                return make_mask(scene, path, new_dir(dest, "mask") / "mask.npy", provider, check=check)

            def done(sc):
                if self.scene is scene:
                    self.source = self.scene = sc
                    self.depth_button.setEnabled(False)
                    self.geometry_cache = None
                    self.guide_help.setText("已绑定自定义遮罩  ·  浅绿色保留")
                    self.rebuild()
                self.notice("遮罩已保存   " + str(sc.mask))

            self.launch(make, done)

    def pick_subject(self, x, y):
        if not self.scene or not self.path or self.mode != "compose" or self.locked:
            return
        resized, box, _ = crop_transform(self.scene.size, self.target_size)
        self.subject_x.setValue((x * self.target_size[0] + box[0]) / resized[0])
        self.subject_y.setValue((y * self.target_size[1] + box[1]) / resized[1])
        if self.motion.currentData() not in ("orbit_left", "orbit_right", "arc_return"):
            choose(self.motion, "orbit_right")
        self.rebuild()

    @guarded
    def key_editor(self):
        if not self.scene:
            raise ValueError("请先打开场景")
        dlg = KeyEditor(self, self.scene, self.keys)
        if dlg.exec() == QDialog.Accepted:
            self.keys = dlg.keys
            self.unlock()
            choose(self.motion, "keyframes")
            self.rebuild()

    def unlock(self):
        self.locked = None
        self.path_lock.setChecked(False)
        self.path_lock.setText("锁定轨迹")

    def lock_path(self):
        if self.path_lock.isChecked() and self.path:
            self.locked = self.path
            self.path_lock.setText("解除锁定")
        else:
            self.unlock()
        self.rebuild()

    def random_seed(self):
        self.seed.setText(str(secrets.randbelow(2**53)))

    def duplicate(self):
        title = self.title_field.text().strip() or "镜头 A"
        tail = title[-1]
        if len(title) > 1 and title[-2] == " " and "A" <= tail < "Z":
            title = title[:-1] + chr(ord(tail) + 1)
        else:
            title = title + " B"
        self.title_field.setText(title)
        if self.path:
            self.notice("已复制当前参数到新版本，种子和轨迹保持不变")
        self.tab(0)

    def current_shot(self):
        self.rebuild()
        if self.scene is None or self.path is None:
            raise ValueError(self.warning.text() if self.scene else "请先添加场景图")
        if not self.seed.text().strip().isdecimal():
            raise ValueError("种子应为非负整数")
        shot = Shot(
            self.prefs.model,
            self.scene,
            self.path,
            self.prefs.output,
            self.target_size,
            title=self.title_field.text().strip() or "镜头",
            prompt=self.prompt.toPlainText(),
            seed=int(self.seed.text()),
            options=self.selected_performance(),
            lite=self.prefs.lite,
            fps=self.fps.value(),
            guidance=self.guidance if self.scene.kind != "camera_only" else 1.0,
            compare=self.compare_guide,
            checkpoints=self.keep,
            stop_at=self.stop_at,
        )
        shot.validate()
        return shot

    @guarded
    def project(self):
        shot = self.current_shot()
        folder = QFileDialog.getExistingDirectory(
            self, "选择上级目录，将新建独立工程文件夹", str(self.prefs.home)
        )
        if folder:

            def save(cb, check):
                cb(Event("project", "正在保存便携工程，包含引用的几何文件", 0.2))
                return shot.save_project(new_dir(folder, shot.title))

            self.launch(save, self.saved)

    @guarded
    def track_video(self):
        from .dialogs import CaptureMotion

        f = QFileDialog.getOpenFileName(
            self, "选择连续参考镜头", "", "视频 (*.mp4 *.mkv *.mov *.avi *.webm *.m4v)"
        )[0]
        if not f:
            return
        dest = self.scene
        dlg = CaptureMotion(self, bool(dest and not dest.mask and not dest.render))
        if dlg.exec() == QDialog.Accepted:
            self.capture_motion(Path(f), **dlg.values())

    def capture_motion(self, filename, *, apply=False, first=0, stride=1, limit=32, scale=1.0, **options):
        from worldverse_t8.tracking import read_samples, solve_motion, transfer

        dest = self.scene if apply else None
        if apply and (dest is None or dest.mask or dest.render):
            raise ValueError("请先选择首图，或移除绑定旧轨迹的预渲染与遮罩")
        roots = (self.prefs.model, self.prefs.home / "models")
        outputs = self.prefs.output

        def work(cb, check):
            def update(i):
                cb(
                    Event(
                        "tracking",
                        "正在估算参考视频首帧深度"
                        if i == 0
                        else f"求解视频机位   ·   采样帧 {i + 1} / {limit}",
                        0.04 + 0.9 * i / limit,
                    )
                )

            frames = read_samples(filename, first, stride, limit, check)
            scene, report = solve_motion(frames, roots, check=check, progress=update, **options)
            check()
            path = transfer(scene.original_path, dest, scale) if apply else scene.original_path
            rec = new_dir(outputs / "tracking", filename.stem)
            report.update(first=first, stride=stride, scale=scale, transferred=apply, result=path.fingerprint)
            scene.original_path.save(rec / "reference.json")
            path.save(rec / "camera.json")
            write_json(rec / "tracking.json", report)
            return scene, path, report, rec

        def ready(result):
            scene, path, report, rec = result
            if apply:
                if self.scene is None or dest.fingerprint != self.scene.fingerprint:
                    self.notice(f"素材已改变，求解结果已另存至 {rec}")
                    return
                self.apply_path(path)
            else:
                self.set_source(scene, filename.stem, False)
                self.source_info.setText(
                    f"{scene.size[0]} × {scene.size[1]}   ·   {len(scene.images)} 张   ·   估计机位"
                )
                self.switch("motion")
            self.notice(
                f"已提取 {len(path)} 帧，最少 {report['min_inliers']} 个内点，重投影中位误差 {report['median_error_px']:.2f} px   ·   {rec}"
            )

        return self.launch(work, ready)

    @guarded
    def pick_path(self):
        f = QFileDialog.getOpenFileName(self, "打开 camera.json", "", "相机路径 (*.json)")[0]
        if f:
            self.use_path(f)

    def use_path(self, f):
        if self.scene is None:
            raise ValueError("先选择首图或场景，再导入要复用的轨迹")
        sc = self.scene
        path = CameraPath.load(f)
        if not sc.render and not sc.mask:
            path = path.rebase(sc.poses[sc.anchor], sc.intrinsics[sc.anchor], self.scale.value())
        self.apply_path(path)

    def apply_path(self, path):
        self.scene.validate_path(path)
        self.unlock()
        self.custom = path
        if self.motion.findData("import") == -1:
            self.motion.addItem("导入轨迹", "import")
        choose(self.motion, "import")
        self.frames.setValue(len(path))
        self.rebuild()
        self.switch("motion")

    @guarded
    def save_path(self):
        shot = self.current_shot()
        dest = QFileDialog.getSaveFileName(self, "保存相机轨迹", slug(shot.title) + ".json", "JSON (*.json)")[
            0
        ]
        if dest:
            self.saved(shot.path.save(dest))

    @guarded
    def favorite(self):
        shot = self.current_shot()
        name, ok = QInputDialog.getText(self, "收藏轨迹", "命名镜头", text=shot.title)
        if ok:
            folder = new_dir(self.prefs.home / "projects" / "cameras", name)
            self.saved(shot.path.save(folder / "camera.json"))

    @guarded
    def browse_favorites(self):
        paths = sorted((self.prefs.home / "projects" / "cameras").glob("*/camera.json"), reverse=True)
        if not paths:
            raise ValueError("尚无收藏。可将当前轨迹保存到镜头库")
        entries = [p.parent.name for p in paths]
        value, ok = QInputDialog.getItem(self, "镜头库", "选择要应用到当前首图的路径", entries, 0, False)
        if ok:
            self.use_path(paths[entries.index(value)])


def make_app():
    app = QApplication.instance() or QApplication([sys.argv[0]])
    if app.platformName() == "offscreen" and sys.platform == "win32":
        from PySide6.QtGui import QFontDatabase
        import os

        fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
        for name in ("msyh.ttc", "msyhbd.ttc", "segoeui.ttf", "segoeuib.ttf", "consola.ttf", "seguisym.ttf"):
            if (fonts / name).is_file():
                QFontDatabase.addApplicationFont(str(fonts / name))
        app.setFont(QFont("Microsoft YaHei UI", 10))
    app.setApplicationName("WorldVerse Studio")
    app.setStyle("Fusion")
    app.setStyleSheet(style())
    app.setWindowIcon(QIcon(logo(128)))
    return app


def start():
    app = make_app()
    window = Window()
    window.show()
    QTimer.singleShot(0, window.updates.start)
    if len(sys.argv) > 2 and sys.argv[1] == "gui":
        f = Path(sys.argv[2])
        if f.exists():
            QTimer.singleShot(0, lambda: guarded(Window.open_source)(window, f))
    return app.exec()
