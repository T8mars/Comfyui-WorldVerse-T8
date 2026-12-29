"""Desk layout. Left and right inspectors can collapse on small displays."""

from __future__ import annotations
from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QWidget,
    QSplitter,
    QCheckBox,
    QLineEdit,
    QPlainTextEdit,
    QButtonGroup,
    QSlider,
    QListWidget,
    QListView,
    QStackedWidget,
    QProgressBar,
)
from worldverse_t8.camera import EASINGS, PRESETS, MAX_FRAMES
from worldverse_t8.profiles import PROFILES
from .widgets import (
    button,
    label,
    flex_text,
    frame,
    row,
    line,
    box,
    spin,
    combo,
    caption,
    scroll,
    Viewer,
    logo,
    menu_button,
)

SIZE_PRESETS = {
    "small": "试拍  ·  416",
    "mid": "标准  ·  512",
    "wide": "宽屏  ·  832",
    "large": "长边  ·  1024",
    "hd": "长边  ·  1280",
    "custom": "自定尺寸",
}
RATIOS = {
    "original": "原图比例",
    "16:9": "16 : 9 横屏",
    "9:16": "9 : 16 竖屏",
    "2.39:1": "2.39 : 1 宽银幕",
    "1:1": "1 : 1 方形",
    "4:3": "4 : 3",
    "3:4": "3 : 4",
}
VIEWS = {"compose": "构图", "motion": "轨迹", "guide": "几何", "clip": "成片", "ab": "A / B"}


class Desk:
    def setup_ui(self):
        self.setAcceptDrops(True)
        self.setWindowTitle("WorldVerse Studio   ·   T8")
        self.setWindowIcon(QIcon(logo(128)))
        self.setMinimumSize(946, 643)
        self.body = QWidget()
        self.body.setObjectName("root")
        self.setCentralWidget(self.body)
        main = box(self.body, gap=0)
        header = frame("header")
        top = box(header, False, (18, 11, 18, 11), 10)
        brand = label()
        brand.setPixmap(logo(35))
        top.addWidget(brand)
        top.addWidget(label("WorldVerse", "brand"))
        top.addWidget(label("STUDIO", "brandTag"))
        top.addSpacing(18)
        top.addWidget(
            menu_button(
                "导入",
                [
                    ("打开首图        Ctrl+O", self.pick_image),
                    ("标定场景 / 便携工程 / COLMAP", self.pick_scene),
                    ("从视频抽帧", self.extract),
                    ("提取视频运镜", self.track_video),
                    ("导入相机轨迹", self.pick_path),
                    None,
                    ("打开成片目录", self.pick_clip),
                    ("示例场景", self.demo),
                    ("导入练习镜头  ·  侧移与弧绕", self.import_practice),
                ],
            )
        )
        top.addWidget(
            button("保存工程", self.project, "ghost", "Ctrl+S  ·  将参考图、相机与引导另存为便携工程")
        )
        top.addWidget(
            menu_button(
                "镜头库",
                [
                    ("接续当前运镜", self.continue_motion),
                    ("收藏当前轨迹", self.favorite),
                    ("打开收藏", self.browse_favorites),
                    ("保存轨迹 JSON", self.save_path),
                    ("导出镜头表", self.export_index),
                    ("同路线多种子连拍", self.seed_burst),
                    ("批量重跑工程", self.batch),
                ],
            )
        )
        top.addStretch()
        self.check_label = flex_text("", "mint")
        self.check_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        top.addWidget(self.check_label, 1)
        top.addWidget(button("模型与输出", self.settings_dialog, "soft"))
        top.addWidget(button("更新", self.updates_dialog, "ghost", "版本、自动更新与回退"))
        top.addWidget(button("帮助", self.help, "ghost"))
        main.addWidget(header)
        holder = QWidget()
        body = box(holder, False, (14, 12, 14, 12), 0)
        self.split = QSplitter(Qt.Horizontal)
        self.split.setHandleWidth(10)
        self.left = self.build_source()
        self.center = self.build_center()
        self.right = self.build_right()
        for i, w in enumerate([self.left, self.center, self.right]):
            self.split.addWidget(w)
            self.split.setStretchFactor(i, int(i == 1))
            self.split.setCollapsible(i, False)
        self.split.setSizes([254, 722, 286])
        body.addWidget(self.split, 1)
        main.addWidget(holder, 1)
        footer = frame("bottom")
        strip = box(footer, False, (17, 10, 17, 10), 10)
        self.status_title = flex_text("拖放场景图开始设计镜头", "sub")
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(5)
        self.progress.setRange(0, 1000)
        self.toggle_source = button("素材栏", self.collapse_source, "ghost", "收起或展开素材栏")
        strip.addWidget(self.toggle_source)
        text = QWidget()
        s = box(text, gap=5)
        s.addWidget(self.status_title)
        s.addWidget(self.progress)
        strip.addWidget(text, 1)
        self.log_button = button("日志", self.log_dialog, "ghost")
        self.cancel_button = button("取消当前", self.cancel, "danger")
        self.cancel_button.setEnabled(False)
        self.draft_button = button("低清试拍", self.draft, "", "原速截取开头或整条路径缩时试拍")
        self.run_button = button("生成镜头   ↗", self.generate, "primary", "Ctrl+Enter · 按当前设置加入队列")
        self.run_button.setMinimumWidth(132)
        for w in (self.log_button, self.cancel_button, self.draft_button, self.run_button):
            strip.addWidget(w)
        main.addWidget(footer)
        for seq, callback in [
            ("Ctrl+O", self.pick_image),
            ("Ctrl+S", self.project),
            ("Ctrl+Return", self.generate),
            ("Ctrl+E", self.export_dialog),
            ("Ctrl+L", self.settings_dialog),
            ("F1", self.help),
            ("Ctrl+1", lambda: self.switch("compose")),
            ("Ctrl+2", lambda: self.switch("motion")),
            ("Ctrl+3", lambda: self.switch("clip")),
            ("Alt+Space", self.toggle_play),
        ]:
            QShortcut(QKeySequence(seq), self).activated.connect(callback)

    def inspector(self):
        panel = frame()
        pane = QWidget()
        body = box(pane, margins=(14, 13, 14, 14), gap=11)
        outer = box(panel)
        outer.addWidget(scroll(pane))
        return panel, body

    def build_source(self):
        panel, b = self.inspector()
        panel.setMinimumWidth(214)
        panel.setMaximumWidth(370)
        b.addWidget(row(label("场景素材", "heading"), None, button("更换", self.pick_image, "ghost")))
        self.thumb = Viewer(small=True)
        self.thumb.setFixedHeight(119)
        self.thumb.open_image.connect(self.pick_image)
        b.addWidget(self.thumb)
        self.source_name = flex_text("未导入图片", "sub")
        self.source_name.setAlignment(Qt.AlignLeft)
        self.source_info = label("支持图片、视频与场景包", "hint", True)
        b.addWidget(self.source_name)
        b.addWidget(self.source_info)
        self.prompt = QPlainTextEdit()
        self.prompt.setPlaceholderText("描述环境、光线和材质，例如傍晚的旧教室。可留空。")
        self.prompt.setFixedHeight(84)
        self.prompt.setTabChangesFocus(True)
        b.addWidget(caption("场景描述", self.prompt))
        self.fov = spin(5, 160, 65, 0.5, 1, "°")
        self.fov.setToolTip("未标定图片使用假定的水平视场角。标定场景读取其内参。")
        self.scale = spin(0.001, 10000, 1.0, 0.05, 3)
        self.scale.setToolTip("新运镜的位移倍率，导入标定路径维持原始比例")
        b.addWidget(row(caption("水平视角", self.fov), caption("位移倍率", self.scale)))
        b.addWidget(line())
        self.ratio = combo(RATIOS)
        self.size_preset = combo(SIZE_PRESETS, "mid")
        b.addWidget(label("输出画幅", "heading"))
        b.addWidget(self.ratio)
        b.addWidget(self.size_preset)
        self.ow = spin(16, 16384, 512, 16)
        self.oh = spin(16, 16384, 288, 16)
        b.addWidget(row(self.ow, label("×", "hint"), self.oh))
        self.sizing = label("按 16 对齐，居中裁切", "hint", True)
        b.addWidget(self.sizing)
        b.addWidget(line())
        b.addWidget(row(label("几何引导", "heading"), None, button("编辑遮罩", self.edit_mask, "ghost")))
        self.depth_button = button(
            "单图估深  /  导入深度", self.setup_depth, "soft", "用独立深度图引导运镜，预览视差和缺口"
        )
        self.depth_button.setEnabled(False)
        b.addWidget(self.depth_button)
        self.geometry = QCheckBox("启用场景引导")
        self.geometry.setEnabled(False)
        b.addWidget(self.geometry)
        self.guide_help = label("单图模式只需要相机路径。", "hint", True)
        b.addWidget(self.guide_help)
        b.addStretch()
        return panel

    def build_center(self):
        holder = QWidget()
        holder.setMinimumWidth(344)
        b = box(holder, gap=10)
        monitor = frame()
        view = box(monitor, margins=(10, 8, 10, 10), gap=8)
        self.views = QButtonGroup(self)
        self.modes = {}
        tabs = QWidget()
        bar = box(tabs, False, gap=2)
        for i, (key, title) in enumerate(VIEWS.items()):
            w = button(title, lambda k=key: self.switch(k), "ghost")
            w.setCheckable(True)
            self.modes[key] = w
            self.views.addButton(w, i)
            bar.addWidget(w)
        self.modes["compose"].setChecked(True)
        bar.addStretch()
        self.guides = button("安全框", self.refresh_view, "ghost", "显示三分线和构图边界")
        self.guides.setCheckable(True)
        self.guides.setChecked(True)
        bar.addWidget(self.guides)
        self.wipe = button(
            "划像", self.refresh_view, "ghost", "左右拖动画面分隔线，对齐检查两条镜头。双击居中。"
        )
        self.wipe.setCheckable(True)
        self.wipe.hide()
        bar.addWidget(self.wipe)
        view.addWidget(tabs)
        self.canvas = Viewer()
        self.canvas.open_image.connect(self.pick_image)
        self.canvas.selected.connect(self.pick_subject)
        view.addWidget(self.canvas, 1)
        self.visual_hint = flex_text("构图预演  ·  拖入图片后可点选弧绕主体", "hint")
        self.visual_info = label("", "mono")
        view.addWidget(row(self.visual_hint, self.visual_info, stretch=0))
        self.play = button("▶", self.toggle_play, "soft", "播放或暂停   Alt+空格")
        self.play.setFixedWidth(41)
        self.seek = QSlider(Qt.Horizontal)
        self.seek.setRange(0, 31)
        self.seek.setPageStep(1)
        self.seek.setFocusPolicy(Qt.StrongFocus)
        self.index = label("01 / 32", "mono")
        self.duration = label("4.00 s", "mint")
        view.addWidget(row(self.play, self.seek, self.index, self.duration, stretch=1, gap=10))
        b.addWidget(monitor, 1)
        self.history_frame = frame()
        hist = box(self.history_frame, margins=(12, 8, 12, 9), gap=6)
        self.history_label = label("镜头历史", "heading")
        self.history_tools = menu_button(
            "更多",
            [
                ("还原工程", self.restore),
                ("从断点续算", self.resume),
                ("从断点改拍后段", self.branch),
                ("选择为 A", lambda: self.pin("A")),
                ("选择为 B", lambda: self.pin("B")),
                ("同步比较", lambda: self.switch("ab")),
                ("循环收尾与接缝预览", self.loop_dialog),
                ("标记当前帧", self.bookmark),
                ("查看标记", self.read_marks),
                None,
                ("打开所在目录", self.reveal),
                ("查看生成参数", self.report_dialog),
                ("刷新列表", self.scan_history),
            ],
        )
        hist.addWidget(
            row(
                self.history_label,
                None,
                button("对比", self.auto_pair, "ghost"),
                button("剪辑", self.edit_clips, "ghost", "Ctrl 多选历史镜头，按顺序选段、叠化、倒放和输出"),
                self.history_tools,
                button("导出", self.export_dialog, "soft", "Ctrl+E · 导出、调速与选段"),
            )
        )
        self.history = QListWidget()
        self.history.setSelectionMode(QListWidget.ExtendedSelection)
        self.history.setViewMode(QListView.IconMode)
        self.history.setResizeMode(QListView.Adjust)
        self.history.setMovement(QListView.Static)
        self.history.setIconSize(QSize(111, 56))
        self.history.setGridSize(QSize(132, 85))
        self.history.setWrapping(False)
        self.history.setFixedHeight(96)
        self.history.setHorizontalScrollMode(QListView.ScrollPerPixel)
        self.history.setContextMenuPolicy(Qt.CustomContextMenu)
        self.history.customContextMenuRequested.connect(
            lambda p: self.history_tools.menu().exec(self.history.mapToGlobal(p))
        )
        self.practice_button = button(
            "导入练习镜头",
            self.import_practice,
            "soft",
            "将工作台的侧移与弧绕镜头复制到输出目录，直接对比、剪辑或导出",
        )
        self.empty_history = row(
            None, self.practice_button, label("无需模型，先试剪两条运镜。", "hint"), None, gap=12
        )
        self.empty_history.setMinimumHeight(66)
        hist.addWidget(self.history)
        hist.addWidget(self.empty_history)
        b.addWidget(self.history_frame)
        return holder

    def build_right(self):
        panel = frame()
        panel.setMinimumWidth(250)
        panel.setMaximumWidth(420)
        b = box(panel, margins=(0, 8, 0, 0), gap=5)
        self.motion_tab = button("运镜设计", lambda: self.tab(0), "ghost")
        self.queue_tab = button("队列  0", lambda: self.tab(1), "ghost")
        for t in (self.motion_tab, self.queue_tab):
            t.setCheckable(True)
        self.motion_tab.setChecked(True)
        self.pages = QStackedWidget()
        b.addWidget(row(None, self.motion_tab, self.queue_tab, None))
        b.addWidget(line())
        pane = QWidget()
        c = box(pane, margins=(14, 6, 14, 14), gap=11)
        self.title_field = QLineEdit("镜头 A")
        self.title_field.setMaxLength(80)
        c.addWidget(
            row(
                self.title_field,
                button("复制", self.duplicate, "", "复制当前设置到下一个版本，已加入队列的版本不受影响"),
                stretch=0,
            )
        )
        self.motion = combo(PRESETS)
        self.ease = combo(EASINGS)
        c.addWidget(row(caption("运动方式", self.motion), caption("速度曲线", self.ease)))
        self.distance = spin(0, 100, 0.65, 0.01, 3)
        self.angle = spin(0, 360, 9, 0.5, 1, "°")
        c.addWidget(row(caption("位移", self.distance), caption("转角", self.angle)))
        self.focus = spin(0.001, 10000, 1, 0.05, 3)
        self.subject_x = spin(0, 1, 0.5, 0.01, 3)
        self.subject_y = spin(0, 1, 0.5, 0.01, 3)
        self.subject_row = row(
            caption("中心 X", self.subject_x),
            caption("中心 Y", self.subject_y),
            caption("主体距离", self.focus),
        )
        c.addWidget(self.subject_row)
        self.diagram = Viewer()
        self.diagram.setFixedHeight(128)
        self.diagram.setToolTip("青色为位移，橙色为旋转。点击查看完整相机示意")
        self.diagram.setCursor(Qt.PointingHandCursor)
        self.diagram.mousePressEvent = lambda e: self.switch("motion")
        c.addWidget(self.diagram)
        self.warning = label("轨迹预演无需加载模型。", "sub", True)
        c.addWidget(self.warning)
        self.path_lock = button("锁定轨迹", self.lock_path, "ghost")
        self.path_lock.setCheckable(True)
        c.addWidget(row(button("关键帧…", self.key_editor), self.path_lock))
        c.addWidget(line())
        self.frames = spin(1, MAX_FRAMES, 32, 8)
        self.fps = spin(1, 240, 8, 1, 2)
        self.frames.setToolTip("改变帧数会重新采样相机轨迹。预渲染或遮罩绑定的轨迹只允许截取开头。")
        self.fps.setToolTip("播放帧率。调整已生成镜头的速度请用成片导出。")
        c.addWidget(row(caption("总帧数", self.frames), caption("播放 fps", self.fps)))
        self.seed = QLineEdit("42")
        self.seed.setToolTip("固定种子便于同条件对比")
        c.addWidget(
            row(label("种子", "sub"), self.seed, button("随机", self.random_seed, "ghost"), stretch=1)
        )
        self.profile = combo(PROFILES)
        self.profile.setToolTip(
            "8G / 12G / 16G 级为省显存参考方案，上限按 7 / 12 / 16 GiB 规划。\n"
            "8G 级在完整模型上默认 INT4，精简模型按自身精度读取。8G 和 12G 优先 Lite。\n"
            "Turbo 保留所有机位，快看仅生成 8 个机位后补间，最多 32 帧，不保存断点。\n"
            "两档在支持的显卡上可用 NVFP4 加速，可能改变画面。NVFP4 试拍需原始或 FP4 模型。"
        )
        c.addWidget(
            row(label("性能", "sub"), self.profile, button("高级", self.advanced, "ghost"), stretch=1)
        )
        self.estimate = label("自动评估显存与推理精度", "hint", True)
        self.fix_precision = button(
            "匹配当前模型精度",
            self.match_precision,
            "soft",
            "保留手动显存预算等高级设置，仅调整冲突的性能档和精度。",
        )
        self.fix_precision.hide()
        c.addWidget(self.fix_precision)
        c.addWidget(self.estimate)
        c.addWidget(
            row(
                button("检查预算", self.performance, "ghost", "检查本机预算与近期生成耗时"),
                menu_button(
                    "常用",
                    [
                        ("将当前性能设置为启动默认", self.save_performance),
                        ("应用已存的性能设置", self.use_performance),
                        None,
                        ("清除启动默认，保留当前镜头", self.clear_performance),
                    ],
                ),
                menu_button(
                    "缓存",
                    [
                        ("导出精简模型", self.export_compact),
                        ("释放内存缓存", self.release_session),
                        ("打开转换缓存目录", self.open_cache),
                    ],
                ),
            )
        )
        c.addStretch()
        self.pages.addWidget(scroll(pane))
        queue = QWidget()
        q = box(queue, margins=(12, 8, 12, 12))
        self.jobs = QListWidget()
        self.jobs.setWordWrap(True)
        self.jobs.setContextMenuPolicy(Qt.CustomContextMenu)
        q.addWidget(label("按加入顺序逐个生成。双击条目可恢复当时的设置。", "sub", True))
        q.addWidget(self.jobs, 1)
        self.pause_queue = button("暂停排队")
        self.pause_queue.setCheckable(True)
        self.pause_queue.toggled.connect(self.toggle_queue)
        q.addWidget(row(self.pause_queue, button("移除等待项", self.remove_queued)))
        self.stop_queue = button(
            "停止并释放显存", self.stop_and_release, "danger",
            "停止当前任务并暂停队列。到达安全位置后释放本工作室的模型和内存缓存，保留等待项与已写入的片段。",
        )
        q.addWidget(self.stop_queue)
        q.addWidget(row(button("重新生成", self.retry), button("恢复设置", self.restore_job)))
        self.events = QPlainTextEdit()
        self.events.setReadOnly(True)
        self.events.setMaximumBlockCount(500)
        self.events.setFixedHeight(150)
        q.addWidget(self.events)
        self.pages.addWidget(queue)
        b.addWidget(self.pages, 1)
        return panel
