"""Local shot assembly dialog. All edits happen on the source frame indices."""

from __future__ import annotations

from dataclasses import replace
import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QListWidget, QListWidgetItem, QSlider, QLineEdit

from worldverse_t8.common import read_json
from worldverse_t8.edit import Cut, Timeline
from .dialogs import Dialog, check
from .widgets import Viewer, button, caption, combo, label, row, spin, box, frame


class Editor(Dialog):
    def __init__(self, parent, clips, fps=8, *, timeline=None, title="剪辑版"):
        super().__init__(parent, "镜头剪辑", 770)
        self.resize(900, 585)
        self.cuts = list(timeline.cuts) if timeline else [Cut(clip) for clip in clips]
        if not 1 <= len(self.cuts) <= 64:
            raise ValueError("请在历史里选择 1 到 64 条镜头，按住 Ctrl 可多选")
        self.names = {}
        self.timeline = None
        self.updating = False
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.body.addWidget(
            label(
                "调整顺序，选择每段的取帧范围。帧号从 0 开始，不含结束帧。输出使用第一段的画幅。",
                "hint",
                True,
            )
        )
        self.list = QListWidget()
        self.list.setMinimumSize(222, 140)
        self.list.setMaximumWidth(310)
        self.list.setTextElideMode(Qt.ElideRight)
        self.viewer = Viewer()
        self.viewer.setMinimumHeight(178)
        panel = frame()
        side = box(panel, margins=6, gap=5)
        side.addWidget(self.list, 1)
        side.addWidget(
            row(
                button("上移", lambda: self.move(-1)),
                button("下移", lambda: self.move(1)),
                button("复制", self.duplicate),
                button("移除", self.remove),
            )
        )
        self.body.addWidget(row(panel, self.viewer, stretch=1), 1)
        self.seek = QSlider(Qt.Horizontal)
        self.play = button("▶", self.toggle, "soft")
        self.play.setFixedWidth(45)
        self.position = label("", "mint")
        self.position.setMinimumWidth(134)
        self.body.addWidget(row(self.play, self.seek, self.position, stretch=1))
        self.start = spin(0, 12000, 0)
        self.stop = spin(1, 12000, 1)
        self.step = spin(1, 12000, 1)
        self.reverse = check("倒放本段", False)
        self.blend = spin(0, 240, timeline.overlap if timeline else 0)
        self.blend.setToolTip("0 为硬切。相邻两段将各有指定数量的帧用于重叠过渡。")
        self.body.addWidget(
            row(
                caption("起始帧", self.start),
                caption("结束帧", self.stop),
                caption("步长", self.step),
                self.reverse,
                caption("叠化帧数", self.blend),
            )
        )
        self.title = QLineEdit(title)
        self.title.setMaxLength(74)
        self.fps = spin(1, 240, fps, 0.5, 2)
        self.fit = combo({"pad": "全图 · 留黑边", "crop": "居中裁切"}, timeline.fit if timeline else "pad")
        self.fit.setMinimumWidth(165)
        self.fps.setMinimumWidth(120)
        self.body.addWidget(
            row(
                caption("版本名称", self.title),
                caption("播放 fps", self.fps),
                caption("不同比例时", self.fit),
                stretch=0,
            )
        )
        self.summary = label("", "hint", True)
        self.body.addWidget(self.summary)
        self.actions("生成剪辑版")
        self.list.currentRowChanged.connect(self.select)
        self.seek.valueChanged.connect(self.preview)
        for control in (self.start, self.stop, self.step, self.blend, self.fps):
            control.valueChanged.connect(self.change)
        self.reverse.toggled.connect(self.change)
        self.fit.currentIndexChanged.connect(self.change)
        self.finished.connect(lambda *_: self.timer.stop())
        self.refresh(0)

    def summary_for(self, i):
        cut = self.cuts[i]
        path = cut.clip.directory
        if path not in self.names:
            try:
                self.names[path] = read_json(path / "run_info.json").get("title") or path.name
            except (ValueError, OSError, AttributeError):
                self.names[path] = path.name
        try:
            duration = f"{len(cut.indices())} 帧"
        except ValueError:
            duration = "区间无效"
        return f"{i + 1:02}   {self.names[path]}\n       {duration}   {'← 倒放' if cut.reverse else '→ 正放'}   {cut.clip.size[0]} × {cut.clip.size[1]}"

    def refresh(self, index):
        self.updating = True
        self.list.clear()
        for i, cut in enumerate(self.cuts):
            item = QListWidgetItem(self.summary_for(i))
            item.setToolTip(str(cut.clip.directory))
            self.list.addItem(item)
        self.updating = False
        self.list.setCurrentRow(index)

    def select(self, index):
        if self.updating or index < 0:
            return
        self.pause()
        self.updating = True
        cut = self.cuts[index]
        n = cut.clip.count
        self.start.setMaximum(n - 1)
        self.stop.setMaximum(n)
        self.step.setMaximum(n)
        self.start.setValue(cut.start)
        self.stop.setValue(cut.stop or n)
        self.step.setValue(cut.step)
        self.reverse.setChecked(cut.reverse)
        self.updating = False
        self.change()
        if self.timeline:
            self.seek.setValue(self.timeline.offsets[index])

    def move(self, delta):
        i = self.list.currentRow()
        j = i + delta
        if i >= 0 and 0 <= j < len(self.cuts):
            self.cuts[i], self.cuts[j] = self.cuts[j], self.cuts[i]
            self.refresh(j)

    def duplicate(self):
        i = self.list.currentRow()
        if 0 <= i and len(self.cuts) < 64:
            self.cuts.insert(i + 1, self.cuts[i])
            self.refresh(i + 1)

    def remove(self):
        i = self.list.currentRow()
        if len(self.cuts) > 1 and i >= 0:
            self.cuts.pop(i)
            self.refresh(min(i, len(self.cuts) - 1))

    def change(self, *args):
        if self.updating:
            return
        self.pause()
        i = self.list.currentRow()
        if i < 0:
            return
        self.cuts[i] = replace(
            self.cuts[i],
            start=self.start.value(),
            stop=self.stop.value(),
            step=self.step.value(),
            reverse=self.reverse.isChecked(),
        )
        self.list.item(i).setText(self.summary_for(i))
        try:
            v = self.timeline = Timeline(self.cuts, self.blend.value(), self.fit.currentData())
        except ValueError as exc:
            self.timeline = None
            self.confirm.setEnabled(False)
            self.play.setEnabled(False)
            self.summary.setText(str(exc))
            return
        self.seek.setMaximum(v.count - 1)
        self.confirm.setEnabled(True)
        self.play.setEnabled(True)
        self.summary.setText(
            f"{len(self.cuts)} 段    ·    {v.count} 帧    ·    {v.count / self.fps.value():.2f} 秒    ·    {v.size[0]} × {v.size[1]}    ·    另存 MP4、无损帧和剪辑单"
        )
        self.preview()

    def preview(self, *args):
        if self.timeline is None:
            return
        i = self.seek.value()
        try:
            self.viewer.set_image(self.timeline.frame(i, preview_width=960))
            a, b, _ = self.timeline.mapping(i)
            segment = f"{a[0] + 1:02} → {b[0] + 1:02}" if b else f"{a[0] + 1:02}"
            self.position.setText(f"{i + 1} / {self.timeline.count}   ·   段 {segment}")
        except (ValueError, OSError, IndexError) as exc:
            self.pause()
            self.confirm.setEnabled(False)
            self.summary.setText("原始帧不可用   " + str(exc)[:100])

    def pause(self):
        self.timer.stop()
        self.play.setText("▶")

    def toggle(self):
        if self.timer.isActive():
            self.pause()
        elif self.timeline:
            if self.seek.value() == self.timeline.count - 1:
                self.seek.setValue(0)
            self.t0 = time.monotonic() - self.seek.value() / self.fps.value()
            self.timer.start(max(8, round(1000 / self.fps.value() / 2)))
            self.play.setText("Ⅱ")

    def tick(self):
        if self.timeline is None:
            self.pause()
            return
        current = int((time.monotonic() - self.t0) * self.fps.value())
        self.seek.setValue(min(self.timeline.count - 1, current))
        if current >= self.timeline.count:
            self.pause()
