"""Non-blocking Release checks. The running application and its render queue stay intact."""
from __future__ import annotations

from queue import Empty, Queue
import sys
import threading
from urllib.error import HTTPError, URLError

from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import QDesktopServices

import studio_bootstrap as boot
from worldverse_t8 import __version__
from .dialogs import Dialog, check
from .widgets import button, label, line, row


class Updates:
    def __init__(self, window):
        self.owner = window
        self.home = window.prefs.home
        self.available = (self.home / "app" / "release.json").is_file()
        self.messages = Queue()
        self.label = None
        self.back_button = None
        self.busy = False
        self.text = "点「检查并下载」即可查询稳定版。" if self.available else "源代码调试模式，已关闭更新。"
        self.timer = QTimer(window)
        self.timer.setInterval(300)
        self.timer.timeout.connect(self.deliver)

    def start(self):
        if not self.available:
            return
        try:
            message = getattr(sys, "_worldverse_warning", "")
            if not message:
                message = boot.ready(self.home, getattr(sys, "_worldverse_trial", ""))
            if message:
                self.display(message, True)
            if boot.status(self.home).get("auto", True):
                QTimer.singleShot(3500, self.background)
        except Exception:
            self.display("更新记录无法读取，工作室可以继续使用。", True)

    def background(self):
        self.request(False)

    def display(self, message, notify=False):
        self.text = message
        if self.label is not None:
            self.label.setText(message)
        if notify:
            self.owner.notice(message)

    def request(self, manual=True):
        if self.busy or not self.available:
            return
        self.busy = True
        old = self.text
        self.display("正在查询 GitHub 稳定版…")
        messages, home = self.messages, self.home

        def run():
            try:
                message = boot.check(home, __version__, manual=manual)
                messages.put((message or old, bool(message)))
            except HTTPError as exc:
                messages.put((f"GitHub 返回 HTTP {exc.code}。请稍后重试。", manual))
            except (URLError, TimeoutError, ConnectionError):
                messages.put(("无法连接 GitHub，可离线继续工作。", manual))
            except ValueError as exc:
                messages.put((f"更新已暂停。{str(exc)[:90]}", manual))
            except Exception as exc:
                messages.put((f"未能完成更新（{type(exc).__name__}）。当前程序保持可用。", manual))

        self.timer.start()
        threading.Thread(target=run, name="StudioReleaseCheck", daemon=True).start()

    def deliver(self):
        try:
            text, notify = self.messages.get_nowait()
        except Empty:
            return
        self.timer.stop()
        self.busy = False
        self.display(text, notify)
        if self.back_button is not None:
            try:
                if "pending" in boot.status(self.home):
                    self.back_button.setText("取消切换")
                    self.back_button.setEnabled(True)
            except (OSError, ValueError):
                pass

    def show(self):
        dlg = Dialog(self.owner, "版本与自动更新", 490)
        dlg.body.addWidget(label(f"WorldVerse Studio    v{__version__}", "mint"))
        dlg.body.addWidget(label(
            "启动后在后台检查 GitHub 稳定版，每 12 小时最多一次。仅下载并校验应用代码包，"
            "下次启动切换。不会改动模型、运行环境、设置、工程或成片。", "sub", True))
        state = boot.status(self.home) if self.available else {}
        auto = check("自动检查、下载并在下次启动应用更新", self.available and state.get("auto", True))
        auto.setEnabled(self.available)
        dlg.body.addWidget(auto)
        self.label = label(self.text, "", True)
        dlg.body.addWidget(self.label)
        dlg.body.addWidget(line())

        def save(value):
            try:
                boot.set_auto(self.home, value)
                self.display("自动更新已开启" if value else "自动更新已关闭")
            except (OSError, ValueError):
                self.display("无法保存，请检查更新目录写入权限。")
                auto.blockSignals(True)
                auto.setChecked(not value)
                auto.blockSignals(False)

        def revert():
            try:
                self.display(boot.rollback(self.home), True)
                auto.blockSignals(True)
                auto.setChecked(False)
                auto.blockSignals(False)
                back.setEnabled(False)
            except (OSError, ValueError) as exc:
                self.display(str(exc))

        auto.toggled.connect(save)
        back = button("取消切换" if "pending" in state else "回退上版", revert, "ghost")
        self.back_button = back
        back.setEnabled("pending" in state or "previous" in state)
        query = button("检查并下载", lambda: self.request(True), "soft")
        query.setEnabled(self.available)
        link = button("发布记录", lambda: QDesktopServices.openUrl(QUrl(boot.RELEASES)), "ghost")
        dlg.body.addWidget(row(link, back, None, query, button("完成", dlg.accept, "primary")))
        try:
            dlg.exec()
        finally:
            self.label = None
            self.back_button = None
            dlg.deleteLater()
