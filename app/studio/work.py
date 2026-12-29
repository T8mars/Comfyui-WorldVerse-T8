"""Sequential jobs, history, export and reconstruction of editable shots."""

from __future__ import annotations
from dataclasses import dataclass, replace
from pathlib import Path
import time, json, csv, traceback

from PIL import Image
from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QIcon, QDesktopServices
from PySide6.QtWidgets import QMessageBox, QListWidgetItem, QFileDialog, QInputDialog, QDialog

from worldverse_t8.common import read_json, write_json, new_dir
from worldverse_t8.jobs import Shot, run, Event, RenderBatch
from worldverse_t8.media import Clip, compare_clips, compare
from .widgets import guarded, Task, pixmap
from .dialogs import description, Draft, Export, ContinueMotion


@dataclass
class Job:
    shot: Shot
    status: str = "等待"
    directory: Path | None = None
    message: str = ""


class Work:
    def init_work(self):
        self.worker = None
        self.active_job = None
        self.warm = RenderBatch()
        self.order = []
        self.errors = []
        self.history_data = {}
        self.speed_data = {}
        self.clip = None
        self.pair = {"A": None, "B": None}
        self.pending_close = False
        self.pending_release = False
        self.loading_history = False
        self.last_progress = ""
        self.scan_history()
        self.jobs.itemDoubleClicked.connect(lambda *_: self.restore_job())
        self.history.itemClicked.connect(self.open_history)
        self.history.itemDoubleClicked.connect(lambda *_: self.restore())

    def notice(self, text, record=True):
        self.status_title.setText(text.splitlines()[0] if text else "")
        self.status_title.setToolTip(text)
        if record:
            self.events.appendPlainText(time.strftime("%H:%M:%S") + "   " + text)
            print(text, flush=True)

    def tab(self, i):
        self.motion_tab.setChecked(i == 0)
        self.queue_tab.setChecked(i == 1)
        self.pages.setCurrentIndex(i)

    def launch(self, target, done, job=None):
        if self.worker:
            self.notice("请先等待当前处理结束，生成任务可以继续排队")
            return False
        self.active_job = job
        self.worker = Task(target, self)
        self.worker.event.connect(self.on_event)
        self.worker.success.connect(self.operation_complete)
        self.worker.failed.connect(self.operation_failed)
        self.worker.finished.connect(self.worker_idle)
        self.done_callback = done
        self.cancel_button.setEnabled(True)
        self.progress.setValue(0)
        self.worker.start()
        return True

    def on_event(self, e):
        if self.active_job and e.directory:
            self.active_job.directory = e.directory
        self.progress.setValue(round(max(0, min(1, e.fraction)) * 1000))
        self.notice(e.text, e.stage != "weights" or self.last_progress != "weights")
        self.last_progress = e.stage
        if e.stage == "memory_stop":
            self.pause_queue.setChecked(True)
        if e.stage == "plan":
            plan = e.fields.get("plan", {})
            for note in plan.get("notes", []):
                self.events.appendPlainText("   ·  " + str(note))
        if e.preview and self.active_job:
            self.canvas.set_image(e.preview)
            self.visual_hint.setText("生成中  ·  " + self.active_job.shot.title)
            self.visual_info.setText(f"{int(e.fraction * 100)} %")
            self.live_view = True

    def operation_complete(self, result):
        self.progress.setValue(1000)
        try:
            self.done_callback(result)
        except Exception as exc:
            self.operation_failed(str(exc), traceback.format_exc(), False)

    def operation_failed(self, msg, details, cancelled):
        if not cancelled:
            self.errors.append(details)
            self.errors = self.errors[-16:]
        self.progress.setValue(0)
        self.notice(msg[:480] if cancelled else "处理失败  ·  " + msg[:480])
        job = self.active_job
        if job:
            job.status = "取消" if cancelled else "失败"
            job.message = msg
            self.update_list()
            self.scan_history()
            self.tab(1)
            if self.live_view:
                self.live_view = False
                clip = self.history_data.get(str(job.directory))
                if clip and not self.pending_close:
                    self.show_clip(clip)
                    self.seek.setValue(clip.count - 1)
                    label = "已取消" if cancelled else "生成中断"
                    self.visual_hint.setText(
                        f"{label}  ·  已保留 {clip.count} / {len(job.shot.path)} 帧  ·  {job.shot.title}"
                    )
                elif not self.pending_close:
                    self.refresh_view()
        if not self.pending_close and not cancelled:
            popup = QMessageBox(self)
            popup.setWindowTitle("WorldVerse Studio")
            popup.setIcon(QMessageBox.Warning)
            popup.setTextFormat(Qt.PlainText)
            popup.setText(msg[:1400])
            popup.setDetailedText(details)
            popup.setAttribute(Qt.WA_DeleteOnClose)
            popup.open()

    def worker_idle(self):
        worker, self.worker = self.worker, None
        if worker:
            worker.deleteLater()
        self.active_job = None
        self.done_callback = None
        self.cancel_button.setEnabled(False)
        self.live_view = False
        if self.pending_release:
            self.pending_release = False
            self.pause_queue.setEnabled(True)
            self.stop_queue.setEnabled(True)
            self.release_session()
        elif (
            self.pending_close
            or self.pause_queue.isChecked()
            or not any(j.status == "等待" for j in self.order)
        ):
            self.warm.clear()
        self.update_list()
        if self.pending_close:
            QTimer.singleShot(0, self.close)
        else:
            QTimer.singleShot(100, self.next_job)

    def cancel(self):
        if self.worker:
            self.worker.interrupted.set()
            self.cancel_button.setEnabled(False)
            self.notice("正在安全取消，当前算子结束后停止")

    @guarded
    def stop_and_release(self):
        self.pause_queue.setChecked(True)
        if not self.worker:
            self.release_session()
            return
        # Only release tensors after the worker has left the current operation.
        self.pending_release = True
        self.pause_queue.setEnabled(False)
        self.stop_queue.setEnabled(False)
        self.cancel()
        self.notice("已暂停排队，当前任务安全停止后释放显存")

    def closeEvent(self, e):
        if self.worker or any(j.status == "等待" for j in self.order):
            if not self.pending_close:
                q = QMessageBox.question(
                    self, "退出工作室", "仍有任务待处理。取消当前任务并放弃等待队列后退出？"
                )
                if q != QMessageBox.Yes:
                    e.ignore()
                    return
                self.pending_close = True
                self.pause_queue.setChecked(True)
            if self.worker:
                self.cancel()
                e.ignore()
                return
        self.timer.stop()
        e.accept()

    def update_list(self):
        sel = self.jobs.currentRow()
        self.jobs.clear()
        for i, j in enumerate(self.order):
            s = j.shot
            it = QListWidgetItem(
                f"{i + 1:02d}   {j.status}   ·   {s.title}\n       {s.size[0]}×{s.size[1]}    {len(s.path)} 帧    {s.options.profile}"
            )
            it.setToolTip(j.message or str(j.directory or s.text))
            self.jobs.addItem(it)
        if 0 <= sel < len(self.order):
            self.jobs.setCurrentRow(sel)
        n = sum(j.status in ("等待", "生成") for j in self.order)
        self.queue_tab.setText(f"队列  {n}")
        self.run_button.setText("加入队列   ＋" if n or self.worker else "生成镜头   ↗")

    def queue(self, shot, start=True):
        shot.validate()
        if shot.model == self.prefs.model and self.model_info is not None:
            from worldverse_t8.compact import mode_options

            mode_options(shot.options, self.model_info)
        self.order.append(Job(shot))
        self.update_list()
        self.jobs.setCurrentRow(len(self.order) - 1)
        self.notice(f"已排队   ·   {shot.title}   ·   {len(shot.path)} 帧")
        if start:
            self.next_job()

    def next_job(self):
        if self.worker or self.pause_queue.isChecked() or self.pending_close:
            return
        job = next((j for j in self.order if j.status == "等待"), None)
        if not job:
            self.warm.clear()
            return
        self.timer.stop()
        self.play.setText("▶")
        job.status = "生成"
        self.update_list()
        self.notice(f"正在准备   ·   {job.shot.title}")
        self.tab(1)

        def done(result):
            job.directory = result.directory
            job.status = "已暂停" if result.report["status"] == "paused" else "完成"
            self.scan_history()
            self.show_clip(result.clip)
            self.notice(
                f"{job.status}    {job.shot.title}     {result.clip.count} 帧    ·    {result.report['elapsed_seconds']:.1f} 秒     {result.directory}"
            )

        self.launch(lambda cb, check: run(job.shot, cb, check, batch=self.warm), done, job)

    @guarded
    def generate(self):
        self.queue(self.current_shot())

    @guarded
    def draft(self):
        d = Draft(self, self.current_shot())
        if d.exec() == QDialog.Accepted:
            self.queue(d.result)

    def get_job(self):
        i = self.jobs.currentRow()
        if i < 0 or i >= len(self.order):
            raise ValueError("请先在队列中选择一个任务")
        return self.order[i]

    @guarded
    def retry(self):
        j = self.get_job()
        self.queue(
            replace(j.shot, model=self.prefs.model, lite=self.prefs.lite, destination=self.prefs.output)
        )

    @guarded
    def restore_job(self):
        self.apply_shot(self.get_job().shot)

    @guarded
    def remove_queued(self):
        j = self.get_job()
        if j.status == "生成":
            raise ValueError("请先取消当前任务")
        self.order.pop(self.jobs.currentRow())
        self.update_list()

    def toggle_queue(self, paused):
        self.pause_queue.setText("继续排队" if paused else "暂停排队")
        if not paused:
            self.next_job()
        elif not self.worker:
            # This also covers pausing during the gap between adjacent shots.
            self.warm.clear()

    @guarded
    def seed_burst(self):
        shot = self.current_shot()
        count, accepted = QInputDialog.getInt(
            self,
            "同路线多种子连拍",
            f"从种子 {shot.seed} 开始，每条加 1。保持画面、提示词和运镜设置。\n"
            "确认后依次加入队列，每条单独保存。可在队列中暂停或移除。\n\n连拍条数",
            2, 2, 8, 1,
        )
        if not accepted:
            return
        if shot.seed + count > 2**63:
            raise ValueError("末条种子超出范围，请减小起始种子或连拍条数。")
        for i in range(count):
            seed = shot.seed + i
            variant = replace(shot, seed=seed, title=f"{i+1:02d} · {shot.title} · 种子 {seed}")
            self.queue(variant, start=False)
        self.tab(1)
        self.next_job()

    @guarded
    def batch(self):
        root = QFileDialog.getExistingDirectory(self, "选择包含多个工程的上级目录", str(self.prefs.output))
        if not root:
            return
        paths = sorted(Path(root).glob("*/shot.json"))
        if not paths:
            raise ValueError("所选目录中没有含 shot.json 的子目录")
        if (
            QMessageBox.question(self, "批量重跑", f"将 {len(paths)} 个工程加入生成队列，每个工程另存版本？")
            != QMessageBox.Yes
        ):
            return
        shots = [self.read_shot(p) for p in paths]
        for s in shots:
            self.queue(s, start=False)
        self.tab(1)
        self.next_job()

    def log_dialog(self):
        description(self, "运行日志", self.events.toPlainText() + "\n\n" + "\n".join(self.errors))

    def scan_history(self):
        self.history.clear()
        self.history_data = {}
        self.clip_titles = {}
        self.speed_data = {}

        # Several clips can finish in one second. A name-based ordering would
        # then put Orbit before Truck in the editor, swapping the example cuts.
        def completed_at(directory):
            try:
                return (directory / "clip.json").stat().st_mtime_ns, directory.name
            except OSError:
                return 0, directory.name

        try:
            roots = sorted(
                (p.parent for p in self.prefs.output.glob("*/clip.json")), key=completed_at, reverse=True
            )
        except OSError:
            roots = []
        for p in roots[:180]:
            try:
                clip = Clip.open(p)
                meta = read_json(p / "run_info.json")
                thumb = clip.load(0)
                thumb.thumbnail((154, 82), Image.Resampling.LANCZOS)
                name = meta["title"]
                item = QListWidgetItem(QIcon(pixmap(thumb)), str(name)[:10])
                item.setToolTip(
                    f"{name}  ·  {clip.count} 帧\n{meta.get('status', '')}    {meta.get('created', '')}\n{p}"
                )
                item.setData(Qt.UserRole, str(p))
                self.history.addItem(item)
                self.history_data[str(p)] = clip
                self.clip_titles[clip.directory] = str(name)
                if (
                    meta.get("status") == "complete"
                    and meta.get("elapsed_seconds")
                    and not meta.get("resumed_frames")
                ):
                    key = (
                        clip.size,
                        clip.count,
                        meta.get("input_images"),
                        meta.get("conditioning"),
                        meta.get("options", {}).get("profile"),
                    )
                    self.speed_data.setdefault(key, []).append(
                        (
                            float(meta["elapsed_seconds"]),
                            meta.get("gpu"),
                            meta.get("plan", {}).get("precision"),
                            meta.get("plan", {}).get("decoder"),
                            meta.get("weight_cache", {}).get("status", "uncached"),
                        )
                    )
                if self.clip and self.clip.directory == clip.directory:
                    self.history.setCurrentItem(item)
            except Exception:
                continue
        n = len(self.history_data)
        self.history.setVisible(n > 0)
        self.empty_history.setVisible(n == 0)
        self.history_label.setText(f"镜头历史   {n}" if n else "镜头历史")

    def current_clip(self):
        if not self.clip:
            raise ValueError("请先生成或打开一个镜头")
        return self.clip

    def show_clip(self, clip):
        self.clip = clip
        self.live_view = False
        self.switch("clip")
        self.seek.setValue(0)
        for i in range(self.history.count()):
            item = self.history.item(i)
            if Path(item.data(Qt.UserRole)) == clip.directory:
                self.history.setCurrentItem(item)
                break

    @guarded
    def pick_clip(self):
        root = QFileDialog.getExistingDirectory(self, "打开带 clip.json 的历史目录", str(self.prefs.output))
        if root:
            self.show_clip(Clip.open(root))

    @guarded
    def open_history(self, item):
        self.clip = self.history_data[item.data(Qt.UserRole)]
        self.switch("clip")
        self.seek.setValue(0)

    @guarded
    def pin(self, key):
        clip = self.current_clip()
        self.pair[key] = clip
        self.notice(f"已设为 {key}   ·   {clip.directory.name}")

    @guarded
    def auto_pair(self):
        selected = sorted(self.history.selectedIndexes(), key=lambda x: x.row(), reverse=True)
        clips = [self.history_data[self.history.item(i.row()).data(Qt.UserRole)] for i in selected]
        if len(clips) == 2:
            self.pair = dict(zip(("A", "B"), clips))
        elif len(clips) > 2:
            raise ValueError("请只选择两个镜头")
        elif not all(self.pair.values()):
            if len(self.history_data) < 2:
                raise ValueError("生成两个版本后即可对照，或从更多菜单分别指定 A 和 B")
            newest = list(self.history_data.values())[:2]
            self.pair = {"A": newest[1], "B": newest[0]}
        self.switch("ab")

    @guarded
    def bookmark(self):
        clip = self.current_clip()
        if self.mode != "clip":
            raise ValueError("请切换到成片后标记具体帧")
        i = self.seek.value()
        note, ok = QInputDialog.getText(self, "添加标记", f"第 {i + 1} 帧   ·   描述要保留或修正的画面")
        if ok:
            p = clip.directory / "marks.json"
            data = read_json(p) if p.exists() else []
            data.append({"frame": i, "note": note})
            write_json(p, data)
            self.notice(f"已标记第 {i + 1} 帧")

    @guarded
    def read_marks(self):
        p = self.current_clip().directory / "marks.json"
        if not p.exists():
            raise ValueError("这个镜头还没有标记")
        items = read_json(p)
        entries = [f"{r['frame'] + 1:04d}   {r['note']}" for r in items]
        val, ok = QInputDialog.getItem(self, "查看标记", "跳到所选帧", entries, 0, False)
        if ok:
            self.switch("clip")
            self.seek.setValue(items[entries.index(val)]["frame"])

    def read_shot(self, p):
        return Shot.load_project(
            p, self.prefs.model, self.prefs.output, lite=self.prefs.lite, allow_external=True
        )

    @guarded
    def restore(self):
        clip = self.current_clip()
        if (clip.directory / "loop.json").is_file():
            from worldverse_t8.loop import Loop

            loop, fps = Loop.restore(clip.directory)
            self.loop_dialog(loop=loop, fps=fps)
            return
        if (clip.directory / "edit.json").is_file():
            from worldverse_t8.edit import Timeline

            timeline, fps = Timeline.restore(clip.directory)
            self.edit_clips(timeline=timeline, fps=fps)
            return
        self.apply_shot(self.read_shot(clip.directory))

    @guarded
    def continue_motion(self):
        shot = self.current_shot()
        if shot.scene.render or shot.scene.mask:
            raise ValueError("预渲染和遮罩绑定原轨迹。请先移除引导，或返回未绑定遮罩的深度或 SPZ 场景")
        dlg = ContinueMotion(self, shot)
        if dlg.exec() == QDialog.Accepted:
            self.apply_shot(dlg.result_shot)
            self.motion.setItemText(self.motion.findData("import"), "组合轨迹")
            self.switch("motion")
            self.seek.setValue(len(shot.path) - 1)
            self.notice("已接续运镜，播放可预演连接处。再次接续可组合更多段落")

    @guarded
    def branch(self):
        clip = self.current_clip()
        shot = self.read_shot(clip.directory)
        if shot.scene.render or shot.scene.mask:
            raise ValueError("预渲染和遮罩锁定原轨迹，不能从该场景改拍后段")
        states = {
            int(p.stem[6:]): p
            for p in sorted((clip.directory / "state").glob("after_*.safetensors"), reverse=True)
            if p.stem[6:].isdigit() and 0 < int(p.stem[6:]) <= clip.count
        }
        if not states:
            raise ValueError("该片段没有可用的完整块断点，请先在高级选项中启用断点保存")
        dlg = ContinueMotion(self, shot, states)
        if dlg.exec() == QDialog.Accepted:
            self.queue(dlg.result_shot)

    @guarded
    def resume(self):
        clip = self.current_clip()
        shot = self.read_shot(clip.directory)
        states = sorted((clip.directory / "state").glob("after_*.safetensors"), reverse=True)
        if not states:
            raise ValueError("没有完整块断点。打开高级设置里的断点保存，至少生成一个完整中间块")
        data, ok = QInputDialog.getItem(
            self, "从块边界续算", "选择已完成的前段，继续生成到工程末尾", [p.name for p in states], 0, False
        )
        if ok:
            self.queue(
                replace(shot, resume=clip.directory / "state" / data, stop_at=0, title=shot.title + " · 续算")
            )

    @guarded
    def reveal(self):
        root = self.clip.directory if self.clip else self.prefs.output
        if root.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(root)))

    @guarded
    def report_dialog(self):
        report = read_json(self.current_clip().directory / "run_info.json")
        description(self, "生成参数", json.dumps(report, ensure_ascii=False, indent=2))

    @guarded
    def edit_clips(self, *, timeline=None, fps=None):
        from .editing import Editor

        selected = sorted(self.history.selectedIndexes(), key=lambda x: x.row(), reverse=True)
        clips = [self.history_data[self.history.item(i.row()).data(Qt.UserRole)] for i in selected]
        if not clips and not timeline:
            clips = [self.current_clip()]
        if self.timer.isActive():
            self.toggle_play()
        dlg = Editor(self, clips, fps or self.fps.value(), timeline=timeline)
        if dlg.exec() == QDialog.Accepted and dlg.timeline is not None:
            self.assemble(dlg.timeline, dlg.fps.value(), dlg.title.text())

    @guarded
    def loop_dialog(self, *, loop=None, fps=None):
        from .dialogs import LoopDialog

        if self.timer.isActive():
            self.toggle_play()
        dlg = LoopDialog(self, loop.clip if loop else self.current_clip(), fps or self.fps.value(), loop)
        if dlg.exec() == QDialog.Accepted and dlg.timeline is not None:
            self.assemble(dlg.timeline, dlg.fps.value(), dlg.title.text())

    def assemble(self, timeline, fps, title):
        output = self.prefs.output

        def target(cb, check):
            def progress(i, n):
                if i % max(1, n // 100) == 0 or i == n:
                    cb(Event("export", f"正在剪辑    {i} / {n} 帧", i / n))

            return timeline.export(output, fps, title, check, progress)

        def done(clip):
            self.scan_history()
            self.show_clip(clip)
            self.fps.setValue(fps)
            self.saved(clip.directory)

        self.launch(target, done)

    @guarded
    def export_dialog(self):
        clip = self.current_clip()
        other = all(self.pair.values())
        dlg = Export(self, clip, self.fps.value(), other)
        if self.mode == "ab" and other:
            dlg.kind.setCurrentIndex(dlg.kind.findData("ab"))
        if dlg.exec() != QDialog.Accepted:
            return
        self.export_result(*dlg.values)

    def export_result(self, mode, fps, start, stop, step, factor=3, strength=1.0):
        clip = self.current_clip()
        a, b = self.pair["A"], self.pair["B"]
        i = min(clip.count - 1, self.seek.value())
        dest = self.prefs.output / "exports"

        def target(cb, check):
            root = new_dir(dest, f"{clip.directory.name}_{fps:g}fps")
            cb(Event("export", "正在导出已有画面", 0.18))
            if mode in ("video", "both"):
                clip.export(root / "video.mp4", fps, start, stop, step, check=check)
            if mode == "smooth":
                from worldverse_t8.interpolate import export_motion

                export_motion(
                    clip,
                    root / f"motion_{factor}x.mp4",
                    fps,
                    factor,
                    strength,
                    start,
                    stop,
                    step,
                    check=check,
                    progress=lambda n, total: cb(Event("export", f"运动补帧   {n} / {total}", n / total)),
                )
            if mode in ("frames", "both"):
                clip.export_frames(root / "frames", start, stop, step, check=check)
            if mode == "ab":
                compare_clips(a, b, root / "comparison.mp4", fps, check)
                compare(a.preview(), b.preview(), height=188).save(root / "contact.png")
            if mode == "still":
                clip.load(i).save(root / f"frame_{i:06d}.png")
            if mode == "sheet":
                clip.preview(540).save(root / "contact.png")
            write_json(
                root / "export.json",
                dict(
                    source=clip.directory.name,
                    mode=mode,
                    interval=[start, stop, step],
                    fps=fps * factor if mode == "smooth" else fps,
                    pair=[a.directory.name, b.directory.name] if mode == "ab" else None,
                ),
            )
            return root

        self.launch(target, self.saved)

    def saved(self, root):
        self.notice(f"已保存至   {root}")
        self.last_saved = Path(root)

    @guarded
    def export_index(self):
        root = new_dir(self.prefs.output / "exports", "shot-list")
        p = root / "镜头表.csv"
        with p.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "名称",
                    "状态",
                    "尺寸",
                    "帧数",
                    "fps",
                    "种子",
                    "图像数",
                    "运镜",
                    "精度",
                    "创建时间",
                    "目录",
                    "描述",
                    "标记",
                ]
            )

            def safe(val):
                return (
                    "'" + val
                    if isinstance(val, str) and val.lstrip().startswith(("=", "+", "-", "@"))
                    else val
                )

            for key, clip in self.history_data.items():
                obj = read_json(clip.directory / "run_info.json")
                marks = clip.directory / "marks.json"
                writer.writerow(
                    map(
                        safe,
                        [
                            obj["title"],
                            obj["status"],
                            "×".join(map(str, clip.size)),
                            clip.count,
                            obj["fps"],
                            obj["seed"],
                            obj["input_images"],
                            obj["trajectory"][:12],
                            obj.get("plan", {}).get("precision"),
                            obj.get("created"),
                            key,
                            obj["prompt"],
                            json.dumps(read_json(marks), ensure_ascii=False) if marks.exists() else "",
                        ],
                    )
                )
        self.saved(p)
