"""Small native view components. All model work stays off the GUI thread."""

from __future__ import annotations

from functools import wraps
import threading, traceback, math
from pathlib import Path

from PIL import Image
from PySide6.QtCore import Qt, QPointF, QRectF, Signal, QThread
from PySide6.QtGui import (
    QColor,
    QPen,
    QPainter,
    QPainterPath,
    QPixmap,
    QImage,
    QFont,
    QRadialGradient,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QWidget,
    QFrame,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QComboBox,
    QSpinBox,
    QDoubleSpinBox,
    QPushButton,
    QSizePolicy,
    QScrollArea,
    QAbstractSpinBox,
    QMessageBox,
    QMenu,
)
from worldverse_t8.common import Cancelled

MINT = "#77E2C6"
GOLD = "#FFC487"
STYLE = """
QWidget { color:#DCE4E8; font-family:"Microsoft YaHei UI","Segoe UI"; font-size:13px; outline:0; }
QMainWindow, QDialog, QWidget#root {background:#0F1318;}
QFrame#header {background:#191E25; border-bottom:1px solid #2E363F;}
QFrame#panel {background:#181E25; border:1px solid #29313B; border-radius:12px;}
QFrame#dark {background:#0A0E12; border-radius:10px; border:1px solid #222B35;}
QFrame#bottom {background:#171D24; border-top:1px solid #303742;}
QFrame#line {background:#2B333D;}
QFrame#chip,QLabel#chip {background:#233832; color:#8EE9CF; border:1px solid #31554B; border-radius:6px; padding:4px 8px; font-size:12px;}
QLabel#brand {font-family:"Segoe UI";font-size:21px;font-weight:700;letter-spacing:-0.6px;color:#F2F6F7;}
QLabel#brandTag {font-family:"Segoe UI";font-size:11px;font-weight:700;letter-spacing:2px;color:#87DCC9;}
QLabel#heading {font-weight:700; font-size:15px; color:#EEF3F5;}
QLabel#sub {color:#A2B1BD;font-size:12px;}
QLabel#mint {color:#8CE5CD; font-size:12px;}
QLabel#gold {color:#FFCA8F;font-size:12px;}
QLabel#hint {color:#8C9CA9;font-size:12px;}
QLabel#mono {font-family:"Consolas";font-size:13px; color:#B9CFD7;}
QPushButton, QToolButton { background:#252E38; border:1px solid #333F4B; min-height:28px; padding:1px 10px; border-radius:6px; font-weight:500; }
QPushButton:hover,QToolButton:hover {background:#34434F; border-color:#546776;color:white;}
QPushButton:pressed,QToolButton:pressed {background:#192128;}
QPushButton:disabled,QToolButton:disabled {background:#202731; color:#657582; border-color:#26303A;}
QPushButton#primary {background:#7AE1C6; border:1px solid #83E9CD; color:#102922;font-weight:700;min-height:34px;}
QPushButton#primary:hover {background:#99F4D9;}
QPushButton#primary:pressed {background:#54B59D;}
QPushButton#primary:disabled {color:#599082; background:#203A34;border-color:#29463F;}
QPushButton#soft {background:#213C37; color:#88E5CB; border:1px solid #355B50;}
QPushButton#soft:hover {background:#2B4A43; border-color:#64B9A4;}
QPushButton#ghost {background:transparent;border-color:transparent; color:#B3C2CE; min-height:25px; padding:2px 8px;}
QPushButton#ghost:hover {background:#2A343F; color:#F0FAFA;}
QPushButton:checked, QPushButton#ghost:checked {background:#293E3C; border-color:#395A52; color:#8EE9CF;}
QPushButton#danger {border-color:#76443D;color:#FFB59C;background:#352B2D;}
QPushButton::menu-indicator {image:none;width:0px;}
QComboBox,QSpinBox,QDoubleSpinBox,QLineEdit,QPlainTextEdit,QTextEdit,QTextBrowser {background:#10151B; color:#DBE6EB; selection-background-color:#366F63; padding:5px 8px; min-height:20px; border:1px solid #303A44; border-radius:6px;}
QPlainTextEdit,QTextEdit {padding:7px; }
QComboBox:hover,QSpinBox:hover,QDoubleSpinBox:hover,QLineEdit:hover,QPlainTextEdit:hover {border:1px solid #465865;}
QComboBox:focus,QSpinBox:focus,QDoubleSpinBox:focus,QLineEdit:focus,QPlainTextEdit:focus {border:1px solid #5DBAA5;}
QComboBox:disabled,QLineEdit:disabled,QSpinBox:disabled,QDoubleSpinBox:disabled {color:#697B86; background:#151B21;}
QComboBox::drop-down {border:none;width:25px;}
QComboBox::down-arrow {image:url(@arrow);width:11px;height:7px;}
QComboBox QAbstractItemView, QMenu {background:#222A33; border:1px solid #3B4753; selection-background-color:#34564F; padding:4px; border-radius:5px;}
QComboBox QAbstractItemView::item,QMenu::item {padding:6px 12px;min-height:19px;}
QMenu::item:selected {background:#32514B;color:#AAFFEB;border-radius:4px;}
QMenu::item:disabled {color:#67747E;}
QMenu::separator {height:1px;background:#3B4650;margin:4px;}
QToolTip {color:#D9E8E9; background:#243039; border:1px solid #415964; padding:6px;}
QScrollArea, QScrollArea>QWidget>QWidget, QScrollArea>QWidget {background:transparent;border:none;}
QScrollBar:vertical {background:transparent;width:7px;margin:0px;}
QScrollBar:horizontal {background:transparent;height:7px;margin:0px;}
QScrollBar::handle {background:#3C4956;border-radius:3px;min-width:25px;min-height:25px;}
QScrollBar::handle:hover {background:#566D78;}
QScrollBar::add-line,QScrollBar::sub-line {width:0px;height:0px;}
QScrollBar::add-page,QScrollBar::sub-page {background:transparent;}
QSlider::groove:horizontal {height:4px;background:#35444F;border-radius:2px;}
QSlider::sub-page:horizontal {background:#5CBAA6;border-radius:2px;}
QSlider::handle:horizontal {background:#91ECD7;width:12px;margin:-4px 0;border-radius:6px;}
QSlider::handle:horizontal:hover {background:white;}
QProgressBar {background:#303B45;border:none;border-radius:3px;min-height:5px;}
QProgressBar::chunk {background:#72DCC2;border-radius:3px;}
QCheckBox {spacing:8px; min-height:23px;}
QCheckBox::indicator {width:14px;height:14px;border:1px solid #45545E;border-radius:4px;background:#0F151C;}
QCheckBox::indicator:checked {border-color:#80DEC7;background:#76DDC1;image:url(@tick);}
QTableWidget,QListWidget {background:#10161D;border:1px solid #303A46;border-radius:7px;gridline-color:#293541;selection-background-color:#25463F;selection-color:#9BF2DC;alternate-background-color:#151C23;}
QListWidget::item {padding:6px; border-bottom:1px solid #202933;}
QListWidget::item:selected {background:#294941;color:#A9F7E4;}
QHeaderView::section,QTableCornerButton::section {background:#212B35;border:none;color:#ABC0CB;padding:6px;}
QTabWidget::pane {border:0;}
QTabBar::tab {background:#1B242E;padding:7px 16px;color:#A2B2BF;border-bottom:2px solid #28353F;}
QTabBar::tab:selected {color:#86E4CA;border-bottom:2px solid #68D9BB;}
QSplitter::handle {background:transparent;}
QMessageBox {background:#181E25;}
"""


def style():
    here = Path(__file__).resolve().parent.as_posix()
    return STYLE.replace("@arrow", f'"{here}/arrow.svg"').replace("@tick", f'"{here}/tick.svg"')


def logo(size=72):
    out = QPixmap(size, size)
    out.fill(Qt.transparent)
    p = QPainter(out)
    p.setRenderHint(QPainter.Antialiasing)
    p.scale(size / 40, size / 40)
    p.setBrush(QColor("#1E403B"))
    p.setPen(QPen(QColor("#366057"), 1))
    p.drawRoundedRect(QRectF(1, 1, 38, 38), 11, 11)
    p.setBrush(Qt.NoBrush)
    for i, col in enumerate(["#52AD99", "#90F0D2"]):
        p.setPen(QPen(QColor(col), 2.4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPolyline(
            QPolygonF(
                [
                    QPointF(7, 13 + 7 * i),
                    QPointF(13, 23 + 7 * i),
                    QPointF(20, 16 + 7 * i),
                    QPointF(27, 23 + 7 * i),
                    QPointF(33, 13 + 7 * i),
                ]
            )
        )
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(GOLD))
    p.drawEllipse(QPointF(20, 9.5), 2.3, 2.3)
    p.end()
    return out


def guarded(fn):
    @wraps(fn)
    def inner(self, *args, **kwargs):
        try:
            return fn(self, *args, **kwargs)
        except Exception as e:
            traceback.print_exc()
            QMessageBox.warning(self, "WorldVerse Studio", str(e)[:1800])

    return inner


def pixmap(im):
    pic = im.convert("RGB")
    return QPixmap.fromImage(
        QImage(pic.tobytes(), pic.width, pic.height, pic.width * 3, QImage.Format_RGB888).copy()
    )


def frame(name="panel"):
    w = QFrame()
    w.setObjectName(name)
    return w


def box(w=None, vertical=True, margins=0, gap=8):
    row = QVBoxLayout(w) if vertical else QHBoxLayout(w)
    row.setContentsMargins(*([margins] * 4 if isinstance(margins, int) else margins))
    row.setSpacing(gap)
    return row


def line():
    l = frame("line")
    l.setFixedHeight(1)
    return l


def label(text="", name="", wrap=False):
    w = QLabel(text)
    w.setTextFormat(Qt.PlainText)
    w.setObjectName(name)
    w.setWordWrap(wrap)
    return w


def flex_text(text="", name=""):
    w = label(text, name)
    w.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
    w.setMinimumWidth(8)
    return w


def button(text, slot=None, kind="", tip=""):
    w = QPushButton(text)
    w.setObjectName(kind)
    w.setCursor(Qt.PointingHandCursor)
    w.setAutoDefault(False)
    if slot:
        w.clicked.connect(lambda _=False: slot())
    if tip:
        w.setToolTip(tip)
    return w


def menu_button(text, items, kind="ghost"):
    w = button(text + "  ∨", kind=kind)
    menu = QMenu(w)
    for item in items:
        if item is None:
            menu.addSeparator()
        else:
            menu.addAction(item[0]).triggered.connect(lambda _=False, cb=item[1]: cb())
    w.setMenu(menu)
    return w


def row(*children, gap=7, stretch=None):
    w = QWidget()
    layout = box(w, False, gap=gap)
    for i, c in enumerate(children):
        if c is None:
            layout.addStretch()
        else:
            layout.addWidget(c, 1 if stretch == i else 0)
    return w


def caption(text, child):
    f = QWidget()
    layout = box(f, gap=5)
    layout.addWidget(label(text, "sub"))
    layout.addWidget(child)
    return f


def scroll(child):
    view = QScrollArea()
    view.setWidgetResizable(True)
    view.setFrameShape(QFrame.NoFrame)
    view.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    view.setWidget(child)
    return view


class IgnoreWheel:
    def wheelEvent(self, e):
        if self.hasFocus():
            super().wheelEvent(e)
        else:
            e.ignore()


class Combo(IgnoreWheel, QComboBox):
    pass


class Float(IgnoreWheel, QDoubleSpinBox):
    pass


class Int(IgnoreWheel, QSpinBox):
    pass


def combo(options, value=None):
    w = Combo()
    w.setFocusPolicy(Qt.StrongFocus)
    w.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    w.setMinimumWidth(55)
    w.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    for k, v in options.items() if isinstance(options, dict) else [(x, str(x)) for x in options]:
        w.addItem(v, k)
    if value is not None:
        choose(w, value)
    return w


def choose(w, val):
    i = w.findData(val)
    if i >= 0:
        w.setCurrentIndex(i)


def spin(lo, hi, default, step=1, digits=0, suffix=""):
    w = Float() if digits else Int()
    if digits:
        w.setDecimals(digits)
    w.setRange(lo, hi)
    w.setValue(default)
    w.setSingleStep(step)
    w.setSuffix(suffix)
    w.setKeyboardTracking(False)
    w.setFocusPolicy(Qt.StrongFocus)
    w.setMinimumWidth(60)
    w.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    w.setAccelerated(True)
    w.setButtonSymbols(QAbstractSpinBox.PlusMinus)
    return w


class Viewer(QWidget):
    selected = Signal(float, float)
    open_image = Signal()

    def __init__(self, small=False):
        super().__init__()
        self.image = None
        self.wipe_image = None
        self.divider = 0.5
        self.drag_wipe = False
        self.small = small
        self.setMinimumSize(72 if small else 230, 60 if small else 150)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.rect_img = QRectF()
        self.clickable = False
        self.fill = small
        self.setCursor(Qt.PointingHandCursor if small else Qt.ArrowCursor)
        self.setMouseTracking(True)

    def set_image(self, im):
        self.wipe_image = None
        self.drag_wipe = False
        self.image = pixmap(im) if isinstance(im, Image.Image) else im
        self.update()

    def set_wipe(self, left, right):
        """Keep the two originals. Dragging repaints without re-reading any PNGs."""
        self.image = pixmap(left)
        self.wipe_image = pixmap(right)
        self.setCursor(Qt.SplitHCursor)
        self.update()

    def move_wipe(self, point):
        fraction = (point.x() - self.rect_img.x()) / max(1, self.rect_img.width())
        self.divider = max(0.0, min(1.0, fraction))
        self.update()

    def draw_wipe(self, p):
        area = self.rect_img
        x = area.left() + area.width() * self.divider
        right = self.wipe_image
        scale = min(area.width() / right.width(), area.height() / right.height())
        rect = QRectF(0, 0, right.width() * scale, right.height() * scale)
        rect.moveCenter(area.center())
        p.save()
        p.setClipRect(QRectF(x, area.top(), area.right() - x, area.height()), Qt.IntersectClip)
        p.fillRect(area, QColor("#0A0E13"))
        p.drawPixmap(rect, right, QRectF(right.rect()))
        p.restore()
        p.save()
        p.setClipRect(area, Qt.IntersectClip)
        top, bottom = QPointF(x, area.top()), QPointF(x, area.bottom())
        p.setPen(QPen(QColor(8, 23, 27, 130), 3.6))
        p.drawLine(top, bottom)
        p.setPen(QPen(QColor("#F5FFFE"), 1.35))
        p.drawLine(top, bottom)
        y = area.center().y()
        p.setBrush(QColor("#142A2B"))
        p.drawEllipse(QPointF(x, y), 12, 12)
        for direction in (-1, 1):
            for dy in (-3, 3):
                p.drawLine(QPointF(x + direction * 3, y + dy), QPointF(x + direction * 6, y))
        p.restore()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        w, h = self.width(), self.height()
        path = QPainterPath()
        path.addRoundedRect(QRectF(0, 0, w, h), 8, 8)
        p.setClipPath(path)
        p.fillRect(self.rect(), QColor("#0A0E13"))
        if self.image:
            scale = (max if self.fill else min)(w / self.image.width(), h / self.image.height())
            iw, ih = scale * self.image.width(), scale * self.image.height()
            self.rect_img = QRectF((w - iw) / 2, (h - ih) / 2, iw, ih)
            p.drawPixmap(self.rect_img, self.image, QRectF(self.image.rect()))
            if self.wipe_image is not None:
                self.draw_wipe(p)
            p.end()
            return
        gradient = QRadialGradient(w * 0.48, h * 0.45, max(w, h) * 0.58)
        gradient.setColorAt(0, QColor("#182C30"))
        gradient.setColorAt(1, QColor("#0D141D"))
        p.fillRect(self.rect(), gradient)
        if self.small:
            p.setPen(QPen(QColor("#4D716E"), 1.3, Qt.DashLine))
            p.drawRoundedRect(QRectF(1.5, 1.5, w - 3, h - 3), 8, 8)
            p.setPen(QColor(MINT))
            p.drawText(self.rect(), Qt.AlignCenter, "＋   添加首图")
        else:
            p.setPen(QPen(QColor(109, 195, 182, 35), 1))
            for i in range(18):
                y = h * 0.65 + i * i * 0.003 * h
                p.drawLine(QPointF(0, y), QPointF(w, y))
            for i in range(-32, 33):
                p.drawLine(QPointF(w * 0.5 + i * 0.024 * w, h * 0.65), QPointF(w * 0.5 + i * 0.18 * w, h))
            for j in range(3):
                p.setPen(QPen(QColor(125, 224, 195, 40 + j * 28), 1.3))
                q = QPainterPath()
                for x in range(-3, w + 4, 3):
                    t = x / w
                    v = (
                        0.59
                        + 0.065 * math.sin(t * 7 + j * 0.8)
                        + 0.045 * math.cos(t * 16 + j)
                        + 0.018 * math.sin(t * 36 + j * 3)
                    )
                    y = h * (v + (j - 1) * 0.05)
                    if x < 0:
                        q.moveTo(x, y)
                    else:
                        q.lineTo(x, y)
                p.drawPath(q)
            y = max(44, h * 0.35)
            p.drawPixmap(int(w / 2 - 22), int(y - 44), 44, 44, logo())
            p.setPen(QColor("#E5F4EF"))
            p.setFont(QFont("Microsoft YaHei UI", 15, QFont.DemiBold))
            p.drawText(QRectF(0, y + 9, w, 34), Qt.AlignCenter, "拖入一张场景图")
            p.setPen(QColor("#A7BDBF"))
            p.setFont(QFont("Microsoft YaHei UI", 9))
            p.drawText(QRectF(0, y + 44, w, 24), Qt.AlignCenter, "或单击打开图片，先预演相机轨迹")
        p.end()

    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton:
            return
        if self.wipe_image is not None and self.rect_img.contains(e.position()):
            self.drag_wipe = True
            self.move_wipe(e.position())
        elif not self.image or self.small:
            self.open_image.emit()
        elif self.clickable and self.rect_img.contains(e.position()):
            self.selected.emit(
                (e.position().x() - self.rect_img.x()) / self.rect_img.width(),
                (e.position().y() - self.rect_img.y()) / self.rect_img.height(),
            )

    def mouseMoveEvent(self, e):
        if self.drag_wipe and e.buttons() & Qt.LeftButton:
            self.move_wipe(e.position())

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton:
            if self.drag_wipe:
                self.move_wipe(e.position())
            self.drag_wipe = False

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.LeftButton and self.wipe_image is not None:
            self.drag_wipe = False
            self.divider = 0.5
            self.update()
        else:
            super().mouseDoubleClickEvent(e)


class Task(QThread):
    """One worker has exclusive use of the GPU. Errors reach the UI without retaining tensor frames."""

    event = Signal(object)
    success = Signal(object)
    failed = Signal(str, str, bool)

    def __init__(self, target, parent=None):
        super().__init__(parent)
        self.target = target
        self.interrupted = threading.Event()

    def check(self):
        if self.interrupted.is_set():
            raise Cancelled("已取消任务，完成的片段会保留在输出目录")

    def run(self):
        try:
            result = self.target(self.event.emit, self.check)
            self.success.emit(result)
        except Cancelled as exc:
            self.failed.emit(str(exc) or "已取消任务", "", True)
        except BaseException as exc:
            details = traceback.format_exc()
            print(details, flush=True)
            self.failed.emit(str(exc) or type(exc).__name__, details, False)
        finally:
            self.target = None
