"""OpenCV camera-to-world paths. Translation and subject distance use scene units."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from .common import identity, read_json, write_json

PRESETS = {
    "push": "推近",
    "pull": "拉远",
    "truck_right": "向右横移",
    "truck_left": "向左横移",
    "rise": "升起",
    "drop": "下降",
    "pan_right": "右摇",
    "pan_left": "左摇",
    "tilt_up": "上摇",
    "tilt_down": "下摇",
    "orbit_right": "右弧绕",
    "orbit_left": "左弧绕",
    "return": "推近再回望",
    "arc_return": "弧绕后回位",
    "still": "固定机位",
    "keyframes": "自定义关键帧",
}
EASINGS = {"smooth": "缓入缓出", "linear": "匀速", "ease_in": "缓入", "ease_out": "缓出", "sine": "正弦"}
MAX_FRAMES = 12000
DEFAULT_KEYS = [
    {"t": 0.0},
    {"t": 0.55, "x": 0.11, "up": 0.025, "z": 0.05, "yaw": -5},
    {"t": 1.0, "x": 0.15, "z": 0.11, "yaw": -7},
]


def lens(width, height, fov=65):
    if not 5 <= fov <= 160 or min(width, height) < 16:
        raise ValueError("水平视场角应为 5–160°，素材边长至少 16 像素")
    f = width / (2 * math.tan(math.radians(fov / 2)))
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], np.float32)


def size_ok(w, h, original):
    if min(w, h) <= 0 or w % 16 or h % 16:
        raise ValueError("输出宽高必须为 16 的正整数倍")
    if w > original[0] or h > original[1]:
        raise ValueError(f"输出 {w}×{h} 超过素材 {original[0]}×{original[1]}，请降低分辨率")
    return int(w), int(h)


def fit_size(original, long_edge=832, ratio=None):
    w, h = original
    ratio = ratio or w / h
    if min(w, h) < 16 or not 0.05 < ratio < 20 or long_edge < 16:
        raise ValueError("画幅或素材尺寸无效")
    x = min(w, h * ratio, long_edge, long_edge * ratio)
    y = x / ratio
    return (max(16, min(round(x / 16), w // 16) * 16), max(16, min(round(y / 16), h // 16) * 16))


def crop_transform(original, target):
    w, h = original
    ow, oh = size_ok(*target, original)
    scale = max(ow / w, oh / h)
    rw, rh = max(round(w * scale), ow), max(round(h * scale), oh)
    x, y = (rw - ow) // 2, (rh - oh) // 2
    return (
        (rw, rh),
        (x, y, x + ow, y + oh),
        np.array([[rw / w, 0, -x], [0, rh / h, -y], [0, 0, 1]], np.float32),
    )


def validate(poses, intrinsics):
    poses = np.asarray(poses, dtype=np.float64)
    k = np.asarray(intrinsics, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not 1 <= len(poses) <= MAX_FRAMES:
        raise ValueError("相机位姿必须为非空的 N×4×4 数组")
    if k.shape != (len(poses), 3, 3) or not np.isfinite(poses).all() or not np.isfinite(k).all():
        raise ValueError("相机内参数量、尺寸或数值无效")
    r = poses[:, :3, :3]
    if (
        not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-6, rtol=0)
        or not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-6, rtol=0)
        or not np.allclose(np.linalg.det(r), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError("相机必须为右手系刚体位姿，请检查坐标转换、旋转或缩放")
    if np.any(k[:, 2] != [0, 0, 1]) or np.any(k[:, [0, 1], [1, 0]] != 0) or np.any(k[:, [0, 1], [0, 1]] <= 0):
        raise ValueError("相机内参需要正焦距且不能有斜切")


def ease(t, kind):
    if kind == "linear":
        return t
    if kind == "smooth":
        return t * t * (3 - 2 * t)
    if kind == "ease_in":
        return t * t
    if kind == "ease_out":
        return t * (2 - t)
    if kind == "sine":
        return (1 - np.cos(np.pi * t)) / 2
    raise ValueError(f"未知速度曲线 {kind}")


def rotation(yaw=0, pitch=0, roll=0):
    """Positive angles look right, up, and roll the camera clockwise."""
    y, p, r = np.radians([yaw, pitch, roll])
    sy, sp, sr = np.sin([y, p, r])
    cy, cp, cr = np.cos([y, p, r])
    return (
        np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        @ np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        @ np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    )


def _quat(m):
    # Use the largest quaternion component as pivot, including near 180 degrees.
    diag = np.diag(m)
    choices = np.r_[1 + np.trace(m), 1 + 2 * diag - np.trace(m)]
    i = int(choices.argmax())
    a = np.zeros(4)
    a[i] = 0.5 * math.sqrt(choices[i])
    v = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]])
    if i == 0:
        a[1:] = v / (4 * a[0])
    else:
        axis = i - 1
        a[0] = v[axis] / (4 * a[i])
        for j in range(3):
            if j != axis:
                a[j + 1] = (m[axis, j] + m[j, axis]) / (4 * a[i])
    return a / np.linalg.norm(a)


def slerp(a, b, t):
    p, q = _quat(a), _quat(b)
    dot = p @ q
    if dot < 0:
        q, dot = -q, -dot
    if dot > 0.9995:
        v = p + (q - p) * t
    else:
        theta = math.acos(dot)
        v = p * math.sin((1 - t) * theta) + q * math.sin(t * theta)
    w, x, y, z = v / np.linalg.norm(v)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


@dataclass(frozen=True, eq=False)
class CameraPath:
    poses: np.ndarray
    intrinsics: np.ndarray
    title: str = "镜头"

    def __post_init__(self):
        for attr in ("poses", "intrinsics"):
            arr = np.array(getattr(self, attr), dtype=np.float32, order="C", copy=True)
            arr.flags.writeable = False
            object.__setattr__(self, attr, arr)
        validate(self.poses, self.intrinsics)

    def __len__(self):
        return len(self.poses)

    @property
    def fingerprint(self):
        return identity(self.poses.tobytes(), self.intrinsics.tobytes())

    def prefix(self, count):
        if not 1 <= count <= len(self):
            raise ValueError("预览帧数超出相机范围")
        return CameraPath(self.poses[:count], self.intrinsics[:count], self.title)

    def retime(self, count, easing="linear"):
        if not 1 <= count <= MAX_FRAMES:
            raise ValueError("相机采样帧数无效")
        if count == len(self) and easing == "linear":
            return self
        t = ease(np.linspace(0.0, 1.0, int(count)), easing) * (len(self) - 1)
        left = t.astype(int)
        right = np.minimum(left + 1, len(self) - 1)
        s = (t - left)[:, None, None]
        out = self.poses[left] * (1 - s) + self.poses[right] * s
        for j, (a, b) in enumerate(zip(left, right)):
            out[j, :3, :3] = slerp(self.poses[a, :3, :3], self.poses[b, :3, :3], t[j] - a)
        intr = self.intrinsics[left] * (1 - s) + self.intrinsics[right] * s
        out[0], intr[0] = self.poses[0], self.intrinsics[0]
        return CameraPath(out, intr, self.title)

    def metrics(self, divisor=1.0):
        center = self.poses[:, :3, 3].astype(float)
        rot = self.poses[:, :3, :3].astype(float)
        speeds = np.linalg.norm(np.diff(center, axis=0), axis=1) / divisor

        def angle(a, b):
            relative = a.swapaxes(-2, -1) @ b
            return np.rad2deg(np.arccos(np.clip((np.trace(relative, axis1=-1, axis2=-2) - 1) / 2, -1, 1)))

        turns = angle(rot[1:], rot[:-1])
        warns = []
        if speeds.max(initial=0) > 0.05:
            warns.append("单帧位移较大，建议减小幅度或增加帧数")
        if turns.max(initial=0) > 3.5:
            warns.append("有急转，可能出现遮挡漂移")
        if (
            np.max(np.linalg.norm(center - center[0], axis=1)) / divisor > 0.5
            or angle(rot, rot[0]).max() > 30
        ):
            warns.append("大范围探索建议增加标定参考或几何引导")
        return {
            "distance": float(speeds.sum()),
            "peak_speed": float(speeds.max(initial=0)),
            "peak_turn": float(turns.max(initial=0)),
            "loop_gap": float(np.linalg.norm(center[-1] - center[0]) / divisor),
            "loop_degrees": float(angle(rot[-1], rot[0])),
            "warnings": warns,
        }

    def save(self, path):
        return write_json(
            path,
            {
                "format": "worldverse.camera/1",
                "coordinates": "opencv_c2w",
                "title": self.title,
                "poses": self.poses.tolist(),
                "intrinsics": self.intrinsics.tolist(),
            },
        )

    @classmethod
    def load(cls, path):
        obj = read_json(Path(path), mb=32)
        if obj.get("format") != "worldverse.camera/1" or obj.get("coordinates") != "opencv_c2w":
            raise ValueError("仅接受本工具导出的 OpenCV 轨迹")
        return cls(obj["poses"], obj["intrinsics"], obj.get("title", "轨迹"))

    def rebase(self, first, k, scale=1):
        if not 0 < scale <= 10000:
            raise ValueError("相机比例无效")
        local = np.linalg.inv(self.poses[0].astype(float)) @ self.poses
        local[:, :3, 3] *= scale
        cameras = first @ local
        intr = k @ np.linalg.inv(self.intrinsics[0].astype(float)) @ self.intrinsics
        intr[:, 0, 1] = intr[:, 1, 0] = 0
        intr[:, 2, :] = [0, 0, 1]
        cameras[0], intr[0] = first, k
        return CameraPath(cameras, intr, self.title)

    def append(self, tail, hold=0, scale=1.0):
        """Attach a local motion at the exact end pose, without duplicating its first frame."""
        if not isinstance(tail, CameraPath) or len(tail) < 2:
            raise ValueError("接续轨迹至少需要 2 帧，首帧用于对齐机位")
        if type(hold) != int or hold < 0 or len(self) + len(tail) - 1 + hold > MAX_FRAMES:
            raise ValueError(f"停留帧数无效或合并后超出 {MAX_FRAMES} 帧")
        aligned = tail.rebase(self.poses[-1], self.intrinsics[-1], scale)

        def join(a, b):
            return np.concatenate((a, np.repeat(a[-1:], hold, axis=0), b[1:]), axis=0)

        return CameraPath(
            join(self.poses, aligned.poses),
            join(self.intrinsics, aligned.intrinsics),
            self.title + " · " + tail.title,
        )


def _key_path(t, keys, curve):
    if not isinstance(keys, list) or not 2 <= len(keys) <= 2000:
        raise ValueError("关键帧至少两行，最多 2000 行")
    times = np.array([float(row["t"]) for row in keys])
    values = np.array(
        [[float(row.get(key, 0)) for key in ("x", "up", "z", "yaw", "pitch", "roll")] for row in keys]
    )
    if not np.isfinite(values).all() or not np.isfinite(times).all():
        raise ValueError("关键帧含有无效数字")
    if times[0] != 0 or times[-1] != 1 or not np.all(np.diff(times) > 0) or np.any(values[0] != 0):
        raise ValueError("时间 t 必须从 0 严格递增到 1，第一行各项位移和旋转必须为 0")
    xyz = values[:, :3] * [1, -1, 1]
    rotations = [rotation(*row[3:]) for row in values]
    out = np.tile(np.eye(4), (len(t), 1, 1))
    for j, f in enumerate(t):
        i = max(0, int(np.searchsorted(times, f)) - 1)
        u = ease((f - times[i]) / (times[i + 1] - times[i]), curve)
        out[j, :3, 3] = xyz[i] * (1 - u) + xyz[i + 1] * u
        out[j, :3, :3] = slerp(rotations[i], rotations[i + 1], u)
    return out


def make_path(
    first,
    intrinsics,
    original,
    preset="push",
    frames=32,
    distance=0.65,
    degrees=9.0,
    easing="smooth",
    subject=(0.5, 0.5),
    focus=1.0,
    keys=None,
    scale=1.0,
):
    """Build a local move in the anchor coordinate system, preserving target 0."""
    if not (1 <= frames <= MAX_FRAMES and int(frames) == frames):
        raise ValueError(f"帧数应为 1–{MAX_FRAMES} 的整数")
    if (
        preset not in PRESETS
        or not 0 <= distance <= 100
        or not 0 <= degrees <= 360
        or not 0.001 <= focus <= 10000
        or not 0 < scale <= 10000
        or len(subject) != 2
        or any(not 0 <= p <= 1 for p in subject)
    ):
        raise ValueError("运镜预设、幅度、焦点或尺度无效")
    count = int(frames)
    t = np.linspace(0.0, 1.0, count)
    if preset in ("return", "arc_return"):
        t = 1 - np.abs(1 - 2 * t)
    u = ease(t, easing)
    local = np.tile(np.eye(4), (count, 1, 1))
    moves = {
        "push": (0, 0, 1),
        "pull": (0, 0, -1),
        "truck_right": (1, 0, 0),
        "truck_left": (-1, 0, 0),
        "rise": (0, -1, 0),
        "drop": (0, 1, 0),
        "return": (0, 0, 1),
        "still": (0, 0, 0),
    }
    if preset in moves:
        local[:, :3, 3] = (u * distance)[:, None] * moves[preset]
    elif preset == "keyframes":
        local = _key_path(t, DEFAULT_KEYS if keys is None else keys, easing)
    else:
        w, h = original
        ray = np.linalg.solve(intrinsics, [subject[0] * w, subject[1] * h, 1.0]) * focus
        for j, f in enumerate(u):
            a = degrees * f
            if preset.startswith("tilt"):
                r = rotation(pitch=a if preset == "tilt_up" else -a)
            elif preset.startswith("pan"):
                r = rotation(yaw=a if preset == "pan_right" else -a)
            else:
                r = rotation(yaw=a if preset == "orbit_left" else -a)
                local[j, :3, 3] = ray - r @ ray
            local[j, :3, :3] = r
    local[:, :3, 3] *= scale
    out = first.astype(float) @ local
    out[0] = first
    return CameraPath(out, np.tile(intrinsics, (count, 1, 1)), PRESETS[preset])
