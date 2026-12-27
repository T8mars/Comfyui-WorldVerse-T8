"""Camera diagrams, composition guides and view coverage. These never invoke the model."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageOps, ImageFont

from .camera import crop_transform

MINT = "#65E0C3"
GOLD = "#FFBF77"
DIM = "#526577"
FG = "#DCE6EC"
BG = "#101720"


def _text(draw, position, label, color=FG):
    draw.text(position, label, fill=color, font=ImageFont.load_default(size=13))


def motion_plot(path, index=None, width=600, height=300, *, relative=False):
    w, h = int(width), int(height)
    image = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(image)
    index = len(path) - 1 if index is None else min(len(path) - 1, max(0, int(index)))
    poses = np.linalg.inv(path.poses[0].astype(float)) @ path.poses
    points = poses[:, :3, 3]
    # Use elevation when the vertical excursion dominates horizontal motion.
    vert = np.ptp(points[:, 1]) > max(np.ptp(points[:, 2]), np.ptp(points[:, 0]))
    axes = [0, 1 if vert else 2]
    direction = poses[:, axes, 2]
    coords = points[:, axes].copy()
    if not vert:
        coords[:, 1] *= -1
        direction[:, 1] *= -1
    y0 = h - 62
    for x in range(0, w, 28):
        d.line((x, 0, x, y0), fill="#1B2834")
    for y in range(0, y0, 28):
        d.line((0, y, w, y), fill="#1B2834")
    scale = min((w - 110) / max(1e-6, np.ptp(coords[:, 0])), (y0 - 82) / max(1e-6, np.ptp(coords[:, 1])))
    mid = (coords.min(axis=0) + coords.max(axis=0)) * 0.5
    coords = (coords - mid) * scale + [w / 2, y0 / 2]
    pts = list(map(tuple, coords))
    if len(pts) > 1:
        d.line(pts, fill=DIM, width=3, joint="curve")
        if index:
            d.line(pts[: index + 1], fill=MINT, width=3, joint="curve")
    for i in sorted(set([0, index, len(path) - 1])):
        x, y = pts[i]
        color = GOLD if i == index else (MINT if i == 0 else FG)
        d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)
        if i == index or i == 0:
            ux, uy = direction[i]
            intr = path.intrinsics[i]
            half_angle = np.arctan2(intr[0, 2], intr[0, 0])
            for angle in (-half_angle, half_angle):
                c, s = np.cos(angle), np.sin(angle)
                d.line((x, y, x + 26 * (ux * c - uy * s), y + 26 * (ux * s + uy * c)), fill=color, width=1)
            d.line((x, y, x + 21 * ux, y + 21 * uy), fill=color, width=2)
    _text(d, (12, 8), "FRONT  /  X Y" if vert else "TOP  /  X Z", DIM)
    _text(d, (w - 107, 8), f"{index + 1:04d} / {len(path):04d}", GOLD)
    d.line((0, y0, w, y0), fill="#2B3A49")
    speeds = np.linalg.norm(np.diff(points, axis=0), axis=1)
    delta = np.diff(poses[:, :3, 2], axis=0)
    angles = np.linalg.norm(delta, axis=1)
    for seq, color in ((angles, GOLD), (speeds, MINT)):
        if len(seq) > 1:
            level = seq / max(1e-7, float(seq.max()))
            d.line(
                [(10 + (w - 20) * j / (len(level) - 1), h - 8 - 31 * v) for j, v in enumerate(level)],
                fill=color,
                width=2,
            )
    mark = 10 + (w - 20) * index / max(1, len(path) - 1)
    d.line((mark, y0 + 23, mark, h - 4), fill=FG)
    _text(d, (10, y0 + 4), "MOVE", MINT)
    _text(d, (68, y0 + 4), "TURN", GOLD)
    return image


def composition(img, target, *, subject=None, safe=True):
    resized, box, _ = crop_transform(img.size, target)
    out = img.resize(resized, Image.Resampling.LANCZOS).crop(box)
    d = ImageDraw.Draw(out, "RGBA")
    w, h = out.size
    if safe:
        for t in (1 / 3, 2 / 3):
            d.line((t * w, 0, t * w, h), fill=(243, 249, 247, 90))
            d.line((0, t * h, w, t * h), fill=(243, 249, 247, 90))
        d.rectangle((w * 0.05, h * 0.05, w * 0.95, h * 0.95), outline=(255, 255, 255, 100))
    if subject is not None:
        x = subject[0] * resized[0] - box[0]
        y = subject[1] * resized[1] - box[1]
        r = max(5, min(w, h) // 38)
        d.ellipse((x - r, y - r, x + r, y + r), outline=GOLD, width=2)
        d.ellipse((x - 2, y - 2, x + 2, y + 2), fill=GOLD)
    return out


def path_board(scene, path, size, index=0):
    photo = composition(scene.image, size)
    width = 512
    height = max(240, min(480, round(photo.height * width / photo.width)))
    board = Image.new("RGB", (width * 2 + 4, height), BG)
    board.paste(ImageOps.pad(photo, (width, height), color=BG))
    board.paste(motion_plot(path, index, width, height), (width + 4, 0))
    return board


def coverage_image(render, mask=None):
    rgb = render[:, :, :3].astype(np.float32)
    alpha = np.where(render[:, :, 3] > 0, render[:, :, 4], 0.0)
    weight = np.clip(1 - alpha, 0, 1)[:, :, None]
    overlay = rgb * (1 - weight * 0.66) + np.array([1, 0.27, 0.12]) * weight * 0.66
    if mask is not None:
        overlay = np.where(mask.astype(bool), 0.62 * overlay + 0.38 * np.array([0.16, 1, 0.70]), overlay)
    return Image.fromarray(np.clip(overlay * 255, 0, 255).astype(np.uint8))
