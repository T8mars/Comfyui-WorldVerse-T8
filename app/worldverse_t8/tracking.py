"""Fit an approximate c2w camera path to an overlapping static shot, locally on CPU.

Each pose is solved against a single depth anchor. Never integrate arbitrary
pairwise translation scales. Reject cuts instead of fabricating intervening poses.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from PIL import Image

from .camera import CameraPath, lens
from .scene import Scene

MAX_TRACK = 160


def _cv():
    try:
        import cv2

        return cv2
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "参考运镜求解需 OpenCV 4.8 或以上。在宿主环境任选一款兼容的 opencv-python 或 opencv-python-headless 即可"
        ) from exc


def read_samples(filename, first=0, stride=1, limit=48, check=lambda: None):
    """Decode a bounded sequence, without changing the material on disk."""
    import av

    if first < 0 or not 1 <= stride <= 10000 or not 2 <= limit <= MAX_TRACK:
        raise ValueError("请检查视频起始帧、间隔和帧数")
    with av.open(filename if hasattr(filename, "read") else str(filename), "r") as container:
        if not container.streams.video:
            raise ValueError("素材中没有视频流")
        for i, f in enumerate(container.decode(video=0)):
            check()
            if i < first or (i - first) % stride:
                continue
            if f.width * f.height > 80_000_000:
                raise ValueError("视频的单帧像素数过大")
            img = f.to_image()
            angle = int(getattr(f, "rotation", 0) or 0) % 360
            if angle in (90, 180, 270):
                img = img.transpose(
                    {
                        90: Image.Transpose.ROTATE_90,
                        180: Image.Transpose.ROTATE_180,
                        270: Image.Transpose.ROTATE_270,
                    }[angle]
                )
            yield img
            if (i - first) // stride + 1 == limit:
                break


def _orthogonal(matrix):
    u, _, vt = np.linalg.svd(matrix)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    return u @ vt


def smooth_poses(poses, radius):
    """Triangular local smoothing, retaining both endpoint poses exactly."""
    result = poses.copy()
    for frame in range(1, len(poses) - 1):
        n = min(frame, len(poses) - frame - 1, radius)
        if n:
            weight = (n + 1 - np.abs(np.arange(-n, n + 1))).astype(float)
            near = poses[frame - n : frame + n + 1]
            m = np.average(near, axis=0, weights=weight)
            result[frame, :3, :3] = _orthogonal(m[:3, :3])
            result[frame, :3, 3] = m[:3, 3]
    return result


def _solve_pose(points, target, camera):
    cv = _cv()
    opts = dict(iterationsCount=200, reprojectionError=3.6, confidence=0.997, flags=cv.SOLVEPNP_EPNP)
    if len(points) < 18:
        raise ValueError("匹配的特征点不足，请缩短区间或减小采样间隔")
    ok, r, t, indices = cv.solvePnPRansac(points, target, camera, None, **opts)
    if not ok or indices is None or len(indices) < max(15, 0.34 * len(points)):
        raise ValueError("无法拟合一致的静态场景，请避开剪辑、快速运动或变焦")
    ids = indices.ravel()
    r, t = cv.solvePnPRefineLM(points[ids], target[ids], camera, None, r, t)
    rotation = cv.Rodrigues(r)[0]
    xyz = points @ rotation.T + t.ravel()
    uv = xyz @ camera.T
    reproj = uv[:, :2] / np.maximum(uv[:, 2:], 1.0e-6)
    residual = np.linalg.norm(reproj - target, axis=1)
    keep = (xyz[:, 2] > 0) & (residual < 4.0)
    if keep.sum() < max(16, 0.35 * len(points)) or not np.isfinite(rotation).all():
        raise ValueError("重投影缺少稳定匹配，请换用纹理丰富的连续片段")
    visible = target[keep]
    area = np.ptp(visible, axis=0) / (2 * camera[:2, 2])
    if np.min(area) < 0.16 or np.prod(area) < 0.09:
        raise ValueError("匹配点集中在局部区域，无法推断可靠的整机运动")
    pose = np.eye(4)
    pose[:3, :3] = rotation.T
    pose[:3, 3] = -rotation.T @ t.ravel()
    if not np.isfinite(pose).all():
        raise ValueError("重投影解算出现无效值")
    return pose, keep, float(np.median(residual[keep]))


def _flow(prev, frame, xy):
    cv = _cv()
    opts = dict(
        winSize=(25, 25), maxLevel=4, criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 24, 0.02)
    )
    forward, good, _ = cv.calcOpticalFlowPyrLK(prev, frame, xy, None, **opts)
    back, valid, _ = cv.calcOpticalFlowPyrLK(frame, prev, forward, None, **opts)
    inside = ((forward >= 2) & (forward < np.array(frame.shape[::-1]) - 2)).all(1)
    keep = (good.ravel() == 1) & (valid.ravel() == 1) & (np.linalg.norm(back - xy, axis=1) < 1.25) & inside
    return forward, keep


def _detect(anchor):
    cv = _cv()
    points = cv.goodFeaturesToTrack(anchor, 1400, 0.008, 5, blockSize=5)
    if points is None or len(points) < 24:
        raise ValueError("首帧缺少稳定角点。请增加画面纹理或换用相邻起始帧")
    return points.reshape(-1, 2)


def _match_descriptors(anchor, current):
    """Reacquire against frame zero when fast moves break optical flow."""
    cv = _cv()
    detector = cv.SIFT_create(nfeatures=1800, contrastThreshold=0.025)
    left, a = detector.detectAndCompute(anchor, None)
    right, b = detector.detectAndCompute(current, None)
    if a is None or b is None or min(len(a), len(b)) < 24:
        raise ValueError("缺少可重定位的首帧特征")
    finder = cv.BFMatcher(cv.NORM_L2)
    pairs = finder.knnMatch(a, b, k=2)
    good = [p for p, q in pairs if p.distance < 0.72 * q.distance]
    if len(good) < 24:
        raise ValueError("与首帧的重叠区域已不足")
    return np.float32([left[p.queryIdx].pt for p in good]), np.float32([right[p.trainIdx].pt for p in good])


def _correspondences(source, depth, camera):
    xy = np.rint(source).astype(np.int32)
    xy = np.clip(xy, 0, np.array(depth.shape[::-1]) - 1)
    z = depth[xy[:, 1], xy[:, 0]]
    homogeneous = np.column_stack((source, np.ones(len(source))))
    return (homogeneous @ np.linalg.inv(camera).T) * z[:, None]


def solve_motion(
    images,
    roots=(),
    *,
    fov=65.0,
    references=1,
    median=3.0,
    strength=0.9,
    smoothing=2,
    field=None,
    prompt="",
    check=lambda: None,
    progress=lambda i: None,
):
    """Solve a short contiguous clip. The returned reference poses stay unsmoothed."""
    from .depth import rgbd_scene

    cv = _cv()
    if not 1 <= references <= 12 or not 0 <= smoothing <= 8:
        raise ValueError("选择 1–12 张参考和 0–8 帧平滑半径")
    poses = []
    records = []
    originals = []
    reacquired = 0
    for i, frame in enumerate(images):
        check()
        if i >= MAX_TRACK:
            raise ValueError(f"本次求解最多 {MAX_TRACK} 帧，请先取一个连续区间")
        if not isinstance(frame, Image.Image) or min(frame.size) < 64:
            raise ValueError("请提供至少 64 像素宽高的连续视频帧")
        if not i:
            input_size = frame.size
        if frame.size != input_size:
            raise ValueError("所有参考帧需要保持相同尺寸")
        if max(frame.size) > 1280:
            scale = 1280.0 / max(frame.size)
            frame = frame.resize(
                tuple(max(1, round(v * scale)) for v in frame.size), Image.Resampling.LANCZOS
            )
        if frame.mode != "RGB":
            frame = frame.convert("RGB")
        if references > 1 or i == 0:
            originals.append(frame)
        if not i:
            s = min(1.0, 768.0 / max(frame.size))
            work = tuple(round(v * s) for v in frame.size)
            if min(work) < 48:
                raise ValueError("长宽比过大，请先裁切到常规画幅")
        gray = cv.resize(np.asarray(frame.convert("L")), work, interpolation=cv.INTER_AREA)
        if not i:
            # Coordinates from OpenCV refer to pixel centers at integer positions.
            camera = lens(*work, fov).astype(np.float64)
            camera[:2, 2] -= 0.5
            origin = prev = gray
            base = tracked = _detect(origin)
            raw = Scene.single(frame, fov, prompt)
            progress(0)
            scene = rgbd_scene(raw, roots, field=field, median=median, strength=strength, check=check)
            depth = cv.resize(scene.depth, work, interpolation=cv.INTER_LINEAR)
            poses.append(np.eye(4))
            continue
        progress(i)
        fallback = False
        try:
            curr, good = _flow(prev, gray, tracked)
            subset = base[good]
            curr = curr[good]
            points = _correspondences(subset, depth, camera)
            pose, keep, err = _solve_pose(points, curr, camera)
        except (ValueError, cv.error):
            check()
            try:
                subset, curr = _match_descriptors(origin, gray)
                points = _correspondences(subset, depth, camera)
                pose, keep, err = _solve_pose(points, curr, camera)
            except (ValueError, cv.error) as exc:
                raise ValueError(f"第 {i + 1} 张采样帧无法与首图对齐，建议只保留前 {i} 帧。{exc}") from exc
            fallback = True
            reacquired += 1
        move = np.linalg.norm(pose[:3, 3] - poses[-1][:3, 3]) / median
        angle = np.degrees(
            np.arccos(np.clip((np.trace(poses[-1][:3, :3].T @ pose[:3, :3]) - 1.0) / 2, -1, 1))
        )
        if move > 0.45 or angle > 32:
            raise ValueError(f"第 {i + 1} 张采样帧机位跳变过大，请缩短间隔，避开剪辑或强烈运动")
        records.append(
            dict(
                index=i,
                inliers=int(keep.sum()),
                matched=len(keep),
                error_px=round(err, 3),
                reacquired=fallback,
            )
        )
        # Keep good round trips even if depth near an edge caused a temporary rejection.
        base, tracked = subset, curr
        prev = gray
        poses.append(pose)
    if len(poses) < 2:
        raise ValueError("需要至少两帧，请检查起始帧和间隔")
    if len(poses) < references:
        raise ValueError("参考图数大于实际可用视频帧数，请减少参考数")
    poses = np.array(poses)
    indices = np.linspace(0, len(poses) - 1, references).round().astype(int)
    intr = np.repeat(raw.intrinsics, len(poses), axis=0)
    path = CameraPath(smooth_poses(poses, smoothing), intr, "参考运镜")
    if references == 1:
        source = replace(scene, original_path=path)
    else:
        source = Scene(
            tuple(originals[i] for i in indices),
            poses[indices],
            intr[indices],
            prompt=prompt,
            original_path=path,
        )
    report = dict(
        method="RGB-D PnP",
        size=list(input_size),
        tracking_size=list(work),
        frames=len(poses),
        reference_frames=indices.tolist(),
        fov=float(fov),
        median_depth=float(median),
        strength=float(strength),
        smooth_radius=smoothing,
        min_inliers=min(r["inliers"] for r in records),
        median_error_px=round(float(np.median([r["error_px"] for r in records])), 3),
        max_frame_median_px=max(r["error_px"] for r in records),
        reacquisitions=reacquired,
        details=records,
        trajectory=path.fingerprint,
    )
    return source, report


def transfer(source_path, target, scale=1.0, frames=0):
    """Rebase the relative camera motion to the destination without changing its lens."""
    path = source_path.rebase(target.poses[target.anchor], target.intrinsics[target.anchor], scale)
    if frames and frames != len(path):
        path = path.retime(frames)
    target.validate_path(path)
    return path
