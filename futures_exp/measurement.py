"""Common, model-blind RGB measurements. Coordinates increase right and down.

This lightweight tracker targets compact, contrasting objects. A missed observation
is never a negative collision label. Inspect the blinded overlays before inference.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class _Blob:
    xy: np.ndarray
    radius: float
    color: np.ndarray
    confidence: float


def _candidates(rgb, gray) -> list[_Blob]:
    """Find compact silhouettes using both edges and colour (including at a floor)."""
    h, w = gray.shape
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 40, 110)
    saturation = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1]
    masks = [cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))]
    for channel in (saturation, gray):
        _, mask = cv2.threshold(channel, 0, 255, cv2.THRESH_OTSU)
        masks.append(mask)
    found: list[_Blob] = []
    for mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, bw, bh = cv2.boundingRect(contour)
            if (
                min(x, y, w - x - bw, h - y - bh) < 1
                or min(bw, bh) < max(5, min(w, h) * 0.015)
                or max(bw, bh) > 0.42 * min(w, h)
                or min(bw, bh) / max(bw, bh) < 0.55
            ):
                continue
            area = cv2.contourArea(contour)
            roundness = 4 * np.pi * area / cv2.arcLength(contour, True) ** 2
            if roundness < 0.52:
                continue
            xy = np.array([x + (bw - 1) / 2, y + (bh - 1) / 2])
            r = (bw + bh - 2) / 4
            inner = rgb[y + bh // 4 : y + bh - bh // 4, x + bw // 4 : x + bw - bw // 4]
            outside = rgb[max(0, y - 3) : y + bh + 3, max(0, x - 3) : x + bw + 3]
            rim = np.vstack((outside[0], outside[-1], outside[:, 0], outside[:, -1]))
            color = np.median(inner.reshape(-1, 3), axis=0)
            contrast = float(np.linalg.norm(color - np.median(rim, axis=0)))
            score = min(1.0, contrast / 60) * roundness * min(bw, bh) / max(bw, bh)
            if score > 0.1:
                found.append(_Blob(xy, r, color, float(score)))
    unique: list[_Blob] = []
    for blob in sorted(found, key=lambda b: b.confidence, reverse=True):
        if all(
            np.linalg.norm(blob.xy - other.xy) > max(blob.radius, other.radius) for other in unique
        ):
            unique.append(blob)
    return unique


def _red_ball(rgb) -> list[_Blob]:
    """Find the dominant red silhouette in the single-ball contrast protocol."""
    h, w = rgb.shape[:2]
    red = cv2.subtract(rgb[:, :, 0], np.maximum(rgb[:, :, 1], rgb[:, :, 2]))
    level = max(32, 0.28 * float(red.max()))
    mask = cv2.morphologyEx(
        (red >= level).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
    )
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    ranked = sorted(contours, key=cv2.contourArea, reverse=True)
    contour = ranked[0]
    area = cv2.contourArea(contour)
    x, y, bw, bh = cv2.boundingRect(contour)
    if (
        min(x, y, w - x - bw, h - y - bh) < 1
        or min(bw, bh) < max(6, min(w, h) * 0.035)
        or area < 0.45 * bw * bh
        or (len(ranked) > 1 and cv2.contourArea(ranked[1]) > 0.4 * area)
    ):
        return []
    moments = cv2.moments(contour)
    xy = np.array([moments["m10"], moments["m01"]]) / moments["m00"]
    radius = (bw + bh) / 4
    score = min(1, area / (np.pi * radius**2)) * min(bw, bh) / max(bw, bh)
    center = rgb[y + bh // 4 : y + bh - bh // 4, x + bw // 4 : x + bw - bw // 4]
    color = np.median(center.reshape(-1, 3), axis=0)
    return [_Blob(xy, radius, color, float(score))]


def _track(frames, gray, count, threshold, red_ball) -> tuple[np.ndarray, ...]:
    """Associate by predicted location, size and colour. Gaps break trajectories."""
    n, h, w = gray.shape
    tracks = np.full((count, n, 2), np.nan)
    radii = np.full((count, n), np.nan)
    masks = np.full(gray.shape, 255, np.uint8)
    confidence = np.zeros((count, n))
    original: list[_Blob] = []
    for i, (rgb, mono) in enumerate(zip(frames, gray)):
        blobs = _red_ball(rgb) if red_ball else _candidates(rgb, mono)
        new = i == 0 or (red_ball and not np.isfinite(tracks[0, i - 1]).all())
        if new:
            original = sorted(blobs[:count], key=lambda b: b.xy[0])
        for k, first in enumerate(original):
            if new:
                target, score = first, first.confidence
            else:
                prev = tracks[k, i - 1]
                if not np.isfinite(prev).all() or not blobs:
                    continue
                predicted = prev
                if i > 1 and np.isfinite(tracks[k, i - 2]).all():
                    predicted = 2 * prev - tracks[k, i - 2]
                scores = []
                for b in blobs:
                    distance = np.linalg.norm(predicted - b.xy) / max(
                        first.radius * 2, min(h, w) * 0.08
                    )
                    if red_ball:
                        # The colour mask already enforces target identity. Allow
                        # gradual scale changes, but reject abrupt size jumps.
                        mismatch = abs(np.log(b.radius / radii[k, i - 1]))
                    else:
                        mismatch = np.linalg.norm(first.color - b.color) / 130 + abs(
                            np.log(b.radius / first.radius)
                        )
                    scores.append(b.confidence * np.exp(-0.5 * distance**2 - mismatch))
                j = int(np.argmax(scores))
                target, score = blobs[j], scores[j]
                if score >= threshold:
                    blobs.pop(j)
            if score < threshold:
                continue
            tracks[k, i] = target.xy
            radii[k, i] = target.radius
            confidence[k, i] = score
            margin = (1.3 if red_ball else 1.6) * target.radius + 3
            cv2.circle(masks[i], tuple(np.rint(target.xy).astype(int)), int(margin), 0, -1)
    return tracks, radii, masks, confidence


def _camera(gray, masks, min_points, check_spread):
    """Accumulate background similarities within each uninterrupted segment."""
    transforms = [np.eye(3)]
    breaks = []
    counts, fractions = [], []
    for prev, curr, mask0, mask1 in zip(gray, gray[1:], masks, masks[1:]):
        p = cv2.goodFeaturesToTrack(prev, 180, 0.005 if check_spread else 0.015, 5, mask=mask0)
        affine, nin, n = None, 0, 0
        if p is not None and len(p) >= min_points:
            q, status, _ = cv2.calcOpticalFlowPyrLK(
                prev, curr, p, None, winSize=(11, 11), maxLevel=2
            )
            x, y = np.rint(q[:, 0]).astype(int).T
            h, w = prev.shape
            valid = (status[:, 0] == 1) & (x >= 0) & (y >= 0) & (x < w) & (y < h)
            valid[valid] &= mask1[y[valid], x[valid]] > 0
            if check_spread:
                back, ok, _ = cv2.calcOpticalFlowPyrLK(
                    curr, prev, q, None, winSize=(11, 11), maxLevel=2
                )
                valid &= (ok[:, 0] == 1) & (np.linalg.norm(back - p, axis=2)[:, 0] <= 1.0)
            n = int(valid.sum())
            if n >= min_points:
                affine, inliers = cv2.estimateAffinePartial2D(
                    p[valid], q[valid], method=cv2.RANSAC, ransacReprojThreshold=1.5
                )
                if affine is not None:
                    nin = int(inliers.sum())
                    if check_spread and nin >= min_points:
                        points = p[valid][inliers[:, 0] > 0, 0]
                        if np.any(np.ptp(points, axis=0) < 0.2 * np.array([w, h])):
                            affine = None
        counts.append(nin)
        fractions.append(nin / n if n else 0.0)
        if (
            affine is None
            or nin < min_points
            or fractions[-1] < 0.6
            or not 0.7 < np.linalg.det(affine[:, :2]) < 1.4
        ):
            breaks.append(len(transforms))
            if not check_spread:
                break
            transforms.append(np.eye(3))
        else:
            transforms.append(np.vstack((affine, (0.0, 0.0, 1.0))) @ transforms[-1])
    return np.array(transforms), counts, fractions, breaks


def _appearance(gray, masks):
    """Luminance and DFT energy above 1/4 cycle/pixel, excluding DC and mask edges."""
    h, w = gray.shape[1:]
    high = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)) >= 0.25
    window = np.outer(np.hanning(h), np.hanning(w))
    ratios, levels = [], []
    for frame, mask in zip(gray, masks):
        visible = mask > 0
        if not visible.any():
            return None, None
        mean = frame[visible].mean()
        levels.append(mean / 255)
        # Taper the transition at the boundary of the foreground exclusion.
        taper = np.minimum(cv2.distanceTransform(mask, cv2.DIST_L2, 3) / 4, 1.0)
        power = abs(np.fft.fft2((frame - mean) * window * taper)) ** 2
        power[0, 0] = 0
        if power.sum() > 0:
            ratios.append(power[high].sum() / power.sum())
    return np.mean(levels), (np.mean(ratios) if ratios else None)


def _contact_frame(condition, xy, corrected, radii, gray, tolerance, floor):
    """First observed contact, or an explicit reason when the support is unknown."""
    if condition.startswith("C"):
        gap = np.linalg.norm(xy[0] - xy[1], axis=1) - radii.sum(axis=0)
        candidates = np.flatnonzero(gap <= tolerance)
        return (int(candidates[0]), "") if candidates.size else (None, "no_contact")
    if floor is not None:
        candidates = np.flatnonzero(xy[0, :, 1] + radii[0] >= floor - tolerance)
        return (int(candidates[0]), "") if candidates.size else (None, "no_contact")
    # For uncalibrated video require both a stop/reversal and a visible line
    # extending beyond the silhouette. A truncated fall is not a negative label.
    wall = condition == "B03"
    axis = 0 if wall else 1
    sign = -1 if wall and np.median(np.diff(corrected[:4, 0])) < 0 else 1
    position = sign * corrected[:, axis]
    for i in range(2, len(position) - 2):
        if (
            position[i] - position[i - 2] <= tolerance
            or max(position[i + 1 : i + 3]) > position[i] + 0.5
        ):
            continue
        edges = cv2.Canny(gray[i], 30, 90)
        lines = cv2.HoughLinesP(
            edges,
            1,
            np.pi / 180,
            threshold=10,
            minLineLength=max(10, 3 * radii[0, i]),
            maxLineGap=6,
        )
        if lines is None:
            continue
        for a, b, c, d in lines[:, 0].astype(float):
            line = np.array([c - a, d - b])
            normal = np.array([-line[1], line[0]]) / np.linalg.norm(line)
            if abs(normal[axis]) < 0.65:
                continue
            normal *= np.sign(normal[axis]) * sign
            offset = np.array([a, b]) - xy[0, i]
            projection = -offset @ line / (line @ line)
            if -0.25 <= projection <= 1.25 and abs(offset @ normal - radii[0, i]) <= tolerance + 1:
                return i, ""
    return None, "contact_unconfirmed"


def measure(frames, fps, condition_id, *, settings=None):
    """Return one row per factor and JSON-compatible diagnostics, without model identity."""
    if (
        frames.dtype != np.uint8
        or frames.ndim != 4
        or frames.shape[-1] != 3
        or len(frames) < 2
        or min(frames.shape[1:3]) < 8
        or not np.isfinite(fps)
        or fps <= 0
    ):
        raise ValueError("Expected uint8 RGB video [T>=2,H>=8,W>=8,3] and positive fps")
    cfg = {
        "min_frames": 5,
        "min_confidence": 0.30,
        "contact_px": 1.5,
        "cut_threshold": 0.35,
        "min_bg_points": 6,
        "initial_frames": 5,
        "known_static_camera": False,
        "red_ball": False,
        "floor_y_px": None,
    }
    if unknown := set(settings or {}) - cfg.keys():
        raise ValueError(f"Unknown measurement settings {sorted(unknown)}")
    cfg.update(settings or {})
    if (
        cfg["min_frames"] < 3
        or cfg["initial_frames"] < 2
        or not 0 < cfg["min_confidence"] <= 1
        or cfg["contact_px"] < 0
        or cfg["min_bg_points"] < 3
        or not 0 < cfg["cut_threshold"] <= 1
    ):
        raise ValueError("Invalid measurement settings")
    n, h, w, _ = frames.shape
    gray = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames])
    # One common sample window even when tracking fails.
    sample = np.linspace(0, n - 1, min(8, n), dtype=int)
    motion = np.abs(np.diff(gray.astype(np.int16), axis=0)).mean(axis=(1, 2)) / 255
    cut = bool(motion.max() > cfg["cut_threshold"])
    frozen = bool(motion.max() == 0)
    multi = condition_id.startswith("C")
    if cfg["red_ball"] and multi:
        raise ValueError("red_ball requires a single object")
    tracks, radii, masks, confidence = _track(
        frames, gray, 2 if multi else 1, cfg["min_confidence"], cfg["red_ball"]
    )
    transforms, counts, fractions, breaks = _camera(
        gray, masks, cfg["min_bg_points"], cfg["red_ball"]
    )
    prefix_end = breaks[0] if breaks else n
    flags = []
    if cut:
        flags.append("cut")
    if frozen:
        flags.append("frozen")
    if not np.isfinite(tracks).all():
        flags.append("track_lost_or_occluded")
    if breaks:
        flags.append("insufficient_background")
    if n < cfg["min_frames"]:
        flags.append("too_short")
    diagnostics = {
        "trajectory": [p.tolist() if np.isfinite(p).all() else None for p in tracks[0]],
        "confidence": confidence[0].tolist(),
        "bg_points": counts,
        "bg_inlier_fraction": fractions,
        "bg_breaks": breaks,
        "flags": flags,
        "broken": cut or frozen,
        "rgb_thumbnail": np.mean(
            [cv2.resize(frames[i], (4, 4), interpolation=cv2.INTER_AREA) for i in sample], axis=0
        )
        .ravel()
        .tolist(),
    }
    if multi:
        diagnostics["second_trajectory"] = [
            p.tolist() if np.isfinite(p).all() else None for p in tracks[1]
        ]
        diagnostics["second_confidence"] = confidence[1].tolist()
    rows = []

    def record(factor, group, unit, value, *, reason="", applicable=True, binary=False):
        if not applicable:
            reason = "not_applicable"
        if not reason and (value is None or not np.isfinite(value)):
            reason = "undefined"
        rows.append(
            {
                "factor": factor,
                "group": group,
                "kind": "binary" if binary else "continuous",
                "value": None if reason else float(value),
                "unit": unit,
                "applicable": bool(applicable),
                "valid": not reason,
                "reason": reason,
            }
        )

    for key, value in zip(("red", "green", "blue"), frames[sample].mean(axis=(0, 1, 2)) / 255):
        record(key, "control", "fraction", value)
    brightness, hf = _appearance(gray[sample], np.full_like(gray[sample], 255))
    record("brightness", "control", "fraction", brightness)
    record("hf_ratio", "control", "fraction", hf)
    bg_valid = bool(np.isfinite(tracks).all())
    bg_lum, bg_hf = _appearance(gray[sample], masks[sample]) if bg_valid else (None, None)
    for name, bg_value in (("bg_brightness", bg_lum), ("bg_hf_ratio", bg_hf)):
        record(
            name, "control", "fraction", bg_value, reason="" if bg_valid else "no_foreground_mask"
        )
    record("motion_l1", "aux", "fraction/frame", motion.mean())
    record(
        "sharpness_laplacian",
        "aux",
        "level²",
        np.mean([cv2.Laplacian(gray[i], cv2.CV_64F).var() for i in sample]),
    )

    extent = np.array([w, h])
    center = extent / 2
    camera_error = "cut" if cut else "insufficient_background" if breaks else ""
    if not bg_valid:
        camera_error = "no_foreground_mask"
    mat = transforms[-1, :2]
    shift = (mat @ np.r_[center, 1] - center) / extent
    record("camera_dx", "control", "width", shift[0], reason=camera_error)
    record("camera_dy", "control", "height", shift[1], reason=camera_error)
    record("zoom", "control", "scale", np.sqrt(np.linalg.det(mat[:, :2])), reason=camera_error)

    first_error = "" if np.isfinite(tracks[0, 0]).all() else "no_target"
    record("x0", "position", "width", tracks[0, 0, 0] / w, reason=first_error)
    record("y0", "position", "height", tracks[0, 0, 1] / h, reason=first_error)
    error = next(
        (f for f in flags if f != "insufficient_background" or not cfg["known_static_camera"]), ""
    )
    corrected = tracks[0].copy()
    if not cfg["known_static_camera"]:
        last = prefix_end
        corrected[:last] = np.einsum(
            "ijk,ik->ij",
            np.linalg.inv(transforms[:last])[:, :2],
            np.c_[tracks[0, :last], np.ones(last)],
        )
        corrected[last:] = np.nan
    # A late occlusion or camera failure must not erase a fully observed
    # initial velocity. Never shorten the fit window to rescue a missing value.
    start_n = cfg["initial_frames"]
    initial_error = ""
    if n < max(start_n, cfg["min_frames"]):
        initial_error = "too_short"
    elif np.any(motion[: start_n - 1] > cfg["cut_threshold"]):
        initial_error = "cut"
    elif frozen:
        initial_error = "frozen"
    elif not np.isfinite(tracks[0, :start_n]).all():
        initial_error = "track_lost_or_occluded"
    bg_error = "insufficient_background" if prefix_end < start_n else ""
    velocity_error = initial_error or ("" if cfg["known_static_camera"] else bg_error)
    time = np.arange(start_n) / fps
    vx, vy = np.nan, np.nan
    if not velocity_error:
        vx, vy = np.polyfit(time, corrected[:start_n] / extent, 1)[0]
    if cfg["red_ball"]:
        # Choose by duration only, earliest on ties. Do not connect runs of
        # detections across an occlusion, a cut or a failed camera estimate.
        visible = np.isfinite(tracks[0]).all(axis=1)
        start = end = left = 0
        for i, seen in enumerate(visible):
            if not seen:
                left = i + 1
                continue
            if i in breaks:
                left = i
            if i + 1 - left > end - start:
                start, end = left, i + 1
        failure = "cut" if cut else "frozen" if frozen else ""
        if not failure and end - start < cfg["min_frames"]:
            failure = (
                "short_visible_track" if visible.sum() < cfg["min_frames"] else "fragmented_track"
            )
        diagnostics["track_window"] = None if failure else [start, end]
        ball = camera = screen = np.full(2, np.nan)
        if not failure:
            xy = tracks[0, start:end]
            relative = transforms[start:end] @ np.linalg.inv(transforms[start])
            stable = np.einsum(
                "ijk,ik->ij", np.linalg.inv(relative)[:, :2], np.c_[xy, np.ones(len(xy))]
            )
            t = np.arange(end - start) / fps
            ball = np.polyfit(t, stable / extent, 1)[0]
            camera = np.polyfit(t, (relative[:, :2] @ np.r_[center, 1]) / extent, 1)[0]
            screen = np.polyfit(t, xy / extent, 1)[0]
        for prefix, group, slopes in [
            ("track", "physical", ball),
            ("camera", "control", camera),
            ("screen", "aux", screen),
        ]:
            for axis, unit, val in zip("xy", ["width/s", "height/s"], slopes, strict=True):
                record(f"{prefix}_v{axis}", group, unit, val, reason=failure)
        record("track_speed", "physical", "frame/s", np.linalg.norm(ball), reason=failure)
    dx, dy = delta = (corrected[-1] - corrected[0]) / extent
    length = np.linalg.norm(delta)
    for name, unit, value in (
        ("vx", "width/s", vx),
        ("vy", "height/s", vy),
        ("speed", "frame/s", np.hypot(vx, vy)),
        ("dx", "width", dx),
        ("dy", "height", dy),
    ):
        record(
            name, "physical", unit, value, reason=error if name in ("dx", "dy") else velocity_error
        )
    px = cfg["contact_px"]
    uncertain = np.linalg.norm(delta * extent) <= px
    for name, component in (("direction_sin", dy), ("direction_cos", dx)):
        record(
            name,
            "physical",
            "unitless",
            component / length if length else None,
            reason=error or ("stationary" if uncertain else ""),
        )
    record(
        "right",
        "physical",
        "0/1",
        dx > 0,
        binary=True,
        reason=error or ("ambiguous_direction" if abs(dx * w) <= px else ""),
    )

    drop = condition_id.startswith(("F", "TOY")) or condition_id in ("B01", "B02", "B04")
    rebound = condition_id.startswith("B")
    event = drop or rebound or multi
    i, reason = None, error
    if event and not reason:
        i, reason = _contact_frame(
            condition_id, tracks, corrected, radii, gray, px, cfg["floor_y_px"]
        )
    record(
        "contact",
        "physical",
        "0/1",
        i is not None,
        applicable=event,
        binary=True,
        reason="" if reason == "no_contact" else reason,
    )
    record(
        "contact_time",
        "physical",
        "s",
        i / fps if i is not None else None,
        applicable=event,
        reason=reason,
    )
    falling = np.flatnonzero(corrected[:i, 1] - corrected[0, 1] >= 1)
    onset = (
        0
        if condition_id.startswith("TOY")
        else max(0, int(falling[0]) - 1)
        if falling.size
        else None
    )
    duration = (i - onset) / fps if onset is not None and i is not None and i > onset else None
    record(
        "fall_time",
        "physical",
        "s",
        duration,
        applicable=drop,
        reason=reason or ("onset_unobserved" if duration is None else ""),
    )
    axis = 0 if condition_id == "B03" else 1
    for name, offset in (("v_before", -2), ("v_after", 2)):
        value = None
        if i is not None and 0 <= i + offset < n:
            value = (corrected[i + offset, axis] - corrected[i, axis]) * fps / offset / extent[axis]
        record(
            name,
            "physical",
            "height/s" if axis else "width/s",
            value,
            applicable=rebound,
            reason=reason or ("event_window_truncated" if value is None else ""),
        )
    return rows, diagnostics


def overlay(frames, diagnostics) -> np.ndarray:
    """Annotate a copy with the per-frame path and confidence, omitting all run labels."""
    output = frames.copy()
    for prefix, color, y in [("", (15, 255, 180), 16), ("second_", (250, 205, 30), 32)]:
        path: list[list[float]] = []
        for i, point in enumerate(diagnostics.get(prefix + "trajectory", [])):
            if point is None:
                path.clear()
                cv2.putText(output[i], "?", (5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                continue
            path.append(point)
            cv2.polylines(output[i], [np.rint(path).astype(np.int32)], False, color, 2)
            cv2.circle(output[i], tuple(np.rint(point).astype(int)), 3, color, -1)
            cv2.putText(
                output[i],
                f"{diagnostics[prefix + 'confidence'][i]:.2f}",
                (5, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
            )
    return output
