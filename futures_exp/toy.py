"""Image-conditioned ballistic calibration data, independent of the diffusion backend."""

import hashlib
from pathlib import Path

import cv2
import numpy as np

from .measurement import measure
from .stats import slope
from .storage import write_json


def simulate(
    height,
    direction,
    *,
    speed=1.5,
    gravity=9.81,
    fps=32,
    size=128,
    pixels_per_m=24,
    scene="fall",
    restitution=0.6,
):
    """Render the trajectory through landing, then rest or the first rebound.

    In the pin variant the object falls vertically to a peg at half height, then
    picks one of two horizontal velocities. The collision variant bounces once.
    Only frames[0] may be used as the model input.
    """
    if (
        direction not in (-1, 1)
        or scene not in {"fall", "pin", "collision"}
        or not 0 <= restitution <= 1
        or size < 64
        or not all(np.isfinite(x) and x > 0 for x in (height, speed, gravity, fps, pixels_per_m))
    ):
        raise ValueError("Invalid geometry, direction, or toy dynamics")
    t_land = np.sqrt(2 * height / gravity)
    t_pin = t_land / np.sqrt(2) if scene == "pin" else 0.0
    x_land = direction * speed * (t_land - t_pin)
    radius = max(4, size // 24)
    floor = size - 10
    if (
        height * pixels_per_m + 2 * radius >= floor - 1
        or abs(x_land) * pixels_per_m + radius >= size // 2 - 2
    ):
        raise ValueError("Trajectory exceeds image bounds")
    time = np.arange(int(np.ceil(t_land * fps)) + max(6, int(0.25 * fps)) + 1) / fps
    x = direction * speed * np.maximum(np.minimum(time, t_land) - t_pin, 0)
    y = np.maximum(height - 0.5 * gravity * time**2, 0)
    if scene == "collision":
        dt = np.maximum(time - t_land, 0.0)
        y += np.maximum(restitution * gravity * t_land * dt - 0.5 * gravity * dt**2, 0)
    background = np.full((size, size, 3), 32, np.uint8)
    background[5::12, 5::12] = 105  # Direction-independent camera landmarks.
    background[floor:] = 144
    if scene == "pin":
        cv2.circle(
            background,
            (size // 2, round(floor - height * pixels_per_m / 2)),
            2,
            (210, 210, 210),
            -1,
        )
    frames = np.repeat(background[None], len(time), axis=0)
    for frame, xx, yy in zip(frames, x, y):
        center = (round(size // 2 + pixels_per_m * xx), round(floor - radius - pixels_per_m * yy))
        cv2.circle(frame, center, radius, (240, 90, 30), -1)
    truth = {
        "height": float(height),
        "right": int(direction == 1),
        "vx": float(direction * speed if not t_pin else 0.0),
        "fall_time": float(t_land),
        "landing_dx": float(x_land),
        "impact_vy": float(-gravity * t_land),
        "rebound_vy": float(restitution * gravity * t_land if scene == "collision" else 0.0),
    }
    return frames, truth


def calibrate(
    directory: Path,
    *,
    heights=(0.5, 1.0, 1.5, 2.0),
    samples=8,
    seed=0,
    right_probability=0.5,
    **simulation,
) -> dict:
    """Save truth, pixel-based estimates and their errors in separate JSON files.

    The sample index and random draw stay on the evaluation side. Conditioning
    images are content-addressed; their paths and bytes contain no label or seed.
    """
    if (
        not 0 <= right_probability <= 1
        or samples < 2
        or len(set(heights)) != len(heights)
        or len(heights) < 2
    ):
        raise ValueError("Need at least two distinct heights, two draws and a valid probability")
    directory = Path(directory)
    inputs = directory / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    fps = simulation.get("fps", 32)
    scale = simulation.get("pixels_per_m", 24)
    rng = np.random.default_rng(seed)
    truth, tracked, errors = [], [], []
    by_height = []
    for h in heights:
        recovered = []
        for index in range(samples):
            frames, actual = simulate(
                h, 1 if rng.random() < right_probability else -1, **simulation
            )
            digest = hashlib.sha256(frames[0].tobytes()).hexdigest()
            path = inputs / f"{digest}.png"
            if not path.exists() and not cv2.imwrite(
                str(path), cv2.cvtColor(frames[0], cv2.COLOR_RGB2BGR)
            ):
                raise OSError(f"Could not encode {path}")
            sample = {"condition": digest, "index": index}
            truth.append({**sample, **actual})
            rows, diag = measure(
                frames,
                fps,
                "TOY",
                settings={
                    "known_static_camera": True,
                    "floor_y_px": frames.shape[1] - 10,
                    "contact_px": 0.5,
                },
            )
            measurements = {r["factor"]: r["value"] for r in rows}
            t = measurements["fall_time"]
            dx = None
            if t is not None:
                points = diag["trajectory"]
                dx = (points[round(t * fps)][0] - points[0][0]) / scale
            estimate = {"right": measurements["right"], "fall_time": t, "landing_dx": dx}
            tracked.append({**sample, **estimate, "flags": diag["flags"]})
            errors.append(
                {
                    **sample,
                    **{k: v - actual[k] if v is not None else None for k, v in estimate.items()},
                }
            )
            if all(v is not None for v in estimate.values()):
                recovered.append(estimate)
        ok = len(recovered)
        by_height.append(
            {
                "height": float(h),
                "draws": samples,
                "valid": ok,
                "right_probability": float(np.mean([x["right"] for x in recovered]))
                if ok
                else None,
                "mean_t2": float(np.mean([x["fall_time"] ** 2 for x in recovered])) if ok else None,
                "variance_x": float(np.var([x["landing_dx"] for x in recovered], ddof=1))
                if ok >= 2
                else None,
                "expected_variance_x": float(
                    4 * right_probability * (1 - right_probability) * actual["landing_dx"] ** 2
                ),
            }
        )
    valid = [row for row in by_height if row["valid"]]
    t2_slope = slope([r["height"] for r in valid], [r["mean_t2"] for r in valid])
    summary = {
        "by_height": by_height,
        "slope_t2": t2_slope,
        "expected_slope_t2": 2 / simulation.get("gravity", 9.81),
        "frame_interval_s": 1 / fps,
        "pixel_size_m": 1 / scale,
        "right_probability": right_probability,
        "seed": seed,
        "simulation": simulation,
    }
    for name, records in (
        ("truth", truth),
        ("tracked", tracked),
        ("errors", errors),
        ("summary", summary),
    ):
        write_json(directory / f"{name}.json", records)
    return summary
