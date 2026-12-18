"""Calibrate the red-ball tracker or audit UniPC on cached teacher states."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import torch

from futures_exp.design import checksum, load_config
from futures_exp.measurement import measure
from futures_exp.sampling import gaussian, renoise
from futures_exp.storage import write_json
from futures_exp.wan import Wan


def calibrate(config):
    """Test known, signed relative motion under pan, loss and illumination noise."""
    rng = np.random.default_rng(417)
    fps = config["fps"]
    size = config["width"]
    records = []
    for i in range(96):
        # Integer trajectories give exact ground truth even after rasterization.
        vx, vy = rng.integers(-3, 4, size=2)
        pan_x, pan_y = rng.integers(-2, 3, size=2)
        radius = int(rng.integers(8, 68))
        n = config["frames"]
        texture = rng.integers(135, 205, size=(size, size), dtype=np.uint8)
        texture = cv2.GaussianBlur(texture, (5, 5), 0.8)
        start, stop = [(0, n), (5, n), (0, n - 5), (6, n - 6)][i % 4]
        clip = []
        for j in range(n):
            t = j - n // 2
            bg = np.roll(texture, (pan_y * t, pan_x * t), axis=(0, 1))
            frame = cv2.cvtColor(bg, cv2.COLOR_GRAY2RGB)
            if start <= j < stop:
                xy = (size // 2 + t * (vx + pan_x), size // 2 + t * (vy + pan_y))
                cv2.circle(frame, xy, radius, (215, 45, 25), -1, cv2.LINE_AA)
                cv2.circle(
                    frame,
                    (xy[0] + radius // 3, xy[1] - radius // 3),
                    radius // 5,
                    (232, 228, 229),
                    -1,
                )
            frame = frame.astype(np.int16) + rng.integers(-4, 5, size=frame.shape, dtype=np.int16)
            clip.append(np.clip(frame, 0, 255).astype(np.uint8))
        rows, diag = measure(np.stack(clip), fps, "R01", settings=config["measurement"])
        values = {row["factor"]: row["value"] for row in rows}
        result = {"sample": i, "window": [start, stop], "detected": diag["track_window"]}
        for name, velocity in zip(
            ("track_vx", "track_vy", "camera_vx", "camera_vy"), (vx, vy, pan_x, pan_y), strict=True
        ):
            estimate = values[name]
            result[name] = {
                "truth": int(velocity * fps),
                "estimate": estimate * size if estimate is not None else None,
            }
        records.append(result)
    return records


@torch.inference_mode()
def retention(root):
    """Measure the first-step L2 response to the original λ=1 draw (branch 0)."""
    manifest = json.loads((root / "manifest.json").read_text())
    model = Wan(manifest["config"], "T")
    rows = []
    for task in manifest["tasks"]:
        if (
            task["role"] != "branch"
            or task["strength"] != 1
            or task["branch"] != 0
            or task["parent"] > 1
        ):
            continue
        i = task["step"]
        path = root / "states" / str(task["parent_seed"]) / f"{i}.pt"
        if checksum(path) != path.with_suffix(".sha256").read_text():
            raise ValueError(f"corrupt teacher snapshot: {path}")
        saved = torch.load(path, map_location=model.device, weights_only=True)
        if saved["parent"] != task["parent_seed"] or saved["step"] != i:
            raise ValueError("mismatched snapshot")
        x, state = saved["x"], saved["state"]
        v, _ = model.predict(x, i, state)
        epsilon = gaussian(model.shape, task["branch_seed"], model.device)
        changed = renoise(x, v, model.sigmas[i], 1, epsilon)
        velocity, _ = model.predict(changed, i, state)
        row = {k: task[k] for k in ("condition", "parent", "step", "u")}
        for name in ("carry", "reset"):
            local = deepcopy(state)
            if name == "reset":
                local["history"].clear()
            baseline = model.step(x, v, i, deepcopy(local))
            result = model.step(changed, velocity, i, local)
            row[name] = float((result - baseline).norm() / (changed - x).norm())
        rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="synthetic tracker calibration")
    source.add_argument("--history", type=Path, help="real teacher run with saved states")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.output.exists():
        parser.error("choose a new output file")
    records = retention(args.history) if args.history else calibrate(load_config(args.config))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, records)
    print(f"{len(records)} records written to {args.output}")
