"""Check the paired videos and summarize pilot estimates without pooling frames."""

import argparse
import hashlib
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from scipy.stats import wasserstein_distance

from futures_exp.design import checksum, digest
from futures_exp.measurement import measure
from futures_exp.stats import _interval, _moments, _ratio
from futures_exp.storage import write_json


def continuity(diagnostics):
    """Count detections and sustained observation, including unsuccessful clips."""
    seen = np.array([p is not None for p in diagnostics["trajectory"]], dtype=bool)
    connected = seen[:-1] & seen[1:]
    connected[np.array(diagnostics["bg_breaks"], dtype=int) - 1] = False
    # A break between frames i-1 and i starts a new segment at i.
    boundaries = np.r_[0, np.flatnonzero(~connected) + 1, len(seen)]
    longest = int(np.diff(boundaries).max()) if seen.any() else 0
    return {"detected_frames": int(seen.sum()), "longest_joint_track": longest}


def paired_statistics(values, floor):
    """Use both roles from the same seeds, including when drawing bootstrap samples."""
    both = np.asarray(values, dtype=float)
    complete = np.isfinite(both).all(axis=1)
    pairs = both[complete]
    summary = {
        "counts_TS": np.isfinite(both).sum(axis=0).tolist(),
        "paired": len(pairs),
        "paired_indices": np.flatnonzero(complete).tolist(),
        "mean_TS": pairs.mean(axis=0).tolist() if len(pairs) else None,
        "variance_TS": pairs.var(axis=0, ddof=1).tolist() if len(pairs) >= 2 else None,
        "wasserstein": float(wasserstein_distance(*pairs.T)) if len(pairs) else None,
    }
    if len(pairs) < 3:
        return {**summary, "ratio": None, "reason": "fewer_than_three_pairs"}
    rng = np.random.default_rng(20261218)
    indices = np.vstack((np.arange(len(pairs)), rng.integers(len(pairs), size=(2000, len(pairs)))))
    _, variance, _ = _moments(pairs[indices, :, None], axis=1)
    teacher, student = variance.T
    summary.update(_interval("difference", student - teacher))
    if teacher[0] <= floor:
        return {**summary, "ratio": None, "reason": "teacher_below_floor"}
    summary.update(_interval("ratio", _ratio(student, teacher, floor)))
    return summary


def read_pair(root, seed, run_key):
    pair = []
    for role in ("T", "S"):
        name = f"{role}-{seed}"
        rec = json.loads((root / f"{name}.json").read_text())
        if (rec["role"], rec["seed"], rec["run"]) != (role, seed, run_key):
            raise ValueError(f"Wrong identity or protocol in {name}")
        if checksum(root / f"{name}.mp4") != rec["video_sha256"]:
            raise ValueError(f"Video checksum mismatch in {name}")
        pair.append(rec)
    if any(pair[0][k] != pair[1][k] for k in ["initial_sha256", "shape"]):
        raise ValueError(f"Unmatched input for seed {seed}")
    return pair


def central_velocity(video, expected_rgb, config):
    """Post hoc sensitivity only. Require every frame in the central second."""
    fps = config["fps"]
    start = (config["frames"] - 1 - fps) // 2
    stop = start + fps + 1
    frames = imageio_ffmpeg.read_frames(
        str(video), pix_fmt="rgb24", output_params=["-threads", "2"]
    )
    meta = next(frames)
    h, w = config["height"], config["width"]
    if meta["size"] != (w, h) or meta["fps"] != fps:
        raise ValueError("Video format differs from protocol")
    rgb = hashlib.sha256()
    window = []
    for i, frame in enumerate(frames):
        rgb.update(frame)
        if start <= i < stop:
            window.append(np.frombuffer(frame, np.uint8).reshape(h, w, 3))
    if rgb.hexdigest() != expected_rgb or len(window) != fps + 1:
        raise ValueError("Lossless RGB verification failed")
    rows, _ = measure(
        np.stack(window),
        fps,
        config["condition"],
        settings={**config["measurement"], "min_frames": fps + 1},
    )
    return next(row["value"] for row in rows if row["factor"] == "track_vx")


def read_teacher_progress(root, manifest, records):
    """Measure existing teacher x0 predictions without any new denoising or branches."""
    import torch
    from diffusers import AutoencoderKLWan

    from scripts.fastwan import decode

    config = manifest["config"]
    source = manifest["weights"]["T"]
    base = Path("weights") / source["repository"].split("/")[1]
    for name, sha in source["sha256"].items():
        if name.startswith("vae/") and checksum(base / name) != sha:
            raise ValueError("Unexpected VAE")
    vae = AutoencoderKLWan.from_pretrained(
        base / "vae", torch_dtype=torch.float32, local_files_only=True
    ).to("cuda")
    observations = []
    with torch.inference_mode():
        for teacher, _ in records:
            seed = teacher["seed"]
            sample = torch.load(root / f"T-{seed}.pt", map_location="cpu", weights_only=True)
            if any(
                sample["meta"][k] != teacher[k]
                for k in ("run", "initial_sha256", "seed", "role", "snapshots")
            ):
                raise ValueError("Unmatched teacher checkpoint")
            for i, u in teacher["snapshots"].items():
                frames = decode(vae, sample["snapshots"][i], config)
                rows, diagnostics = measure(
                    frames, config["fps"], config["condition"], settings=config["measurement"]
                )
                observations.append(
                    {
                        "seed": seed,
                        "step_index": int(i),
                        "u": u,
                        "window": diagnostics["track_window"],
                        "values": {
                            r["factor"]: r["value"] for r in rows if r["factor"] in config["floors"]
                        },
                    }
                )
                del frames
    write_json(root / "teacher_progress.json", observations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/fastwan-pilot"))
    parser.add_argument("--teacher-progress", action="store_true", help="decode saved x0 on GPU")
    args = parser.parse_args()
    root = args.out
    manifest = json.loads((root / "manifest.json").read_text())
    config = manifest["config"]
    records = [read_pair(root, seed, digest(manifest)) for seed in config["seeds"]]
    if len({pair[0]["initial_sha256"] for pair in records}) != len(records):
        raise ValueError("Repeated noise across seeds")
    scores = {}
    for factor, floor in config["floors"].items():
        values = [
            [next(row["value"] for row in rec["rows"] if row["factor"] == factor) for rec in pair]
            for pair in records
        ]
        scores[factor] = {"values_TS": values, **paired_statistics(values, floor)}
    tracks = {
        f"{r['role']}-{r['seed']}": continuity(r["diagnostics"]) for pair in records for r in pair
    }
    central = [
        [
            central_velocity(root / f"{r['role']}-{r['seed']}.mp4", r["rgb_sha256"], config)
            for r in pair
        ]
        for pair in records
    ]
    write_json(
        root / "summary.json",
        {
            "seeds": config["seeds"],
            "scores": scores,
            "continuity": tracks,
            "post_hoc_central_second_vx": {
                "values_TS": central,
                **paired_statistics(central, config["floors"]["track_vx"]),
            },
        },
    )
    print(json.dumps(scores, ensure_ascii=False, indent=2))
    if args.teacher_progress:
        read_teacher_progress(root, manifest, records)


if __name__ == "__main__":
    main()
