"""Batch execution and recovery. Models are created lazily, one at a time."""

import gc
import hashlib
import json
import os
import time
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import numpy as np
import torch

from .design import checksum, digest, seed_for
from .measurement import measure, overlay
from .sampling import gaussian, sample
from .storage import collect, inspect_output, locked, log_event, write_json
from .wan import Wan


def save_video(path, rgb, fps):
    # Lossless RGB for review. Measurement uses the original, uncoded array.
    h, w = rgb.shape[1:3]
    stream = imageio_ffmpeg.write_frames(
        str(path),
        (w, h),
        fps=fps,
        codec="libx264rgb",
        pix_fmt_out="rgb24",
        macro_block_size=1,
        output_params=["-crf", "0", "-threads", "2"],
        quality=None,
        ffmpeg_log_level="error",
    )
    stream.send(None)
    try:
        for frame in rgb:
            stream.send(np.ascontiguousarray(frame))
    finally:
        stream.close()
    if not path.is_file() or imageio_ffmpeg.count_frames_and_secs(str(path))[0] != len(rgb):
        raise OSError(f"video encoding failed: {path}")


@torch.inference_mode()
def execute_task(root, manifest, task, model):
    config = manifest["config"]
    device = model.device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    begin = time.perf_counter()
    start_seed = task["branch_seed"] if task["role"] == "positive" else task["parent_seed"]
    initial = gaussian(model.shape, start_seed, device) * model.initial_scale
    noise_hash = hashlib.sha256(initial.cpu().numpy().tobytes()).hexdigest()
    prompt = config["prompts"][task["condition"]]["prompt"]
    with TemporaryDirectory(dir=root / "tasks") as name:
        folder = Path(name)
        final, nfe = sample(model, task, prompt, initial, root, manifest["grid"], folder)
        comparison = {}
        if (
            task["method"] == "T"
            and task["role"] in {"ordinary", "identity"}
            and config["identity"]
        ):
            if task["role"] == "ordinary":
                torch.save(final, folder / "final.pt")
            else:
                source = next(
                    t
                    for t in manifest["tasks"]
                    if t["role"] == "ordinary"
                    and t["method"] == "T"
                    and t["parent_seed"] == task["parent_seed"]
                )
                ordinary = torch.load(
                    root / "tasks" / source["id"] / "final.pt",
                    weights_only=True,
                    map_location=device,
                )
                comparison = {
                    "max_abs_error": float((ordinary - final).abs().max()),
                    "matches": torch.allclose(final, ordinary, rtol=1e-5, atol=1e-6),
                }
                if not comparison["matches"]:
                    raise ValueError(f"unperturbed continuation failed: {comparison}")
        frames = model.decode(final)
        shape = (config["frames"], config["height"], config["width"], 3)
        if frames.shape != shape or frames.dtype != np.uint8:
            raise ValueError("unexpected decoded video format")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        generation_s = time.perf_counter() - begin
        save_video(folder / "video.mp4", frames, config["fps"])
        rows, diagnostics = measure(
            frames, config["fps"], task["condition"], settings=config["measurement"]
        )
        blind = None
        if task["role"] == "ordinary" and task["parent"] == 0:
            blind = digest([manifest["fingerprint"], task["id"]])[:16] + ".mp4"
            save_video(folder / "overlay.mp4", overlay(frames, diagnostics), config["fps"])
            # The blind directory contains opaque names only, no paths giving away the model.
            dest = root / "blind" / blind
            dest.unlink(missing_ok=True)
            os.link(folder / "overlay.mp4", dest)
        files = {f.name: checksum(f) for f in folder.iterdir()}
        timing = {
            "nfe": nfe,
            "generation_s": generation_s,
            "wall_s": time.perf_counter() - begin,
            "peak_vram": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            "output_bytes": sum(f.stat().st_size for f in folder.iterdir()),
        }
        record = {
            "task": task,
            "files": files,
            "noise_hash": noise_hash,
            "rgb_hash": hashlib.sha256(np.ascontiguousarray(frames)).hexdigest(),
            "diagnostics": diagnostics,
            "rows": rows,
            "timing": timing,
            "identity": comparison,
            "blind": blind,
        }
        write_json(folder / "record.json", record)
        (folder / "complete").write_text(checksum(folder / "record.json"))
        folder.rename(root / "tasks" / task["id"])
    log_event(root, id=task["id"], status="complete", noise_hash=noise_hash, **timing)


def run(root: Path, manifest, *, backend_factory=None, shard=0, shards=1, limit=None):
    if not 0 <= shard < shards or (limit is not None and limit <= 0):
        raise ValueError("invalid shard or condition limit")
    config = manifest["config"]
    # Shard by stable condition IDs, keeping the whole parent and all methods together.
    order = sorted(config["conditions"], key=lambda c: seed_for("condition", c))
    owned = set(order[shard::shards])
    assigned = [c for c in config["conditions"] if c in owned]
    if limit:
        pending = []
        for condition in assigned:
            if any(
                inspect_output(root, t) is None
                for t in manifest["tasks"]
                if t["condition"] == condition
            ):
                pending.append(condition)
            if len(pending) == limit:
                break
        assigned = pending
    tasks = [t for t in manifest["tasks"] if t["condition"] in assigned]
    errors = []
    for method, batch in groupby(tasks, key=lambda t: t["method"]):
        model = None
        for task in batch:
            with locked(root / "locks" / (task["id"] + ".lock")):
                if inspect_output(root, task, quarantine=True):
                    continue
                log_event(
                    root,
                    id=task["id"],
                    status="started",
                    shard=shard,
                    **{
                        k: task[k]
                        for k in (
                            "condition",
                            "method",
                            "role",
                            "parent_seed",
                            "branch_seed",
                            "step",
                        )
                    },
                )
                try:
                    if model is None:
                        opts = {**config, "features": dict(config["features"])}
                        if method == "T":
                            opts["features"]["steps"] = [p["step"] for p in manifest["grid"]]
                        model = (
                            Wan(opts, method)
                            if backend_factory is None
                            else backend_factory(opts, method)
                        )
                        if list(manifest["schedules"][method]) != [model.sigmas, model.timesteps]:
                            raise ValueError("actual schedule differs from plan")
                        with locked(root / ".lock"):
                            path = root / "manifest.json"
                            current = json.loads(path.read_text())
                            prior = current["models"].setdefault(method, model.metadata)
                            if digest(prior) != digest(model.metadata):
                                raise ValueError("model provenance or configuration changed")
                            if (
                                len(
                                    {
                                        (tuple(m["shape"]), m["initial_scale"])
                                        for m in current["models"].values()
                                    }
                                )
                                > 1
                            ):
                                raise ValueError(
                                    "initial noise shape or scale differs across models"
                                )
                            write_json(path, current)
                    execute_task(root, manifest, task, model)
                except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError) as exc:
                    log_event(root, id=task["id"], status="failed", error=str(exc))
                    errors.append((task["id"], str(exc)))
                    # A missing checkpoint should not prevent other groups running.
                    break
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    _, records, _ = collect(root)
    if errors:
        raise RuntimeError(f"incomplete run, see {root}/jobs.jsonl: {errors}")
    return len(records)
