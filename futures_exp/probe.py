"""Partial inversion/probe replication on paired, procedurally rendered Toy clips.

Compared with the public videodiffusionphysics WAN inversion, the ascending
sigma grid here is snapped to exact student evaluation points. All inversion
paths use T alone. Free generations live in the separate run/analysis pipeline.
"""

import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .design import digest, seed_for
from .sampling import gaussian
from .storage import write_json
from .toy import simulate
from .wan import Wan, schedule


def inversion_grid(config, steps, targets):
    """Use exactly steps updates, preserving the shifted grid away from probes."""
    if steps < len(targets) or not np.all(np.diff(targets) > 0):
        raise ValueError("Need one or more updates per ascending student interval")
    cfg = {**config, "models": {**config["models"], "teacher_steps": steps}}
    grid = np.array(schedule(cfg, "T")[0][::-1])
    grid[-1] = targets[-1]
    a, b = linear_sum_assignment(abs(np.array(targets[:-1])[:, None] - grid[None, 1:-1]))
    grid[1 + b] = np.array(targets)[a]
    grid.sort()
    if not np.all(np.diff(grid) > 0) or grid[-1] != targets[-1]:
        raise ValueError("Cannot match student training times on the requested inversion grid")
    return grid.tolist()


def invert(teacher, clean, state, grid, integrator, targets):
    """Integrate dx/dsigma = v_T upward, retaining only requested boundary states."""
    if integrator not in ("euler", "heun"):
        raise ValueError("Use euler or heun")
    x = clean
    for a, b in itertools.pairwise(grid):
        v, _ = teacher.at_sigma(x, a, state, capture=False)
        proposal = x + (b - a) * v
        if integrator == "heun":
            v_next, _ = teacher.at_sigma(proposal, b, state, capture=False)
            x = x + ((b - a) / 2) * (v + v_next)
        else:
            x = proposal
        if b in targets:
            yield b, x


def _fit_scores(samples, options):
    """Fit on train only, choose alpha on validation only, score held-out scenes."""
    split = np.array([row["split"] for row, _ in samples])
    train, val, test = (split == name for name in ("train", "validation", "test"))
    result = []
    recipes = ["input", "vae_abs_dt", "x0"]
    for layer in options["layers"]:
        recipes.extend([f"block_{layer}", f"x0+block_{layer}", f"shuffle_block_{layer}"])
    methods = list(samples[0][1])
    for target in options["targets"]:
        y = np.array([row[target] for row, _ in samples])
        shuffled = np.random.default_rng(options["seed"]).permutation(y[train])
        for kind in ("linear", "mlp"):
            for source in methods:
                baseline = {}
                for recipe in recipes:
                    parts = recipe.removeprefix("shuffle_").split("+")
                    features = {
                        m: np.stack(
                            [np.concatenate([arrays[m][p] for p in parts]) for _, arrays in samples]
                        )
                        for m in methods
                    }
                    x = features[source]
                    labels = shuffled if recipe.startswith("shuffle_") else y[train]
                    best = None
                    for alpha in options["regularization"]:
                        model = (
                            Ridge(alpha=alpha)
                            if kind == "linear"
                            else MLPRegressor(
                                hidden_layer_sizes=(16,),
                                activation="tanh",
                                solver="lbfgs",
                                max_iter=500,
                                alpha=alpha,
                                random_state=options["seed"],
                            )
                        )
                        estimator = make_pipeline(StandardScaler(), model)
                        estimator.fit(x[train], labels)
                        score = estimator.score(x[val], y[val])
                        if best is None or score > best[0]:
                            best = score, alpha, estimator
                    for method in [source] if source == "S" else methods:
                        r2 = best[2].score(features[method][test], y[test])
                        if recipe == "x0":
                            baseline[method] = r2
                        result.append(
                            {
                                "target": target,
                                "type": kind,
                                "trained_on": source,
                                "tested_on": method,
                                "features": recipe,
                                "alpha": best[1],
                                "validation_r2": float(best[0]),
                                "test_r2": float(r2),
                                "delta_r2": float(r2 - baseline[method])
                                if recipe.startswith("x0+")
                                else None,
                                "n_train": int(train.sum()),
                                "n_validation": int(val.sum()),
                                "n_test": int(test.sum()),
                            }
                        )
    return result


def score_probes(output: Path):
    """Recompute probe scores entirely from saved pooled arrays, without a GPU."""
    manifest = json.loads((output / "manifest.json").read_text())
    splits = json.loads((output / "splits.json").read_text())
    grouped = defaultdict(list)
    keys = set()
    for line in (output / "states.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["key"] in keys or row["split"] != splits[row["scene"]]:
            raise ValueError("Repeated sample or inconsistent scene split")
        keys.add(row["key"])
        grouped[row["mode"], row["integrator"], row["steps"], row["sigma"]].append(row)
    scores: list[dict] = []
    with threadpool_limits(limits=1):
        for (mode, integrator, steps, sigma), rows in grouped.items():
            if len(rows) != 2 * len(splits):
                raise ValueError("Missing paired Toy reference clips")
            samples = []
            for row in rows:
                features = {}
                for method, path in row["features"].items():
                    with np.load(output / path, allow_pickle=False) as data:
                        features[method] = dict(data)
                samples.append((row, features))
            info = {"mode": mode, "integrator": integrator, "steps": steps, "sigma": sigma}
            scores.extend({**info, **s} for s in _fit_scores(samples, manifest["config"]["probe"]))
    write_json(output / "scores.json", scores)
    return scores


@torch.inference_mode()
def probe(config, output: Path, *, backend_factory=None):
    """Stage T inputs on disk for exact replay on S with only one model in VRAM."""
    options = config["probe"]
    n, seed = options["scenes"], options["seed"]
    if (
        n < 6
        or not options["regularization"]
        or not options["layers"]
        or not options["modes"]
        or not set(options["modes"]) <= {"forward", "inverse"}
        or not options["targets"]
        or not set(options["targets"]) <= {"height", "vx"}
        or any(alpha <= 0 for alpha in options["regularization"])
        or any(
            len(values) != len(set(values))
            for values in (
                options["layers"],
                options["modes"],
                options["targets"],
                options["regularization"],
            )
        )
    ):
        raise ValueError("Need six scenes, a probe grid and Toy height/vx targets")
    cfg = {
        **config,
        "models": {**config["models"], "cfg": 1.0},
        "features": {"steps": [], "layers": options["layers"]},
    }
    targets = schedule(cfg, "S")[0][:-1][::-1]
    grids = {}
    if "inverse" in options["modes"]:
        if (
            not options["steps"]
            or not options["integrators"]
            or len(options["integrators"]) != len(set(options["integrators"]))
            or not set(options["integrators"]) <= {"euler", "heun"}
        ):
            raise ValueError("Inverse probes require a grid and supported integrators")
        grids = {k: inversion_grid(cfg, k, targets) for k in options["steps"]}
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    prompt = "A ball falls onto a flat floor. Fixed side view."
    manifest: dict = {
        "config": cfg,
        "dataset": "toy_fall",
        "partial_replication": True,
        "test_backend": backend_factory is not None,
        "prompt": prompt,
        "student_sigmas": targets,
        "inversion_grids": grids,
        "inversion_nfe_per_reference": sum(grids)
        * sum(1 if s == "euler" else 2 for s in options.get("integrators", [])),
        "models": {},
        "status": "pending",
    }
    if any(output.iterdir()):
        raise FileExistsError("Choose an empty probe directory to avoid overwriting a split")
    write_json(output / "manifest.json", manifest)
    count = max(2, n // 5)
    labels = ["validation"] * count + ["test"] * count + ["train"] * (n - 2 * count)
    perm = np.random.default_rng(seed).permutation(n)
    splits = [labels[idx] for idx in perm]
    write_json(output / "splits.json", splits)
    features = output / "features"
    features.mkdir()
    teacher = Wan(cfg, "T") if backend_factory is None else backend_factory(cfg, "T")
    manifest["models"]["T"] = getattr(teacher, "metadata", {})
    state = teacher.start(prompt)
    rows = []
    scale = max(24, int(np.ceil(n / 2)))
    with TemporaryDirectory(dir=output) as cache:
        for scene, split in enumerate(splits):
            height = 0.5 + 2 * scene / (n - 1)
            for direction in (-1, 1):
                rgb, truth = simulate(
                    height,
                    direction,
                    fps=cfg["fps"],
                    pixels_per_m=scale,
                    size=max(128, scale * 4 + 32),
                )
                frames = np.stack([cv2.resize(f, (cfg["width"], cfg["height"])) for f in rgb])
                frames = frames[np.minimum(np.arange(cfg["frames"]), len(frames) - 1)]
                clean = teacher.encode(frames).float()
                if tuple(clean.shape) != tuple(teacher.shape) or clean.shape[1] < 2:
                    raise ValueError("Probe requires encoded [C,T>=2,H,W] reference videos")
                delta = torch.diff(clean, dim=1).abs()
                dt = (
                    torch.nn.functional.adaptive_avg_pool3d(delta, (4, 2, 2))
                    .flatten()
                    .cpu()
                    .numpy()
                )
                noise_seed = seed_for("probe", seed, scene, direction)
                paths = []
                if "forward" in options["modes"]:
                    eps = gaussian(teacher.shape, noise_seed, teacher.device)
                    paths.append(
                        ("forward", None, 0, ((s, (1 - s) * clean + s * eps) for s in targets))
                    )
                for k, grid in grids.items():
                    for solver in options["integrators"]:
                        paths.append(
                            (
                                "inverse",
                                solver,
                                k,
                                invert(teacher, clean, state, grid, solver, targets),
                            )
                        )
                for mode, solver, k, trajectory in paths:
                    for sigma, x in trajectory:
                        key = digest((scene, direction, mode, solver, k, sigma))[:24]
                        raw = x.contiguous().cpu().numpy()
                        np.save(Path(cache) / f"{key}.npy", raw)
                        rows.append(
                            {
                                "key": key,
                                "scene": scene,
                                "split": split,
                                "height": height,
                                "vx": truth["vx"],
                                "mode": mode,
                                "integrator": solver,
                                "steps": k,
                                "sigma": sigma,
                                "seed": noise_seed if mode == "forward" else None,
                                "input_sha256": hashlib.sha256(raw).hexdigest(),
                                "features": {},
                            }
                        )
                        _extract(teacher, state, rows[-1], x, dt, output, "T")
        del teacher, state
        if "S" in cfg.get("methods", ["T", "S"]):
            try:
                student = Wan(cfg, "S") if backend_factory is None else backend_factory(cfg, "S")
            except FileNotFoundError as error:
                manifest["missing_student"] = str(error)
            else:
                manifest["models"]["S"] = getattr(student, "metadata", {})
                state = student.start(prompt)
                for row in rows:
                    raw = np.load(Path(cache) / (row["key"] + ".npy"), allow_pickle=False)
                    if row["input_sha256"] != hashlib.sha256(raw).hexdigest():
                        raise ValueError("Changed probe latent")
                    x = torch.from_numpy(raw).to(student.device)
                    with np.load(output / row["features"]["T"], allow_pickle=False) as data:
                        _extract(student, state, row, x, data["vae_abs_dt"], output, "S")
                del student, state
    with (output / "states.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    manifest["status"] = "features_saved"
    write_json(output / "manifest.json", manifest)
    scores = score_probes(output)
    manifest["status"] = "teacher_only" if "S" not in manifest["models"] else "complete"
    write_json(output / "manifest.json", manifest)
    return scores


def _extract(model, state, row, x, dt, output, method):
    """Capture only the requested blocks and save low-dimensional controls immediately."""
    sigma = row["sigma"]
    v, blocks = model.at_sigma(x, sigma, state)
    pooled = torch.nn.functional.adaptive_avg_pool3d(torch.stack((x, x - sigma * v)), (4, 2, 2))
    inputs, x0 = pooled.flatten(1).cpu().numpy()
    name = f"features/{row['key']}_{method}.npz"
    np.savez_compressed(output / name, input=inputs, x0=x0, vae_abs_dt=dt, **blocks)
    row["features"][method] = name
