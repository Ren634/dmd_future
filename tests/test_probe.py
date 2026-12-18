import hashlib
import json

import numpy as np
import pytest
import torch

from futures_exp.design import load_config
from futures_exp.probe import _fit_scores, inversion_grid, invert, probe, score_probes
from futures_exp.wan import schedule


@pytest.mark.parametrize("steps", [20, 100])
def test_integrators_reach_the_same_student_times_with_known_ode(steps):
    class Flow:
        def __init__(self):
            self.calls = 0

        def at_sigma(self, x, sigma, state, *, capture):
            assert not capture
            self.calls += 1
            return x, {}

    config = load_config("configs/smoke.yaml")
    targets = schedule(config, "S")[0][:-1][::-1]
    grid = inversion_grid(config, steps, targets)
    assert len(grid) == steps + 1 and grid[0] == 0 and np.all(np.diff(grid) > 0)
    errors = []
    for solver in ["euler", "heun"]:
        flow = Flow()
        values = dict(invert(flow, 1.0, {}, grid, solver, targets))
        assert list(values) == targets
        assert flow.calls == steps * (2 if solver == "heun" else 1)
        errors.append(abs(values[targets[-1]] - np.exp(targets[-1])))
    assert errors[1] < errors[0]


def test_fixed_scene_splits_teacher_only_inversion_and_transfer(tmp_path):
    config = load_config("configs/smoke.yaml")
    config.update({"frames": 9, "height": 32, "width": 32})
    config["probe"].update(
        {
            "scenes": 6,
            "targets": ["height"],
            "steps": [4],
            "integrators": ["heun"],
            "layers": [3],
            "regularization": [0.1],
        }
    )
    captures = {"T": [], "S": []}
    solver_steps = []

    class Backend:
        shape = (1, 3, 2, 2)
        device = torch.device("cpu")

        def __init__(self, cfg, method):
            assert (tmp_path / "splits.json").exists()
            assert cfg["models"]["cfg"] == 1
            assert cfg["features"]["layers"] == [3]
            self.method = method

        def encode(self, frames):
            assert self.method == "T" and frames.shape == (9, 32, 32, 3)
            return (
                torch.tensor(frames[::4, :, :, 0], dtype=torch.float32)
                .reshape(3, 2, 16, 2, 16)
                .mean((2, 4))[None]
                / 255
            )

        def start(self, prompt):
            return prompt

        def at_sigma(self, x, sigma, state, *, capture=True):
            if capture:
                assert sigma in schedule(config, "S")[0][:-1]
                captures[self.method].append(
                    (state, sigma, hashlib.sha256(x.contiguous().numpy()).hexdigest())
                )
            else:
                assert self.method == "T"
                solver_steps.append(sigma)
            return 0.25 * x, {
                "block_3": x.mean((1, 2, 3)).numpy() * (1 if self.method == "T" else -1)
            }

    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        result = probe(config, tmp_path, backend_factory=Backend)
    finally:
        torch.set_num_threads(old_threads)
    assert config["models"]["cfg"] == 5
    assert captures["T"] == captures["S"]
    assert len(solver_steps) == 6 * 2 * 4 * 2
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["status"] == "complete" and manifest["partial_replication"]
    rows = [json.loads(line) for line in (tmp_path / "states.jsonl").read_text().splitlines()]
    assert len(rows) == 6 * 2 * 2 * 4
    assert {row["mode"] for row in rows} == {"inverse", "forward"}
    assert [row["input_sha256"] for row in rows] == [c[-1] for c in captures["S"]]
    for scene in range(6):
        same = [r for r in rows if r["scene"] == scene]
        assert len({r["split"] for r in same}) == 1
        assert {r["vx"] for r in same} == {-1.5, 1.5}
    assert {r["type"] for r in result} == {"linear", "mlp"}
    assert {(r["trained_on"], r["tested_on"]) for r in result} == {
        ("T", "T"),
        ("T", "S"),
        ("S", "S"),
    }
    assert {r["features"] for r in result} == {
        "input",
        "vae_abs_dt",
        "x0",
        "block_3",
        "shuffle_block_3",
        "x0+block_3",
    }
    for joint in (r for r in result if r["features"] == "x0+block_3"):
        base = next(
            r
            for r in result
            if r["features"] == "x0"
            and all(joint[k] == r[k] for k in ("type", "mode", "sigma", "trained_on", "tested_on"))
        )
        assert joint["delta_r2"] == pytest.approx(joint["test_r2"] - base["test_r2"])
    assert result == score_probes(tmp_path)
    with pytest.raises(FileExistsError):
        probe(config, tmp_path, backend_factory=Backend)
    splits = json.loads((tmp_path / "splits.json").read_text())
    splits[0] = "test" if splits[0] == "train" else "train"
    (tmp_path / "splits.json").write_text(json.dumps(splits))
    with pytest.raises(ValueError, match="split"):
        score_probes(tmp_path)


def test_rotation_can_break_transfer_while_refitting_preserves_information():
    samples = []
    for split in ("train", "validation", "test"):
        for value in (-2.0, -1.0, 1.0, 2.0):
            controls = {name: np.zeros(1) for name in ("input", "vae_abs_dt", "x0")}
            samples.append(
                (
                    {"split": split, "vx": value},
                    {
                        m: {**controls, "block_0": np.array([sign * value])}
                        for m, sign in (("T", 1), ("S", -1))
                    },
                )
            )
    settings = {"targets": ["vx"], "layers": [0], "regularization": [0.001], "seed": 7}
    rows = _fit_scores(samples, settings)
    gains = {
        (r["trained_on"], r["tested_on"]): r["delta_r2"]
        for r in rows
        if r["features"] == "x0+block_0" and r["type"] == "linear"
    }
    assert gains["T", "T"] > 0.99
    assert gains["T", "S"] < 0
    assert gains["S", "S"] > 0.99


def test_rejects_free_generation_or_an_unusable_split(tmp_path):
    cfg = load_config("configs/pilot.yaml")
    cfg["probe"]["modes"] = ["free"]
    with pytest.raises(ValueError):
        probe(cfg, tmp_path)
    cfg["probe"].update({"modes": ["forward"], "scenes": 5})
    with pytest.raises(ValueError):
        probe(cfg, tmp_path)
    assert not list(tmp_path.iterdir())
