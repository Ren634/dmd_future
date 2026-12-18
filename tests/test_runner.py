"""CPU contract tests. No pretrained weights or real video generation."""

import csv
import json
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
import torch

from futures_exp.design import branch_grid, load_config, plan, seed_for
from futures_exp.runner import run
from futures_exp.sampling import gaussian, renoise
from futures_exp.storage import collect, prepare
from futures_exp.wan import schedule


class FakeFlow:
    # The next velocity intentionally depends on all preceding corrector states.
    shape = (2, 3, 4, 4)
    device = torch.device("cpu")
    calls: ClassVar[list] = []

    def __init__(self, config, method):
        self.sigmas, self.timesteps = schedule(config, method)
        self.initial_scale = self.timesteps[0] / 1000
        self.metadata = {
            "shape": list(self.shape),
            "initial_scale": self.initial_scale,
            "nfe_per_step": 2 if method.startswith("T") else 1,
        }
        self.method = method

    def start(self, prompt):
        return {"step": 0, "history": [], "prompt": prompt}

    def predict(self, x, index, state):
        self.calls.append((self.method, index))
        assert state["step"] == index
        return 0.2 * x + sum(state["history"]) * 0.1, {"hidden": x.mean((1, 2, 3)).numpy()}

    def step(self, x, velocity, index, state):
        state["history"].append(velocity.clone())
        state["step"] += 1
        return x + (self.sigmas[index + 1] - self.sigmas[index]) * velocity

    def decode(self, x):
        # A bounded non-constant test pattern, preserving the planned RGB shape.
        frame = (torch.sigmoid(x[0]) * 255).byte().permute(1, 2, 0).numpy()
        return np.tile(frame[None], (5, 16, 16, 1))


def test_protocol_and_grid():
    c = load_config("configs/pilot.yaml")
    schedules = {m: schedule(c, m) for m in c["methods"]}
    grid, tasks = plan(c, schedules)
    assert len(grid) == len({p["step"] for p in grid}) == 6
    assert all(0 < p["u"] < 1 and p["step"] < 50 for p in grid)
    assert len({t["id"] for t in tasks}) == len(tasks)
    assert len([t for t in tasks if t["role"] == "ordinary"]) == 640
    assert len([t for t in tasks if t["role"] == "branch" and t["strength"] == 1]) == 2880
    assert len({t["parent_seed"] for t in tasks}) == 160
    assert len({t["branch_seed"] for t in tasks if t["branch"] is not None}) == len(tasks) - 640
    prompts = c["prompts"]
    assert sum(v["camera"] == "fixed" for v in prompts.values()) == 16
    assert all(k not in p["prompt"] for k, p in prompts.items())
    assert not prompts.keys() & load_config("configs/smoke.yaml")["prompts"].keys()
    assert load_config("configs/reference.yaml")["width"] == 832
    g = branch_grid([0.31, 0.32], [1, 0.7, 0.4, 0], [1, 0.9, 0])
    assert [i["step"] for i in g] == [1, 2] and g[-1]["reassigned"]
    with pytest.raises(ValueError):
        branch_grid([0.2, 0.4, 0.6], [1, 0.5, 0], [1, 0.9, 0])


def test_noise_and_limits():
    clean = torch.ones(10000)
    a, b = [gaussian(clean.shape, seed_for("branch", i), "cpu") for i in (0, 1)]
    assert torch.equal(a, gaussian(clean.shape, seed_for("branch", 0), "cpu"))
    assert abs(float(torch.corrcoef(torch.stack((a, b)))[0, 1])) < 0.035
    x = 0.3 * clean + 0.7 * a
    v = a - clean
    assert torch.equal(renoise(x, v, 0.7, 0, b), x)
    torch.testing.assert_close(renoise(x, v, 0.7, 1, b), 0.3 * clean + 0.7 * b)
    torch.testing.assert_close(
        renoise(x, v, 0.7, 0.5, b), 0.3 * clean + 0.7 * (np.sqrt(0.75) * a + 0.5 * b)
    )
    with pytest.raises(ValueError):
        renoise(x, v, 0.7, 1.1, b)


@pytest.fixture
def design():
    c = load_config("configs/smoke.yaml")
    c.update(
        width=64,
        height=64,
        frames=5,
        conditions=["F90"],
        points=[0.35],
        positive_branches=1,
        device="cpu",
    )
    c["models"]["teacher_steps"] = 5
    c["analysis"]["repeats"] = 6
    schedules = {m: schedule(c, m) for m in c["methods"]}
    return c, schedules


def test_partial_resume_corruption_and_recount(design, tmp_path):
    c, schedules = design
    root, meta = prepare(c, schedules, base=tmp_path, test=True)
    with pytest.raises(FileExistsError):
        prepare(c, schedules, directory=root, test=True)
    with pytest.raises(ValueError, match="incompatible"):
        prepare({**c, "seed": 2}, schedules, directory=root, resume=True, test=True)
    count = len(meta["tasks"])
    run(root, meta, backend_factory=FakeFlow)
    saved, records, rows = collect(root)
    assert len(records) == count and saved["models"].keys() == set(c["methods"])
    assert len({(r["id"], r["factor"]) for r in rows}) == len(rows)
    assert {r["identity"]["max_abs_error"] for r in records if r["identity"]} == {0}
    shared = {r["noise_hash"] for r in records if r["task"]["role"] != "positive"}
    independent = {r["noise_hash"] for r in records if r["task"]["role"] == "positive"}
    assert len(shared) == len(independent) == c["parents"]
    assert not shared & independent
    assert all(r["timing"]["nfe"] == r["task"]["nfe"] for r in records)
    assert len(list((root / "blind").glob("*.mp4"))) == 4
    done = (root / "measurements.csv").read_bytes()
    # Resume must not even construct the real backend if all results are valid.
    FakeFlow.calls.clear()
    same, again = prepare(c, schedules, base=tmp_path, resume=True, test=True)
    assert root == same and run(same, again) == count
    assert done == (root / "measurements.csv").read_bytes()
    task = next(t for t in meta["tasks"] if t["role"] == "branch")
    path = root / "tasks" / task["id"] / "video.mp4"
    path.write_bytes(b"bad")
    assert len(collect(root)[1]) == count - 1
    assert run(root, meta, backend_factory=FakeFlow) == count
    assert FakeFlow.calls[0] == ("T", task["step"])
    assert len(FakeFlow.calls) == len(schedules["T"][1]) - task["step"] + 1
    assert path.stat().st_size > 3 and len(list((root / "quarantine").iterdir())) == 1
    # Invalid state and missing output together force reconstruction of just this prefix.
    (root / "states" / str(task["parent_seed"]) / f"{task['step']}.pt").write_bytes(b"bad")
    path.unlink()
    FakeFlow.calls.clear()
    assert run(root, meta, backend_factory=FakeFlow) == count
    assert FakeFlow.calls[0] == ("T", 0)
    assert len(list((root / "quarantine").iterdir())) == 3
    assert len(list(csv.DictReader((root / "measurements.csv").read_text().splitlines()))) == len(
        rows
    )
    logged = [json.loads(line) for line in (root / "jobs.jsonl").read_text().splitlines()]
    assert sum(e["status"] == "complete" for e in logged) == count + 2
    assert done == (root / "measurements.csv").read_bytes()


def test_failure_is_audited_and_retry_is_selective(design, tmp_path):
    c, schedules = design
    c.update(methods=["T", "S"], identity=False, positive_branches=0)
    root, meta = prepare(c, schedules, directory=tmp_path, test=True)

    class MissingStudent(FakeFlow):
        def __init__(self, config, method):
            if method == "S":
                raise FileNotFoundError("student missing")
            super().__init__(config, method)

    with pytest.raises(RuntimeError, match="student missing"):
        run(root, meta, backend_factory=MissingStudent)
    assert "未完了" in (root / "STATUS.md").read_text()
    assert {r["method"] for r in collect(root)[2]} == {"T"}
    FakeFlow.calls.clear()
    run(root, meta, backend_factory=FakeFlow)
    assert {m for m, i in FakeFlow.calls} == {"S"}
    assert "生成完了" in (root / "STATUS.md").read_text()


def test_config_validation(tmp_path):
    path = Path(tmp_path) / "invalid.yaml"
    path.write_text("extends: invalid.yaml\n")
    with pytest.raises(ValueError, match="cyclic"):
        load_config(path)


def test_offline_analysis_and_sharding(design, tmp_path, capsys):
    from futures_exp.__main__ import main

    c, schedules = design
    c.update(conditions=["F90", "R90"], methods=["T", "S"])
    root, meta = prepare(c, schedules, directory=tmp_path, test=True)
    for shard in (1, 0):
        run(root, meta, backend_factory=FakeFlow, shard=shard, shards=2)
    assert len(collect(root)[1]) == len(meta["tasks"])
    FakeFlow.calls.clear()
    before = (root / "measurements.csv").read_bytes()
    main(["analyze", "--run-dir", str(root)])
    assert "集計" in capsys.readouterr().out
    assert not FakeFlow.calls
    assert before == (root / "measurements.csv").read_bytes()
    for table in ("times", "residuals", "coverage", "ratios", "budget", "prediction_rank"):
        assert json.loads((root / f"summary/{table}.json").read_text())
    assert (root / "figures/figure1.pdf").read_bytes().startswith(b"%PDF")
    assert "合成テスト" in (root / "REPORT.md").read_text()
    controls = json.loads((root / "summary/controls.json").read_text())
    assert len(controls) == 8
    assert all(r["same_noise"] == r["same_rgb"] == (r["role"] == "identity") for r in controls)
    with pytest.raises(SystemExit):
        main(["plan", "--config", "configs/smoke.yaml", "--cost-from", str(root)])
    with pytest.raises(ValueError, match="invalid shard"):
        run(root, meta, backend_factory=FakeFlow, shard=2, shards=2)


def test_dry_plan_cli(tmp_path, capsys, monkeypatch):
    from futures_exp.__main__ import main

    config = Path("configs/pilot.yaml").resolve()
    monkeypatch.chdir(tmp_path)
    main(["plan", "--config", str(config)])
    estimate = json.loads(capsys.readouterr().out)
    assert estimate["roles"] == {"branch": 5760, "ordinary": 640, "identity": 960, "positive": 320}
    assert estimate["projected_worker_hours"] is None
    assert estimate["missing_costs"] == estimate["videos"]
    assert not list(tmp_path.iterdir())


def test_history_reset_is_separate_from_identity_and_branches(design, tmp_path):
    config, schedules = design
    config["branch_history"] = "reset"
    root, manifest = prepare(config, schedules, base=tmp_path, test=True)
    run(root, manifest, backend_factory=FakeFlow)
    _, records, _ = collect(root)
    outputs = {}
    for rec in records:
        t = rec["task"]
        assert t["reset_history"] == (t["role"] in {"branch", "reset"})
        assert rec["timing"]["nfe"] == t["nfe"]
        if t["method"] == "T" and t["parent"] == 0:
            outputs[t["role"]] = rec["rgb_hash"]
    assert outputs["identity"] == outputs["ordinary"]
    assert outputs["reset"] != outputs["ordinary"]
    assert outputs["reset"] != outputs["branch"]
    with pytest.raises(ValueError, match="identity"):
        plan({**config, "identity": False}, schedules)
    with pytest.raises(ValueError, match="branch_history"):
        plan({**config, "branch_history": "typo"}, schedules)


def test_pool_independent_replicates_and_reject_reused_seeds(design, tmp_path):
    from scripts.contrast_sensitivity import combine

    config, schedules = design
    config["branches"] = 3
    config["branch_history"] = "reset"
    config["measurement"]["red_ball"] = True
    config["analysis"]["rank_factors"] = ["track_vx", "brightness"]
    sources = []
    for i, strengths in enumerate(([1.0, 0.5], [1.0])):
        cfg = {**config, "seed": 100 + i, "strengths": strengths}
        root, manifest = prepare(cfg, schedules, base=tmp_path, test=True)
        run(root, manifest, backend_factory=FakeFlow)
        sources.append((root, collect(root)))
    with pytest.raises(ValueError, match="reused"):
        combine([sources[0], sources[0]], tmp_path / "bad")
    dest = tmp_path / "pooled"
    combine(sources, dest)
    with (dest / "measurements.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert {r["parent"] for r in rows} == {"0", "1", "2", "3"}
    assert {r["strength"] for r in rows if r["role"] == "branch"} == {"1.0"}
    assert all((dest / r["output"]).is_file() for r in rows)
    assert len({(r["id"], r["factor"]) for r in rows}) == len(rows)
    checks = json.loads((dest / "summary/contrast_sensitivity.json").read_text())
    assert {x["total"] for x in checks["motion"]} == {4}
    assert checks["common_conditions"] == []
    reference = json.loads((dest / "summary/time_sensitivity.json").read_text())
    expected = {r["factor"]: r["tau"] for r in reference if r["variant"] == "one_fewer_branch"}
    assert all(x["tau"] == expected[x["factor"]] for x in checks["two_branches"]["times"])
