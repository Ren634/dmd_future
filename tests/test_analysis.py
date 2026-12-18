import numpy as np
import pytest

from futures_exp.analysis import budget, check_teacher_prediction, report


def test_validation_precedes_test_without_student_leakage(tmp_path):
    config = {"analysis": {"prediction_gain": 0.5}, "parents": 8, "conditions": ["A", "B"]}
    manifest = {"config": config, "grid": [{"step": 3, "u": 0.2}, {"step": 7, "u": 0.7}]}
    records = []
    for c, offset in [("A", 10), ("B", -20)]:
        for p, z in enumerate([-3, 1, -1, 3, -2, 2, -4, 4]):
            task = {
                "condition": c,
                "parent": p,
                "role": "ordinary",
                "method": "T",
                "id": c + str(p),
            }
            records.append(
                {"task": task, "rows": [{"factor": "f", "value": offset + z, "valid": True}]}
            )
            folder = tmp_path / "tasks" / task["id"]
            folder.mkdir(parents=True)
            # Earlier test predictions are perfect, but validation is poor. Never select them.
            for step, sign in [(3, -1 if 4 <= p < 6 else 1), (7, -1 if p >= 6 else 1)]:
                np.savez(folder / f"free_{step}.npz", x0=np.array([z * sign + offset], float))
    records.append({"task": {"role": "ordinary", "method": "S"}})
    scores, times, rank = check_teacher_prediction(
        tmp_path,
        manifest,
        records,
        [{"factor": "f", "strength": 1, "tau": 0.4, "group": "physical"}],
    )
    assert scores[0]["test_gain"] > 0.99 and scores[0]["validation_gain"] < 0
    assert times[0]["prediction_time"] == 0.7
    assert times[0]["test_gain_at_crossing"] < 0
    assert scores[1]["split_sizes"] == [8, 4, 4]
    assert rank["spearman"] is None


def test_walltime_projection_keeps_controls_separate():
    tasks = [{"method": "T", "step": 10, "parent_seed": 1, "role": "branch", "nfe": 8}]
    records = [
        {
            "task": {**tasks[0], "step": 6},
            "timing": {
                "nfe": 16,
                "generation_s": 6,
                "wall_s": 10,
                "peak_vram": 100,
                "output_bytes": 50,
            },
        }
    ]
    result = budget(tasks, records, checkpoint_bytes=32)
    assert result["projected_worker_hours"] == pytest.approx(7 / 3600)
    assert result["projected_bytes"] == 82
    assert budget(tasks + [{**tasks[0], "role": "identity"}], records)["missing_costs"] == 1


def test_report_reserves_inference_for_complete_pilot():
    config = {"stage": "pilot", "parents": 8, "analysis": {"max_invalid": 0.25}}
    meta = {"config": config, "tasks": [{}], "test": False}
    records = [{"task": {"method": "T", "condition": "F01", "role": "ordinary"}}]
    tables = {
        "budget": {"observed_nfe": 12},
        "ratios": [
            {
                "method": "S",
                "factor": "dx",
                "group": "physical",
                "n_conditions": 2,
                "rho": 0.25,
                "exploratory": False,
                "rho_low": 0.1,
                "rho_high": 0.9,
                "diff": -1,
                "rho_invalid": 0.1,
            }
        ],
        "correlations": [
            {
                "method": "S",
                "spearman": 0.88,
                "spearman_low": -0.1,
                "spearman_high": 1,
                "spearman_invalid": 0.1,
                "n_factors": 5,
                "exploratory": False,
            }
        ],
    }
    output = report(meta, records, tables)
    assert "|低下|" in output and "正の関連" not in output
    meta["tasks"].append({})
    output = report(meta, records, tables)
    assert "|低下|" not in output and "未完了" in output
    config["stage"] = "smoke"
    meta["tasks"].pop()
    assert "|低下|" not in report(meta, records, tables)
