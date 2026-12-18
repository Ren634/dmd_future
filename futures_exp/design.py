"""Immutable inputs, deterministic nested sampling and pre-generation planning."""

import hashlib
import json
import os
import platform
import shutil
import subprocess
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment


def digest(data):
    payload = json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def seed_for(*keys):
    """Keep all entropy in Torch's portable signed range, separate streams by role."""
    return int(digest(keys)[:15], 16)


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_config(source: str | Path) -> dict:
    path = Path(source).resolve()
    seen = set()
    chain = []
    while path not in seen:
        seen.add(path)
        block = yaml.safe_load(path.read_text())
        if "prompts" in block:
            block["prompts"] = yaml.safe_load((path.parent / block["prompts"]).read_text())
        chain.append(block)
        if "extends" not in block:
            break
        path = (path.parent / block.pop("extends")).resolve()
    else:
        raise ValueError("cyclic config inheritance")
    config: dict = {}
    for block in reversed(chain):
        for key, value in block.items():
            if isinstance(value, dict) and key in config and key != "prompts":
                config[key].update(value)
            else:
                config[key] = value
    ids = config["conditions"]
    config["prompts"] = {key: config["prompts"][key] for key in ids}
    for name in ("conditions", "points", "strengths", "methods"):
        items = config[name]
        if not items or len(items) != len(set(items)):
            raise ValueError(f"{name} must be unique and nonempty")
    if not set(config["methods"]) <= {"T", "T4", "S", "S+R"} or "T" not in config["methods"]:
        raise ValueError("methods must include T")
    if config["parents"] < 2 or config["branches"] < 2 or config["positive_branches"] < 0:
        raise ValueError("need at least two parents and two branches")
    if 1 not in config["strengths"] or any(not 0 < x <= 1 for x in config["strengths"]):
        raise ValueError("strengths must include 1 and be in (0, 1]")
    if (
        config["frames"] < 5
        or config["frames"] % 4 != 1
        or config["fps"] <= 0
        or any(config[k] <= 0 or config[k] % 16 for k in ("height", "width"))
    ):
        raise ValueError("Wan expects 4n+1 frames and spatial multiples of 16")
    return config


def branch_grid(points, teacher, student):
    """Use the teacher progress axis for *both* the requests and the actual grid."""
    sigma = np.asarray(teacher, float)
    if not np.all(np.diff(sigma) < 0) or len(points) > len(sigma) - 2:
        raise ValueError("need distinct interior teacher sigma boundaries")
    progress = (sigma[0] - sigma) / (sigma[0] - sigma[-1])
    target = np.array(
        [(sigma[0] - student[1]) / (sigma[0] - sigma[-1]) if p == "student" else p for p in points],
        float,
    )
    if not np.all((target > 0) & (target < 1)):
        raise ValueError("control endpoints cannot be measurement points")
    distances = abs(target[:, None] - progress[None, 1:-1])
    requests, columns = linear_sum_assignment(distances)
    grid = []
    for req, col in zip(requests, columns, strict=True):
        step = int(col + 1)
        nearest = int(np.argmin(distances[req])) + 1
        grid.append(
            {
                "request": points[req],
                "target": float(target[req]),
                "step": step,
                "nearest": nearest,
                "reassigned": nearest != step,
                "sigma": float(sigma[step]),
                "u": float(progress[step]),
                "error": float(progress[step] - target[req]),
            }
        )
    return sorted(grid, key=lambda d: d["step"])


def plan(config, schedules):
    grid = branch_grid(config["points"], schedules["T"][0], schedules["S"][0])
    history = config.get("branch_history", "carry")
    if history not in {"carry", "reset"} or (history == "reset" and not config["identity"]):
        raise ValueError("branch_history must be carry or reset, with identity controls for reset")
    tasks = []
    for method in config["methods"]:
        for condition in config["conditions"]:
            for parent in range(config["parents"]):
                seed = seed_for("parent", config["seed"], condition, parent)
                common = {
                    "method": method,
                    "condition": condition,
                    "parent": parent,
                    "parent_seed": seed,
                    "expected_branches": config["branches"],
                    "specified": config["prompts"][condition]["specified"],
                }
                requests = [("ordinary", None, 0, None, None)]
                if method == "T":
                    for point in grid:
                        for strength in config["strengths"]:
                            requests.extend(
                                ("branch", b, point["step"], strength, point["u"])
                                for b in range(config["branches"])
                            )
                        if config["identity"]:
                            requests.append(("identity", 0, point["step"], 0.0, point["u"]))
                        if history == "reset":
                            requests.append(("reset", 0, point["step"], 0.0, point["u"]))
                    requests.extend(
                        ("positive", b, 0, 1.0, 0.0) for b in range(config["positive_branches"])
                    )
                for role, branch, step, strength, u in requests:
                    branch_seed = (
                        None if branch is None else seed_for(role, seed, step, strength, branch)
                    )
                    nfe = len(schedules[method][1]) - step + int(role == "branch")
                    if method in {"T", "T4"} and config["models"]["cfg"] != 1:
                        nfe *= 2
                    task = dict(
                        **common,
                        role=role,
                        branch=branch,
                        step=step,
                        strength=strength,
                        u=u,
                        branch_seed=branch_seed,
                        nfe=nfe,
                    )
                    if history == "reset":
                        task["reset_history"] = role in {"branch", "reset"}
                    task["id"] = digest(task)[:24]
                    tasks.append(task)
    return grid, tasks


def environment():
    import imageio_ffmpeg
    import torch

    packages = {}
    for name in (
        "torch",
        "diffusers",
        "transformers",
        "numpy",
        "scipy",
        "opencv-python-headless",
        "matplotlib",
        "scikit-learn",
        "imageio-ffmpeg",
        "accelerate",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    gpus = []
    for i in range(torch.cuda.device_count()):
        with torch.cuda.device(i):
            free, total = torch.cuda.mem_get_info()
            gpus.append(
                {
                    "index": i,
                    "name": torch.cuda.get_device_name(),
                    "free": free,
                    "total": total,
                    "bf16": torch.cuda.is_bf16_supported(),
                }
            )
    git = None
    if shutil.which("git"):
        git = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        ).stdout.strip()
    return {
        "python": platform.python_version(),
        "packages": packages,
        "cuda": torch.version.cuda,
        "gpus": gpus,
        "free_bytes": shutil.disk_usage(".").free,
        "git": git or None,
        "ffmpeg": imageio_ffmpeg.get_ffmpeg_version(),
        "allocation": {
            k: os.environ[k]
            for k in (
                "SLURM_JOB_ID",
                "SLURM_JOB_END_TIME",
                "SLURM_CPUS_PER_TASK",
                "PBS_JOBID",
                "JOB_ID",
                "CUDA_VISIBLE_DEVICES",
            )
            if k in os.environ
        },
    }


def protocol(config, grid, tasks):
    a = config["analysis"]
    counts = dict(Counter(t["role"] for t in tasks))
    history = (
        "分岐時に UniPC の履歴を消去し、同じ時刻から低次で再始動する。"
        "各点で履歴保持と履歴消去の無摂動対照を両方作る。"
        if config.get("branch_history") == "reset"
        else "分岐前の履歴を維持する。"
    )
    return f"""# 測定前に固定した手順

段階は {config["stage"]}。{config["width"]}×{config["height"]}、{config["frames"]} フレーム、
{config["fps"]} fps。条件数 {len(config["conditions"])}、親数 {config["parents"]}、枝数 {config["branches"]}。
動画数の内訳は {counts}。計画 NFE は {sum(t["nfe"] for t in tasks)}（CFG の両側と再加噪用予測を含む）。
設定変更時は別 run とし、変更理由は {config.get("reason", "初期設定")}。

- H2 は通常生成での条件内不偏分散の比と差。各条件の比を等重みで平均する。
  教師の計測下限以下は比を欠測とする。二値は確率も報告する。
- H4 は教師の分岐だけで決めた τ と各手法の ρ の正の順位相関。
  生成進捗 u = (σ開始 − σ)/(σ開始 − σ終了)。主設定は λ=1、R < 0.5 の初回交差。
  打ち切りを端点で置換しない。{history}λ=0 と開始時の引き直しは対照に限る。
  順位相関の候補は {a.get("rank_factors", "補助指標を除く全因子")}。
  {config.get("protocol_note", "")}
- 事前指定した位置・運動・物理イベントとカメラ・色・テクスチャを対象とする。
  判定不能例の値は欠測のまま、全試行の判定可能率と破綻率を表示する。
  全枝のある親が最低 {a["min_parents"]} 件、全時刻で有効な条件の平均を用いる。
  下限（分散単位、未指定は 0）は {a["floors"]}。採用基準は計測設定に従う。
- 条件と親を対応させた {a["repeats"]} 回の再標本化で 95% 区間を推定する。
  有効因子 {a["min_factors"]} 未満、物理と対照の両方がない場合、判定可能率 {a["min_valid_rate"]} 未満、
  無効反復率 {a["max_invalid"]} 超または打ち切り率 {a["max_censored"]} 超は探索的とする。
  区間が帰無値を含むとき、未完了時、スモークでは判定を保留する。
- H3 の定量傾きは Toy の高さに対する平均落下時間二乗で評価。文言対は順序差のみ。
  H1 は同じ入力と分割で線形・MLP、転移と再学習を比較する。
  独立確認の基準は条件だけの予測を上回る検証 R² の増分 {a["prediction_gain"]}。
- 代表例は設定先頭の条件で親番号の小さい順に各群最大16件。目視検査用動画は各条件・群の親0。
  Figure 1 には dx、x0、brightness の曲線と S の散布図を使う。S 欠測時の順は T4、S+R。
  画面上の運動は物理量の代理指標。T4、S、S+R との比較は蒸留だけの効果に帰さない。

## 分岐点と計測設定

```json
{json.dumps({"grid": grid, "measurement": config["measurement"]}, indent=2, ensure_ascii=False)}
```
"""
