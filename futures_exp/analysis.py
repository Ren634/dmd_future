"""Offline diagnostics and reporting. No weight access or sampler execution."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

from .stats import summarize
from .storage import collect, write_json


def budget(tasks, records, *, checkpoint_bytes=0):
    """Scale observed costs by actual remaining NFE, separately per method and role."""
    costs = defaultdict(list)
    for record in records:
        t = record["task"]
        costs[t["method"], t["role"], t["step"]].append(record["timing"])
    measured = []
    for (method, role, step), samples in sorted(costs.items()):
        peaks = [s["peak_vram"] for s in samples if s["peak_vram"] is not None]
        measured.append(
            dict(
                method=method,
                role=role,
                step=step,
                count=len(samples),
                peak_vram=max(peaks) if peaks else None,
                **{
                    k: float(np.mean([s[k] for s in samples]))
                    for k in ("wall_s", "generation_s", "nfe", "output_bytes")
                },
            )
        )
    seconds, size, unknown = 0.0, 0.0, 0
    for task in tasks:
        choices = [
            m for m in measured if m["method"] == task["method"] and m["role"] == task["role"]
        ]
        if not choices:
            unknown += 1
            continue
        m = min(choices, key=lambda m: abs(m["step"] - task["step"]))
        seconds += m["wall_s"] + (task["nfe"] / m["nfe"] - 1) * m["generation_s"]
        size += m["output_bytes"]
    snapshots = {(t["parent_seed"], t["step"]) for t in tasks if t["role"] == "branch"}
    return {
        "videos": len(tasks),
        "roles": dict(Counter(t["role"] for t in tasks)),
        "nfe": sum(t["nfe"] for t in tasks),
        "measured": measured,
        "missing_costs": unknown,
        "projected_worker_hours": seconds / 3600 if not unknown else None,
        "projected_bytes": round(size + checkpoint_bytes * len(snapshots)) if not unknown else None,
        "observed_nfe": sum(r["timing"]["nfe"] for r in records),
    }


def check_teacher_prediction(root, manifest, records, times):
    """Predict within-prompt variation from the clean estimate on unbranched T paths.

    Hold out parent IDs before looking at targets. Center inputs and targets on
    training seeds *within each condition*. No student column enters this check.
    """
    n = manifest["config"]["parents"]
    if n < 5:
        return [], [], {"reason": "need_at_least_five_parents"}
    holdout = max(1, n // 4)
    teacher = [r for r in records if r["task"]["method"] == "T" and r["task"]["role"] == "ordinary"]
    validation = n - 2 * holdout
    scores, crossings = [], []
    threshold = manifest["config"]["analysis"]["prediction_gain"]
    main = {
        r["factor"]: r["tau"]
        for r in times
        if r["strength"] == 1 and r.get("rank_factor", r["group"] != "aux")
    }
    labels = [{f["factor"]: f["value"] for f in r["rows"] if f["valid"]} for r in teacher]
    for point in manifest["grid"]:
        estimates = []
        for record in teacher:
            path = root / "tasks" / record["task"]["id"] / f"free_{point['step']}.npz"
            with np.load(path, allow_pickle=False) as feature:
                estimates.append(feature["x0"])
        for factor in sorted(main):
            splits = [[], [], []]
            for c in manifest["config"]["conditions"]:
                indices = [
                    i
                    for i, r in enumerate(teacher)
                    if r["task"]["condition"] == c and factor in labels[i]
                ]
                train = [i for i in indices if teacher[i]["task"]["parent"] < validation]
                if len(train) < 2:
                    continue
                baseline = np.mean([labels[i][factor] for i in train])
                center = np.mean([estimates[i] for i in train], axis=0)
                for i in indices:
                    p = teacher[i]["task"]["parent"]
                    split = 0 if p < validation else 1 if p < n - holdout else 2
                    splits[split].append((estimates[i] - center, labels[i][factor] - baseline))
            if not all(splits):
                continue
            x, y = zip(*splits[0])
            estimator = Ridge(alpha=1.0, fit_intercept=False).fit(np.asarray(x), np.asarray(y))
            result = {"factor": factor, "u": point["u"], "split_sizes": list(map(len, splits))}
            for key, split_rows in zip(("validation", "test"), splits[1:], strict=True):
                x, y = zip(*split_rows)
                base_sse = np.sum(np.square(y))
                sse = np.sum((np.asarray(y) - estimator.predict(np.asarray(x))) ** 2)
                result[key + "_gain"] = float(1 - sse / base_sse) if base_sse > 0 else None
            scores.append(result)
    for factor, tau in main.items():
        hit = next(
            (
                s
                for s in scores
                if s["factor"] == factor
                and s["validation_gain"] is not None
                and s["validation_gain"] > threshold
            ),
            None,
        )
        crossings.append(
            {
                "factor": factor,
                "threshold": threshold,
                "tau": tau,
                "prediction_time": hit["u"] if hit else None,
                "test_gain_at_crossing": hit["test_gain"] if hit else None,
            }
        )
    pairs = [
        (r["prediction_time"], r["tau"])
        for r in crossings
        if r["prediction_time"] is not None and r["tau"] is not None
    ]
    rank = None
    if pairs and all(len(set(x)) > 1 for x in zip(*pairs)):
        rank = float(spearmanr(*zip(*pairs)).statistic)
    return (
        scores,
        crossings,
        {
            "spearman": rank,
            "n_factors": len(pairs),
            "first_validation": validation,
            "first_test": n - holdout,
            "mode": "free",
            "feature": "pooled_x0",
        },
    )


def report(manifest, records, tables):
    cfg = manifest["config"]
    total = len(manifest["tasks"])
    complete = len(records) == total
    pilot = cfg["stage"] == "pilot" and complete and not manifest["test"]
    summary = tables["budget"]
    groups = Counter(r["task"]["method"] for r in records if r["task"]["role"] == "ordinary")
    branch_counts = Counter(r["task"]["role"] for r in records)
    headline = "合成テスト" if manifest["test"] else cfg["stage"]
    lines = [
        f"# 動画の条件付き分散と決定時刻（{headline}）",
        "",
        f"検証済み {len(records)} / {total} 件。通常動画は {dict(groups)}。",
        (
            f"分岐 {branch_counts['branch']} 件、無摂動 {branch_counts['identity']} 件、"
            f"無摂動・履歴消去 {branch_counts['reset']} 件、"
            f"開始時の引き直し {branch_counts['positive']} 件。保存済み動画の NFE は {summary['observed_nfe']}。"
        ),
        (
            f"条件数 {len({r['task']['condition'] for r in records})}、"
            f"設計上の親数は条件当たり {cfg['parents']}。"
        ),
        "",
        "## H2　通常生成の分散比",
        "",
        "|群|因子|区分|条件数|ρ|95%区間|分散差|判定|",
        "|---|---|---|---:|---:|---|---:|---|",
    ]

    def number(x):
        return "欠測" if x is None else f"{x:.4g}"

    for row in tables["ratios"]:
        low, high = row["rho_low"], row["rho_high"]
        verdict = "保留"
        if (
            pilot
            and not row["exploratory"]
            and row["rho"] is not None
            and low is not None
            and row["rho_invalid"] <= cfg["analysis"]["max_invalid"]
        ):
            verdict = "低下" if high < 1 else "増加" if low > 1 else "保留"
        lines.append(
            f"|{row['method']}|{row['factor']}|{row['group']}|{row['n_conditions']}|"
            f"{number(row['rho'])}|{number(low)} 〜 {number(high)}|{number(row['diff'])}|{verdict}|"
        )
    lines.extend(["", "## H4　教師の決定時刻と分散比", ""])
    if not tables["correlations"]:
        lines.append("比較可能な群がないため保留。")
    for row in tables["correlations"]:
        low, high = row["spearman_low"], row["spearman_high"]
        verdict = "保留"
        if pilot and not row["exploratory"] and low is not None:
            verdict = "正の関連" if low > 0 else "負の関連" if high < 0 else "保留"
        label = "（探索的）" if row["exploratory"] else ""
        lines.append(
            f"- {row['method']} は {row['n_factors']} 因子、Spearman {number(row['spearman'])}、"
            f"95% 区間 {number(low)} 〜 {number(high)}、無効反復率 {number(row['spearman_invalid'])}。"
            f"{verdict}{label}。"
        )
    times = [r for r in tables.get("times", []) if r["strength"] == 1 and r["group"] != "aux"]
    if times:
        lines.extend(
            ["", "|因子|条件数|τ|95%区間|打ち切り・欠測|再交差数|", "|---|---:|---:|---|---|---:|"]
        )
        for entry in times:
            reason = {None: "なし", "left": "左", "right": "右", "missing": "欠測"}[entry["censor"]]
            lines.append(
                f"|{entry['factor']}|{entry['n_conditions']}|{number(entry['tau'])}|"
                f"{number(entry['tau_low'])} 〜 {number(entry['tau_high'])}|"
                f"{reason}|{number(entry['recrossings'])}|"
            )
    controls = tables.get("controls", [])
    if controls:
        lines.extend(["", "### 教師の分岐対照", ""])
        for role, description in [
            ("positive", "開始時引き直し"),
            ("identity", "無摂動再開"),
            ("reset", "無摂動・履歴消去"),
        ]:
            matched = [r for r in controls if r["role"] == role and r["same_rgb"] is not None]
            if matched:
                same = sum(r["same_rgb"] for r in matched)
                lines.append(
                    f"- {description}で親と全フレームが画素単位で一致した動画は {same} / {len(matched)} 件。"
                )
    lines.extend(
        [
            "",
            (
                "τ は生成進捗上の最初の下方交差。打ち切りと再交差は summary/times.json、"
                "順位の頑健性は summary/rank_sensitivity.json、独立確認は summary/prediction_rank.json に記録。"
            ),
            "S+R の評価は分散比の変化、分布距離、画質の代理指標、判定可能率に分ける。",
            "",
            "## 制約と次の検証",
            "",
        ]
    )
    if not complete:
        lines.append("未完了。STATUS.md の手順で欠けた動画を再開し、再集計する。")
    if not pilot:
        lines.append("この集計から研究仮説の支持を判定しない。")
    lines += [
        (
            "画面上の運動は実空間の重力を示さない。CFG と solver の差を含む。"
            "盲検用動画で追跡とカットを確認する。物理と対照の τ が重なる範囲も照合する。"
        ),
        (
            "閾値、強度、測定成功率に対して順位が安定する場合に限り、初回区間の交換を次の検証候補とする。"
            "不安定な場合は有効条件と親数を見直す。"
        ),
        (
            "H3 の文言差は summary/ordinal.json。定量傾きと H1 は別の Toy・プローブ評価が必要。"
            "H5・H6 は本集計の対象外。"
        ),
        "",
        (
            "設定と採用規則は protocol.md、推定値は summary/、図は figures/、"
            "失敗と再試行は jobs.jsonl を参照。"
        ),
    ]
    return "\n".join(lines) + "\n"


def analyze(root: Path):
    manifest, records, rows = collect(root)
    if not records:
        raise ValueError("no verified outputs to analyze")
    options = dict(manifest["config"]["analysis"])
    options.pop("prediction_gain")
    tables = summarize(rows, **options)
    snapshots = [p.stat().st_size for p in (root / "states").glob("*/*.pt")]
    tables["budget"] = budget(
        manifest["tasks"], records, checkpoint_bytes=float(np.mean(snapshots)) if snapshots else 0
    )
    tables["prediction_scores"], tables["prediction_times"], tables["prediction_rank"] = (
        check_teacher_prediction(root, manifest, records, tables["times"])
    )
    parents = {
        r["task"]["parent_seed"]: r
        for r in records
        if r["task"]["role"] == "ordinary" and r["task"]["method"] == "T"
    }
    tables["controls"] = []
    thumbs = defaultdict(list)
    for rec in records:
        t = rec["task"]
        if t["role"] == "ordinary":
            thumbs[t["method"], t["condition"]].append(rec["diagnostics"]["rgb_thumbnail"])
        elif t["role"] in {"identity", "reset", "positive"}:
            parent = parents.get(t["parent_seed"])
            tables["controls"].append(
                {
                    "id": t["id"],
                    "role": t["role"],
                    "condition": t["condition"],
                    "parent": t["parent"],
                    "step": t["step"],
                    "branch": t["branch"],
                    **rec["identity"],
                    "same_noise": rec["noise_hash"] == parent["noise_hash"] if parent else None,
                    "same_rgb": rec["rgb_hash"] == parent["rgb_hash"] if parent else None,
                }
            )
    tables["rgb_thumbnail_diversity"] = [
        {
            "method": m,
            "condition": c,
            "n": len(values),
            "mean_pairwise_l2": float(pdist(values).mean()) if len(values) > 1 else None,
        }
        for (m, c), values in thumbs.items()
    ]
    output = root / "summary"
    output.mkdir(exist_ok=True)
    for name, table in tables.items():
        write_json(output / f"{name}.json", table)
    from .figures import draw

    draw(root, manifest, records, tables)
    (root / "REPORT.md").write_text(report(manifest, records, tables))
    return len(records)
