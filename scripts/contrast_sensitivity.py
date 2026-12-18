"""Extra matched-sample and solver-control checks for a completed contrast run."""

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from futures_exp.analysis import budget, check_teacher_prediction, report
from futures_exp.design import checksum
from futures_exp.figures import draw
from futures_exp.stats import summarize
from futures_exp.storage import collect, write_json


def sensitivity(cfg: dict, records: list, rows: list, output: Path):
    opts = dict(cfg["analysis"])
    opts.pop("prediction_gain")
    factors = opts["rank_factors"]
    curves = json.loads((output / "curves.json").read_text())
    identified = {
        t["factor"]
        for t in json.loads((output / "times.json").read_text())
        if t["strength"] == 1 and t["rank_factor"] and t["tau"] is not None
    }
    conditions = set(cfg["conditions"])
    matched = conditions.copy() if identified else set()
    for row in curves:
        if row["factor"] in factors and row["strength"] == 1:
            conditions.intersection_update(row["conditions"])
            if row["factor"] in identified:
                matched.intersection_update(row["conditions"])
    # Teacher branch coverage alone determines the common prompt set.
    report: dict = {"common_conditions": sorted(conditions), "identified_common": sorted(matched)}
    selected = [
        row
        for row in rows
        if row["factor"] in factors
        and row["method"] in ("S", "T")
        and (row["role"] == "ordinary" or (row["role"] == "branch" and row["strength"] == 1))
    ]
    valid = defaultdict(set)
    for row in selected:
        if row["role"] == "ordinary" and row["valid"]:
            valid[row["factor"], row["parent_seed"]].add(row["method"])
    paired = [
        {**r, "valid": False, "reason": "unpaired"}
        if r["role"] == "ordinary" and len(valid[r["factor"], r["parent_seed"]]) < 2
        else r
        for r in selected
    ]
    variants = [("paired_ts", paired, opts), ("min_three", selected, {**opts, "min_parents": 3})]
    if cfg["branches"] == 3:
        # The main estimator requires all three branches. Reproduce the existing
        # one_fewer_branch sensitivity with paired bootstrap intervals as well.
        two = [r for r in selected if r["role"] == "ordinary"]
        groups = defaultdict(list)
        for r in selected:
            if r["role"] == "branch":
                groups[r["factor"], r["parent_seed"], r["step"]].append(r)
        for candidates in groups.values():
            ordered = sorted(candidates, key=lambda r: (not r["valid"], r["branch"]))
            if len(ordered) != 3:
                raise ValueError("expected three branch attempts per parent and time")
            two.extend(
                {**r, "branch": i, "expected_branches": 2} for i, r in enumerate(ordered[:2])
            )
        variants.append(("two_branches", two, opts))
    if conditions:
        variants.append(("common", [r for r in selected if r["condition"] in conditions], opts))
    if matched and matched != conditions:
        # Retain the all-candidate result above, even when its intersection
        # is empty. Match the factors with measured teacher times separately.
        variants.append(
            (
                "common_measured",
                [r for r in selected if r["condition"] in matched],
                {**opts, "rank_factors": sorted(identified)},
            )
        )
    for label, subset, options in variants:
        tables = summarize(subset, **options)
        report[label] = {k: tables[k] for k in ("ratios", "times", "correlations", "conditions")}

    speed = defaultdict(list)
    windows = defaultdict(list)
    for rec in records:
        t = rec["task"]
        if t["role"] != "ordinary":
            continue
        value = next(r["value"] for r in rec["rows"] if r["factor"] == "track_speed")
        key = t["method"], t["condition"]
        if value is not None:
            start, end = rec["diagnostics"]["track_window"]
            windows[key].append(end - start)
            speed[key].append(value * cfg["width"])
    report["motion"] = []
    if cfg["width"] != cfg["height"]:
        raise ValueError("the pixel velocity threshold assumes square frames")
    for method in cfg["methods"]:
        for c in cfg["conditions"]:
            values = speed[method, c]
            count = sum(v > 4 for v in values)
            report["motion"].append(
                {
                    "method": method,
                    "condition": c,
                    "total": cfg["parents"],
                    "valid": len(values),
                    "over_4px_s": count,
                    "rate": count / len(values) if values else None,
                    "median_frames": float(np.median(windows[method, c])) if values else None,
                }
            )

    # Use identical (condition, parent, step) triplets for both errors. Average
    # valid branches within each parent first so failures never add weight.
    ordinary = {}
    reset = {}
    branches = defaultdict(list)
    for r in rows:
        if r["method"] != "T" or r["factor"] not in factors or not r["valid"]:
            continue
        key = r["factor"], r["parent_seed"]
        if r["role"] == "ordinary":
            ordinary[key] = r["value"]
        elif r["role"] == "reset":
            reset[key, r["step"]] = r["value"]
        elif r["role"] == "branch" and r["strength"] == 1:
            branches[key, r["step"]].append(r["value"])
    errors = defaultdict(list)
    for (key, step), reference in reset.items():
        if key in ordinary and branches[key, step]:
            y = ordinary[key]
            impact = np.mean(np.abs(np.asarray(branches[key, step]) - y))
            errors[key[0], step].append([abs(reference - y), impact])
    report["reset_impact"] = []
    for (name, step), pairs in sorted(errors.items()):
        reset_mae, branch_mae = np.mean(pairs, axis=0)
        report["reset_impact"].append(
            {
                "factor": name,
                "step": step,
                "parents": len(pairs),
                "reset_mae": float(reset_mae),
                "branch_mae": float(branch_mae),
            }
        )
    write_json(output / "contrast_sensitivity.json", report)


def combine(sources, output: Path):
    """Pool only the common design. Preserve the original IDs and raw records."""
    merged = []
    measurements = []
    source_info = []
    seeds = set()
    hashes = set()
    reference = None
    offset = 0
    for root, (manifest, records, rows) in sources:
        config = manifest["config"]
        shared = {
            k: v
            for k, v in config.items()
            if k not in {"strengths", "seed", "reason", "protocol_note"}
        }
        design = [
            shared,
            *(manifest[k] for k in ("grid", "models", "sources", "schedules", "test")),
        ]
        if reference is None:
            reference = design
        if design != reference or 1 not in config["strengths"]:
            raise ValueError("incompatible protocols, models or schedules")
        if (
            len(records) != len(manifest["tasks"])
            or checksum(root / "protocol.md") != manifest["protocol_sha256"]
        ):
            raise ValueError("incomplete run or modified protocol")
        info = {
            "run": root.name,
            "fingerprint": manifest["fingerprint"],
            "seed": config["seed"],
            "parent_offset": offset,
            "protocol_sha256": manifest["protocol_sha256"],
        }
        source_info.append(info)
        for rec in records:
            task = rec["task"]
            if task["role"] == "branch" and task["strength"] != 1:
                continue
            if task["method"] == "T" and task["role"] == "ordinary":
                if task["parent_seed"] in seeds or rec["noise_hash"] in hashes:
                    raise ValueError("reused parent seed or initial noise")
                seeds.add(task["parent_seed"])
                hashes.add(rec["noise_hash"])
            merged.append({**rec, "task": {**task, "parent": task["parent"] + offset}})
        for r in rows:
            if r["role"] != "branch" or r["strength"] == 1:
                measurements.append(
                    {
                        **r,
                        "parent": r["parent"] + offset,
                        "output": os.path.relpath(root / r["output"], output),
                    }
                )
        offset += config["parents"]
    if output.exists() and any(output.iterdir()):
        prior = output / "sources.json"
        if not prior.is_file() or json.loads(prior.read_text()) != source_info:
            raise ValueError("choose a new analysis directory")
    summary = output / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    write_json(output / "sources.json", source_info)
    # The predictor reads only the verified, unbranched teacher features.
    folder = output / "tasks"
    folder.mkdir(exist_ok=True)
    for root, (_, records, _) in sources:
        for rec in records:
            t = rec["task"]
            if t["method"] != "T" or t["role"] != "ordinary":
                continue
            target = root / "tasks" / t["id"]
            link = folder / t["id"]
            if not link.exists():
                link.symlink_to(os.path.relpath(target, folder), target_is_directory=True)
            if not link.samefile(target):
                raise ValueError("unexpected feature directory")
    with (output / "measurements.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(measurements[0]))
        writer.writeheader()
        writer.writerows(measurements)
    config = {**sources[0][1][0]["config"], "parents": offset, "strengths": [1.0]}
    opts = dict(config["analysis"])
    opts.pop("prediction_gain")
    tables = summarize(measurements, **opts)
    meta = {
        "config": config,
        "tasks": [r["task"] for r in merged],
        "test": sources[0][1][0]["test"],
        "grid": sources[0][1][0]["grid"],
    }
    tables["budget"] = budget(meta["tasks"], merged)
    tables["prediction_scores"], tables["prediction_times"], tables["prediction_rank"] = (
        check_teacher_prediction(output, meta, merged, tables["times"])
    )
    for name, table in tables.items():
        write_json(summary / f"{name}.json", table)
    draw(output, meta, merged, tables)
    (output / "REPORT.md").write_text(
        report(meta, merged, tables)
        + "\n統合解析は通常生成、対照と λ=1 のみ。各実験の設定と出典は sources.json を参照。\n"
    )
    sensitivity(config, merged, measurements, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--replication", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if bool(args.replication) != bool(args.output):
        parser.error("supply both --replication and --output to pool two runs")
    runs = [args.run_dir] + ([args.replication] if args.replication else [])
    sources = []
    for root in runs:
        manifest, records, rows = collect(root)
        cfg = manifest["config"]
        if len(records) != len(manifest["tasks"]):
            parser.error("finish the planned samples before the sensitivity analysis")
        if cfg.get("branch_history") != "reset" or not cfg["measurement"].get("red_ball"):
            parser.error("requires the contrast protocol")
        sensitivity(cfg, records, rows, root / "summary")
        sources.append((root, (manifest, records, rows)))
    if args.output:
        combine(sources, args.output)
