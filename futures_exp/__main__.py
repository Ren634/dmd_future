"""Command-line interface. Only 'run', 'probe' and 'toy' generate new data."""

import argparse
import json
from pathlib import Path

from .design import environment, load_config, plan
from .storage import inspect_output, prepare


def main(argv=None):
    parser = argparse.ArgumentParser(prog="futures_exp")
    commands = parser.add_subparsers(required=True, dest="command")
    commands.add_parser(
        "doctor", help="Report local software, GPU and storage without loading models"
    )
    estimate = commands.add_parser(
        "plan", help="Count videos/NFE and extrapolate from compatible timings"
    )
    estimate.add_argument("--config", required=True, type=Path)
    estimate.add_argument("--cost-from", type=Path)
    generate = commands.add_parser("run", help="Run or resume frozen T, T4, S and S+R")
    generate.add_argument("--config", type=Path)
    generate.add_argument("--resume", action="store_true")
    generate.add_argument("--run-dir", type=Path)
    generate.add_argument("--limit-conditions", type=int)
    generate.add_argument("--shards", type=int, default=1)
    generate.add_argument("--shard", type=int, default=0)
    offline = commands.add_parser("analyze", help="Verify and aggregate existing output")
    offline.add_argument("--run-dir", required=True, type=Path)
    toy = commands.add_parser(
        "toy", help="Calibrate the image-plane measurements on analytic trajectories"
    )
    toy.add_argument("--output", type=Path, required=True)
    toy.add_argument("--scene", choices=["fall", "pin", "collision"], default="fall")
    toy.add_argument("--samples", type=int, default=8)
    toy.add_argument("--seed", type=int, default=0)
    toy.add_argument("--right-probability", type=float, default=0.5)
    probe_cmd = commands.add_parser("probe", help="Probe matched reference states")
    probe_cmd.add_argument("--config", required=True, type=Path)
    probe_cmd.add_argument("--output", required=True, type=Path)
    score = commands.add_parser(
        "score-probes", help="Refit from pooled features without generation"
    )
    score.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == "doctor":
        print(json.dumps(environment(), ensure_ascii=False, indent=2))
    elif args.command == "analyze":
        from .analysis import analyze

        n = analyze(args.run_dir)
        print(f"{n} 件を集計しました。{args.run_dir / 'REPORT.md'}")
    elif args.command == "toy":
        from .toy import calibrate

        if args.output.exists() and any(args.output.iterdir()):
            parser.error("toy requires a new or empty output directory")
        calibrate(
            args.output,
            scene=args.scene,
            samples=args.samples,
            seed=args.seed,
            right_probability=args.right_probability,
        )
        print(args.output / "summary.json")
    elif args.command in {"probe", "score-probes"}:
        from .probe import probe, score_probes

        if args.command == "probe":
            probe(load_config(args.config), args.output)
        else:
            score_probes(args.output)
        print(args.output / "scores.json")
    else:
        from .wan import schedule

        if args.config is not None:
            config = load_config(args.config)
        elif args.resume and args.run_dir is not None:
            config = json.loads((args.run_dir / "manifest.json").read_text())["config"]
        else:
            parser.error("supply --config, or both --resume and --run-dir")
        schedules = {method: schedule(config, method) for method in ("T", "T4", "S", "S+R")}
        if args.command == "plan":
            from .analysis import budget

            grid, tasks = plan(config, schedules)
            records = []
            sizes = []
            if args.cost_from:
                source = args.cost_from
                old = json.loads((source / "manifest.json").read_text())
                if old["test"] or any(
                    old["config"][k] != config[k]
                    for k in ("width", "height", "frames", "fps", "models")
                ):
                    parser.error("cost source must use real weights and the same shape and models")
                records = [r for t in old["tasks"] if (r := inspect_output(source, t))]
                sizes = [p.stat().st_size for p in (source / "states").glob("*/*.pt")]
            summary = budget(
                tasks, records, checkpoint_bytes=sum(sizes) / len(sizes) if sizes else 0
            )
            print(json.dumps({"grid": grid, **summary}, indent=2, allow_nan=False))
        else:
            from .runner import run

            if args.shards > 1 and not (args.run_dir and args.resume):
                parser.error("parallel workers need a shared --run-dir and --resume")
            root, manifest = prepare(config, schedules, directory=args.run_dir, resume=args.resume)
            print(f"run directory = {root}", flush=True)
            n = run(
                root, manifest, limit=args.limit_conditions, shard=args.shard, shards=args.shards
            )
            print(f"{n} / {len(manifest['tasks'])} 件。{root / 'STATUS.md'}")


if __name__ == "__main__":
    main()
