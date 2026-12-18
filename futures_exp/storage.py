"""Commit a task only after video, measurements and their checksums are durable."""

import csv
import fcntl
import json
import os
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from .design import checksum, digest, environment, plan, protocol


@contextmanager
def locked(path):
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def write_json(path, data):
    encoded = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as temp:
        temp.write(encoded)
    os.replace(temp.name, path)


def log_event(root, **fields):
    line = json.dumps(
        dict(time=datetime.now(UTC).isoformat(), **fields), ensure_ascii=False, allow_nan=False
    )
    with (root / "jobs.jsonl").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(line + "\n")
        stream.flush()


def prepare(config, schedules, *, directory=None, resume=False, base=Path("runs"), test=False):
    """Use the latest *compatible* run for automatic resume. Never mix designs."""
    grid, tasks = plan(config, schedules)
    sources = {p.name: checksum(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    if Path("uv.lock").is_file():
        sources["uv.lock"] = checksum(Path("uv.lock"))
    fingerprint = digest([config, schedules, sources, test])
    prefix = f"{config['stage']}-{fingerprint[:12]}-"
    if directory is None:
        previous = sorted(base.glob(prefix + "*/manifest.json"))
        if resume and previous:
            directory = previous[-1].parent
        else:
            directory = base / (prefix + datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ"))
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    with locked(root / ".lock"):
        manifest = root / "manifest.json"
        if manifest.exists():
            saved = json.loads(manifest.read_text())
            if not resume:
                raise FileExistsError("existing run requires --resume")
            if (
                saved["fingerprint"] != fingerprint
                or digest([saved["config"], saved["schedules"], saved["sources"], saved["test"]])
                != fingerprint
                or saved["tasks"] != tasks
                or saved["grid"] != grid
                or checksum(root / "protocol.md") != saved["protocol_sha256"]
            ):
                raise ValueError("incompatible run, modified plan or protocol")
        else:
            if any(p.name != ".lock" for p in root.iterdir()):
                raise ValueError("refusing to adopt a nonempty directory without manifest")
            for name in ("tasks", "states", "quarantine", "locks", "blind"):
                (root / name).mkdir()
            (root / "protocol.md").write_text(protocol(config, grid, tasks))
            (root / "jobs.jsonl").touch()
            saved = {
                "run_id": root.name,
                "fingerprint": fingerprint,
                "config": config,
                "grid": grid,
                "tasks": tasks,
                "schedules": schedules,
                "sources": sources,
                "test": test,
                "protocol_sha256": checksum(root / "protocol.md"),
                "environment": environment(),
                "models": {},
            }
            write_json(manifest, saved)
            (root / "STATUS.md").write_text(f"# 未完了\n\n0 / {len(tasks)} 件\n")
    return root, saved


def inspect_output(root, task, *, quarantine=False):
    folder = root / "tasks" / task["id"]
    if not folder.exists():
        return None
    try:
        if checksum(folder / "record.json") != (folder / "complete").read_text():
            raise ValueError("invalid completion marker")
        record = json.loads((folder / "record.json").read_text())
        if record["task"] != task or not record["rows"]:
            raise ValueError("task mismatch or empty measurements")
        for name, expected in record["files"].items():
            if checksum(folder / name) != expected:
                raise ValueError(f"corrupt {name}")
        return record
    except (OSError, ValueError, KeyError, TypeError) as error:
        if quarantine:
            folder.rename(root / "quarantine" / f"{task['id']}-{time.time_ns()}")
            log_event(root, id=task["id"], status="quarantined", reason=str(error))
        return None


def collect(root: Path):
    """Reconstruct the analysis input from committed records, never the append-only log."""
    with locked(root / ".collect.lock"):
        manifest = json.loads((root / "manifest.json").read_text())
        rows, records = [], []
        samples: dict = {}
        for task in manifest["tasks"]:
            record = inspect_output(root, task)
            if record is None:
                continue
            key = task["condition"], task["parent"]
            if (
                task["role"] != "positive"
                and samples.setdefault(key, record["noise_hash"]) != record["noise_hash"]
            ):
                raise ValueError(f"mismatched parent noise for {key}")
            records.append(record)
            for factor in record["rows"]:
                rows.append(
                    dict(
                        run=manifest["run_id"],
                        **task,
                        **factor,
                        broken=record["diagnostics"]["broken"],
                        output=f"tasks/{task['id']}/video.mp4",
                    )
                )
        with NamedTemporaryFile(mode="w", newline="", dir=root, delete=False) as temp:
            if rows:
                writer = csv.DictWriter(temp, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        os.replace(temp.name, root / "measurements.csv")
        count, total = len(records), len(manifest["tasks"])
        status = "生成完了" if count == total else "未完了"
        command = f"./in-env uv run --extra wan -m futures_exp run --resume --run-dir {root}"
        (root / "STATUS.md").write_text(
            f"# {status}\n\n検証済み {count} / {total} 件。残り {total - count} 件。\n\n"
            f"再開は `USE_GPU=1 {command}`。失敗と再試行は jobs.jsonl を参照。\n"
        )
    return manifest, records, rows
