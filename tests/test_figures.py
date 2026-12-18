from PIL import Image

from futures_exp.figures import draw
from futures_exp.stats import summarize


def test_render_auditable_synthetic_plots(tmp_path):
    manifest = {"test": True, "config": {"conditions": ["F01"], "width": 128, "height": 96}}
    rows, records = [], []
    for parent, z in enumerate([-1.0, 0.0, 1.0, 2.0]):
        for method, scale in [("T", 1), ("S", 0.5)]:
            task = {
                "method": method,
                "parent": parent,
                "condition": "F01",
                "role": "ordinary",
                "strength": None,
                "u": None,
                "branch": None,
                "expected_branches": 3,
            }
            track = [[64, 20], [64 + z, 40], None, [64 + 2 * z, 60], [64 + 3 * z, 80]]
            records.append({"task": task, "diagnostics": {"trajectory": track}})
            for name, group in [
                ("dx", "physical"),
                ("x0", "position"),
                ("brightness", "control"),
                ("fall_time", "physical"),
            ]:
                factor = {
                    "factor": name,
                    "group": group,
                    "kind": "continuous",
                    "applicable": True,
                    "valid": name != "fall_time",
                    "reason": "lost" if name == "fall_time" else "",
                }
                rows.append({**task, **factor, "value": scale * z if factor["valid"] else None})
                if method == "T":
                    for u in (0.1, 0.45, 0.9):
                        for branch, e in enumerate([-1, 0, 1]):
                            value = z if name == "x0" else z * u + e * (1 - u)
                            rows.append(
                                {
                                    **task,
                                    **factor,
                                    "value": value if factor["valid"] else None,
                                    "role": "branch",
                                    "u": u,
                                    "branch": branch,
                                    "strength": 1,
                                }
                            )
    tables = summarize(rows, repeats=6)
    draw(tmp_path, manifest, records, tables)
    for name in ("figure1", "trajectories", "tau_rho", "curves", "ratios", "coverage"):
        path = tmp_path / "figures" / name
        assert path.with_suffix(".pdf").read_bytes().startswith(b"%PDF-")
        with Image.open(path.with_suffix(".png")) as image:
            assert "合成テスト" in image.info["Title"]
            assert image.width > 750 and image.height > 400


def test_plotting_incomplete_run(tmp_path):
    manifest = {"test": True, "config": {"conditions": ["F01"], "width": 128, "height": 96}}
    draw(tmp_path, manifest, [], summarize([]))
    assert len(list((tmp_path / "figures").iterdir())) == 12
