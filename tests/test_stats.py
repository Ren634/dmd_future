"""Analytic tests independent of any downloaded checkpoint or generated run."""

import json

import numpy as np
import pytest

from futures_exp.stats import commitment_time, residual_variance, slope, summarize


def row(
    parent,
    value,
    *,
    method="T",
    condition="X",
    factor="x",
    group="physical",
    kind="continuous",
    branch=None,
    u=None,
    strength=None,
    role=None,
    m=3,
):
    return {
        "condition": condition,
        "parent": parent,
        "method": method,
        "factor": factor,
        "group": group,
        "kind": kind,
        "value": value,
        "branch": branch,
        "u": u,
        "strength": strength,
        "expected_branches": m,
        "role": role or ("ordinary" if branch is None else "branch"),
        "applicable": True,
        "valid": value is not None,
        "broken": False,
        "reason": "occluded" if value is None else "",
        "specified": condition == "F03",
    }


def test_known_gaussian_process():
    # Fixed a priori absolute errors for K=30,000, M=5 including both endpoints.
    r_tolerance, tau_tolerance = 0.013, 0.015
    rng = np.random.default_rng(173)
    z = rng.normal(size=(30_000, 1))
    grid = np.linspace(0, 1, 11)
    curve = []
    for u in grid:
        e = rng.normal(size=(len(z), 5))
        r = residual_variance(np.sqrt(u) * z + np.sqrt(1 - u) * e)
        assert r["R"] == pytest.approx(1 - u, abs=r_tolerance)
        curve.append(r["R"])
    assert commitment_time(grid, curve)["tau"] == pytest.approx(0.5, abs=tau_tolerance)


def test_finite_branch_correction_and_nonpositive_denominator():
    result = residual_variance([[0, 2], [2, 4], [1, np.nan]])
    assert (result["K"], result["W"], result["B"], result["between"]) == (2, 2, 2, 1)
    assert result["total"] == 3
    assert result["R"] == pytest.approx(2 / 3)
    over = residual_variance([[0, 1], [0, 1]])
    assert over["R"] == 2
    assert set(over["warnings"]) == {"negative_between", "R_above_one"}
    zero = residual_variance(np.ones((4, 4)))
    assert zero["R"] is None and "small_denominator" in zero["warnings"]
    tiny = residual_variance([[0, 2e-9], [2e-9, 4e-9]], floor=1e-15)
    assert tiny["R"] is None and tiny["R_raw"] == pytest.approx(2 / 3)
    assert residual_variance([[0, 1], [0, np.nan]])["R"] is None
    assert residual_variance([[0, 0], [1, 1]])["R"] == 0
    assert residual_variance(np.full((3, 3), 0.1))["R"] is None


def test_censoring_nonmonotonicity_and_strict_crossing():
    grid = [0.1, 0.3, 0.5, 0.7, 0.9]
    r = [0.8, 0.2, 0.6, 0.4, 0.1]
    first = commitment_time(grid, r)
    assert first["tau"] == pytest.approx(0.2)
    assert (first["left"], first["right"]) == (0.1, 0.3)
    assert first["recrossings"] == 1 and first["nonmonotone"]
    assert commitment_time(grid, r, consecutive=2)["tau"] == pytest.approx(0.6)
    for y, censor in (([0.2] * 5, "left"), ([0.5] * 5, "right"), ([np.nan] * 5, "missing")):
        result = commitment_time(grid, y)
        assert result["tau"] is None and result["censor"] == censor
    with pytest.raises(ValueError):
        commitment_time([0.5, 0.4], [0.6, 0.4])


@pytest.mark.parametrize(("a", "b", "rho"), [(2.0, 1.0, 1.0), (3.0, 1.0, 1.0), (2.0, 0.5, 0.25)])
def test_h2_and_h3_are_independent(a, b, rho):
    x, y, rows = [], [], []
    for c in range(1, 5):
        for i, z in enumerate((-2, -1, 0, 1, 2)):
            x.append(c)
            y.append(a * c + b * z)
            rows.extend(
                [
                    row(i, 2 * c + z, condition=f"F0{c}"),
                    row(i, y[-1], condition=f"F0{c}", method="S"),
                ]
            )
        # Non-ordinary measurements have no influence on H2.
        rows.append(row(0, 1e8, condition=f"F0{c}", role="positive", branch=0, u=0, strength=1))
    tables = summarize(rows, repeats=50)
    assert slope(x, y) == pytest.approx(a)
    assert slope([1, 1], [1, 2]) is None
    ratios = tables["ratios"][0]
    for name in ("rho", "rho_low", "rho_high", "median_rho", "ratio_of_means"):
        assert ratios[name] == pytest.approx(rho)
    assert ratios["diff"] == pytest.approx((rho - 1) * 2.5)
    assert next(r for r in tables["ordinal"] if r["method"] == "S")["change"] == a
    assert next(r for r in tables["ordinal"] if r["method"] == "S")["vs_teacher"] == a - 2
    json.dumps(tables, allow_nan=False)


def test_equal_condition_weights_floor_missingness_and_categorical_labels():
    rows = []
    for method, scale in (("T", 1), ("S", 0.5)):
        for p in range(4):
            rows.extend(
                [
                    row(p, scale * p if p < 3 or method == "T" else None, method=method),
                    row(p, 10 * p, condition="Y", method=method),
                    row(p, 1 if method == "T" else p, condition="Z", method=method),
                    row(
                        p,
                        int((p == 0) == (method == "T")),
                        method=method,
                        factor="b",
                        kind="binary",
                    ),
                    row(
                        p,
                        (1 if method == "T" else 100) * (p % 2),
                        method=method,
                        factor="label",
                        kind="categorical",
                    ),
                ]
            )
    tables = summarize(rows, repeats=10, seed=30)
    cases = {(r["condition"], r["factor"]): r for r in tables["conditions"]}
    assert cases["X", "x"]["common_rho"] == pytest.approx(0.25)
    assert cases["X", "x"]["rho"] == pytest.approx(0.15)
    assert cases["Z", "x"]["rho"] is None and cases["Z", "x"]["diff"] > 0
    assert cases["X", "b"]["prob_t"] == 0.25
    assert cases["X", "b"]["prob"] == 0.75
    assert cases["X", "b"]["distance"] == 0.5
    assert cases["X", "label"]["distance"] == 0.5
    assert cases["X", "label"]["rho"] == 1
    assert cases["X", "label"]["variance"] == pytest.approx(2 / 3)
    coverage = next(
        r
        for r in tables["coverage"]
        if r["factor"] == "x" and r["method"] == "S" and r["condition"] == "X"
    )
    assert coverage["valid_rate"] == 0.75
    assert coverage["reasons"] == {"occluded": 1}
    summary = next(r for r in tables["ratios"] if r["factor"] == "x")
    assert summary["rho"] == pytest.approx((0.15 + 1) / 2)
    assert summary["ratio_of_means"] != summary["rho"]
    json.dumps(tables, allow_nan=False)


def test_teacher_curves_bootstrap_controls_and_sensitivities():
    rows = []
    for f, group in enumerate(["physical", "control", "control", "position", "aux"], 1):
        info = {"factor": str(f), "group": group}
        for p, z in enumerate([-1, -1, 1, 1, -1, 1]):
            for method, scale in (("T", 1), ("S", f * 0.25), ("S+R", f * 0.5)):
                rows.append(row(p, scale * z, method=method, **info))
            for u in (0.1, 0.45, 0.9):
                for j, e in enumerate((-1, 0, 1)):
                    y = z * u + e * (1 - u) * f * 0.5
                    for strength in (0.5, 1):
                        rows.append(row(p, y, branch=j, u=u, strength=strength, **info))
                rows.append(row(p, 1e6, branch=0, u=u, strength=0, role="identity", **info))
    tables = summarize(rows, repeats=24, seed=23, crossed=True, min_factors=4)
    assert tables == summarize(reversed(rows), repeats=24, seed=23, crossed=True, min_factors=4)
    assert len(tables["curves"]) == 5 * 3 * 2
    restricted = summarize(rows, repeats=10, rank_factors=["1", "2", "4"])
    assert all(r["n_factors"] == 3 for r in restricted["correlations"])
    assert {r["omit"] for r in restricted["leave_one_out"]} == {"1", "2", "4"}
    assert all(r["rank_factor"] == (r["factor"] in {"1", "2", "4"}) for r in restricted["times"])
    with pytest.raises(ValueError, match="rank_factors"):
        summarize(rows, repeats=2, rank_factors=["5"])
    assert len(tables["matched_conditions"]) == 4
    assert all(r["conditions"] == ["X"] for r in tables["matched_conditions"])
    assert all(r["valid_rate_change"] == 0 for r in tables["residuals"])
    assert all(
        r["total_ratio"] == pytest.approx(r["total"] / r["var_t"]) for r in tables["residuals"]
    )
    assert len(tables["correlations"]) == 2
    for record in tables["correlations"]:
        assert record["spearman"] == pytest.approx(1)
        assert record["n_factors"] == 4
        assert not record["exploratory"]
    assert all(row["delta_rho"] > 0 for row in tables["comparisons"])
    assert len(tables["leave_one_out"]) == 8
    assert all(
        r["tau_rank_agreement"] == pytest.approx(1)
        for r in tables["rank_sensitivity"]
        if r["variant"] == "strength_0.5"
    )
    assert all(row["n_conditions"] == 1 for row in tables["times"])
    json.dumps(tables, allow_nan=False)


def test_imbalanced_design_and_fixed_condition_set():
    rows = []
    for c in ("B", "A"):
        for p in range(3):
            for u in (0.2, 0.6, 0.8):
                for j in range(3):
                    missing = c == "B" and u == 0.2 and p > 0 and j == 0
                    rows.append(
                        row(
                            p,
                            None if missing else p * u + (1 - u) * j,
                            condition=c,
                            u=u,
                            branch=j,
                            strength=1,
                        )
                    )
    tables = summarize(rows, repeats=8)
    assert all(curve["conditions"] == ["A"] for curve in tables["curves"])
    assert next(r for r in tables["residuals"] if r["condition"] == "B" and r["u"] == 0.2)["K"] == 1
    assert "one_fewer_branch" in {r["variant"] for r in tables["time_sensitivity"]}
    with pytest.raises(ValueError, match="duplicate"):
        summarize(rows + rows[:1])
    with pytest.raises(ValueError, match="same seed IDs"):
        summarize(rows + [row(99, 0, condition="A")], crossed=True)


def test_one_factor_is_exploratory_and_repeated_noninteger_values_are_constant():
    rows = []
    for parent in range(3):
        rows += [row(parent, 0.1), row(parent, parent, method="S")]
        for u in (0.1, 0.9):
            rows.extend(
                row(parent, parent * u + (1 - u) * j, branch=j, u=u, strength=1) for j in range(3)
            )
    tables = summarize(rows, repeats=8)
    assert tables["ratios"][0]["rho"] is None
    assert tables["ratios"][0]["exploratory"]
    assert tables["conditions"][0]["var_t"] == 0
    assert tables["correlations"][0]["spearman"] is None
    assert tables["correlations"][0]["exploratory"]
    assert tables["times"][0]["tau"] is not None
    teacher = summarize([r for r in rows if r["method"] == "T"], repeats=8)
    assert teacher["times"] == tables["times"]
    assert not teacher["ratios"]
