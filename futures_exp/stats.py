"""H2 and H4 with paired, nested resampling of *whole* trajectories.

The leading axis of an estimate stores the observation, then bootstrap draws.
Missing estimates stay NaN internally and become null in the exported tables.
"""

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
from scipy.stats import rankdata, wasserstein_distance


def slope(x, y):
    """H3 OLS slope with an intercept and equal weight per observed condition."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = np.isfinite(x) & np.isfinite(y)
    values, indices = np.unique(x[keep], return_inverse=True)
    if len(values) < 2:
        return None
    means = np.bincount(indices, weights=y[keep]) / np.bincount(indices)
    centered = values - values.mean()
    return float(centered @ means / (centered @ centered))


def _finite(x):
    """Convert scalar estimates to lossless JSON numbers or explicit missingness."""
    return float(x) if np.isfinite(x) else None


def _interval(name, draws):
    valid = draws[1:][np.isfinite(draws[1:])]
    low, high = np.quantile(valid, [0.025, 0.975]) if valid.size else (np.nan, np.nan)
    return {
        name: _finite(draws[0]),
        name + "_low": _finite(low),
        name + "_high": _finite(high),
        name + "_invalid": 1 - valid.size / (len(draws) - 1) if len(draws) > 1 else None,
    }


def _ratio(numerator, denominator, floor=0.0):
    # A limit on the denominator is an exclusion criterion, never a pseudocount.
    return np.divide(
        numerator,
        denominator,
        out=np.full_like(denominator, np.nan, dtype=float),
        where=denominator > floor,
    )


def _moments(x, axis):
    """Mean and trace of the unbiased covariance of vectors in the final axis."""
    n = np.isfinite(x[..., 0]).sum(axis=axis)
    mean = np.nansum(x, axis=axis) / np.maximum(n[..., None], 1)
    mean[n == 0] = np.nan
    # Repeated draws of one parent must give exactly zero variance. Rounding
    # sum([0.1, 0.1, 0.1])/3 can otherwise manufacture a nonzero denominator.
    lower = np.fmin.reduce(x, axis=axis, initial=np.nan)
    upper = np.fmax.reduce(x, axis=axis, initial=np.nan)
    mean = np.where(lower == upper, lower, mean)
    squared = (x - np.expand_dims(mean, axis)) ** 2
    variance = _ratio(np.nansum(squared, axis=(axis, -1)), n - 1)
    return mean, variance, n


def _branch_moments(x, m):
    # [conditions, parents, times, branches, coordinates]; remove incomplete parents.
    means, within, n = _moments(x, 3)
    means[n != m] = np.nan
    within[n != m] = np.nan
    return means, within


def _components(means, within, m, floor, min_parents):
    """Pool parent summaries, removing the finite-M contribution to B."""
    _, b, k = _moments(means, 2)
    w = _ratio(np.nansum(within, axis=2), k)
    total = b + (1 - 1 / m) * w
    raw = _ratio(w, total)
    return {
        "K": k,
        "W": w,
        "B": b,
        "total": total,
        "between": b - w / m,
        "R_raw": raw,
        "R": np.where((k >= min_parents) & (total > floor), raw, np.nan),
    }


def _residual_record(components, index, m, floor, min_parents):
    record = {name: _finite(values[index]) for name, values in components.items()}
    record["K"] = int(components["K"][index])
    record["M"] = m
    warnings = []
    if record["K"] < min_parents:
        warnings.append("insufficient_parents")
    if components["between"][index] < 0:
        warnings.append("negative_between")
    if components["R_raw"][index] > 1:
        warnings.append("R_above_one")
    if components["total"][index] <= floor:
        warnings.append("small_denominator")
    return {**record, "warnings": warnings}


def residual_variance(branches, *, floor=0.0, min_parents=2):
    """Balanced estimator for a K by M scalar array; NaNs drop the whole parent."""
    x = np.asarray(branches, float)
    if x.ndim != 2 or x.shape[1] < 2 or min_parents < 2 or floor < 0:
        raise ValueError("need a K by M matrix, M and min_parents >= 2, and floor >= 0")
    m = x.shape[1]
    means, within = _branch_moments(x[None, :, None, :, None], m)
    components = _components(means[None], within[None], m, floor, min_parents)
    return _residual_record(components, (0, 0, 0), m, floor, min_parents)


def _crossings(u, curves, threshold, consecutive):
    """Return all interpolated draws and the observed crossing's censoring metadata."""
    if len(u) == 0 or not np.all(np.diff(u) > 0) or not np.all((0 <= u) & (u <= 1)):
        raise ValueError("u must be a strictly increasing nonempty grid in [0, 1]")
    if curves.shape[1] != len(u) or consecutive not in (1, 2):
        raise ValueError("use the same grid for every curve and one or two consecutive points")
    valid = np.isfinite(curves).all(axis=1)
    below = curves < threshold
    hit = below.copy()
    if consecutive == 2:
        hit[:, :-1] &= below[:, 1:]
        hit[:, -1] = False
    found = hit.any(axis=1)
    i = hit.argmax(axis=1)
    crossed = valid & found & (i > 0)
    tau = np.full(len(curves), np.nan)
    j = i[crossed]
    a, b = curves[crossed, j - 1], curves[crossed, j]
    tau[crossed] = u[j - 1] + (u[j] - u[j - 1]) * (a - threshold) / (a - b)
    censor = None
    left = right = None
    if not valid[0]:
        censor = "missing"
    elif not found[0]:
        censor, left = "right", float(u[-1])
    elif i[0] == 0:
        censor, right = "left", float(u[0])
    else:
        left, right = float(u[i[0] - 1]), float(u[i[0]])
    return tau, {
        **_interval("tau", tau),
        "threshold": threshold,
        "consecutive": consecutive,
        "left": left,
        "right": right,
        "censor": censor,
        "nonmonotone": bool((np.diff(curves[0]) > 0).any()) if valid[0] else None,
        "recrossings": int((below[0, :-1] & ~below[0, 1:]).sum()) if valid[0] else None,
        "bootstrap_left": int((valid & found & (i == 0))[1:].sum()),
        "bootstrap_right": int((valid & ~found)[1:].sum()),
    }


def commitment_time(u, r, *, threshold=0.5, consecutive=1):
    """First strict down-crossing; no imputation of interval endpoints."""
    grid, values = np.asarray(u, float), np.asarray(r, float)
    if grid.ndim != 1 or values.ndim != 1:
        raise ValueError("u and r must be 1D")
    _, record = _crossings(grid, values[None], threshold, consecutive)
    return record


class _Design:
    """Shared bootstrap indices including an unused final parent for padding."""

    def __init__(self, rows, repeats, seed, crossed):
        ids = defaultdict(set)
        for row in rows:
            ids[row["condition"]].add(row["parent"])
        self.conditions = sorted(ids)
        self.c_index = {name: i for i, name in enumerate(self.conditions)}
        self.p_index = {(name, p): j for name in ids for j, p in enumerate(sorted(ids[name]))}
        counts = np.array([len(ids[name]) for name in self.conditions])
        n, k = len(ids), int(counts.max())
        self.shape = (n, k + 1)
        rng = np.random.default_rng(seed)
        self.c = rng.integers(n, size=(1 + repeats, n))
        self.c[0] = np.arange(n)
        if crossed and any(s != ids[self.conditions[0]] for s in ids.values()):
            raise ValueError("crossed resampling requires the same seed IDs per condition")
        # The same uniform draws also give within-condition intervals at fixed c.
        rand = rng.random((1 + repeats, 1 if crossed else n, k))
        self.p = self._indices(rand, counts[self.c, None])
        self.fixed = self._indices(rand, counts[None, :, None])
        self.first_half = np.arange(k + 1) < (counts[:, None] // 2)

    @staticmethod
    def _indices(rand, lengths):
        indices = (rand * lengths).astype(int)
        indices[0] = np.arange(rand.shape[-1])
        return np.where(np.arange(rand.shape[-1]) < lengths, indices, -1)


def _rank_correlation(x, y):
    """Pairwise-complete Spearman with average ranks for ties in every draw."""
    keep = np.isfinite(x) & np.isfinite(y)
    n = keep.sum(axis=1)
    rx, ry = (
        rankdata(np.where(keep, values, np.nan), axis=1, nan_policy="omit") - (n[:, None] + 1) / 2
        for values in (x, y)
    )
    scale = np.sqrt(np.nansum(rx**2, axis=1) * np.nansum(ry**2, axis=1))
    return _ratio(np.nansum(rx * ry, axis=1), scale), int(n[0])


def _mean_valid(values, axis):
    """Equal weighting of eligible cells, including explicit all-missing groups."""
    return _ratio(np.nansum(values, axis=axis), np.isfinite(values).sum(axis=axis))


def _distribution(t, s, kind, labels):
    a, b = (x[np.isfinite(x[:, 0])] for x in (t, s))
    if kind == "categorical":
        pt, ps = (dict(zip(labels, x.mean(0).tolist())) if len(x) else None for x in (a, b))
        distance = 0.5 * abs(a.mean(0) - b.mean(0)).sum() if len(a) and len(b) else None
        return {"prob_t": pt, "prob": ps, "distance": distance, "metric": "TV"}
    at, bs = (float(x.mean()) if len(x) else None for x in (a, b))
    if kind == "binary":
        distance = abs(at - bs) if at is not None and bs is not None else None
        return {"prob_t": at, "prob": bs, "distance": distance, "metric": "TV"}
    distance = wasserstein_distance(a[:, 0], b[:, 0]) if len(a) and len(b) else None
    return {"mean_t": at, "mean": bs, "distance": distance, "metric": "Wasserstein"}


def _ordinary(tables, design, data, info, floor, min_parents, specified, labels):
    """Use ordinary outputs only. Keep pairing for all contrasts and sensitivities."""
    var, fixed, paired, split = {}, {}, {}, {}
    contrasts = defaultdict(dict)
    common = np.logical_and.reduce([np.isfinite(x[..., 0]) for x in data.values()])
    for method, values in data.items():
        _, variance, n = _moments(values[design.c[..., None], design.p], 2)
        var[method] = np.where(n >= min_parents, variance, np.nan)
        means, variance, n = _moments(
            values[np.arange(len(values))[None, :, None], design.fixed], 2
        )
        if info["kind"] != "categorical":
            for a, b in (("F02", "F03"), ("R02", "R03")):
                if {a, b} <= design.c_index.keys():
                    contrast = means[:, design.c_index[b], 0] - means[:, design.c_index[a], 0]
                    contrasts[a, b][method] = contrast
        fixed[method] = np.where(n >= min_parents, variance, np.nan)
        for mask, target in ((common, paired), (design.first_half, split)):
            _, variance, count = _moments(np.where(mask[..., None], values, np.nan), 1)
            target[method] = np.where(count >= min_parents, variance, np.nan)
    for (a, b), contrasts_by_method in contrasts.items():
        for method, contrast in contrasts_by_method.items():
            tables["ordinal"].append(
                {
                    **info,
                    "method": method,
                    "from": a,
                    "to": b,
                    **_interval("change", contrast),
                    **_interval("vs_teacher", contrast - contrasts_by_method["T"]),
                }
            )
    ratios, changes = {}, {}
    for method in sorted(data.keys() - {"T"}):
        meta = {**info, "method": method}
        t, s = var["T"], var[method]
        rho = _ratio(s, t, floor)
        diff = s - t
        ratios[method] = _mean_valid(rho, 1)
        changes[method] = rho
        finite = rho[0, np.isfinite(rho[0])]
        matched = np.isfinite(diff[0])
        t_mean, s_mean = (x[0, matched].mean() if matched.any() else np.nan for x in (t, s))
        tables["ratios"].append(
            {
                **meta,
                **_interval("rho", ratios[method]),
                **_interval("diff", _mean_valid(diff, 1)),
                "n_conditions": len(finite),
                "median_rho": float(np.median(finite)) if len(finite) else None,
                "ratio_of_means": _finite(s_mean / t_mean) if t_mean > floor else None,
                "var_t": _finite(t_mean),
                "variance": _finite(s_mean),
                "mean_abs_diff": _finite(_mean_valid(abs(diff[0]), 0)),
            }
        )
        fixed_rho = _ratio(fixed[method], fixed["T"], floor)
        paired_rho = _ratio(paired[method], paired["T"], floor)
        for i, condition in enumerate(design.conditions):
            y, z = data["T"][i], data[method][i]
            tables["conditions"].append(
                {
                    **meta,
                    "condition": condition,
                    "n_t": int(np.isfinite(y[:, 0]).sum()),
                    "n": int(np.isfinite(z[:, 0]).sum()),
                    "n_common": int(common[i].sum()),
                    "var_t": _finite(t[0, i]),
                    "variance": _finite(s[0, i]),
                    **_interval("diff", fixed[method][:, i] - fixed["T"][:, i]),
                    "abs_diff": _finite(abs(diff[0, i])),
                    **_interval("rho", fixed_rho[:, i]),
                    "common_rho": _finite(paired_rho[i]),
                    **_distribution(y, z, info["kind"], labels),
                }
            )
        variants = {
            "valid_all_methods": paired_rho,
            "specified": rho[0, specified],
            "unspecified": rho[0, ~specified],
            "split_parents": _ratio(split[method], split["T"], floor),
        }
        for variant, values in variants.items():
            tables["ratio_sensitivity"].append(
                {
                    **meta,
                    "variant": variant,
                    "rho": _finite(_mean_valid(values, 0)),
                    "n_conditions": int(np.isfinite(values).sum()),
                }
            )
    for a, b in combinations(sorted(changes), 2):
        delta = _mean_valid(changes[b] - changes[a], 1)
        tables["comparisons"].append({**info, "from": a, "to": b, **_interval("delta_rho", delta)})
    return ratios


def _curve(components):
    # Hold the condition set fixed through time, including within each draw.
    r = components["R"]
    complete = np.isfinite(r).all(axis=2)
    return _mean_valid(np.where(complete[:, :, None], r, np.nan), 1), complete


def _branched(tables, design, x, grid, info, floor, min_parents):
    m = x.shape[3]
    means, within = _branch_moments(x, m)
    index = (design.c[..., None], design.p)
    parts = _components(means[index], within[index], m, floor, min_parents)
    curves, eligible = _curve(parts)
    tau, crossing = _crossings(grid, curves, 0.5, 1)
    n = int(eligible[0].sum())
    tables["times"].append({**info, **crossing, "n_conditions": n})
    for j, u in enumerate(grid):
        point = {**info, "u": float(u)}
        tables["curves"].append(
            {
                **point,
                **_interval("R", curves[:, j]),
                "n_conditions": n,
                "conditions": [c for i, c in enumerate(design.conditions) if eligible[0, i]],
            }
        )
        for i, c in enumerate(design.conditions):
            tables["residuals"].append(
                {
                    **point,
                    "condition": c,
                    "included": bool(eligible[0, i]),
                    **_residual_record(parts, (0, i, j), m, floor, min_parents),
                }
            )
    variants = {
        "threshold_0.4": (grid, curves[:1], 0.4, 1),
        "threshold_0.6": (grid, curves[:1], 0.6, 1),
        "two_below": (grid, curves[:1], 0.5, 2),
    }
    if len(grid) > 2:
        keep = np.arange(len(grid)) % 2 == 0
        keep[-1] = True
        variants["coarse_grid"] = grid[keep], curves[:1, keep], 0.5, 1
    # For the split analysis only the second half contributes to teacher tau.
    latter = np.where(design.first_half[:, :, None, None, None], np.nan, x)
    subsets = {"split_parents": latter}
    if m > 2:
        # Missingness sensitivity: take first M-1 available IDs (in ID order),
        # retaining a balanced design even when different branches failed.
        order = np.argsort(~np.isfinite(x[..., 0]), axis=3, kind="stable")
        subsets["one_fewer_branch"] = np.take_along_axis(x, order[..., :-1, None], axis=3)
    for variant, values in subsets.items():
        size = values.shape[3]
        mu, w = _branch_moments(values, size)
        reduced, _ = _curve(_components(mu[None], w[None], size, floor, min_parents))
        variants[variant] = grid, reduced, 0.5, 1
    for variant, (u, r, threshold, consecutive) in variants.items():
        _, point_estimate = _crossings(u, r, threshold, consecutive)
        tables["time_sensitivity"].append({**info, "variant": variant, **point_estimate})
    return tau


def _correlations(
    tables,
    groups,
    times,
    ratios,
    min_factors,
    min_valid_rate,
    max_invalid,
    max_censored,
    rank_factors,
):
    eligible = {name for name, group in groups.items() if group != "aux"}
    if rank_factors is not None:
        if not rank_factors or not set(rank_factors) <= eligible:
            raise ValueError("rank_factors must select known non-auxiliary factors")
        eligible = set(rank_factors)
    for row in tables["times"]:
        row["rank_factor"] = row["factor"] in eligible
    selected = {name for name, draws in times.items() if name in eligible and np.isfinite(draws[0])}
    split = {
        (row["factor"], row["method"]): row["rho"]
        for row in tables["ratio_sensitivity"]
        if row["variant"] == "split_parents"
    }
    variants = defaultdict(dict)
    for row in tables["time_sensitivity"]:
        if row["strength"] == 1:
            variants[row["variant"]][row["factor"]] = row["tau"]
    for row in tables["times"]:
        if row["strength"] != 1:
            variants[f"strength_{row['strength']}"][row["factor"]] = row["tau"]
    # Eligibility and censoring are determined without using student outcomes.
    applicable = set()
    counts = defaultdict(Counter)
    for row in tables["coverage"]:
        if row["factor"] not in eligible or not row["applicable"]:
            continue
        if row["role"] == "branch" and row["method"] == "T" and row["strength"] == 1:
            applicable.add(row["factor"])
        elif row["role"] != "ordinary":
            continue
        key = row["role"], row["method"], row["factor"]
        counts[key]["valid"] += row["valid"]
        counts[key]["applicable"] += row["applicable"]
    censored = sum(
        row["strength"] == 1 and row["factor"] in applicable and row["censor"] in ("left", "right")
        for row in tables["times"]
    )
    censored_rate = censored / len(applicable) if applicable else None
    for method, data in sorted(ratios.items()):
        min_rate = min(
            (
                count["valid"] / count["applicable"]
                for (role, group, factor), count in counts.items()
                if group in {"T", method} and factor in selected
            ),
            default=0.0,
        )
        quality = {
            "method": method,
            "min_valid_rate": min_rate,
            "censored_rate": censored_rate,
            "n_teacher_factors": len(applicable),
            "n_uncensored": len(selected),
        }
        names = sorted(selected & data.keys())
        if not names:
            tables["correlations"].append(
                {
                    **quality,
                    "n_factors": 0,
                    "spearman": None,
                    "spearman_low": None,
                    "spearman_high": None,
                    "spearman_invalid": None,
                    "exploratory": True,
                }
            )
            continue
        x = np.column_stack([times[f] for f in names])
        y = np.column_stack([data[f] for f in names])
        spearman, n = _rank_correlation(x, y)
        present = {groups[f] for f, v in zip(names, y[0]) if np.isfinite(v)}
        estimate = _interval("spearman", spearman)
        tables["correlations"].append(
            {
                **quality,
                "n_factors": n,
                **estimate,
                "exploratory": n < min_factors
                or not {"physical", "control"} <= present
                or min_rate < min_valid_rate
                or censored_rate is None
                or censored_rate > max_censored
                or estimate["spearman"] is None
                or estimate["spearman_invalid"] is None
                or estimate["spearman_invalid"] > max_invalid,
            }
        )
        for i, name in enumerate(names):
            keep = np.arange(len(names)) != i
            estimate, count = _rank_correlation(x[:1, keep], y[:1, keep])
            tables["leave_one_out"].append(
                {
                    "method": method,
                    "omit": name,
                    "spearman": _finite(estimate[0]),
                    "n_factors": count,
                }
            )
        for variant, altered in variants.items():
            candidate_x = np.array([[altered.get(name) for name in names]], float)
            candidate_y = (
                np.array([[split.get((name, method)) for name in names]], float)
                if variant == "split_parents"
                else y[:1]
            )
            estimate, count = _rank_correlation(candidate_x, candidate_y)
            stability, paired = _rank_correlation(candidate_x, x[:1])
            tables["rank_sensitivity"].append(
                {
                    "method": method,
                    "variant": variant,
                    "spearman": _finite(estimate[0]),
                    "n_factors": count,
                    "tau_rank_agreement": _finite(stability[0]),
                    "n_tau_pairs": paired,
                }
            )
        # Determine the overlap from teacher times before looking at student values.
        groups_to_compare = ["physical", "control"]
        masks = [np.array([groups[f] == g for f in names]) for g in groups_to_compare]
        if all(mask.any() for mask in masks):
            low = max(x[0, mask].min() for mask in masks)
            high = min(x[0, mask].max() for mask in masks)
            overlap = (x[0] >= low) & (x[0] <= high)
            for group, mask in zip(groups_to_compare, masks):
                values = y[:, mask & overlap]
                tables["overlap"].append(
                    {
                        "method": method,
                        "group": group,
                        "low": float(low),
                        "high": float(high),
                        "n_factors": int(np.isfinite(values[0]).sum()),
                        **_interval("rho", _mean_valid(values, 1)),
                    }
                )


def _matched_diagnostics(tables, floors, min_parents, min_valid_rate):
    """Match branch diagnostics to ordinary T and factors to the same prompts."""
    teacher = {}
    rates = defaultdict(Counter)
    for row in tables["coverage"]:
        factor, method = row["factor"], row["method"]
        if row["role"] == "ordinary":
            rates[factor, method].update({"valid": row["valid"], "applicable": row["applicable"]})
        if method == "T":
            teacher[factor, row["condition"], row["role"], row["strength"], row["u"]] = row
    for row in tables["residuals"]:
        name, condition = row["factor"], row["condition"]
        ordinary = teacher.get((name, condition, "ordinary", None, None), {})
        branch = teacher.get((name, condition, "branch", row["strength"], row["u"]), {})
        vt = ordinary.get("variance")
        row["var_t"] = vt
        row["total_ratio"] = (
            row["total"] / vt
            if vt is not None and vt > floors.get(name, 0) and row["K"] >= min_parents
            else None
        )
        for key in ("valid_rate", "broken_rate", "mean"):
            a, b = ordinary.get(key), branch.get(key)
            row[key + "_change"] = b - a if a is not None and b is not None else None
    for row in tables["ratios"]:
        counts = [rates[row["factor"], method] for method in ("T", row["method"])]
        rate = min(c["valid"] / c["applicable"] if c["applicable"] else 0.0 for c in counts)
        row["min_valid_rate"] = rate
        row["exploratory"] = rate < min_valid_rate or row["rho"] is None
    by_prompt = defaultdict(dict)
    for row in tables["conditions"]:
        if row["rho"] is not None:
            by_prompt[row["method"], row["group"], row["factor"]][row["condition"]] = row["rho"]
    for (method, group, name), physical in by_prompt.items():
        if group != "physical":
            continue
        for (m, g, other), control in by_prompt.items():
            if m != method or g != "control":
                continue
            common = sorted(physical.keys() & control.keys())
            if common:
                tables["matched_conditions"].append(
                    {
                        "method": method,
                        "physical": name,
                        "control": other,
                        "conditions": common,
                        "rho_physical": float(np.mean([physical[c] for c in common])),
                        "rho_control": float(np.mean([control[c] for c in common])),
                    }
                )


def summarize(
    rows,
    *,
    repeats=2000,
    seed=42,
    floors=None,
    min_parents=2,
    crossed=False,
    min_factors=5,
    min_valid_rate=0.8,
    max_invalid=0.25,
    max_censored=0.5,
    rank_factors=None,
):
    """Aggregate typed, one-row-per-video-and-factor records; no model access.

    Tables have explicit condition/parent counts. For every bootstrapped quantity
    q, q_low/q_high delimit the percentile interval and q_invalid is the fraction
    of draws for which it was undefined. The main H4 test uses strength 1 only.
    """
    if (
        repeats < 0
        or min_parents < 2
        or any(not np.isfinite(f) or f < 0 for f in (floors or {}).values())
    ):
        raise ValueError("require nonnegative repeats and variance floors, min_parents >= 2")
    tables = {
        key: []
        for key in (
            "coverage",
            "conditions",
            "ratios",
            "comparisons",
            "ordinal",
            "residuals",
            "curves",
            "times",
            "correlations",
            "ratio_sensitivity",
            "time_sensitivity",
            "rank_sensitivity",
            "leave_one_out",
            "overlap",
            "matched_conditions",
        )
    }
    rows = list(rows)
    if not rows:
        return tables
    design = _Design(rows, repeats, seed, crossed)
    coverage = defaultdict(Counter)
    sample = defaultdict(list)
    reasons = defaultdict(Counter)
    factors = defaultdict(list)
    grids = defaultdict(set)
    sizes = defaultdict(int)
    flags = np.zeros(len(design.conditions), dtype=bool)
    seen = set()
    methods = {"T"}
    for row in rows:
        role, method = row["role"], row["method"]
        c, factor, group = row["condition"], row["factor"], row["group"]
        strength, u = row["strength"], row["u"]
        key = (c, factor, group, method, role, strength, u, row["kind"])
        identity = (*key, row["parent"], row["branch"])
        if identity in seen:
            raise ValueError(f"duplicate measurement {identity}")
        seen.add(identity)
        applicable = row["applicable"]
        valid = applicable and row["valid"] and row["value"] is not None
        if valid and row["kind"] != "categorical":
            valid = np.isfinite(row["value"])
        counts = coverage[key]
        counts["attempts"] += 1
        counts["applicable"] += int(applicable)
        counts["valid"] += int(valid)
        counts["broken"] += int(row.get("broken", False))
        if valid:
            sample[key].append(row["value"])
        else:
            reasons[key][row.get("reason") or "missing"] += 1
        flags[design.c_index[c]] |= row.get("specified", False)
        if role == "ordinary" and row["branch"] is None:
            methods.add(method)
        elif role == "branch" and method == "T" and strength and strength > 0:
            grids[strength].add(u)
            sizes[strength] = max(sizes[strength], row["expected_branches"])
        else:
            continue
        factors[factor].append((row, valid))
    for key, counts in sorted(coverage.items(), key=lambda pair: str(pair[0])):
        c, factor, group, method, role, strength, u, kind = key
        values = sorted(sample[key], key=str if kind == "categorical" else None)
        distribution = {}
        if values:
            # Means describe the measured samples. A pooled variance of dependent
            # branches would not be the unconditional variance estimated by R.
            if kind == "categorical":
                prob = {str(k): v / len(values) for k, v in Counter(values).items()}
                distribution["prob"] = prob
                if role == "ordinary" and len(values) >= 2:
                    distribution["variance"] = (
                        (1 - sum(p**2 for p in prob.values())) * len(values) / (len(values) - 1)
                    )
            else:
                distribution["prob" if kind == "binary" else "mean"] = float(np.mean(values))
                if role == "ordinary" and len(values) >= 2:
                    distribution["variance"] = (
                        0.0 if values[0] == values[-1] else float(np.var(values, ddof=1))
                    )
        tables["coverage"].append(
            {
                "condition": c,
                "factor": factor,
                "group": group,
                "method": method,
                "kind": kind,
                "role": role,
                "strength": strength,
                "u": u,
                **counts,
                **distribution,
                "valid_rate": counts["valid"] / counts["applicable"]
                if counts["applicable"]
                else None,
                "broken_rate": counts["broken"] / counts["attempts"],
                "reasons": dict(reasons[key]),
            }
        )
    if any(size < 2 for size in sizes.values()):
        raise ValueError("R requires at least two branches per parent")
    grids = {s: sorted(grid) for s, grid in grids.items()}
    groups, times, ratios = {}, {}, defaultdict(dict)
    for factor, entries in sorted(factors.items()):
        first = entries[0][0]
        kind = first["kind"]
        groups[factor] = first["group"]
        info = {"factor": factor, "group": groups[factor], "kind": kind}
        floor = (floors or {}).get(factor, 0.0)
        labels = (
            sorted({str(r["value"]) for r, valid in entries if valid})
            if kind == "categorical"
            else []
        )
        dim = max(1, len(labels))
        data = {m: np.full((*design.shape, dim), np.nan) for m in sorted(methods)}
        branches = {
            s: np.full((*design.shape, len(grid), sizes[s], dim), np.nan)
            for s, grid in grids.items()
        }
        for row, valid in entries:
            if row["kind"] != kind or row["group"] != groups[factor]:
                raise ValueError(f"inconsistent factor metadata for {factor}")
            if not valid:
                continue
            value = row["value"]
            if kind == "categorical":
                value = np.asarray(labels) == str(value)
            elif kind == "binary" and value not in (0, 1):
                raise ValueError("binary observations must be 0 or 1")
            c = row["condition"]
            i = design.c_index[c]
            p = design.p_index[c, row["parent"]]
            if row["role"] == "ordinary":
                data[row["method"]][i, p] = value
            else:
                strength, j = row["strength"], row["branch"]
                if not 0 <= j < sizes[strength]:
                    raise ValueError("branch ID outside the planned 0-based range")
                branches[strength][i, p, grids[strength].index(row["u"]), j] = value
        for strength, x in sorted(branches.items()):
            tau = _branched(
                tables,
                design,
                x,
                np.array(grids[strength]),
                {**info, "strength": strength},
                floor,
                min_parents,
            )
            if strength == 1:
                times[factor] = tau
        estimates = _ordinary(tables, design, data, info, floor, min_parents, flags, labels)
        for method, rho in estimates.items():
            ratios[method][factor] = rho
    _matched_diagnostics(tables, floors or {}, min_parents, min_valid_rate)
    _correlations(
        tables,
        groups,
        times,
        ratios,
        min_factors,
        min_valid_rate,
        max_invalid,
        max_censored,
        rank_factors,
    )
    return tables
