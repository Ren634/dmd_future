"""Publication and audit plots from committed records and statistical tables."""

from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.ticker import PercentFormatter

METHOD = {"T": "#314058", "T4": "#7651aa", "S": "#bd5021", "S+R": "#007969"}
GROUP = {
    "physical": ("#025c9c", "o"),
    "position": ("#bf510b", "s"),
    "control": ("#09755b", "^"),
    "aux": ("#686877", "D"),
}
RULE: dict[str, Any] = {"color": "#6f7786", "lw": 0.9, "linestyle": "--", "zorder": 0}


def _tracks(ax, examples, config):
    """Use screen coordinates, leaving missing segments disconnected."""
    for method, samples in examples.items():
        visible = 0
        for path in samples:
            xy = np.array([p if p is not None else [np.nan, np.nan] for p in path], float)
            if not xy.size or not np.isfinite(xy).any():
                continue
            visible += 1
            xy /= [config["width"], config["height"]]
            ax.plot(*xy.T, color=METHOD[method], lw=1.15, alpha=0.63)
            ax.scatter(*xy[-1], color=METHOD[method], s=10)
        ax.plot([], [], color=METHOD[method], label=f"{method}  {visible}/{len(samples)}")
    ax.set(xlim=(0, 1), ylim=(1, 0), xlabel="x / width", ylabel="y / height")
    ax.set_box_aspect(config["height"] / config["width"])
    if examples:
        ax.legend(loc="best", ncol=2, title="Tracks / videos", fontsize=8, title_fontsize=8)
    else:
        ax.text(0.5, 0.5, "No ordinary videos", ha="center", transform=ax.transAxes)


def _scatter(ax, method, tables, times):
    paired = [
        row
        for row in tables["ratios"]
        if row["method"] == method
        and row["group"] != "aux"
        and row["rho"] is not None
        and times.get(row["factor"], {}).get("rank_factor", True)
        and times.get(row["factor"], {}).get("tau") is not None
    ]
    for group, (color, symbol) in GROUP.items():
        rows = [row for row in paired if row["group"] == group]
        if rows:
            ax.scatter(
                [times[r["factor"]]["tau"] for r in rows],
                [r["rho"] for r in rows],
                color=color,
                marker=symbol,
                label=group,
                s=40,
                edgecolors="white",
                lw=0.5,
            )
    ax.axhline(1, **RULE)
    ax.set(xlabel="Teacher commitment τ", ylabel="Variance ratio ρ", xlim=(0, 1))
    if paired:
        if max(r["rho"] for r in paired) > 8:
            ax.set_yscale("symlog", linthresh=1)
        ax.set_ylim(bottom=0)
        ax.legend(loc="best", fontsize=8)
    else:
        ax.text(0.5, 0.62, "No uncensored pairs", ha="center", transform=ax.transAxes)
    corr = next((r["spearman"] for r in tables["correlations"] if r["method"] == method), None)
    label = "n/a" if corr is None else f"{corr:.2f}"
    ax.set_title(f"{method or 'No comparator'}   ·   {len(paired)} factors   ·   rₛ = {label}")


def _series(ax, rows, timing, *, label=None):
    """Show raw estimates including R>1, resampling bands and crossing brackets."""
    color, symbol = GROUP[rows[0]["group"]]
    u, y, lo, hi = (np.array([r[k] for r in rows], float) for k in ["u", "R", "R_low", "R_high"])
    ax.fill_between(u, lo, hi, color=color, alpha=0.12)
    ax.plot(u, y, color=color, marker=symbol, ms=4, lw=1.6, label=label)
    if timing and timing["tau"] is not None:
        ax.axvspan(timing["left"], timing["right"], color=color, alpha=0.065)
        ax.plot(timing["tau"], 0.5, "x", color=color, ms=7)
    upper = np.nanmax(np.r_[1.0, y, hi])
    ax.set(xlim=(0, 1), ylim=(0, max(1.05 * upper, ax.get_ylim()[1])))


def draw(root: Path, manifest: dict, records: list[dict], tables: dict):
    """Render without decoding videos, touching model state or creating any new samples."""
    directory = Path(root) / "figures"
    directory.mkdir(exist_ok=True)
    config = manifest["config"]
    test = manifest.get("test", False)
    first = config["conditions"][0]
    methods = [
        m
        for m in METHOD
        if any(r["task"]["method"] == m and r["task"]["role"] == "ordinary" for r in records)
    ]
    examples = defaultdict(list)
    for record in sorted(records, key=lambda r: r["task"]["parent"]):
        task = record["task"]
        if task["role"] == "ordinary" and task["condition"] == first and task["parent"] < 16:
            examples[task["method"]].append(record["diagnostics"]["trajectory"])
    targets = [m for m in ("S", "T4", "S+R") if m in methods]
    times = {r["factor"]: r for r in tables["times"] if r["strength"] == 1}
    series = defaultdict(list)
    for row in tables["curves"]:
        if row["strength"] == 1 and row["group"] != "aux":
            series[row["factor"]].append(row)
    for rows in series.values():
        rows.sort(key=lambda r: r["u"])
    meta = {r["factor"]: r["group"] for r in tables["coverage"]}
    factors = sorted(meta, key=lambda f: (list(GROUP).index(meta[f]), f))
    cjk = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if test and not cjk.is_file():
        for family in ("Noto Sans CJK JP", "Yu Gothic", "Hiragino Sans", "IPAexGothic"):
            try:
                cjk = Path(findfont(family, fallback_to_default=False))
                break
            except ValueError:
                continue
    title_font = FontProperties(fname=cjk, size=13) if test and cjk.is_file() else None

    def export(figure, stem, title):
        separator = "\n" if figure.get_figwidth() < 9 else "     "
        heading = ("合成テスト  /  SYNTHETIC TEST" + separator if test else "") + title
        figure.suptitle(heading, fontproperties=title_font, color="#953619" if test else "#18283c")
        for extension in ("png", "pdf"):
            figure.savefig(directory / f"{stem}.{extension}", dpi=165, metadata={"Title": heading})
        figure.clear()

    style: dict = {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlepad": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#e0e6ee",
        "grid.linewidth": 0.6,
        "legend.framealpha": 0.87,
        "legend.edgecolor": "none",
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.w_pad": 0.12,
        "figure.constrained_layout.h_pad": 0.1,
    }
    with mpl.rc_context(style):
        fig = Figure(figsize=(13.5, 4.8))
        a, b, c = fig.subplots(1, 3)
        _tracks(a, examples, config)
        a.set_title(f"Image-plane paths   ·   {first}")
        _scatter(b, targets[0] if targets else None, tables, times)
        c.axhline(0.5, **RULE)
        for name in ("dx", "x0", "brightness"):
            if name in series:
                _series(c, series[name], times.get(name), label=name)
        c.set(
            xlim=(0, 1),
            xlabel="Generation progress u",
            ylabel="Residual fraction R",
            title="Teacher branches   ·   λ = 1",
        )
        if c.get_legend_handles_labels()[0]:
            c.legend(loc="best", fontsize=8)
        else:
            c.text(0.5, 0.65, "No representative curves", ha="center", transform=c.transAxes)
        export(fig, "figure1", "Conditional paths, commitment and residual variance")

        cols = max(1, len(examples))
        fig = Figure(figsize=(max(7, 3.65 * cols), 4.65))
        for ax, method in zip(fig.subplots(1, cols, squeeze=False)[0], list(examples) or [""]):
            _tracks(ax, {method: examples[method]} if method else {}, config)
            ax.set_title(method or "No observations")
        export(fig, "trajectories", f"{first}    /    Ordinary trajectories in screen coordinates")

        cols = max(len(targets), 1)
        fig = Figure(figsize=(max(7.5, 4.75 * cols), 4.8))
        for ax, method in zip(fig.subplots(1, cols, squeeze=False)[0], targets or [""]):
            _scatter(ax, method, tables, times)
        export(fig, "tau_rho", "Teacher commitment and conditional variance ratios")

        names = [f for f in factors if f in series]
        cols = min(4, max(1, len(names)))
        nrows = max(1, (len(names) + cols - 1) // cols)
        fig = Figure(figsize=(max(8, cols * 3.65), 0.9 + 2.55 * nrows))
        axes = fig.subplots(nrows, cols, squeeze=False)
        for i, ax in enumerate(axes.flat):
            if not names:
                ax.text(0.5, 0.5, "No teacher branches", ha="center")
                ax.set_axis_off()
            elif i >= len(names):
                ax.set_visible(False)
            else:
                name = names[i]
                rows = series[name]
                timing = times[name]
                ax.axhline(0.5, **RULE)
                _series(ax, rows, timing)
                description = (
                    f"τ = {timing['tau']:.2f}"
                    if timing["tau"] is not None
                    else {
                        "left": "left censored",
                        "right": "right censored",
                        "missing": "unavailable",
                    }[timing["censor"]]
                )
                ax.set_title(f"{name}   ·   {description}", color=GROUP[meta[name]][0])
                n = timing["n_conditions"]
                ax.set(xlabel=f"u    /    {n} condition{'s' if n != 1 else ''}", ylabel="R")
        export(
            fig, "curves", "Residual variance    /    λ = 1, 95% intervals and crossing brackets"
        )

        fig = Figure(figsize=(10, max(4, len(factors) * 0.45 + 1.7)))
        ax = fig.subplots()
        ax.axvline(1, **RULE)
        ax.set_yticks(range(len(factors)), factors)
        ax.invert_yaxis()
        ax.set_xlabel("Variance ratio ρ   /   ordinary samples")
        for method, offset in zip(
            targets, (np.arange(len(targets)) - (len(targets) - 1) / 2) * 0.235
        ):
            for row in tables["ratios"]:
                if row["method"] != method or row["rho"] is None:
                    continue
                y = factors.index(row["factor"]) + offset
                if row["rho_low"] is not None:
                    ax.hlines(y, row["rho_low"], row["rho_high"], color=METHOD[method], lw=1.25)
                ax.plot(row["rho"], y, "o", ms=4.5, color=METHOD[method])
            ax.plot([], [], "o", color=METHOD[method], label=method)
        if ax.get_xlim()[1] > 8:
            ax.set_xscale("symlog", linthresh=1)
        ax.set_xlim(left=0)
        if targets:
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(targets))
        else:
            ax.text(0.5, 0.5, "No comparison group", ha="center", transform=ax.transAxes)
        export(fig, "ratios", "Conditional variance ratios    /    95% bootstrap intervals")

        available: dict[tuple[str, str], np.ndarray] = defaultdict(lambda: np.zeros(2, int))
        strengths = set()
        for row in tables["coverage"]:
            if row["role"] == "ordinary":
                label = row["method"]
            elif row["role"] == "branch" and row["method"] == "T":
                strengths.add(row["strength"])
                label = f"T  λ={row['strength']:g}"
            else:
                continue
            available[row["factor"], label] += [row["valid"], row["applicable"]]
        columns = methods + [f"T  λ={s:g}" for s in sorted(strengths, reverse=True)]
        fig = Figure(figsize=(max(8, len(columns) * 1.5 + 2), max(4, len(factors) * 0.36 + 1.9)))
        ax = fig.subplots()
        if columns and factors:
            cells = np.array([[available[f, label] for label in columns] for f in factors])
            fractions = np.divide(
                cells[..., 0],
                cells[..., 1],
                where=cells[..., 1] > 0,
                out=np.full(cells.shape[:2], np.nan),
            )
            ax.grid(False)
            palette = mpl.colormaps["Blues"].with_extremes(bad="#ebedef")
            image = ax.imshow(fractions, vmin=0, vmax=1, aspect="auto", cmap=palette)
            for (i, j), fraction in np.ndenumerate(fractions):
                valid, total = cells[i, j]
                ax.text(
                    j,
                    i,
                    f"{valid}/{total}" if total else "–",
                    ha="center",
                    va="center",
                    color="white" if fraction > 0.6 else "#17283e",
                    fontsize=8,
                )
            ax.set_yticks(range(len(factors)), factors)
            ax.set_xticks(range(len(columns)), columns)
            ax.xaxis.tick_top()
            fig.colorbar(image, ax=ax, format=PercentFormatter(xmax=1), shrink=0.8)
        else:
            ax.set_axis_off()
            ax.text(0.5, 0.5, "No observations", ha="center")
        export(fig, "coverage", "Measurement coverage    /    valid per applicable video")
