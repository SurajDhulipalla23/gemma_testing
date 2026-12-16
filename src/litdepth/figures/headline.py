"""The two headline panels (PROJECT_SPEC.md §6.2).

Panel A — accuracy delta over baseline against literature depth, one line per arm, with
bootstrap confidence bands and TDL classes shaded along the x-axis. *The gap between arm
1 and arm 4 as a function of x is the result.*

Panel B — the fitted LDS as a bar per model class, which is the comparative claim.

``matplotlib`` is an optional dependency; both functions also return the plotted data, so
the numbers behind every figure can be written out and checked without rendering
anything. No figure is the source of truth for a number in the paper.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["PanelData", "headline_panel_data", "plot_headline_panel", "plot_lds_panel"]

#: Shading order for TDL classes along the x-axis, best-characterised first.
TDL_SHADE_ORDER = ("Tclin", "Tchem", "Tbio", "Tdark")


@dataclass
class PanelData:
    """Binned curve data behind panel A, one series per arm."""

    depth_column: str
    metric_column: str
    bin_centers: list[float] = field(default_factory=list)
    series: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    n_per_bin: dict[str, list[int]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "depth_column": self.depth_column,
            "metric_column": self.metric_column,
            "bin_centers": self.bin_centers,
            "series": self.series,
            "n_per_bin": self.n_per_bin,
            "notes": self.notes,
        }

    def gap(self, arm_a: str = "1", arm_b: str = "4") -> list[float]:
        """The arm-a minus arm-b gap per bin — the result itself."""
        if arm_a not in self.series or arm_b not in self.series:
            raise KeyError(f"need both {arm_a!r} and {arm_b!r} in the panel")
        a = self.series[arm_a]["mean"]
        b = self.series[arm_b]["mean"]
        return [float(x - y) for x, y in zip(a, b)]


def headline_panel_data(
    frame: Any,
    *,
    metric_column: str = "metric_delta",
    depth_column: str = "depth_year",
    arm_column: str = "arm_id",
    n_bins: int = 8,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 20260101,
    min_per_bin: int = 5,
) -> PanelData:
    """Bin perturbations by literature depth and bootstrap each arm's mean per bin.

    Bins are defined **once, globally**, so every arm is evaluated on the same x-axis
    partition; binning per arm would move the x positions between lines and make the
    arm-1-minus-arm-4 gap a comparison of different genes.
    """
    import pandas as pd

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    for col in (metric_column, depth_column, arm_column):
        if col not in frame.columns:
            raise ValueError(f"column {col!r} not in frame; have {list(frame.columns)}")

    data = frame[[metric_column, depth_column, arm_column]].copy()
    data[metric_column] = pd.to_numeric(data[metric_column], errors="coerce")
    data[depth_column] = pd.to_numeric(data[depth_column], errors="coerce")
    data = data.dropna()
    if data.empty:
        raise ValueError("no complete rows to plot")

    notes: list[str] = []
    try:
        bins = pd.qcut(data[depth_column], q=n_bins, duplicates="drop")
    except ValueError as exc:
        raise ValueError(f"could not bin {depth_column!r}: {exc}") from exc
    data["_bin"] = bins
    categories = list(bins.cat.categories)
    # With constant or near-constant depth every quantile edge coincides, and qcut with
    # duplicates="drop" returns an all-NaN column and *no* categories rather than
    # raising. Left alone that yields a PanelData with no points, no series and no
    # notes — an empty figure that looks like a rendering problem instead of what it is,
    # which is that there is no depth variation to plot against. Two bins is the minimum
    # at which "accuracy against literature depth" means anything.
    if len(categories) < 2:
        raise ValueError(
            f"could not bin {depth_column!r} into at least 2 quantiles: "
            f"{data[depth_column].nunique()} distinct value(s) across {len(data)} rows. "
            "There is no depth variation here to plot accuracy against."
        )
    centers = [float((c.left + c.right) / 2) for c in categories]

    rng = np.random.default_rng(seed)
    panel = PanelData(depth_column=depth_column, metric_column=metric_column, bin_centers=centers)

    for arm, arm_rows in data.groupby(arm_column, sort=True):
        means: list[float] = []
        lowers: list[float] = []
        uppers: list[float] = []
        counts: list[int] = []
        for category in categories:
            values = arm_rows.loc[arm_rows["_bin"] == category, metric_column].to_numpy(dtype=float)
            counts.append(int(values.size))
            if values.size < min_per_bin:
                means.append(float("nan"))
                lowers.append(float("nan"))
                uppers.append(float("nan"))
                continue
            draws = np.array(
                [values[rng.integers(0, values.size, values.size)].mean() for _ in range(n_boot)]
            )
            means.append(float(values.mean()))
            lo, hi = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
            lowers.append(float(lo))
            uppers.append(float(hi))
        panel.series[str(arm)] = {"mean": means, "ci_lower": lowers, "ci_upper": uppers}
        panel.n_per_bin[str(arm)] = counts

    sparse = [a for a, c in panel.n_per_bin.items() if any(n < min_per_bin for n in c)]
    if sparse:
        notes.append(
            f"arms with at least one bin below {min_per_bin} perturbations (gaps in the "
            f"curve, not zeros): {sorted(sparse)}"
        )
    panel.notes = notes
    return panel


def plot_headline_panel(
    panel: PanelData,
    *,
    out_path: str | Path | None = None,
    arms: Sequence[str] | None = None,
    tdl_bounds: Mapping[str, tuple[float, float]] | None = None,
    secondary_axis_label: str | None = None,
    title: str = "Accuracy over baseline vs literature depth",
) -> Any:
    """Render panel A. Returns the matplotlib figure, or raises if matplotlib is absent."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required to render figures; install with "
            "`pip install -e '.[plot]'`. The panel data is available without it via "
            "PanelData.to_dict()."
        ) from exc

    fig, ax = plt.subplots(figsize=(7.5, 5.0))

    if tdl_bounds:
        # Labels are positioned in a blended frame — data x, axes-fraction y — so they
        # track their span horizontally but sit just inside the top of the axes whatever
        # the y range turns out to be. Placing them at ax.get_ylim()[1] instead puts them
        # outside the axes, which tight_layout cannot accommodate and warns about.
        label_frame = ax.get_xaxis_transform()
        shades = np.linspace(0.06, 0.16, len(TDL_SHADE_ORDER))
        for level, shade in zip(TDL_SHADE_ORDER, shades):
            if level in tdl_bounds:
                lo, hi = tdl_bounds[level]
                ax.axvspan(lo, hi, color="grey", alpha=float(shade), lw=0)
                ax.text(
                    (lo + hi) / 2,
                    0.985,
                    level,
                    transform=label_frame,
                    ha="center",
                    va="top",
                    fontsize=8,
                    color="dimgrey",
                )

    keys = list(arms) if arms is not None else sorted(panel.series)
    for arm in keys:
        if arm not in panel.series:
            continue
        s = panel.series[arm]
        # Emphasise the two arms whose gap is the result.
        emphasis = arm in {"1", "4"}
        ax.plot(
            panel.bin_centers,
            s["mean"],
            marker="o",
            linewidth=2.2 if emphasis else 1.1,
            alpha=1.0 if emphasis else 0.65,
            label=f"arm {arm}",
            zorder=3 if emphasis else 2,
        )
        ax.fill_between(panel.bin_centers, s["ci_lower"], s["ci_upper"], alpha=0.15, lw=0)

    ax.axhline(0.0, color="black", lw=0.8, ls="--")
    ax.set_xlabel(panel.depth_column)
    ax.set_ylabel(f"{panel.metric_column} (delta over mean-shift baseline)")
    ax.set_title(title)
    ax.legend(ncol=2, fontsize=8, frameon=False)

    if secondary_axis_label:
        secax = ax.secondary_xaxis("top")
        secax.set_xlabel(secondary_axis_label)

    fig.tight_layout()
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200)
    return fig


def plot_lds_panel(
    lds_results: Mapping[str, Any],
    *,
    out_path: str | Path | None = None,
    title: str = "Literature-depth slope by model class",
) -> Any:
    """Render panel B: one bar per model class, with intervals.

    A flat slope (interval spanning zero) is drawn hollow, since "no detectable
    literature dependence" is the claim that matters for novel-target work and should be
    visible at a glance rather than inferred from an error bar.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required; install with `pip install -e '.[plot]'`"
        ) from exc

    keys = sorted(lds_results)
    slopes = [float(lds_results[k].slope) for k in keys]
    lowers = [float(lds_results[k].ci_lower) for k in keys]
    uppers = [float(lds_results[k].ci_upper) for k in keys]
    flat = [bool(lds_results[k].is_flat) for k in keys]

    fig, ax = plt.subplots(figsize=(max(5.0, 1.1 * len(keys)), 4.4))
    positions = np.arange(len(keys))
    for i, (slope, is_flat) in enumerate(zip(slopes, flat)):
        ax.bar(
            positions[i],
            slope,
            color="none" if is_flat else "#3b6ea5",
            edgecolor="#3b6ea5",
            linewidth=1.6,
            hatch="//" if is_flat else None,
        )
    errs = np.vstack([np.array(slopes) - np.array(lowers), np.array(uppers) - np.array(slopes)])
    ax.errorbar(positions, slopes, yerr=np.abs(errs), fmt="none", ecolor="black", capsize=3, lw=1.0)

    ax.axhline(0.0, color="black", lw=0.9)
    ax.set_xticks(positions)
    ax.set_xticklabels(keys, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("LDS (accuracy delta per SD of literature depth)")
    ax.set_title(title)
    ax.text(
        0.99,
        0.02,
        "hollow = interval spans zero (flat)",
        transform=ax.transAxes,
        ha="right",
        fontsize=8,
        color="grey",
    )
    fig.tight_layout()
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200)
    return fig
