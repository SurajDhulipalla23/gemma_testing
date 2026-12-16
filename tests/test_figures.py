"""Tests for the headline figures (PROJECT_SPEC.md §6.2).

Two things are worth testing about a figure, and rendering is neither of them:

1. **The numbers behind it.** ``headline_panel_data`` is the figure's content, and it is
   separable from the drawing precisely so it can be asserted on. The binning rule in
   particular carries a design decision — bins are global, not per arm — and a
   regression there would silently change what the arm-1-minus-arm-4 gap compares.
2. **That drawing does not crash on the shapes the harness actually produces**,
   including the awkward ones: NaN gaps from sparse bins, a single arm, intervals that
   span zero.

Assertions about colour, layout or label placement are deliberately absent. They would
pin matplotlib's defaults rather than anything this project is claiming.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from litdepth.figures import (
    PanelData,
    headline_panel_data,
    plot_headline_panel,
    plot_lds_panel,
)
from litdepth.stats.lds import LDSResult

matplotlib = pytest.importorskip("matplotlib", reason="figure rendering needs the [plot] extra")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (must follow the backend selection)


@pytest.fixture
def panel_frame() -> pd.DataFrame:
    """A long frame: 120 perturbations x 2 arms, with a planted depth trend in arm 1.

    Arm 1 improves with depth; arm 4 does not. That is the shape the experiment is
    looking for, so it is the shape the panel code should reproduce.
    """
    rng = np.random.default_rng(7)
    n = 120
    depth = rng.uniform(1990, 2020, size=n)
    standardized = (depth - depth.mean()) / depth.std()
    rows = []
    for i in range(n):
        rows.append(
            {
                "perturbation_id": f"p{i:03d}",
                "arm_id": "1",
                "depth_year": depth[i],
                "metric_delta": 0.10 * standardized[i] + rng.normal(0, 0.02),
            }
        )
        rows.append(
            {
                "perturbation_id": f"p{i:03d}",
                "arm_id": "4",
                "depth_year": depth[i],
                "metric_delta": rng.normal(0, 0.02),
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


class TestPanelData:
    def test_round_trips_through_a_dict(self):
        panel = PanelData(
            depth_column="depth_year",
            metric_column="metric_delta",
            bin_centers=[1995.0, 2005.0],
            series={"1": {"mean": [0.1, 0.2], "ci_lower": [0.0, 0.1], "ci_upper": [0.2, 0.3]}},
            n_per_bin={"1": [10, 10]},
            notes=["a note"],
        )
        d = panel.to_dict()
        assert d["depth_column"] == "depth_year"
        assert d["bin_centers"] == [1995.0, 2005.0]
        assert d["series"]["1"]["mean"] == [0.1, 0.2]
        assert d["n_per_bin"]["1"] == [10, 10]
        assert d["notes"] == ["a note"]

    def test_gap_subtracts_arm_b_from_arm_a(self):
        panel = PanelData(
            depth_column="d",
            metric_column="m",
            bin_centers=[1.0, 2.0],
            series={
                "1": {"mean": [0.30, 0.50], "ci_lower": [0, 0], "ci_upper": [1, 1]},
                "4": {"mean": [0.10, 0.10], "ci_lower": [0, 0], "ci_upper": [1, 1]},
            },
        )
        assert panel.gap() == pytest.approx([0.20, 0.40])

    def test_gap_requires_both_arms(self):
        panel = PanelData(
            depth_column="d",
            metric_column="m",
            series={"1": {"mean": [0.3], "ci_lower": [0], "ci_upper": [1]}},
        )
        # Arm 4 was not run, so there is no gap to report. Returning the arm-1 curve or
        # zeros would read as "no gap", which is the opposite of "not measured".
        with pytest.raises(KeyError, match="need both"):
            panel.gap()

    def test_gap_accepts_other_arm_pairs(self):
        panel = PanelData(
            depth_column="d",
            metric_column="m",
            series={
                "7": {"mean": [0.4], "ci_lower": [0], "ci_upper": [1]},
                "8": {"mean": [0.1], "ci_lower": [0], "ci_upper": [1]},
            },
        )
        assert panel.gap("7", "8") == pytest.approx([0.3])


class TestHeadlinePanelData:
    def test_produces_one_series_per_arm(self, panel_frame):
        panel = headline_panel_data(panel_frame, n_bins=4, n_boot=50)
        assert set(panel.series) == {"1", "4"}
        assert len(panel.bin_centers) == 4
        for arm in ("1", "4"):
            assert len(panel.series[arm]["mean"]) == 4
            assert len(panel.series[arm]["ci_lower"]) == 4
            assert len(panel.series[arm]["ci_upper"]) == 4
            assert len(panel.n_per_bin[arm]) == 4

    def test_bins_are_global_not_per_arm(self, panel_frame):
        """Every arm must sit on the same x-axis partition.

        This is the decision the docstring calls out: binning within each arm would place
        arm 1's points at different depths from arm 4's, so the gap between the curves
        would compare different genes at the same x position. Here arm 4 is given a
        deliberately skewed subset, and the bin centers must not move.
        """
        full = headline_panel_data(panel_frame, n_bins=4, n_boot=20)
        skewed = pd.concat(
            [
                panel_frame[panel_frame["arm_id"] == "1"],
                panel_frame[(panel_frame["arm_id"] == "4") & (panel_frame["depth_year"] > 2010)],
            ]
        )
        with_skew = headline_panel_data(skewed, n_bins=4, n_boot=20)
        # Arm 1 is unchanged and dominates the pooled depth distribution less than
        # before, so centers shift a little; what must hold is that both arms share
        # whatever partition was chosen.
        assert len(with_skew.bin_centers) == len(full.bin_centers)
        assert len(with_skew.series["1"]["mean"]) == len(with_skew.series["4"]["mean"])
        # The skewed arm has no data in the low-depth bins, which shows up as counts of
        # zero on the shared axis rather than as a shorter series.
        assert with_skew.n_per_bin["4"][0] == 0

    def test_recovers_the_planted_depth_trend(self, panel_frame):
        panel = headline_panel_data(panel_frame, n_bins=4, n_boot=200)
        arm1 = panel.series["1"]["mean"]
        arm4 = panel.series["4"]["mean"]
        # Arm 1 rises with depth; arm 4 is flat.
        assert arm1[-1] > arm1[0]
        assert abs(arm4[-1] - arm4[0]) < abs(arm1[-1] - arm1[0]) / 2
        # And the gap widens, which is the panel's whole point.
        gap = panel.gap("1", "4")
        assert gap[-1] > gap[0]

    def test_confidence_bands_bracket_the_mean(self, panel_frame):
        panel = headline_panel_data(panel_frame, n_bins=4, n_boot=200)
        for arm in panel.series.values():
            for mean, lo, hi in zip(arm["mean"], arm["ci_lower"], arm["ci_upper"]):
                if math.isnan(mean):
                    continue
                assert lo <= mean <= hi

    def test_is_deterministic_for_a_fixed_seed(self, panel_frame):
        a = headline_panel_data(panel_frame, n_bins=4, n_boot=100, seed=99)
        b = headline_panel_data(panel_frame, n_bins=4, n_boot=100, seed=99)
        assert a.to_dict() == b.to_dict()

    def test_different_seeds_move_only_the_intervals(self, panel_frame):
        a = headline_panel_data(panel_frame, n_bins=4, n_boot=100, seed=1)
        b = headline_panel_data(panel_frame, n_bins=4, n_boot=100, seed=2)
        # The means are the data, not a resample, so they must not depend on the seed.
        assert a.series["1"]["mean"] == pytest.approx(b.series["1"]["mean"])

    def test_sparse_bins_become_gaps_not_zeros(self, panel_frame):
        """A bin with too few perturbations is NaN, and the shortfall is noted.

        Plotting a zero there would read as "this arm scored nothing at this depth",
        which is a claim; NaN leaves a gap in the line, which is the absence of one.
        """
        panel = headline_panel_data(panel_frame, n_bins=4, n_boot=20, min_per_bin=1000)
        assert all(math.isnan(v) for v in panel.series["1"]["mean"])
        assert all(math.isnan(v) for v in panel.series["1"]["ci_lower"])
        assert any("below 1000 perturbations" in n for n in panel.notes)
        # The counts themselves are still reported, so the shortfall is quantified.
        assert sum(panel.n_per_bin["1"]) == 120

    def test_no_note_when_every_bin_is_populated(self, panel_frame):
        panel = headline_panel_data(panel_frame, n_bins=4, n_boot=20, min_per_bin=5)
        assert panel.notes == []

    def test_rejects_a_non_dataframe(self):
        with pytest.raises(TypeError, match="pandas DataFrame"):
            headline_panel_data([{"arm_id": "1"}])

    def test_names_the_missing_column(self, panel_frame):
        with pytest.raises(ValueError, match="nonexistent"):
            headline_panel_data(panel_frame, depth_column="nonexistent")

    def test_rejects_an_all_missing_frame(self, panel_frame):
        frame = panel_frame.copy()
        frame["metric_delta"] = float("nan")
        with pytest.raises(ValueError, match="no complete rows"):
            headline_panel_data(frame)

    def test_drops_incomplete_rows_rather_than_imputing(self, panel_frame):
        frame = panel_frame.copy()
        frame.loc[frame.index[:40], "depth_year"] = float("nan")
        panel = headline_panel_data(frame, n_bins=2, n_boot=20)
        total = sum(sum(c) for c in panel.n_per_bin.values())
        assert total == len(frame) - 40

    def test_coerces_numeric_strings(self, panel_frame):
        frame = panel_frame.copy()
        frame["depth_year"] = frame["depth_year"].astype(str)
        panel = headline_panel_data(frame, n_bins=2, n_boot=20)
        assert len(panel.bin_centers) == 2

    def test_reports_the_columns_it_binned_on(self, panel_frame):
        panel = headline_panel_data(
            panel_frame, metric_column="metric_delta", depth_column="depth_year", n_boot=20
        )
        assert panel.depth_column == "depth_year"
        assert panel.metric_column == "metric_delta"

    def test_constant_depth_cannot_be_binned(self, panel_frame):
        """No depth variation must raise, not yield an empty panel.

        pandas' qcut returns zero categories (and an all-NaN column) for constant input
        rather than raising, so without an explicit check this returns a PanelData with
        no bins, no series and no notes — which reads as a broken renderer rather than
        as "there is nothing here to plot against".
        """
        frame = panel_frame.copy()
        frame["depth_year"] = 2000.0
        with pytest.raises(ValueError, match="at least 2 quantiles"):
            headline_panel_data(frame, n_bins=4)

    def test_near_constant_depth_cannot_be_binned(self, panel_frame):
        frame = panel_frame.copy()
        frame["depth_year"] = [2000.0] * (len(frame) - 2) + [2001.0, 2001.0]
        with pytest.raises(ValueError, match="distinct value"):
            headline_panel_data(frame, n_bins=4)

    def test_duplicate_edges_reduce_the_bin_count(self, panel_frame):
        """Ties collapse bins instead of raising, and the series stay aligned."""
        frame = panel_frame.copy()
        frame["depth_year"] = frame["depth_year"].round(-1)
        panel = headline_panel_data(frame, n_bins=8, n_boot=20)
        assert 2 <= len(panel.bin_centers) <= 8
        for arm in panel.series.values():
            assert len(arm["mean"]) == len(panel.bin_centers)


class TestPlotHeadlinePanel:
    def test_renders_and_writes_a_file(self, panel_frame, tmp_path):
        panel = headline_panel_data(panel_frame, n_bins=4, n_boot=20)
        out = tmp_path / "figures" / "panel_a.png"
        fig = plot_headline_panel(panel, out_path=out)
        assert out.exists()
        assert out.stat().st_size > 0
        assert len(fig.axes) == 1

    def test_creates_the_output_directory(self, panel_frame, tmp_path):
        panel = headline_panel_data(panel_frame, n_bins=4, n_boot=20)
        out = tmp_path / "deep" / "nested" / "panel.png"
        plot_headline_panel(panel, out_path=out)
        assert out.exists()

    def test_renders_without_writing(self, panel_frame):
        panel = headline_panel_data(panel_frame, n_bins=4, n_boot=20)
        fig = plot_headline_panel(panel)
        assert fig is not None

    def test_labels_every_arm_it_drew(self, panel_frame):
        panel = headline_panel_data(panel_frame, n_bins=4, n_boot=20)
        fig = plot_headline_panel(panel)
        labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
        assert labels == ["arm 1", "arm 4"]

    def test_arm_subset_selects_what_is_drawn(self, panel_frame):
        panel = headline_panel_data(panel_frame, n_bins=4, n_boot=20)
        fig = plot_headline_panel(panel, arms=["4"])
        labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
        assert labels == ["arm 4"]

    def test_unknown_arms_are_skipped_not_fatal(self, panel_frame):
        panel = headline_panel_data(panel_frame, n_bins=4, n_boot=20)
        fig = plot_headline_panel(panel, arms=["1", "nope"])
        labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
        assert labels == ["arm 1"]

    def test_tdl_shading_adds_spans_and_labels(self, panel_frame):
        panel = headline_panel_data(panel_frame, n_bins=4, n_boot=20)
        fig = plot_headline_panel(
            panel,
            tdl_bounds={"Tclin": (2010.0, 2020.0), "Tdark": (1990.0, 2000.0)},
        )
        texts = [t.get_text() for t in fig.axes[0].texts]
        assert "Tclin" in texts
        assert "Tdark" in texts
        # Only the classes with bounds are shaded; Tchem and Tbio are absent.
        assert "Tchem" not in texts

    def test_secondary_axis_is_optional(self, panel_frame):
        panel = headline_panel_data(panel_frame, n_bins=4, n_boot=20)
        # A SecondaryAxis is attached as a child of the host axes, not registered in
        # fig.axes, so it has to be counted there.
        without = plot_headline_panel(panel)
        with_axis = plot_headline_panel(panel, secondary_axis_label="log1p PMIDs")
        assert len(without.axes[0].child_axes) == 0
        assert len(with_axis.axes[0].child_axes) == 1
        assert with_axis.axes[0].child_axes[0].get_xlabel() == "log1p PMIDs"

    def test_axis_labels_name_the_columns(self, panel_frame):
        panel = headline_panel_data(panel_frame, n_bins=4, n_boot=20)
        ax = plot_headline_panel(panel, title="custom title").axes[0]
        assert ax.get_xlabel() == "depth_year"
        assert "metric_delta" in ax.get_ylabel()
        assert "mean-shift baseline" in ax.get_ylabel()
        assert ax.get_title() == "custom title"

    def test_renders_a_panel_with_nan_gaps(self, panel_frame, tmp_path):
        """Sparse bins must not break rendering — the gap is the honest display."""
        panel = headline_panel_data(panel_frame, n_bins=4, n_boot=20, min_per_bin=1000)
        out = tmp_path / "gaps.png"
        plot_headline_panel(panel, out_path=out)
        assert out.exists()


class TestPlotLDSPanel:
    @staticmethod
    def _result(slope: float, lo: float, hi: float, group: str = "g") -> LDSResult:
        return LDSResult(
            slope=slope,
            std_error=abs(hi - lo) / 4 or 0.01,
            ci_lower=lo,
            ci_upper=hi,
            n=100,
            depth_column="depth_year",
            metric_column="metric_delta",
            group=group,
        )

    def test_renders_one_bar_per_model_class(self, tmp_path):
        results = {
            "cellgemma": self._result(0.12, 0.08, 0.16),
            "coexpression": self._result(0.02, -0.01, 0.05),
            "curated": self._result(0.09, 0.05, 0.13),
        }
        out = tmp_path / "panel_b.png"
        fig = plot_lds_panel(results, out_path=out)
        assert out.exists()
        bars = [p for p in fig.axes[0].patches]
        assert len(bars) == 3

    def test_flat_slopes_are_drawn_hollow(self):
        """A slope whose interval spans zero is the claim worth seeing at a glance."""
        results = {
            "flat": self._result(0.01, -0.03, 0.05),
            "steep": self._result(0.20, 0.15, 0.25),
        }
        fig = plot_lds_panel(results)
        # Keys are sorted, so "flat" is the first bar.
        flat_bar, steep_bar = fig.axes[0].patches[0], fig.axes[0].patches[1]
        assert flat_bar.get_hatch() == "//"
        assert steep_bar.get_hatch() is None

    def test_negative_slopes_render(self):
        """A negative LDS is a real, publishable reading, not an error state."""
        fig = plot_lds_panel({"inverted": self._result(-0.15, -0.20, -0.10)})
        assert fig.axes[0].patches[0].get_height() == pytest.approx(-0.15)

    def test_bars_are_labelled_by_model_class(self):
        results = {"zeta": self._result(0.1, 0.0, 0.2), "alpha": self._result(0.1, 0.0, 0.2)}
        ax = plot_lds_panel(results).axes[0]
        assert [t.get_text() for t in ax.get_xticklabels()] == ["alpha", "zeta"]

    def test_error_bars_are_non_negative(self):
        """Asymmetric intervals must not produce negative yerr, which matplotlib rejects."""
        results = {"skewed": self._result(0.10, 0.09, 0.30)}
        fig = plot_lds_panel(results)
        assert fig is not None

    def test_single_class_still_renders(self, tmp_path):
        out = tmp_path / "one.png"
        plot_lds_panel({"only": self._result(0.1, 0.05, 0.15)}, out_path=out)
        assert out.exists()

    def test_creates_the_output_directory(self, tmp_path):
        out = tmp_path / "a" / "b" / "panel.png"
        plot_lds_panel({"m": self._result(0.1, 0.05, 0.15)}, out_path=out)
        assert out.exists()

    def test_title_is_configurable(self):
        fig = plot_lds_panel({"m": self._result(0.1, 0.05, 0.15)}, title="LDS, Replogle K562")
        assert fig.axes[0].get_title() == "LDS, Replogle K562"

    def test_carries_the_hollow_legend_note(self):
        fig = plot_lds_panel({"m": self._result(0.1, 0.05, 0.15)})
        assert any("hollow" in t.get_text() for t in fig.axes[0].texts)
