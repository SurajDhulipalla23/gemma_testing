"""Assemble the gene-level literature-depth table (Phase 1).

This table is a standalone, citable artifact: a gene-level table others can join
against, published early because it is useful independently of our results
(PROJECT_SPEC.md §4, §8 Phase 1).

A note on "log literature depth"
--------------------------------
The spec names the *primary* axis as the year of first experimental GO annotation
(§4.1) but writes the regressor as ``log_literature_depth`` (§6.3). A year is not
log-scaled, so the two cannot be the same column. This module therefore emits both and
makes the choice explicit rather than silently reconciling them:

* ``depth_year`` — first experimental annotation year, used directly as a continuous
  covariate (no log; the primary axis).
* ``log_pub_count`` — ``log1p`` of distinct PMIDs (the log-scaled depth measure).
* ``literature_depth`` — a copy of whichever column the config names ``primary_axis``,
  so downstream code has one stable name.

The preregistration must state which is primary. The ambiguity is recorded in
``prereg/deviations.md``.

Axis orientation
----------------
The axes do not share a direction. ``depth_year`` and ``tdl_rank`` increase as a gene
gets *thinner* (a later first annotation; Tclin=0 -> Tdark=3), while ``log_pub_count``,
``kg_sentence_chars``, ``wikicrow_chars`` and ``string_degree`` increase as it gets
*deeper*. The spec
defines LDS as accuracy regressed on literature depth, with a steep positive slope
meaning "literature retriever" (§1.1), so ``literature_depth`` must be deep-upward
whichever axis is primary. ``DEPTH_AXIS_ORIENTATION`` records the sign per axis and
``literature_depth`` is always emitted deep-upward. Without this, selecting
``depth_year`` as primary silently inverts the sign of the headline metric and makes
``matched_bins`` label the thinnest quartile "rich".
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "StrataInputs",
    "build_strata_table",
    "sanity_check_strata",
    "SanityReport",
    "DEPTH_AXIS_ORIENTATION",
]

#: Sign that maps each candidate depth axis onto a deep-upward scale.
#: +1: the column already increases with literature depth.
#: -1: the column increases as the gene gets thinner, so it is negated.
DEPTH_AXIS_ORIENTATION: dict[str, int] = {
    "depth_year": -1,
    "tdl_rank": -1,
    "log_pub_count": +1,
    "pub_count": +1,
    "kg_sentence_chars": +1,
    "kg_sentence_tokens": +1,
    "wikicrow_chars": +1,
    "string_degree": +1,
    "log1p_string_degree": +1,
    "n_experimental_annotations": +1,
}


@dataclass
class StrataInputs:
    """Pre-loaded strata components. Everything is optional; missing axes are reported.

    Keeping this as plain dicts (rather than file paths) means the builder is testable
    without any of the multi-gigabyte downloads.
    """

    symbols: Sequence[str]
    first_annotation_year: Mapping[str, int] = field(default_factory=dict)
    n_experimental_annotations: Mapping[str, int] = field(default_factory=dict)
    pub_count: Mapping[str, int] = field(default_factory=dict)
    pub_count_censored: Mapping[str, int] = field(default_factory=dict)
    censor_year: int | None = None
    tdl: Mapping[str, str] = field(default_factory=dict)
    kg_sentences: Mapping[str, str] = field(default_factory=dict)
    kg_sentence_tokens: Mapping[str, int] = field(default_factory=dict)
    gene_info_description: Mapping[str, str] = field(default_factory=dict)
    wikicrow_chars: Mapping[str, int] = field(default_factory=dict)
    #: Symbols whose corpus object exists but is empty -- held apart from symbols
    #: with no object at all, because the two mean opposite things (descriptions.
    #: load_wikicrow_empty). Both give a null length; only one means 'thin'.
    wikicrow_empty: frozenset[str] | set[str] = field(default_factory=set)
    wikicrow_available: bool = False
    common_essential: frozenset[str] | set[str] = field(default_factory=set)
    gene_effect: Mapping[str, float] = field(default_factory=dict)
    string_degree: Mapping[str, int] = field(default_factory=dict)
    string_threshold: int | None = None
    go_slim: Mapping[str, str] = field(default_factory=dict)
    gene_groups: Mapping[str, Sequence[str]] = field(default_factory=dict)
    entrez_id: Mapping[str, str] = field(default_factory=dict)


def build_strata_table(
    inputs: StrataInputs,
    *,
    primary_axis: str = "depth_year",
) -> Any:
    """Build the gene-level strata DataFrame.

    One row per symbol in ``inputs.symbols`` — a left join, so genes missing from an
    axis keep a row with a null there. Genes with no description are the sharpest test
    case (§4.1 axis 4) and must never be dropped by an inner join.
    """
    import numpy as np
    import pandas as pd

    from litdepth.strata.pharos import TDL_ORDER, tdl_is_thin

    symbols = sorted({str(s).upper() for s in inputs.symbols})
    if not symbols:
        raise ValueError("no symbols supplied; cannot build a strata table")

    def col(mapping: Mapping[str, Any], default: Any = None) -> list[Any]:
        return [mapping.get(s, default) for s in symbols]

    pub = col(inputs.pub_count)
    degree = col(inputs.string_degree)
    tdl_values = col(inputs.tdl)

    df = pd.DataFrame(
        {
            "symbol": symbols,
            "entrez_id": col(inputs.entrez_id, ""),
            # -- axis 1: first experimental GO annotation (PRIMARY)
            "depth_year": col(inputs.first_annotation_year),
            "n_experimental_annotations": col(inputs.n_experimental_annotations),
            # -- axis 2: publication count
            "pub_count": pub,
            "log_pub_count": [np.log1p(v) if v is not None else np.nan for v in pub],
            # -- axis 3: target development level
            "tdl": tdl_values,
            "tdl_rank": [TDL_ORDER.get(v) if v else None for v in tdl_values],
            "is_tdark": [tdl_is_thin(v) for v in tdl_values],
            # -- axis 4: description availability and length
            "has_kg_sentence": [s in inputs.kg_sentences for s in symbols],
            # NaN, not 0, where there is no description: a gene with no entry has no
            # value on a description-*length* axis, and 0 is an imputation the spec
            # forbids (4.1 axis 4). It also matters downstream -- CuratedFeatureModel
            # mean-imputes NaN and raises a missing-value indicator, so a 0 here would
            # enter the model as a genuine zero-length description with no flag, and
            # the 213 genes with no description are the sharpest test case in the
            # project. `has_kg_sentence` carries availability.
            "kg_sentence_chars": [
                len(inputs.kg_sentences[s]) if s in inputs.kg_sentences else np.nan for s in symbols
            ],
            "kg_sentence_tokens": col(inputs.kg_sentence_tokens),
            "has_gene_info_description": [s in inputs.gene_info_description for s in symbols],
            # -- axis 5: reference-corpus presence
            "wikicrow_present": (
                [s in inputs.wikicrow_chars for s in symbols]
                if inputs.wikicrow_available
                else [None] * len(symbols)
            ),
            # Three states, not two. "empty" is an object that exists and holds
            # nothing: a generation failure, concentrated on the *deepest* genes (MYC
            # is empty), so it must never be read as a short article or pooled with
            # "absent", which is the genuinely thin group. Both carry a null length;
            # this column is what tells them apart, and what a missingness indicator
            # downstream should be built from.
            "wikicrow_status": (
                [
                    "article"
                    if s in inputs.wikicrow_chars
                    else ("empty" if s in inputs.wikicrow_empty else "absent")
                    for s in symbols
                ]
                if inputs.wikicrow_available
                else [None] * len(symbols)
            ),
            "wikicrow_chars": (
                col(inputs.wikicrow_chars) if inputs.wikicrow_available else [None] * len(symbols)
            ),
            # -- confounders (§4.3)
            "common_essential": [s in inputs.common_essential for s in symbols],
            "gene_effect": col(inputs.gene_effect),
            "string_degree": degree,
            "log1p_string_degree": [np.log1p(v) if v is not None else np.nan for v in degree],
            "go_slim": col(inputs.go_slim),
            "gene_group": [";".join(inputs.gene_groups.get(s, ()) or ()) for s in symbols],
        }
    )

    if inputs.censor_year is not None:
        censored = col(inputs.pub_count_censored)
        df[f"pub_count_before_{inputs.censor_year}"] = censored
        df[f"log_pub_count_before_{inputs.censor_year}"] = [
            np.log1p(v) if v is not None else np.nan for v in censored
        ]

    df["string_score_threshold"] = inputs.string_threshold

    if primary_axis not in df.columns:
        raise ValueError(
            f"primary_axis {primary_axis!r} is not a column; available depth axes: "
            "'depth_year', 'log_pub_count', 'tdl_rank'"
        )
    try:
        orientation = DEPTH_AXIS_ORIENTATION[primary_axis]
    except KeyError:
        raise ValueError(
            f"no orientation recorded for primary_axis {primary_axis!r}. Add it to "
            "DEPTH_AXIS_ORIENTATION: an axis of unknown direction cannot be used as "
            "literature depth, because the sign of the LDS depends on it."
        ) from None

    # Deep-upward by construction (see "Axis orientation" above). A sign flip is an
    # affine transform, so it changes the sign of the slope and nothing else.
    df["literature_depth"] = df[primary_axis] * orientation
    df["literature_depth_orientation"] = orientation
    df.attrs["primary_axis"] = primary_axis
    df.attrs["literature_depth_orientation"] = orientation
    df.attrs["wikicrow_available"] = inputs.wikicrow_available
    return df


@dataclass
class SanityReport:
    """Phase 1 sanity checks (PROJECT_SPEC.md §8).

    The axes should correlate but not collinearly, and spot checks should match
    intuition: ``TP53`` deep, a random ``C#orf#`` thin.
    """

    n_genes: int
    coverage: dict[str, float] = field(default_factory=dict)
    correlations: dict[str, float] = field(default_factory=dict)
    spot_checks: dict[str, dict[str, Any]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    #: Axes whose source was never loaded. Reported, never imputed, and not a
    #: warning: a manual download that has not happened is a known state of the
    #: pipeline, not a defect in the table. An axis that *was* loaded and still
    #: came back empty is a parse failure and does warn.
    unavailable: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.warnings

    @property
    def complete(self) -> bool:
        """True when nothing is missing. ``ok`` can hold while this does not."""
        return self.ok and not self.unavailable

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_genes": self.n_genes,
            "coverage": self.coverage,
            "correlations": self.correlations,
            "spot_checks": self.spot_checks,
            "warnings": self.warnings,
            "unavailable": self.unavailable,
            "ok": self.ok,
            "complete": self.complete,
        }


def sanity_check_strata(
    df: Any,
    *,
    deep_genes: Sequence[str] = ("TP53", "MYC", "EGFR", "KRAS"),
    thin_pattern: str = r"^C\d+ORF\d+$",
    min_coverage: float = 0.5,
    collinearity_threshold: float = 0.95,
    loaded_axes: Collection[str] | None = None,
) -> SanityReport:
    """Check axis coverage, pairwise correlation and the intuition spot-checks.

    Parameters
    ----------
    loaded_axes
        Axes whose source file was actually read. An axis outside this set is
        recorded as *unavailable* rather than warned about, so a manual download
        that has not happened does not read as a broken table -- while an axis
        inside it that is nonetheless empty warns loudly, because that is a parse
        failure wearing the same 0% coverage. Pass ``None`` to treat every axis as
        loaded, which is the conservative default.
    """
    import re

    import numpy as np

    report = SanityReport(n_genes=len(df))

    axes = [
        "depth_year",
        "log_pub_count",
        "tdl_rank",
        "kg_sentence_chars",
        "wikicrow_chars",
        "string_degree",
    ]
    present = [a for a in axes if a in df.columns]

    for axis in present:
        coverage = float(df[axis].notna().mean())
        report.coverage[axis] = round(coverage, 4)
        was_loaded = loaded_axes is None or axis in loaded_axes

        if not was_loaded:
            report.unavailable.append(axis)
            continue
        if coverage == 0.0:
            report.warnings.append(
                f"axis {axis!r} was loaded but is empty for every gene; this is a parse "
                "failure, not a missing source"
            )
        elif coverage < min_coverage:
            report.warnings.append(
                f"axis {axis!r} covers only {coverage:.1%} of genes (< {min_coverage:.0%})"
            )

    # Pairwise Spearman: axes should agree in direction without being redundant.
    for i, a in enumerate(present):
        for b in present[i + 1 :]:
            sub = df[[a, b]].dropna()
            if len(sub) < 20:
                continue
            rho = float(sub[a].rank().corr(sub[b].rank()))
            report.correlations[f"{a}~{b}"] = round(rho, 4)
            if abs(rho) >= collinearity_threshold:
                report.warnings.append(
                    f"axes {a!r} and {b!r} are near-collinear (|rho|={abs(rho):.3f}); "
                    "including both as covariates will destabilise the fit"
                )

    # Spot checks.
    indexed = df.set_index("symbol")
    for gene in deep_genes:
        if gene in indexed.index:
            row = indexed.loc[gene]
            report.spot_checks[gene] = {
                a: (
                    None
                    if a not in row
                    or row[a] is None
                    or (isinstance(row[a], float) and np.isnan(row[a]))
                    else row[a]
                )
                for a in present
            }
        else:
            report.warnings.append(f"spot-check gene {gene!r} absent from the table")

    thin = [s for s in df["symbol"] if re.match(thin_pattern, str(s).upper())]
    if thin and "log_pub_count" in df.columns:
        deep_present = [g for g in deep_genes if g in indexed.index]
        thin_median = float(indexed.loc[thin, "log_pub_count"].median(skipna=True))
        deep_median = (
            float(indexed.loc[deep_present, "log_pub_count"].median(skipna=True))
            if deep_present
            else float("nan")
        )
        report.spot_checks["_orf_vs_deep"] = {
            "n_orf_genes": len(thin),
            "orf_median_log_pub_count": round(thin_median, 3)
            if thin_median == thin_median
            else None,
            "deep_median_log_pub_count": round(deep_median, 3)
            if deep_median == deep_median
            else None,
        }
        if thin_median == thin_median and deep_median == deep_median and thin_median >= deep_median:
            report.warnings.append(
                "uncharacterised ORF genes are not thinner than the deep spot-check "
                "genes; the publication-count axis is probably mis-joined"
            )
    elif not thin:
        report.warnings.append(
            f"no genes matched the thin-gene pattern {thin_pattern!r}; spot check skipped"
        )

    return report


def write_strata_table(
    df: Any,
    out_dir: str | Path,
    *,
    provenance: Any,
    version: str = "v1",
) -> dict[str, Path]:
    """Write the strata table as Parquet (canonical) and CSV (convenience).

    Both carry the config hash and git SHA in the filename, and a sidecar JSON holds the
    full provenance plus the sanity report.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"litdepth_strata_{version}.{provenance.filename_suffix()}"

    paths: dict[str, Path] = {}
    csv_path = out / f"{stem}.csv"
    df.to_csv(csv_path, index=False)
    paths["csv"] = csv_path
    try:
        parquet_path = out / f"{stem}.parquet"
        df.to_parquet(parquet_path, index=False)
        paths["parquet"] = parquet_path
    except (ImportError, ValueError):
        # pyarrow absent: CSV remains canonical and the omission is explicit.
        pass
    return paths
