#!/usr/bin/env python3
"""Render manuscript Figure 2 of genome-wide GWAS concordance.

Inputs: Steps 05, 10b, 13 and 14.
Outputs: results/15_figures/Figure_02_phenotypic_vs_genetic_concordance/.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from scipy import stats

import sys
SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
from pipeline_utils import configured_path


# Repository root

def find_repo_root(start: Path) -> Path:
    start = start.resolve()

    for candidate in [start, *start.parents]:
        if (candidate / "config.yaml").exists():
            return candidate

    raise FileNotFoundError(
        "Could not locate repository root containing config.yaml."
    )


REPO_ROOT = find_repo_root(Path(__file__).resolve().parent)


# Inputs and outputs

PHENOTYPE_FILE = (
    configured_path('results/05_analysis_inputs/phenotypes_2025.csv')
)

GEMMA_FAM_FILE = (
    configured_path('results/13_snp_heritability/gemma_inputs/barley_gemma.fam')
)

GENETIC_CORRELATION_FILE = (
    configured_path('results/14_genetic_correlation/genetic_correlations_pairwise.csv')
)

CONCORDANCE_DIR = (
    configured_path('results/10b_genomewide_concordance')
)

CONCORDANCE_SUMMARY_FILE = (
    CONCORDANCE_DIR
    / "genomewide_concordance_summary.csv"
)

LD_PRUNED_MARKER_FILE = (
    CONCORDANCE_DIR
    / "ld_pruned_marker_statistics.csv"
)

RANK_ENRICHMENT_FILE = (
    CONCORDANCE_DIR
    / "rank_enrichment_curve.csv"
)

OUTDIR = (
    configured_path('results/15_figures/Figure_02_phenotypic_vs_genetic_concordance')
)

OUT_BASENAME = "Figure_02_phenotypic_vs_genetic_concordance"


# Analysis constants

SAMPLE_ID_COL = "sample_id"
AI_RAW_COL = "ramularia_ai_median_2025"
VISUAL_RAW_COL = "ramularia_visual_midpoint_pct_2025"

EXPECTED_N = 175


# Style

# Consistent paper-wide palette: method colours are reserved for phenotype
# labels; representation colours encode which transformation was analysed.
AI_COLOR = "#188780"          # AI-derived phenotype
VISUAL_COLOR = "#B05D80"      # Visual phenotype
RAW_POINT_COLOR = "#376BA7"   # Untransformed representation: blue
BOXCOX_POINT_COLOR = "#C28C39"  # Box--Cox representation: warm ochre

GRID_COLOR = "#D9DDE2"
TEXT_DARK = "#1F2937"
TEXT_MID = "#4B5563"


def configure_matplotlib() -> str:
    preferred_fonts = [
        "Times New Roman",
        "Nimbus Roman",
        "Liberation Serif",
        "DejaVu Serif",
    ]

    selected_font = None

    for font_name in preferred_fonts:
        try:
            font_manager.findfont(
                font_name,
                fallback_to_default=False,
            )
            selected_font = font_name
            break

        except ValueError:
            continue

    if selected_font is None:
        selected_font = "serif"

    if selected_font != "Times New Roman":
        print(
            "WARNING: Times New Roman was not found. "
            f"Using '{selected_font}' instead."
        )

    plt.rcParams.update(
        {
            "font.family": selected_font,
            "font.size": 10.3,
            "axes.titlesize": 12.0,
            "axes.labelsize": 10.8,
            "xtick.labelsize": 9.8,
            "ytick.labelsize": 9.8,
            "legend.fontsize": 8.8,
            "figure.titlesize": 14.0,
            "axes.linewidth": 0.8,
            "axes.edgecolor": TEXT_MID,
            "axes.labelcolor": TEXT_DARK,
            "xtick.color": "#374151",
            "ytick.color": "#374151",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    return selected_font


def add_panel_letter(
    ax,
    letter: str,
) -> None:
    ax.text(
        -0.12,
        1.07,
        letter,
        transform=ax.transAxes,
        fontsize=14.5,
        fontweight="bold",
        ha="left",
        va="top",
    )


def clean_axis(
    ax,
    *,
    grid_axis: str = "y",
) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.grid(
        axis=grid_axis,
        color=GRID_COLOR,
        linewidth=0.7,
        alpha=0.65,
        zorder=0,
    )

    ax.set_axisbelow(True)


def as_bool(value) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    text = str(value).strip().lower()

    if text in {"true", "1", "yes", "y"}:
        return True

    if text in {"false", "0", "no", "n"}:
        return False

    raise ValueError(
        f"Cannot interpret boolean value {value!r}"
    )


def norm_text(value) -> str:
    return (
        str(value)
        .strip()
        .lower()
        .replace("–", "-")
        .replace("—", "-")
        .replace("_", " ")
    )


def fmt_empirical_p(value: float) -> str:
    value = float(value)

    if value <= 0.0001 + 1e-12:
        return r"$p_{\mathrm{emp}} \leq 0.0001$"

    return rf"$p_{{\mathrm{{emp}}}} = {value:.4f}$"


# Phenotypic statistics

def read_gemma_sample_ids() -> set[str]:
    if not GEMMA_FAM_FILE.exists():
        raise FileNotFoundError(
            GEMMA_FAM_FILE
        )

    ids: set[str] = set()

    with GEMMA_FAM_FILE.open(
        "r",
        encoding="utf-8",
    ) as handle:

        for line_number, line in enumerate(
            handle,
            start=1,
        ):
            line = line.strip()

            if not line:
                continue

            fields = line.split()

            if len(fields) < 2:
                raise ValueError(
                    "Malformed GEMMA FAM line "
                    f"{line_number}: fewer than 2 fields."
                )

            ids.add(
                fields[1].strip()
            )

    return ids


def calculate_phenotypic_statistics() -> dict[str, float]:
    """
    Calculate phenotype-level agreement for the 175 GEMMA-matched samples.

    These statistics are exported in the Figure 2 summary CSV.
    """
    if not PHENOTYPE_FILE.exists():
        raise FileNotFoundError(
            PHENOTYPE_FILE
        )

    df = pd.read_csv(
        PHENOTYPE_FILE,
        dtype={
            SAMPLE_ID_COL: str,
        },
        low_memory=False,
    )

    required = [
        SAMPLE_ID_COL,
        AI_RAW_COL,
        VISUAL_RAW_COL,
    ]

    missing = [
        col
        for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Phenotype file missing columns: {missing}"
        )

    df[SAMPLE_ID_COL] = (
        df[SAMPLE_ID_COL]
        .astype(str)
        .str.strip()
    )

    gemma_ids = read_gemma_sample_ids()

    work = df.loc[
        df[SAMPLE_ID_COL].isin(gemma_ids),
        [
            SAMPLE_ID_COL,
            AI_RAW_COL,
            VISUAL_RAW_COL,
        ],
    ].copy()

    work[AI_RAW_COL] = pd.to_numeric(
        work[AI_RAW_COL],
        errors="coerce",
    )

    work[VISUAL_RAW_COL] = pd.to_numeric(
        work[VISUAL_RAW_COL],
        errors="coerce",
    )

    work = work.dropna(
        subset=[
            AI_RAW_COL,
            VISUAL_RAW_COL,
        ]
    ).copy()

    if len(work) != EXPECTED_N:
        raise RuntimeError(
            f"Expected {EXPECTED_N} phenotype-complete "
            f"GEMMA-matched samples; observed {len(work)}."
        )

    pearson_r, pearson_p = stats.pearsonr(
        work[AI_RAW_COL],
        work[VISUAL_RAW_COL],
    )

    spearman_rho, spearman_p = stats.spearmanr(
        work[AI_RAW_COL],
        work[VISUAL_RAW_COL],
    )

    kendall_tau, kendall_p = stats.kendalltau(
        work[AI_RAW_COL],
        work[VISUAL_RAW_COL],
        variant="b",
    )

    return {
        "n": int(len(work)),
        "pearson_r": float(pearson_r),
        "pearson_p": float(pearson_p),
        "spearman_rho": float(spearman_rho),
        "spearman_p": float(spearman_p),
        "kendall_tau_b": float(kendall_tau),
        "kendall_p": float(kendall_p),
    }


# Genetic-correlation statistics

def load_primary_genetic_correlations() -> dict[str, float]:
    """
    Read the primary cross-adjusted bivariate GEMMA correlations.

    These values are exported in the Figure 2 summary CSV.
    """
    if not GENETIC_CORRELATION_FILE.exists():
        raise FileNotFoundError(
            GENETIC_CORRELATION_FILE
        )

    df = pd.read_csv(
        GENETIC_CORRELATION_FILE
    )

    required = {
        "transformation",
        "genetic_correlation",
        "residual_correlation_report",
    }

    missing = required.difference(
        df.columns
    )

    if missing:
        raise ValueError(
            "Genetic-correlation table missing columns: "
            + ", ".join(
                sorted(missing)
            )
        )

    if "cross_covariate" in df.columns:
        primary_mask = (
            df["cross_covariate"]
            .map(as_bool)
        )

    elif "family_covariate" in df.columns:
        primary_mask = (
            df["family_covariate"]
            .map(as_bool)
        )

    else:
        raise ValueError(
            "Genetic-correlation table contains neither "
            "cross_covariate nor family_covariate."
        )

    out: dict[str, float] = {}

    for mode, accepted in {
        "raw": {
            "raw",
            "untransformed",
        },
        "boxcox": {
            "boxcox",
            "box-cox",
            "box cox",
        },
    }.items():

        trans = (
            df["transformation"]
            .map(norm_text)
        )

        selected = df.loc[
            primary_mask
            & trans.isin(accepted)
        ].copy()

        if len(selected) != 1:
            raise RuntimeError(
                "Expected exactly one cross-adjusted "
                f"bivariate GEMMA row for {mode}; "
                f"found {len(selected)}."
            )

        row = selected.iloc[0]

        out[f"rg_{mode}"] = float(
            row["genetic_correlation"]
        )

        out[f"re_{mode}"] = float(
            row["residual_correlation_report"]
        )

    return out


# Step 10b genome-wide concordance inputs

def load_genomewide_concordance(
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    for path in [
        CONCORDANCE_SUMMARY_FILE,
        LD_PRUNED_MARKER_FILE,
        RANK_ENRICHMENT_FILE,
    ]:
        if not path.exists():
            raise FileNotFoundError(
                path
            )

    summary = pd.read_csv(
        CONCORDANCE_SUMMARY_FILE
    )

    markers = pd.read_csv(
        LD_PRUNED_MARKER_FILE,
        low_memory=False,
    )

    enrichment = pd.read_csv(
        RANK_ENRICHMENT_FILE
    )

    return (
        summary,
        markers,
        enrichment,
    )


def get_concordance_row(
    summary: pd.DataFrame,
    representation: str,
) -> pd.Series:

    work = summary.copy()

    work["representation"] = (
        work["representation"]
        .map(norm_text)
    )

    selected = work.loc[
        work["representation"]
        == norm_text(representation)
    ].copy()

    if len(selected) != 1:
        raise RuntimeError(
            "Expected exactly one Step 10b "
            f"summary row for {representation}; "
            f"found {len(selected)}."
        )

    return selected.iloc[0]


def get_top_enrichment(
    enrichment: pd.DataFrame,
    representation: str,
    top_fraction: float = 0.05,
) -> pd.Series:

    work = enrichment.copy()

    work["representation"] = (
        work["representation"]
        .map(norm_text)
    )

    selected = work.loc[
        (
            work["representation"]
            == norm_text(representation)
        )
        & np.isclose(
            work["top_fraction"].astype(float),
            float(top_fraction),
        )
    ].copy()

    if len(selected) != 1:
        raise RuntimeError(
            "Expected exactly one rank-enrichment row "
            f"for {representation} at "
            f"top_fraction={top_fraction}; "
            f"found {len(selected)}."
        )

    return selected.iloc[0]


# Plotting — Panel A

def _top_shared_indices(
    markers: pd.DataFrame,
    representation: str,
    fraction: float = 0.05,
) -> set[int]:
    """
    Return marker-row indices in the intersection of the
    two phenotype-specific top-k p-value sets.
    """
    rep = norm_text(
        representation
    )

    p_ai = pd.to_numeric(
        markers[f"p_{rep}_ai"],
        errors="coerce",
    ).to_numpy(float)

    p_vis = pd.to_numeric(
        markers[f"p_{rep}_visual"],
        errors="coerce",
    ).to_numpy(float)

    n = len(markers)

    k = max(
        1,
        int(
            np.ceil(
                n * fraction
            )
        ),
    )

    ai_idx = set(
        np.argsort(
            p_ai,
            kind="stable",
        )[:k].tolist()
    )

    vis_idx = set(
        np.argsort(
            p_vis,
            kind="stable",
        )[:k].tolist()
    )

    return (
        ai_idx
        & vis_idx
    )


def plot_compact_signed_z(
    ax,
    markers: pd.DataFrame,
    summary_row: pd.Series,
    representation: str,
    title: str,
    point_color: str,
    display_limit: float = 10.0,
    show_ylabel: bool = True,
) -> None:
    """
    Plot genome-wide signed-z concordance.

    The correlations are calculated by Step 10b using the original
    signed-z values.

    Values outside ±display_limit are clipped only for visualisation.
    All markers use circular symbols, including points at the display limits.
    """
    rep = norm_text(
        representation
    )

    xcol = f"z_{rep}_ai"
    ycol = f"z_{rep}_visual"

    valid = (
        np.isfinite(
            pd.to_numeric(
                markers[xcol],
                errors="coerce",
            )
        )
        & np.isfinite(
            pd.to_numeric(
                markers[ycol],
                errors="coerce",
            )
        )
    )

    idx = np.flatnonzero(
        valid.to_numpy()
        if hasattr(valid, "to_numpy")
        else valid
    )

    x = pd.to_numeric(
        markers.loc[
            valid,
            xcol,
        ],
        errors="coerce",
    ).to_numpy(float)

    y = pd.to_numeric(
        markers.loc[
            valid,
            ycol,
        ],
        errors="coerce",
    ).to_numpy(float)

    shared_top = _top_shared_indices(
        markers,
        rep,
        0.05,
    )

    is_top_shared = np.array(
        [
            i in shared_top
            for i in idx
        ],
        dtype=bool,
    )

    # Display cap applies only to plotting. Correlations and p-values are
    # always read from the original, uncapped association statistics.
    xplot = np.clip(x, -display_limit, display_limit)
    yplot = np.clip(y, -display_limit, display_limit)

    # All SNPs use circles, including points at the visible boundaries.
    # Outlined circles identify the intersection of the two top-5% lists.
    ordinary = ~is_top_shared
    top = is_top_shared
    ax.scatter(
        xplot[ordinary],
        yplot[ordinary],
        s=19,
        color=point_color,
        alpha=0.42,
        edgecolors="none",
        zorder=2,
    )
    ax.scatter(
        xplot[top],
        yplot[top],
        s=48,
        facecolors=point_color,
        edgecolors=TEXT_DARK,
        linewidths=0.7,
        alpha=0.95,
        zorder=4,
    )

    # Equal signed association line.
    ax.plot(
        [
            -display_limit,
            display_limit,
        ],
        [
            -display_limit,
            display_limit,
        ],
        color="#6B7280",
        linewidth=1.1,
        linestyle=(
            0,
            (4, 3),
        ),
        zorder=1,
    )

    ax.axhline(
        0.0,
        color=GRID_COLOR,
        linewidth=0.9,
        zorder=0,
    )

    ax.axvline(
        0.0,
        color=GRID_COLOR,
        linewidth=0.9,
        zorder=0,
    )

    ax.set_xlim(
        -display_limit,
        display_limit,
    )

    ax.set_ylim(
        -display_limit,
        display_limit,
    )

    ax.set_aspect(
        "equal",
        adjustable="box",
    )

    ax.set_xlabel(
        r"AI signed $z$"
    )

    if show_ylabel:
        ax.set_ylabel(
            r"Visual signed $z$"
        )
    else:
        ax.set_ylabel("")

    ax.set_title(
        title,
        fontsize=10.4,
        pad=5,
    )

    r = float(
        summary_row[
            "pearson_signed_z"
        ]
    )

    rho = float(
        summary_row[
            "spearman_signed_z"
        ]
    )

    p_emp = float(
        summary_row[
            "pearson_signed_z_empirical_p_upper"
        ]
    )

    ax.text(
        0.04,
        0.96,
        (
            rf"$r$ = {r:.3f}"
            + "\n"
            + rf"$\rho$ = {rho:.3f}"
            + "\n"
            + fmt_empirical_p(
                p_emp
            )
        ),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.7,
        bbox=dict(
            boxstyle="round,pad=0.22",
            facecolor="white",
            edgecolor="#D1D5DB",
            linewidth=0.7,
            alpha=0.92,
        ),
    )

    clean_axis(
        ax,
        grid_axis="both",
    )


# Plotting — Panel B

def plot_rank_enrichment(
    ax,
    enrichment: pd.DataFrame,
) -> None:
    """
    Show how frequently the top AI and visual association
    ranks overlap.
    """
    work = enrichment.copy()

    work["representation_norm"] = (
        work["representation"]
        .map(norm_text)
    )

    keep = [
        2.0,
        5.0,
        10.0,
        20.0,
    ]

    work = work.loc[
        work["top_percent"]
        .astype(float)
        .isin(keep)
    ].copy()

    styles = {
        "raw": (
            RAW_POINT_COLOR,
            "Observed (untransformed)",
        ),
        "boxcox": (
            BOXCOX_POINT_COLOR,
            "Observed (Box–Cox)",
        ),
    }

    # Collect the two curves before placing labels so same-height pairs can be
    # separated deliberately (e.g. the raw/Box--Cox labels at top 5%).
    series_by_rep = {}
    for rep, (color, label) in styles.items():
        sub = (
            work.loc[work["representation_norm"].eq(rep)]
            .sort_values("top_percent")
        )
        if len(sub) != len(keep):
            raise RuntimeError(
                f"Expected {len(keep)} enrichment rows for {rep}; found {len(sub)}."
            )
        x = sub["top_percent"].to_numpy(float)
        top_k = sub["top_k"].to_numpy(float)
        overlap = sub["observed_overlap"].to_numpy(float)
        y = 100.0 * overlap / top_k
        series_by_rep[rep] = (x, y, overlap.astype(int), top_k.astype(int))
        ax.plot(
            x, y,
            marker="o", markersize=6.2, linewidth=1.8,
            color=color, label=label, zorder=4,
        )

    for rep, (_, _, overlaps, top_ks) in series_by_rep.items():
        xvals, yvals, _, _ = series_by_rep[rep]
        other_rep = "boxcox" if rep == "raw" else "raw"
        other_yvals = series_by_rep[other_rep][1]
        for i, (xx, yy, oo, kk) in enumerate(zip(xvals, yvals, overlaps, top_ks)):
            # Always label the higher series above and the lower series below.
            # For ties, put Box--Cox above and untransformed below. This
            # prevents the two labels crossing over at 2% or colliding at 5%.
            other_yy = other_yvals[i]
            higher = (yy > other_yy) or (abs(yy - other_yy) < 1e-8 and rep == "boxcox")
            offset_y = 17 if higher else -20
            close_pair = abs(yy - other_yy) < 4.0
            offset_x = (12 if rep == "boxcox" else -12) if close_pair else 0
            ax.annotate(
                f"{oo}/{kk}",
                xy=(xx, yy),
                xytext=(offset_x, offset_y),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=8.5,
                color=TEXT_DARK,
                bbox={"boxstyle": "round,pad=0.13", "facecolor": "white",
                      "edgecolor": "none", "alpha": 0.90},
                zorder=6,
            )

    # Under independent rankings, the expected fraction shared
    # among a top-x% set is x%.
    xx = np.linspace(
        0,
        22,
        100,
    )

    ax.plot(
        xx,
        xx,
        color="#6B7280",
        linewidth=1.2,
        linestyle=(
            0,
            (4, 3),
        ),
        label="Expected under independence",
        zorder=2,
    )

    ax.set_xlim(
        0,
        22,
    )

    ax.set_ylim(
        0,
        86,
    )

    ax.set_xticks(
        keep,
        [
            "2%",
            "5%",
            "10%",
            "20%",
        ],
    )

    ax.set_xlabel(
        "Top association fraction in each GWAS"
    )

    ax.set_ylabel(
        "Shared SNPs within top-ranked set (%)"
    )

    ax.set_title(
        "Enrichment of shared top-ranked associations",
        pad=10,
    )

    ax.legend(
        frameon=False,
        loc="upper left",
        fontsize=9.0,
        handlelength=2.2,
    )

    clean_axis(
        ax,
        grid_axis="both",
    )

    add_panel_letter(
        ax,
        "B",
    )


# Main

def main() -> None:
    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    selected_font = configure_matplotlib()

    # Export phenotype and genetic correlations in the summary CSV.
    phenotype_stats = (
        calculate_phenotypic_statistics()
    )

    genetic_stats = (
        load_primary_genetic_correlations()
    )

    (
        concordance_summary,
        ld_pruned_markers,
        enrichment,
    ) = load_genomewide_concordance()

    raw_summary = get_concordance_row(
        concordance_summary,
        "raw",
    )

    box_summary = get_concordance_row(
        concordance_summary,
        "boxcox",
    )

    raw_enrich = get_top_enrichment(
        enrichment,
        "raw",
        top_fraction=0.05,
    )

    box_enrich = get_top_enrichment(
        enrichment,
        "boxcox",
        top_fraction=0.05,
    )

    print(
        f"Plot font: {selected_font}"
    )

    print(
        "Phenotype Pearson r: "
        f"{phenotype_stats['pearson_r']:.6f}"
    )

    print(
        "Bivariate rG raw/boxcox: "
        f"{genetic_stats['rg_raw']:.6f} / "
        f"{genetic_stats['rg_boxcox']:.6f}"
    )

    print(
        "Step 10b signed-z Pearson raw/boxcox: "
        f"{float(raw_summary['pearson_signed_z']):.6f} / "
        f"{float(box_summary['pearson_signed_z']):.6f}"
    )

    # Summary CSV

    summary = {
        "analysis": (
            "primary_cross_adjusted_"
            "additive_encoding_with_10b"
        ),
        **phenotype_stats,
        **genetic_stats,
        "raw_signed_z_pearson": float(
            raw_summary[
                "pearson_signed_z"
            ]
        ),
        "raw_signed_z_spearman": float(
            raw_summary[
                "spearman_signed_z"
            ]
        ),
        "raw_signed_z_p_emp": float(
            raw_summary[
                "pearson_signed_z_empirical_p_upper"
            ]
        ),
        "raw_top5_overlap": int(
            raw_enrich[
                "observed_overlap"
            ]
        ),
        "raw_top5_topk": int(
            raw_enrich[
                "top_k"
            ]
        ),
        "raw_top5_fold_enrichment": float(
            raw_enrich[
                "fold_enrichment_observed"
            ]
        ),
        "boxcox_signed_z_pearson": float(
            box_summary[
                "pearson_signed_z"
            ]
        ),
        "boxcox_signed_z_spearman": float(
            box_summary[
                "spearman_signed_z"
            ]
        ),
        "boxcox_signed_z_p_emp": float(
            box_summary[
                "pearson_signed_z_empirical_p_upper"
            ]
        ),
        "boxcox_top5_overlap": int(
            box_enrich[
                "observed_overlap"
            ]
        ),
        "boxcox_top5_topk": int(
            box_enrich[
                "top_k"
            ]
        ),
        "boxcox_top5_fold_enrichment": float(
            box_enrich[
                "fold_enrichment_observed"
            ]
        ),
    }

    pd.DataFrame(
        [summary]
    ).to_csv(
        OUTDIR
        / f"{OUT_BASENAME}_summary.csv",
        index=False,
    )

    # Figure layout

    fig = plt.figure(
        figsize=(
            8.8,
            8.0,
        )
    )

    outer = fig.add_gridspec(
        2,
        1,
        height_ratios=[
            1.0,
            1.0,
        ],
        hspace=0.52,
    )

    # Panel A:
    # signed-z concordance

    panel_a_grid = (
        outer[
            0,
            0,
        ]
        .subgridspec(
            1,
            2,
            wspace=0.32,
        )
    )

    ax_a_raw = fig.add_subplot(
        panel_a_grid[
            0,
            0,
        ]
    )

    ax_a_box = fig.add_subplot(
        panel_a_grid[
            0,
            1,
        ]
    )

    plot_compact_signed_z(
        ax_a_raw,
        ld_pruned_markers,
        raw_summary,
        representation="raw",
        title="Untransformed",
        point_color=RAW_POINT_COLOR,
        display_limit=10.0,
        show_ylabel=True,
    )

    plot_compact_signed_z(
        ax_a_box,
        ld_pruned_markers,
        box_summary,
        representation="boxcox",
        title="Box–Cox",
        point_color=BOXCOX_POINT_COLOR,
        display_limit=10.0,
        show_ylabel=False,
    )

    # Shared legend for Panel A

    # Colour encodes representation; outlines identify shared top-ranked SNPs.
    legend_handles = [
        Line2D(
            [0], [0], marker="o", linestyle="None", markersize=6.3,
            markerfacecolor=RAW_POINT_COLOR, markeredgecolor="none",
            label="Untransformed",
        ),
        Line2D(
            [0], [0], marker="o", linestyle="None", markersize=6.3,
            markerfacecolor=BOXCOX_POINT_COLOR, markeredgecolor="none",
            label="Box–Cox",
        ),
        Line2D(
            [0], [0], marker="o", linestyle="None", markersize=7,
            markerfacecolor="white", markeredgecolor=TEXT_DARK,
            markeredgewidth=1.1, label="Outlined: shared top 5%",
        ),
        Line2D(
            [0], [0], color="#6B7280", linestyle=(0, (4, 3)),
            linewidth=1.2, label=r"Dashed: $y=x$",
        ),
    ]

    raw_pos = ax_a_raw.get_position(
        fig
    )

    box_pos = ax_a_box.get_position(
        fig
    )

    panel_a_center_x = (
        raw_pos.x0
        + box_pos.x1
    ) / 2

    # Panel A letter.
    fig.text(
        raw_pos.x0 - 0.050,
        raw_pos.y1 + 0.008,
        "A",
        ha="left",
        va="bottom",
        fontsize=14.5,
        fontweight="bold",
    )

    # Shared legend below the two signed-z mini-panels.
    panel_a_legend_y = (
        min(
            raw_pos.y0,
            box_pos.y0,
        )
        - 0.050
    )

    fig.legend(
        handles=legend_handles,
        frameon=False,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(
            panel_a_center_x,
            panel_a_legend_y,
        ),
        fontsize=8.2,
        handletextpad=0.45,
        columnspacing=1.0,
        labelspacing=0.65,
    )

    # Panel B:
    # rank enrichment

    panel_b_grid = (
        outer[
            1,
            0,
        ]
        .subgridspec(
            1,
            3,
            width_ratios=[
                0.18,
                1.0,
                0.18,
            ],
            wspace=0.0,
        )
    )

    ax_b = fig.add_subplot(
        panel_b_grid[
            0,
            1,
        ]
    )

    plot_rank_enrichment(
        ax_b,
        enrichment,
    )

    # Figure title and spacing

    fig.suptitle(
        "Genome-wide association concordance",
        y=0.985,
        fontsize=14.2,
        fontweight="bold",
    )

    fig.subplots_adjust(
        left=0.095,
        right=0.975,
        bottom=0.075,
        top=0.895,
    )

    # Save

    png_path = (
        OUTDIR
        / f"{OUT_BASENAME}.png"
    )

    pdf_path = (
        OUTDIR
        / f"{OUT_BASENAME}.pdf"
    )

    fig.savefig(
        png_path,
        dpi=400,
        bbox_inches="tight",
        facecolor="white",
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(
        fig
    )

    print(
        f"Saved PNG: {png_path}"
    )

    print(
        f"Saved PDF: {pdf_path}"
    )


if __name__ == "__main__":
    main()
