#!/usr/bin/env python3
"""Render supplementary Figure S1 QQ plots for GWAS models.

Inputs: Step 06 primary and GRM-only scans.
Outputs: results/15_figures/Figure_S01_QQ_overlay/.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from scipy.stats import chi2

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


REPO_ROOT = find_repo_root(
    Path(__file__).resolve().parent
)

# Paths


GWAS_DIR = (
    configured_path('results/06_gwas')
)

PRIMARY_DIR = (
    GWAS_DIR
    / "primary_grm_cross"
)

SENSITIVITY_DIR = (
    GWAS_DIR
    / "sensitivity_grm_only"
)

OUTDIR = (
    configured_path('results/15_figures/Figure_S01_QQ_overlay')
)

OUT_BASENAME = "Figure_S01_QQ_overlay"

# Style


# Transformation colours.
RAW_COLOR = "#376BA7"
BOXCOX_COLOR = "#C28C39"

REF_COLOR = "#6B7280"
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
            "font.size": 10.2,
            "axes.titlesize": 11.0,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.4,
            "ytick.labelsize": 9.4,
            "legend.fontsize": 9.2,
            "figure.titlesize": 12.0,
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
        -0.13,
        1.06,
        letter,
        transform=ax.transAxes,
        fontsize=14.0,
        fontweight="bold",
        ha="left",
        va="top",
    )


def clean_axis(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.grid(
        True,
        color=GRID_COLOR,
        linewidth=0.7,
        alpha=0.65,
        zorder=0,
    )

    ax.set_axisbelow(True)

# P-value loading


P_VALUE_CANDIDATES = [
    "p_wald",
    "p_lrt",
    "p_score",
    "p_lm",
    "pvalue",
    "p_value",
    "pval",
    "P",
    "P_VALUE",
]


def find_pvalue_column(
    df: pd.DataFrame,
) -> str:
    """
    Identify the GWAS p-value column.
    """
    lower_map = {
        col.lower(): col
        for col in df.columns
    }

    for candidate in P_VALUE_CANDIDATES:
        if candidate.lower() in lower_map:
            return lower_map[
                candidate.lower()
            ]

    # Fallback for slightly different naming conventions.
    for col in df.columns:
        col_lower = col.lower()

        if (
            col_lower.startswith("p")
            and (
                "value" in col_lower
                or col_lower == "p"
                or "wald" in col_lower
                or "lrt" in col_lower
            )
        ):
            return col

    raise ValueError(
        "Could not identify p-value column. "
        f"Available columns: {list(df.columns)}"
    )


def load_pvalues(
    path: Path,
) -> np.ndarray:
    """
    Load valid GWAS p-values from a result CSV.
    """
    if not path.exists():
        raise FileNotFoundError(
            path
        )

    df = pd.read_csv(
        path,
        low_memory=False,
    )

    pcol = find_pvalue_column(
        df
    )

    pvalues = pd.to_numeric(
        df[pcol],
        errors="coerce",
    ).to_numpy(float)

    pvalues = pvalues[
        np.isfinite(pvalues)
    ]

    pvalues = pvalues[
        (pvalues > 0.0)
        & (pvalues <= 1.0)
    ]

    if pvalues.size == 0:
        raise ValueError(
            f"No valid p-values found in {path}"
        )

    print(
        f"Loaded {pvalues.size:,} p-values "
        f"from {path.name} "
        f"(column: {pcol})"
    )

    return pvalues

# QQ statistics


def compute_lambda_gc(
    pvalues: np.ndarray,
) -> float:
    """
    Calculate genomic inflation factor lambda_GC
    assuming a one-degree-of-freedom test.

    lambda_GC =
        median(observed chi-square statistics)
        /
        median(expected chi-square statistic)
    """
    chi2_observed = chi2.isf(
        pvalues,
        df=1,
    )

    observed_median = np.median(
        chi2_observed
    )

    expected_median = chi2.ppf(
        0.5,
        df=1,
    )

    return float(
        observed_median
        / expected_median
    )


def qq_curve_from_pvalues(
    pvalues: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate expected and observed -log10(P)
    coordinates for a QQ plot.
    """
    p_sorted = np.sort(
        pvalues
    )

    n = p_sorted.size

    # Numerical safeguard against log10(0).
    p_sorted = np.clip(
        p_sorted,
        np.finfo(float).tiny,
        1.0,
    )

    expected_p = (
        np.arange(
            1,
            n + 1,
        )
        - 0.5
    ) / n

    expected = -np.log10(
        expected_p
    )

    observed = -np.log10(
        p_sorted
    )

    return (
        expected,
        observed,
    )

# QQ plotting


def plot_overlay_panel(
    ax,
    raw_path: Path,
    boxcox_path: Path,
    title: str,
    panel_letter: str,
) -> dict[str, float]:
    """
    Plot untransformed and Box–Cox QQ distributions
    on the same axes.
    """

    # Load p-values


    raw_p = load_pvalues(
        raw_path
    )

    boxcox_p = load_pvalues(
        boxcox_path
    )

    # Lambda GC


    raw_lambda = compute_lambda_gc(
        raw_p
    )

    boxcox_lambda = compute_lambda_gc(
        boxcox_p
    )

    # QQ coordinates


    x_raw, y_raw = qq_curve_from_pvalues(
        raw_p
    )

    x_box, y_box = qq_curve_from_pvalues(
        boxcox_p
    )

    # Both transformations within this panel use the same axes.
    x_max = max(
        float(x_raw.max()),
        float(x_box.max()),
    )

    y_max = max(
        float(y_raw.max()),
        float(y_box.max()),
        x_max,
    )

    # Small amount of headroom.
    y_max *= 1.03

    # Null expectation


    ref_max = min(
        x_max,
        y_max,
    )

    ax.plot(
        [0, ref_max],
        [0, ref_max],
        linestyle=(0, (4, 3)),
        linewidth=1.15,
        color=REF_COLOR,
        zorder=1,
    )

    # QQ points


    ax.scatter(
        x_raw, y_raw, s=9, color=RAW_COLOR, alpha=0.43,
        edgecolors="none", rasterized=True, zorder=3,
    )
    ax.scatter(
        x_box, y_box, s=9, color=BOXCOX_COLOR, alpha=0.43,
        edgecolors="none", rasterized=True, zorder=4,
    )

    # Axes


    ax.set_xlim(
        0,
        x_max * 1.015,
    )

    ax.set_ylim(
        0,
        y_max,
    )

    ax.set_xlabel(
        r"Expected $-\log_{10}(P)$"
    )

    ax.set_ylabel(
        r"Observed $-\log_{10}(P)$"
    )

    ax.set_title(
        title,
        pad=9,
    )

    # Report calibration in each panel without repeating the colour legend.
    ax.text(
        0.035, 0.975,
        rf"$\lambda_{{\mathrm{{GC}}}}$: untransformed {raw_lambda:.3f}  |  Box–Cox {boxcox_lambda:.3f}",
        transform=ax.transAxes, ha="left", va="top",
        fontsize=8.9, color=TEXT_DARK,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=2.5),
        zorder=6,
    )

    clean_axis(
        ax
    )

    add_panel_letter(
        ax,
        panel_letter,
    )

    # Return summary


    return {
        "n_untransformed": int(
            raw_p.size
        ),
        "n_boxcox": int(
            boxcox_p.size
        ),
        "lambda_gc_untransformed": raw_lambda,
        "lambda_gc_boxcox": boxcox_lambda,
        "minimum_p_untransformed": float(
            raw_p.min()
        ),
        "minimum_p_boxcox": float(
            boxcox_p.min()
        ),
        "maximum_observed_minuslog10p_untransformed": float(
            y_raw.max()
        ),
        "maximum_observed_minuslog10p_boxcox": float(
            y_box.max()
        ),
    }

# Main


def main() -> None:
    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    selected_font = configure_matplotlib()

    print(
        f"Plot font: {selected_font}"
    )

    # Panel definitions


    panel_specs = [
        {
            "letter": "A",
            "phenotype": "AI-derived severity",
            "model": "GRM + cross membership",
            "title": (
                "AI-derived severity · GRM + cross"
            ),
            "raw": (
                PRIMARY_DIR
                / "p_values_ramularia_ai_median_2025.csv"
            ),
            "boxcox": (
                PRIMARY_DIR
                / "p_values_ramularia_ai_median_boxcox_2025.csv"
            ),
        },
        {
            "letter": "B",
            "phenotype": "Visual severity",
            "model": "GRM + cross membership",
            "title": (
                "Visual severity · GRM + cross"
            ),
            "raw": (
                PRIMARY_DIR
                / "p_values_ramularia_visual_midpoint_pct_2025.csv"
            ),
            "boxcox": (
                PRIMARY_DIR
                / "p_values_ramularia_visual_midpoint_pct_boxcox_2025.csv"
            ),
        },
        {
            "letter": "C",
            "phenotype": "AI-derived severity",
            "model": "GRM only",
            "title": (
                "AI-derived severity · GRM only"
            ),
            "raw": (
                SENSITIVITY_DIR
                / "p_values_ramularia_ai_median_2025.csv"
            ),
            "boxcox": (
                SENSITIVITY_DIR
                / "p_values_ramularia_ai_median_boxcox_2025.csv"
            ),
        },
        {
            "letter": "D",
            "phenotype": "Visual severity",
            "model": "GRM only",
            "title": (
                "Visual severity · GRM only"
            ),
            "raw": (
                SENSITIVITY_DIR
                / "p_values_ramularia_visual_midpoint_pct_2025.csv"
            ),
            "boxcox": (
                SENSITIVITY_DIR
                / "p_values_ramularia_visual_midpoint_pct_boxcox_2025.csv"
            ),
        },
    ]

    # Figure


    fig, axes = plt.subplots(
        2,
        2,
        figsize=(
            11.2,
            9.0,
        ),
    )

    axes = axes.flatten()

    summary_rows = []

    for ax, spec in zip(
        axes,
        panel_specs,
    ):
        print()
        print(
            "=" * 80
        )

        print(
            f"Panel {spec['letter']}: "
            f"{spec['title']}"
        )

        print(
            "=" * 80
        )

        result = plot_overlay_panel(
            ax=ax,
            raw_path=spec["raw"],
            boxcox_path=spec["boxcox"],
            title=spec["title"],
            panel_letter=spec["letter"],
        )

        summary_rows.append(
            {
                "panel": spec["letter"],
                "phenotype": spec["phenotype"],
                "model": spec["model"],
                "untransformed_file": str(
                    spec["raw"]
                ),
                "boxcox_file": str(
                    spec["boxcox"]
                ),
                **result,
            }
        )

        print(
            "lambda_GC — untransformed: "
            f"{result['lambda_gc_untransformed']:.3f}"
        )

        print(
            "lambda_GC — Box–Cox:       "
            f"{result['lambda_gc_boxcox']:.3f}"
        )

    # A single shared legend keeps the four panels uncluttered.
    legend_handles = [
        Line2D([0], [0], marker="o", linestyle="None", color=RAW_COLOR,
               markersize=6.0, label="Untransformed"),
        Line2D([0], [0], marker="o", linestyle="None", color=BOXCOX_COLOR,
               markersize=6.0, label="Box–Cox"),
        Line2D([0], [0], linestyle=(0, (4, 3)), color=REF_COLOR,
               linewidth=1.4, label="Null expectation"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", ncol=3,
        bbox_to_anchor=(0.5, 0.018), frameon=False,
        handletextpad=0.5, columnspacing=1.6,
    )

    # Spacing


    fig.subplots_adjust(
        left=0.080,
        right=0.985,
        bottom=0.155,
        top=0.955,
        wspace=0.24,
        hspace=0.30,
    )

    # Outputs


    png_path = (
        OUTDIR
        / f"{OUT_BASENAME}.png"
    )

    pdf_path = (
        OUTDIR
        / f"{OUT_BASENAME}.pdf"
    )

    summary_path = (
        OUTDIR
        / f"{OUT_BASENAME}_summary.csv"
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

    pd.DataFrame(
        summary_rows
    ).to_csv(
        summary_path,
        index=False,
    )

    print()
    print(
        "=" * 80
    )
    print(
        "OUTPUTS"
    )
    print(
        "=" * 80
    )
    print(
        f"Saved PNG:     {png_path}"
    )
    print(
        f"Saved PDF:     {pdf_path}"
    )
    print(
        f"Saved summary: {summary_path}"
    )


if __name__ == "__main__":
    main()
