#!/usr/bin/env python3
"""Render manuscript Figure 1 on phenotype distributions and agreement.

Inputs: Step 05 phenotypes and genotype-level sample metadata.
Outputs: results/15_figures/Figure_01_phenotypic_representation/.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy import stats

import sys
SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
from pipeline_utils import configured_path


REPO_ROOT = Path(__file__).resolve().parents[2]

PHENOTYPE_FILE = (
    configured_path('results/05_analysis_inputs/phenotypes_2025.csv')
)

# Use Step 05 sample metadata to identify the retained analysis samples.
RETAINED_SAMPLES_FILE = (
    configured_path('results/05_analysis_inputs/sample_metadata_2025.csv')
)

OUTPUT_DIR = (
    configured_path('results/15_figures/Figure_01_phenotypic_representation')
)

OUTPUT_BASENAME = "Figure_01_phenotypic_representation"

SAMPLE_ID_COL = "sample_id"
AI_COL = "ramularia_ai_median_2025"
VISUAL_COL = "ramularia_visual_midpoint_pct_2025"

AI_LABEL = "AI-derived severity"
VISUAL_LABEL = "Visual severity"

# Phenotype colours for panel A only.
AI_COLOR = "#188780"       # deep teal
VISUAL_COLOR = "#B05D80"   # muted raspberry

# Family colours for panel B.
FAMILY_STYLES = {
    "Focus × IPZ-24727": {
        "color": "#376BA7",  # muted blue
    },
    "Sunshine × IPZ-24727": {
        "color": "#C28C39",  # warm ochre
    },
}

TEXT_DARK = "#1F2937"
TEXT_MID = "#4B5563"
GRID_COLOR = "#D1D5DB"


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
            font_manager.findfont(font_name, fallback_to_default=False)
            selected_font = font_name
            break
        except ValueError:
            continue

    if selected_font is None:
        selected_font = "serif"

    if selected_font != "Times New Roman":
        print(
            "\nWARNING: Times New Roman was not found on this system.\n"
            f"Using '{selected_font}' as a serif fallback.\n"
        )

    plt.rcParams.update(
        {
            "font.family": selected_font,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 11,
            "axes.titleweight": "semibold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "axes.edgecolor": TEXT_MID,
            "axes.labelcolor": TEXT_DARK,
            "xtick.color": "#374151",
            "ytick.color": "#374151",
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "legend.frameon": False,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.6,
            "grid.alpha": 0.45,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    return selected_font


def panel_label(ax, label: str) -> None:
    ax.text(
        -0.10,
        1.06,
        label,
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold",
        ha="left",
        va="top",
    )


def clean_ids(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .str.strip()
        .replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "<NA>": pd.NA})
    )


def load_retained_ids(path: Path) -> set[str]:
    if not path.exists():
        raise FileNotFoundError(f"Retained-sample file not found: {path}")

    df = pd.read_csv(path, dtype=str)

    if df.empty:
        raise ValueError(f"Retained-sample file is empty: {path}")

    possible_cols = ["sample_id", "IID", "iid"]
    id_col = next((col for col in possible_cols if col in df.columns), None)

    if id_col is None:
        if df.shape[1] == 1:
            id_col = df.columns[0]
        else:
            raise ValueError(
                "Could not identify retained-sample ID column. "
                f"Columns: {list(df.columns)}"
            )

    return set(clean_ids(df[id_col]).dropna().astype(str))


def infer_family(sample_id: str) -> str:
    if pd.isna(sample_id):
        return "Unknown"

    sid = str(sample_id).strip()
    try:
        numeric_suffix = int(sid.split("-")[-1])
    except Exception:
        return "Unknown"

    if numeric_suffix < 111:
        return "Focus × IPZ-24727"
    return "Sunshine × IPZ-24727"


def load_plot_data() -> pd.DataFrame:
    if not PHENOTYPE_FILE.exists():
        raise FileNotFoundError(f"Phenotype file not found: {PHENOTYPE_FILE}")

    phenotype_df = pd.read_csv(
        PHENOTYPE_FILE,
        dtype={SAMPLE_ID_COL: str},
        low_memory=False,
    )

    required = [SAMPLE_ID_COL, AI_COL, VISUAL_COL]
    missing = [col for col in required if col not in phenotype_df.columns]
    if missing:
        raise ValueError(
            "Phenotype file is missing required columns:\n"
            + "\n".join(f"  - {col}" for col in missing)
        )

    phenotype_df[SAMPLE_ID_COL] = clean_ids(phenotype_df[SAMPLE_ID_COL])

    retained_ids = load_retained_ids(RETAINED_SAMPLES_FILE)

    before = len(phenotype_df)
    phenotype_df = phenotype_df.loc[
        phenotype_df[SAMPLE_ID_COL].astype(str).isin(retained_ids)
    ].copy()

    print(f"Phenotype rows before retained-sample filtering: {before}")
    print(f"Phenotype rows retained: {len(phenotype_df)}")

    phenotype_df[AI_COL] = pd.to_numeric(phenotype_df[AI_COL], errors="coerce")
    phenotype_df[VISUAL_COL] = pd.to_numeric(phenotype_df[VISUAL_COL], errors="coerce")

    plot_df = phenotype_df[[SAMPLE_ID_COL, AI_COL, VISUAL_COL]].dropna().copy()
    plot_df["family"] = plot_df[SAMPLE_ID_COL].map(infer_family)

    family_counts = plot_df["family"].value_counts().to_dict()
    print("Paired non-missing observations by family:")
    for fam, n in family_counts.items():
        print(f"  {fam}: {n}")
    print(f"Total paired non-missing observations: {len(plot_df)}")

    return plot_df


def calculate_correlations(plot_df: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame(
        {
            "ai_derived_severity": pd.to_numeric(plot_df[AI_COL], errors="coerce"),
            "visual_severity": pd.to_numeric(plot_df[VISUAL_COL], errors="coerce"),
        }
    ).dropna()

    pearson_r, pearson_p = stats.pearsonr(d["ai_derived_severity"], d["visual_severity"])
    spearman_rho, spearman_p = stats.spearmanr(d["ai_derived_severity"], d["visual_severity"])
    kendall_tau, kendall_p = stats.kendalltau(
        d["ai_derived_severity"],
        d["visual_severity"],
        variant="b",
    )

    return pd.DataFrame(
        [
            {
                "n": len(d),
                "pearson_r": pearson_r,
                "pearson_p": pearson_p,
                "spearman_rho": spearman_rho,
                "spearman_p": spearman_p,
                "kendall_tau_b": kendall_tau,
                "kendall_p": kendall_p,
                "ai_median_median": d["ai_derived_severity"].median(),
                "visual_midpoint_median": d["visual_severity"].median(),
                "ai_mean": d["ai_derived_severity"].mean(),
                "visual_mean": d["visual_severity"].mean(),
                "ai_sd": d["ai_derived_severity"].std(ddof=1),
                "visual_sd": d["visual_severity"].std(ddof=1),
                "ai_min": d["ai_derived_severity"].min(),
                "visual_min": d["visual_severity"].min(),
                "ai_max": d["ai_derived_severity"].max(),
                "visual_max": d["visual_severity"].max(),
            }
        ]
    )


def ecdf(values: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    x = np.sort(np.asarray(values, dtype=float))
    y = np.arange(1, len(x) + 1, dtype=float) / len(x)
    return x, y


def make_figure(plot_df: pd.DataFrame, corr_df: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    ax_dist, ax_scatter = axes

    ai = plot_df[AI_COL]
    visual = plot_df[VISUAL_COL]

    # Panel A: empirical cumulative distribution curves.
    ai_x, ai_y = ecdf(ai)
    vis_x, vis_y = ecdf(visual)

    ax_dist.step(
        ai_x,
        ai_y,
        where="post",
        color=AI_COLOR,
        linewidth=2.2,
        label=AI_LABEL,
    )
    ax_dist.step(
        vis_x,
        vis_y,
        where="post",
        color=VISUAL_COLOR,
        linewidth=2.2,
        label=VISUAL_LABEL,
    )

    ax_dist.set_xlabel("Ramularia severity (%)")
    ax_dist.set_ylabel("Cumulative proportion")
    ax_dist.set_xlim(0.0, max(30.0, np.ceil(float(max(ai.max(), visual.max())))))
    ax_dist.set_ylim(0.0, 1.02)
    ax_dist.set_yticks(np.linspace(0, 1, 6))
    ax_dist.grid(axis="both")
    ax_dist.set_axisbelow(True)
    ax_dist.legend(loc="lower right")
    panel_label(ax_dist, "A")

    # Panel B: genotype-wise scatter plot coloured by family.
    for family, style in FAMILY_STYLES.items():
        fam_df = plot_df.loc[plot_df["family"] == family].copy()
        if fam_df.empty:
            continue

        ax_scatter.scatter(
            fam_df[AI_COL],
            fam_df[VISUAL_COL],
            s=40,
            alpha=0.82,
            marker="o",
            facecolor=style["color"],
            edgecolor="white",
            linewidth=0.45,
            label=f"{family} (n={len(fam_df)})",
            zorder=3,
        )

    ax_scatter.set_xlabel(f"{AI_LABEL} (%)")
    ax_scatter.set_ylabel(f"{VISUAL_LABEL} (%)")
    ax_scatter.grid(True)
    ax_scatter.set_axisbelow(True)
    ax_scatter.set_xlim(-0.1, 6.0)
    ax_scatter.set_ylim(-0.4, max(30.0, np.ceil(float(plot_df[VISUAL_COL].max()))))
    ax_scatter.legend(
        loc="upper right",
        bbox_to_anchor=(0.985, 0.985),
        borderaxespad=0.0,
        fontsize=9.1,
    )

    metrics = corr_df.iloc[0]
    stats_text = (
        f"Pearson $r$ = {metrics['pearson_r']:.3f}\n"
        f"Spearman $\\rho$ = {metrics['spearman_rho']:.3f}\n"
        f"Kendall $\\tau_b$ = {metrics['kendall_tau_b']:.3f}"
    )
    ax_scatter.text(
        0.035,
        0.965,
        stats_text,
        transform=ax_scatter.transAxes,
        ha="left",
        va="top",
        fontsize=9.0,
        color=TEXT_DARK,
        bbox={
            "boxstyle": "round,pad=0.30",
            "facecolor": "white",
            "edgecolor": GRID_COLOR,
            "linewidth": 0.8,
            "alpha": 0.95,
        },
        zorder=5,
    )

    panel_label(ax_scatter, "B")

    fig.subplots_adjust(
        left=0.080,
        right=0.985,
        top=0.93,
        bottom=0.15,
        wspace=0.22,
    )

    return fig


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    selected_font = configure_matplotlib()

    print(f"Plot font: {selected_font}")
    print(f"Phenotype file: {PHENOTYPE_FILE}")
    print(f"Retained samples: {RETAINED_SAMPLES_FILE}")

    plot_df = load_plot_data()
    corr_df = calculate_correlations(plot_df)

    print("\nCorrelation and summary metrics:")
    print(corr_df.to_string(index=False))

    plot_df.rename(
        columns={
            AI_COL: "ai_derived_severity",
            VISUAL_COL: "visual_severity",
        }
    ).to_csv(
        OUTPUT_DIR / "Figure_01_phenotypic_representation_plot_data.csv",
        index=False,
    )

    corr_df.to_csv(
        OUTPUT_DIR / "Figure_01_phenotypic_representation_correlations.csv",
        index=False,
    )

    fig = make_figure(plot_df, corr_df)

    png_path = OUTPUT_DIR / f"{OUTPUT_BASENAME}.png"
    pdf_path = OUTPUT_DIR / f"{OUTPUT_BASENAME}.pdf"

    fig.savefig(png_path, dpi=400, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved PNG: {png_path}")
    print(f"Saved PDF: {pdf_path}")


if __name__ == "__main__":
    main()
