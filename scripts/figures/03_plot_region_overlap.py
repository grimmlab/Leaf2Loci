#!/usr/bin/env python3
"""Render manuscript Figure 3 of GWAS locus overlap.

Inputs: Steps 08, 09 and 09b locus comparisons and permutation tests.
Outputs: results/15_figures/Figure_03_region_overlap/.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import matplotlib.patheffects as path_effects
import numpy as np
import pandas as pd

import sys
SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
from pipeline_utils import configured_path


# Paths

REPO_ROOT = Path(__file__).resolve().parents[2]

LOCI_FILE = (
    configured_path('results/08_loci/all_loci.csv')
)
CLASSIFICATION_FILE = (
    configured_path('results/09_overlap/ai_visual_locus_classification.csv')
)
COUNTERPART_SUMMARY_FILE = (
    configured_path('results/09_overlap/ai_visual_counterpart_summary.csv')
)
MATCH_FILE = (
    configured_path('results/09_overlap/pairwise_primary_matches.csv')
)
PERMUTATION_FILE = (
    configured_path('results/09_overlap/permutation_test/ai_visual_overlap_permutation_summary.csv')
)

OUTDIR = (
    configured_path('results/15_figures/Figure_03_region_overlap')
)
OUT_BASENAME = "Figure_03_region_overlap"


# Analysis definition / QC

CLASS_ORDER = [
    "one_to_one_matched",
    "additional_counterpart_supported",
    "phenotype_specific",
]

CLASS_LABEL = {
    "one_to_one_matched": "1:1 matched",
    "additional_counterpart_supported": "Additional counterpart-supported",
    "phenotype_specific": "No qualifying counterpart",
}

# The three matching-status colours are deliberately well separated in hue
# and brightness, especially on the narrow chromosome tracks in panels C/D.
# These are matching-status colours, not AI/visual or transformation colours.
CLASS_COLOR = {
    "one_to_one_matched": "#344B66",              # deep slate navy
    "additional_counterpart_supported": "#D7A343", # golden amber
    "phenotype_specific": "#C16B78",             # dusty coral
}

TEXT_DARK = "#1F2937"
TEXT_MID = "#4B5563"
GRID_COLOR = "#D1D5DB"
CHROMOSOME_COLOR = "#D7DCE2"
AI_TRACK_LABEL = "AI-derived"
VIS_TRACK_LABEL = "Visual"


# Style / helpers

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
            "axes.titlesize": 12,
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


def normalise_chromosome(value) -> int | None:
    if pd.isna(value):
        return None
    match = re.search(r"(\d+)", str(value))
    return int(match.group(1)) if match else None


def add_panel_letter(ax, letter: str) -> None:
    ax.text(
        -0.08,
        1.05,
        letter,
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold",
        va="top",
        ha="left",
    )


def representation_display(rep: str) -> str:
    return "Untransformed" if rep == "raw" else "Box–Cox"


# Load + validate

def load_inputs():
    for path, label in [
        (LOCI_FILE, "Step-08 locus table"),
        (CLASSIFICATION_FILE, "Step-09 locus classification"),
        (COUNTERPART_SUMMARY_FILE, "Step-09 counterpart summary"),
        (MATCH_FILE, "Step-09 primary matches"),
        (PERMUTATION_FILE, "Step-09b permutation summary"),
    ]:
        if not path.exists():
            raise FileNotFoundError(f"{label} not found: {path}")

    loci = pd.read_csv(LOCI_FILE, dtype={"locus_id": str}, low_memory=False)
    classification = pd.read_csv(
        CLASSIFICATION_FILE,
        dtype={"locus_id": str, "one_to_one_partner_locus_id": str},
        low_memory=False,
    )
    summary = pd.read_csv(COUNTERPART_SUMMARY_FILE, low_memory=False)
    matches = pd.read_csv(MATCH_FILE, low_memory=False)
    permutation = pd.read_csv(PERMUTATION_FILE, low_memory=False)

    required_class = {
        "representation",
        "phenotype_role",
        "locus_id",
        "chromosome",
        "locus_start_bp",
        "locus_end_bp",
        "counterpart_class",
        "has_qualifying_counterpart",
        "is_one_to_one_matched",
        "is_phenotype_specific",
    }
    missing = required_class.difference(classification.columns)
    if missing:
        raise ValueError(
            "ai_visual_locus_classification.csv missing columns: "
            f"{sorted(missing)}"
        )

    classification = classification.copy()
    classification["representation"] = (
        classification["representation"].astype(str).str.lower()
    )
    classification["phenotype_role"] = classification["phenotype_role"].astype(str)
    classification["counterpart_class"] = classification["counterpart_class"].astype(str)
    classification["chromosome_num"] = classification["chromosome"].map(
        normalise_chromosome
    )
    classification["locus_start_bp"] = pd.to_numeric(
        classification["locus_start_bp"], errors="coerce"
    )
    classification["locus_end_bp"] = pd.to_numeric(
        classification["locus_end_bp"], errors="coerce"
    )

    if classification[
        ["chromosome_num", "locus_start_bp", "locus_end_bp"]
    ].isna().any().any():
        raise ValueError("Invalid chromosome or locus coordinates in classification file.")

    bad_classes = sorted(
        set(classification["counterpart_class"]) - set(CLASS_ORDER)
    )
    if bad_classes:
        raise ValueError(f"Unexpected counterpart classes: {bad_classes}")

    # Exact one-row-per-Step08-AI/Visual-locus safeguard for the two representations.
    if classification["locus_id"].duplicated().any():
        raise RuntimeError("Duplicate locus IDs in Step-09 AI/Visual classification.")

    step08_ids = set(loci["locus_id"].astype(str))
    unknown = set(classification["locus_id"].astype(str)) - step08_ids
    if unknown:
        raise RuntimeError(
            "Classification contains locus IDs absent from Step-08: "
            + ", ".join(sorted(unknown)[:20])
        )

    return classification, summary, matches, permutation


def stats_for_representation(
    classification: pd.DataFrame,
    summary: pd.DataFrame,
    permutation: pd.DataFrame,
    representation: str,
) -> dict[str, object]:
    group = classification.loc[
        classification["representation"].eq(representation)
    ].copy()

    if group.empty:
        raise ValueError(f"No classification rows for {representation}")

    counts = {}
    for role, prefix in [("AI", "ai"), ("Visual", "visual")]:
        r = group.loc[group["phenotype_role"].eq(role)]
        counts[f"{prefix}_total"] = int(len(r))
        for cls, short in [
            ("one_to_one_matched", "one"),
            ("additional_counterpart_supported", "additional"),
            ("phenotype_specific", "specific"),
        ]:
            counts[f"{prefix}_{short}"] = int(
                r["counterpart_class"].eq(cls).sum()
            )

    summary_row = summary.loc[
        summary["representation"].astype(str).str.lower().eq(representation)
    ]
    if len(summary_row) != 1:
        raise RuntimeError(
            f"Expected exactly one Step-09 counterpart summary row for {representation}."
        )
    summary_row = summary_row.iloc[0]

    comparison_label = "raw" if representation == "raw" else "Box-Cox"
    perm_row = permutation.loc[
        permutation["comparison"].astype(str).eq(comparison_label)
        & permutation["is_primary_overlap_definition"].astype(bool)
    ]
    if len(perm_row) != 1:
        raise RuntimeError(
            f"Expected exactly one primary permutation row for {comparison_label}."
        )
    perm_row = perm_row.iloc[0]

    counts.update(
        {
            "representation": representation,
            "pairs": int(summary_row["n_one_to_one_pairs"]),
            "jaccard": float(perm_row["observed_jaccard"]),
            "null_mean": float(perm_row["null_shared_mean"]),
            "null_low": float(perm_row["null_shared_q025"]),
            "null_high": float(perm_row["null_shared_q975"]),
            "empirical_p": float(perm_row["empirical_p_greater_overlap"]),
            "ai_coverage": float(summary_row["ai_counterpart_coverage"]),
            "visual_coverage": float(summary_row["visual_counterpart_coverage"]),
        }
    )

    # Cross-check counts against Step-09 summary.
    checks = {
        "ai_total": "n_ai_loci",
        "ai_one": "n_ai_one_to_one_matched",
        "ai_additional": "n_ai_additional_counterpart_supported",
        "ai_specific": "n_ai_phenotype_specific",
        "visual_total": "n_visual_loci",
        "visual_one": "n_visual_one_to_one_matched",
        "visual_additional": "n_visual_additional_counterpart_supported",
        "visual_specific": "n_visual_phenotype_specific",
    }
    for calc_key, source_key in checks.items():
        if int(counts[calc_key]) != int(summary_row[source_key]):
            raise RuntimeError(
                f"{representation}: classification count {calc_key}={counts[calc_key]} "
                f"!= Step-09 summary {source_key}={summary_row[source_key]}"
            )

    return counts


# Panels A-B: stacked classification bars

def plot_classification_panel(
    ax, stats: dict[str, object], title: str, letter: str, *, show_role_labels: bool = True
):
    """Stacked per-phenotype locus classification, with counts shown in bars."""
    roles = [
        f"AI-derived  ($n$={int(stats['ai_total'])})",
        f"Visual  ($n$={int(stats['visual_total'])})",
    ]
    prefixes = ["ai", "visual"]
    y = np.arange(2)
    left = np.zeros(2, dtype=float)

    for cls, short in [
        ("one_to_one_matched", "one"),
        ("additional_counterpart_supported", "additional"),
        ("phenotype_specific", "specific"),
    ]:
        values = np.array(
            [float(stats[f"{prefix}_{short}"]) for prefix in prefixes],
            dtype=float,
        )
        ax.barh(
            y,
            values,
            left=left,
            height=0.52,
            color=CLASS_COLOR[cls],
            edgecolor="white",
            linewidth=0.8,
            label=CLASS_LABEL[cls],
        )

        for idx, value in enumerate(values):
            if value <= 0:
                continue
            x = left[idx] + value / 2.0
            # A one-locus segment cannot hold legible text. Put its count
            # just above the bar with a thin guide line instead.
            if value <= 2:
                ax.annotate(
                    f"{int(value)}",
                    xy=(x, y[idx]),
                    xytext=(x, y[idx] - 0.36),
                    fontsize=10.6,
                    fontweight="bold",
                    color=TEXT_DARK,
                    ha="center",
                    va="center",
                    arrowprops={"arrowstyle": "-", "color": TEXT_MID, "lw": 0.9},
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.45},
                    zorder=6,
                )
            else:
                # Use a dark outline to keep white labels legible.
                ax.text(
                    x,
                    y[idx],
                    f"{int(value)}",
                    ha="center",
                    va="center",
                    fontsize=10.8,
                    fontweight="bold",
                    color="white",
                    path_effects=[
                        path_effects.withStroke(linewidth=1.35, foreground=TEXT_DARK)
                    ],
                    zorder=5,
                )
        left += values

    ax.set_yticks(y)
    if show_role_labels:
        ax.set_yticklabels(roles, color=TEXT_DARK, fontweight="medium")
    else:
        # Panel A establishes the two rows; don't repeat labels in panel B.
        ax.tick_params(axis="y", labelleft=False, left=False)
    ax.invert_yaxis()
    # Leave enough room above the first row for the one-locus callout.
    ax.set_ylim(1.65, -0.55)
    ax.set_xlabel("Number of GWAS loci", labelpad=5)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.set_title(title, pad=8)

    add_panel_letter(ax, letter)


# Panels C-D: chromosome landscapes

def plot_genome_landscape(
    ax,
    classification: pd.DataFrame,
    matches: pd.DataFrame,
    representation: str,
    title: str,
    letter: str,
):
    group = classification.loc[
        classification["representation"].eq(representation)
    ].copy()

    comparison_id = (
        "AI_vs_VIS_raw" if representation == "raw" else "AI_vs_VIS_boxcox"
    )
    m = matches.loc[matches["comparison_id"].astype(str).eq(comparison_id)].copy()

    chromosomes = list(range(1, 8))
    chromosome_max_mb = (
        group.groupby("chromosome_num")["locus_end_bp"].max().div(1e6).to_dict()
    )
    global_max_mb = max(chromosome_max_mb.values())
    x_max = np.ceil(global_max_mb / 50.0) * 50.0
    y_lookup = {chrom: 8 - chrom for chrom in chromosomes}

    locus_lookup = group.set_index(group["locus_id"].astype(str), drop=False)

    for chrom in chromosomes:
        y0 = y_lookup[chrom]
        chrom_end = chromosome_max_mb.get(chrom, x_max)
        ax.hlines(
            y0,
            0,
            chrom_end,
            color=CHROMOSOME_COLOR,
            linewidth=3.0,
            zorder=1,
        )

        # Connect only the conservative one-to-one pairs. The extra
        # counterpart-supported loci remain visible through their class colour
        # but are not connected, avoiding spaghetti in one-to-many regions.
        for row in m.itertuples(index=False):
            left_id = str(row.left_locus_id)
            right_id = str(row.right_locus_id)
            if left_id not in locus_lookup.index or right_id not in locus_lookup.index:
                continue
            left = locus_lookup.loc[left_id]
            right = locus_lookup.loc[right_id]
            if int(left["chromosome_num"]) != chrom:
                continue
            ai_mid = (float(left["locus_start_bp"]) + float(left["locus_end_bp"])) / 2e6
            vis_mid = (float(right["locus_start_bp"]) + float(right["locus_end_bp"])) / 2e6
            # A slanted connector makes differing locus midpoints explicit.
            ax.plot(
                [ai_mid, vis_mid],
                [y0 + 0.14, y0 - 0.14],
                color=CLASS_COLOR["one_to_one_matched"],
                linewidth=0.65,
                alpha=0.28,
                zorder=2,
            )

        chrom_df = group.loc[group["chromosome_num"].eq(chrom)]
        for role, offset in [("AI", 0.14), ("Visual", -0.14)]:
            role_df = chrom_df.loc[chrom_df["phenotype_role"].eq(role)]
            for row in role_df.itertuples(index=False):
                start_mb = float(row.locus_start_bp) / 1e6
                end_mb = float(row.locus_end_bp) / 1e6
                if end_mb - start_mb < 0.35:
                    midpoint = (start_mb + end_mb) / 2.0
                    start_mb = midpoint - 0.18
                    end_mb = midpoint + 0.18

                cls = str(row.counterpart_class)
                ax.hlines(
                    y0 + offset,
                    start_mb,
                    end_mb,
                    color=CLASS_COLOR[cls],
                    linewidth=4.0,
                    alpha=0.95,
                    zorder=3,
                    capstyle="round",
                )

    ax.set_xlim(0, x_max)
    ax.set_ylim(0.45, 7.55)
    ax.set_yticks(
        [y_lookup[c] for c in chromosomes],
        [f"{c}H" for c in chromosomes],
    )
    ax.tick_params(axis="both", labelsize=10.1)
    ax.set_xlabel("Physical position (Mb)")
    ax.set_ylabel("Chromosome")
    ax.set_title(title, pad=10)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)

    add_panel_letter(ax, letter)


# Export / console summary

def export_tables(
    classification: pd.DataFrame,
    raw_stats: dict[str, object],
    boxcox_stats: dict[str, object],
):
    OUTDIR.mkdir(parents=True, exist_ok=True)

    keep = [
        "comparison_id",
        "representation",
        "phenotype_role",
        "locus_id",
        "chromosome",
        "locus_start_bp",
        "locus_end_bp",
        "lead_snp",
        "lead_bp",
        "lead_p",
        "counterpart_class",
        "has_qualifying_counterpart",
        "n_qualifying_counterparts",
        "qualifying_counterpart_locus_ids",
        "is_one_to_one_matched",
        "one_to_one_partner_locus_id",
        "is_phenotype_specific",
    ]
    existing = [c for c in keep if c in classification.columns]
    (
        classification[existing]
        .sort_values(
            ["representation", "phenotype_role", "chromosome", "locus_start_bp"],
            kind="stable",
        )
        .to_csv(
            OUTDIR / f"{OUT_BASENAME}_locus_classification.csv",
            index=False,
        )
    )

    rows = []
    for stats in [raw_stats, boxcox_stats]:
        rows.append(
            {
                "representation": representation_display(str(stats["representation"])),
                "ai_total": stats["ai_total"],
                "ai_one_to_one_matched": stats["ai_one"],
                "ai_additional_counterpart_supported": stats["ai_additional"],
                "ai_phenotype_specific": stats["ai_specific"],
                "ai_counterpart_coverage": stats["ai_coverage"],
                "visual_total": stats["visual_total"],
                "visual_one_to_one_matched": stats["visual_one"],
                "visual_additional_counterpart_supported": stats["visual_additional"],
                "visual_phenotype_specific": stats["visual_specific"],
                "visual_counterpart_coverage": stats["visual_coverage"],
                "nonredundant_one_to_one_pairs": stats["pairs"],
                "jaccard": stats["jaccard"],
                "permutation_null_mean": stats["null_mean"],
                "permutation_null_q025": stats["null_low"],
                "permutation_null_q975": stats["null_high"],
                "empirical_p": stats["empirical_p"],
            }
        )

    pd.DataFrame(rows).to_csv(
        OUTDIR / f"{OUT_BASENAME}_summary.csv",
        index=False,
    )


def print_summary(raw_stats, boxcox_stats):
    print("\n" + "=" * 78)
    print("FIGURE 3 — AI-DERIVED VS VISUAL LOCUS CONCORDANCE")
    print("=" * 78)

    for stats in [raw_stats, boxcox_stats]:
        label = representation_display(str(stats["representation"]))
        print(f"\n{label.upper()}")
        print(
            "  AI:     "
            f"{stats['ai_one']} 1:1 matched | "
            f"{stats['ai_additional']} additional counterpart | "
            f"{stats['ai_specific']} phenotype-specific | "
            f"total {stats['ai_total']}"
        )
        print(
            "  Visual: "
            f"{stats['visual_one']} 1:1 matched | "
            f"{stats['visual_additional']} additional counterpart | "
            f"{stats['visual_specific']} phenotype-specific | "
            f"total {stats['visual_total']}"
        )
        print(
            f"  Counterpart coverage: AI={100*stats['ai_coverage']:.1f}% | "
            f"Visual={100*stats['visual_coverage']:.1f}%"
        )
        print(
            f"  Non-redundant pairs={stats['pairs']}; "
            f"J={stats['jaccard']:.3f}; null mean={stats['null_mean']:.2f}; "
            f"p_emp={stats['empirical_p']:.5f}"
        )

    print("=" * 78 + "\n")


# Main

def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    selected_font = configure_matplotlib()

    print(f"Plot font: {selected_font}")
    print(f"Step-09 classification: {CLASSIFICATION_FILE}")
    print(f"Step-09 counterpart summary: {COUNTERPART_SUMMARY_FILE}")
    print(f"Step-09b permutation summary: {PERMUTATION_FILE}")

    classification, summary, matches, permutation = load_inputs()

    raw_stats = stats_for_representation(
        classification, summary, permutation, "raw"
    )
    boxcox_stats = stats_for_representation(
        classification, summary, permutation, "boxcox"
    )

    print_summary(raw_stats, boxcox_stats)
    export_tables(classification, raw_stats, boxcox_stats)

    fig = plt.figure(figsize=(13.2, 10.4))
    gs = fig.add_gridspec(
        3,
        2,
        height_ratios=[0.90, 0.18, 1.58],
        hspace=0.30,
        wspace=0.24,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_legend = fig.add_subplot(gs[1, :])
    ax_c = fig.add_subplot(gs[2, 0])
    ax_d = fig.add_subplot(gs[2, 1])

    plot_classification_panel(
        ax_a,
        raw_stats,
        "Untransformed phenotypes",
        "A",
    )
    plot_classification_panel(
        ax_b,
        boxcox_stats,
        "Box–Cox phenotypes",
        "B",
        show_role_labels=False,
    )

    ax_legend.axis("off")
    legend_handles = [
        Line2D(
            [0],
            [0],
            color=CLASS_COLOR[cls],
            lw=6,
            label=CLASS_LABEL[cls],
        )
        for cls in CLASS_ORDER
    ]
    ax_legend.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=3,
        frameon=False,
        columnspacing=1.9,
        handlelength=2.2,
        fontsize=10.0,
    )
    ax_legend.text(
        0.5,
        0.18,
        "Chromosome panels: AI-derived loci above each chromosome · Visual loci below",
        transform=ax_legend.transAxes,
        ha="center",
        va="center",
        fontsize=9.4,
        color=TEXT_MID,
    )

    plot_genome_landscape(
        ax_c,
        classification,
        matches,
        "raw",
        "Untransformed GWAS loci",
        "C",
    )
    plot_genome_landscape(
        ax_d,
        classification,
        matches,
        "boxcox",
        "Box–Cox GWAS loci",
        "D",
    )

    fig.suptitle(
        "Regional GWAS concordance between AI-derived and visual severity",
        y=0.985,
        fontsize=14,
        fontweight="bold",
    )
    fig.subplots_adjust(
        left=0.075,
        right=0.985,
        top=0.925,
        bottom=0.060,
    )

    png_path = OUTDIR / f"{OUT_BASENAME}.png"
    pdf_path = OUTDIR / f"{OUT_BASENAME}.pdf"

    fig.savefig(png_path, dpi=400, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved PNG: {png_path}")
    print(f"Saved PDF: {pdf_path}")


if __name__ == "__main__":
    main()
