#!/usr/bin/env python3
"""Render supplementary Figure S3 of literature-supported candidate genes.

Inputs: Steps 09 and 12 candidate/literature evidence.
Outputs: results/15_figures/Figure_05_literature_supported_candidates/.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

import sys
SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
from pipeline_utils import configured_path


def find_repo_root() -> Path:
    """Locate the repository root."""
    starts = [Path(__file__).resolve().parent, Path.cwd().resolve()]
    seen = set()
    for start in starts:
        for candidate in [start, *start.parents]:
            if candidate in seen:
                continue
            seen.add(candidate)
            if (
                (candidate / "config.yaml").is_file()
                and (candidate / "results").exists()
            ):
                return candidate
    raise FileNotFoundError(
        "Could not locate repository root "
        "(expected config.yaml and results/)."
    )


REPO_ROOT = find_repo_root()

LITERATURE_FILE = (
    configured_path('results/12_literature_support/primary_candidate_genes_annotated_with_literature.csv')
)

CANDIDATE_FILE = (
    configured_path('results/09_overlap/candidate_regions_all.csv')
)

OUTDIR = (
    configured_path('results/15_figures/Figure_05_literature_supported_candidates')
)

OUT_BASENAME = "Figure_05_literature_supported_candidates"

TRAITS = {
    "raw_ai": "ramularia_ai_median_2025",
    "raw_visual": "ramularia_visual_midpoint_pct_2025",
    "boxcox_ai": "ramularia_ai_median_boxcox_2025",
    "boxcox_visual": "ramularia_visual_midpoint_pct_boxcox_2025",
}

FORBIDDEN_PHENOTYPE_TERMS = [
    "corrected_visual",
    "corrected visual",
    "discretised",
    "discretized",
]

STUDY_CODE_MAP = {
    "Sjokvist_2019": "SJO19",
    "Lemcke_2021": "LEM21",
    "Lemcke_2024": "LEM24",
}

STUDY_ORDER = ["SJO19", "LEM21", "LEM24"]

STUDY_LEGEND = (
    "SJO19: Sjökvist (2019)   ·   "
    "LEM21: Lemcke (2021)   ·   "
    "LEM24: Lemcke (2024)"
)

AI_COLOR = "#188780"
VISUAL_COLOR = "#B05D80"
LITERATURE_COLOR = "#6B7280"

TEXT_DARK = "#1F2937"
TEXT_MID = "#4B5563"
GRID_COLOR = "#D1D5DB"
LIGHT_GREY = "#F5F6F7"
MID_GREY = "#A8B0BA"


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
            "\nWARNING: Times New Roman was not found on this system.\n"
            f"Using '{selected_font}' as a serif fallback.\n"
        )

    plt.rcParams.update(
        {
            "font.family": selected_font,
            "font.size": 10,
            "axes.titlesize": 11.2,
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
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    return selected_font


def split_semicolon(value) -> set[str]:
    if pd.isna(value):
        return set()
    return {
        item.strip()
        for item in str(value).split(";")
        if item.strip()
    }


def parse_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if pd.isna(value):
        return False
    return str(value).strip().lower() in {
        "true",
        "1",
        "yes",
        "y",
        "t",
    }


def clean_description(value, max_chars: int = 50) -> str:
    if pd.isna(value) or not str(value).strip():
        return "Uncharacterised protein"

    text = str(value).strip().replace(";", " / ")
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"


def short_gene_id(value) -> str:
    text = str(value)
    match = re.search(r"r3\.(\dHG\d+)", text)
    if match:
        return match.group(1)
    return text


def study_codes(value) -> set[str]:
    studies = split_semicolon(value)
    codes = set()
    for study in studies:
        if study in STUDY_CODE_MAP:
            codes.add(STUDY_CODE_MAP[study])
        else:
            codes.add(
                study.replace("_", "").replace(" ", "")
            )
    return codes


def pattern_label(row) -> str:
    pattern = (
        int(bool(row.raw_ai)),
        int(bool(row.raw_visual)),
        int(bool(row.boxcox_ai)),
        int(bool(row.boxcox_visual)),
    )

    labels = {
        (1, 1, 1, 1): "Stable shared",
        (1, 0, 1, 1): "Untransformed AI support -> Box-Cox shared",
        (0, 1, 1, 1): "Untransformed Visual support -> Box-Cox shared",
        (0, 0, 1, 1): "Box-Cox shared only",
        (1, 0, 1, 0): "Persistent AI support",
        (0, 1, 0, 1): "Persistent Visual support",
        (1, 1, 1, 0): "Shared untransformed -> Box-Cox AI support",
        (1, 1, 0, 1): "Shared untransformed -> Box-Cox Visual support",
    }

    return labels.get(
        pattern,
        f"{pattern[0]}{pattern[1]}{pattern[2]}{pattern[3]}",
    )


PATTERN_ORDER = {
    "Stable shared": 0,
    "Untransformed AI support -> Box-Cox shared": 1,
    "Untransformed Visual support -> Box-Cox shared": 2,
    "Box-Cox shared only": 3,
    "Persistent AI support": 4,
    "Persistent Visual support": 5,
    "Shared untransformed -> Box-Cox AI support": 6,
    "Shared untransformed -> Box-Cox Visual support": 7,
}


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not LITERATURE_FILE.exists():
        raise FileNotFoundError(
            f"Literature file not found: {LITERATURE_FILE}"
        )
    if not CANDIDATE_FILE.exists():
        raise FileNotFoundError(
            f"Candidate-region file not found: {CANDIDATE_FILE}"
        )

    genes = pd.read_csv(
        LITERATURE_FILE,
        dtype={
            "candidate_gene_id": str,
            "candidate_ids": str,
        },
        low_memory=False,
    )

    candidates = pd.read_csv(
        CANDIDATE_FILE,
        dtype={"candidate_id": str},
        low_memory=False,
    )

    required_gene_cols = {
        "candidate_gene_id",
        "descriptions",
        "candidate_ids",
        "supported_any",
        "n_supporting_studies",
        "supporting_studies",
    }

    missing_gene_cols = required_gene_cols.difference(
        genes.columns
    )
    if missing_gene_cols:
        raise ValueError(
            "Literature file is missing required columns: "
            f"{sorted(missing_gene_cols)}"
        )

    required_candidate_cols = {
        "candidate_id",
        "supports_ai_raw",
        "supports_visual_raw",
        "supports_ai_boxcox",
        "supports_visual_boxcox",
    }

    missing_candidate_cols = required_candidate_cols.difference(
        candidates.columns
    )
    if missing_candidate_cols:
        raise ValueError(
            "Candidate-region file is missing required columns: "
            f"{sorted(missing_candidate_cols)}"
        )

    scan_cols = [
        col
        for col in genes.columns
        if (
            "phenotype" in col.lower()
            or "trait" in col.lower()
            or "support" in col.lower()
        )
    ]

    full_text = (
        genes[scan_cols]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
        .str.lower()
    )

    print("\nPhenotype terminology QC:")
    for term in FORBIDDEN_PHENOTYPE_TERMS:
        n_hits = int(
            full_text.str.contains(
                term,
                regex=False,
            ).sum()
        )
        print(f"  {term}: {n_hits} rows")

    genes["supported_any_bool"] = (
        genes["supported_any"].map(parse_bool)
    )

    supported = genes.loc[
        genes["supported_any_bool"]
    ].copy()

    supported["n_supporting_studies"] = (
        pd.to_numeric(
            supported["n_supporting_studies"],
            errors="coerce",
        )
        .fillna(0)
        .astype(int)
    )

    candidates = candidates.copy()
    candidates["raw_ai"] = (
        candidates["supports_ai_raw"].map(parse_bool)
    )
    candidates["raw_visual"] = (
        candidates["supports_visual_raw"].map(parse_bool)
    )
    candidates["boxcox_ai"] = (
        candidates["supports_ai_boxcox"].map(parse_bool)
    )
    candidates["boxcox_visual"] = (
        candidates["supports_visual_boxcox"].map(parse_bool)
    )

    return supported, candidates


def build_candidate_lookup(
    candidates: pd.DataFrame,
) -> dict[str, dict[str, bool]]:
    lookup = {}

    for row in candidates.itertuples(index=False):
        lookup[str(row.candidate_id)] = {
            "raw_ai": bool(row.raw_ai),
            "raw_visual": bool(row.raw_visual),
            "boxcox_ai": bool(row.boxcox_ai),
            "boxcox_visual": bool(row.boxcox_visual),
        }

    return lookup


def classify_supported_genes(
    supported: pd.DataFrame,
    candidates: pd.DataFrame,
) -> pd.DataFrame:
    lookup = build_candidate_lookup(candidates)
    rows = []

    for row in supported.itertuples(index=False):
        candidate_ids = sorted(
            split_semicolon(row.candidate_ids)
        )

        valid_ids = [
            cid
            for cid in candidate_ids
            if cid in lookup
        ]

        missing_ids = [
            cid
            for cid in candidate_ids
            if cid not in lookup
        ]

        detection = {
            key: any(
                lookup[cid][key]
                for cid in valid_ids
            )
            for key in TRAITS
        }

        literature_codes = study_codes(
            row.supporting_studies
        )

        record = {
            "candidate_gene_id": str(
                row.candidate_gene_id
            ),
            "short_gene_id": short_gene_id(
                row.candidate_gene_id
            ),
            "description": clean_description(
                row.descriptions
            ),
            "candidate_ids": ";".join(
                candidate_ids
            ),
            "n_supporting_studies": int(
                row.n_supporting_studies
            ),
            "supporting_studies": (
                ""
                if pd.isna(row.supporting_studies)
                else str(row.supporting_studies)
            ),
            "missing_candidate_ids": ";".join(
                missing_ids
            ),
            "SJO19": "SJO19" in literature_codes,
            "LEM21": "LEM21" in literature_codes,
            "LEM24": "LEM24" in literature_codes,
            **detection,
        }

        rows.append(record)

    out = pd.DataFrame(rows)

    out["detection_pattern"] = out.apply(
        pattern_label,
        axis=1,
    )

    out["pattern_rank"] = (
        out["detection_pattern"]
        .map(PATTERN_ORDER)
        .fillna(99)
        .astype(int)
    )

    out["n_detection_columns"] = (
        out[
            [
                "raw_ai",
                "raw_visual",
                "boxcox_ai",
                "boxcox_visual",
            ]
        ]
        .astype(int)
        .sum(axis=1)
    )

    out["plot_label"] = (
        out["short_gene_id"] + "  ·  " + out["description"].str.slice(0, 37)
    )

    return out


def representation_summary(
    classification: pd.DataFrame,
    ai_col: str,
    visual_col: str,
) -> dict[str, int]:
    ai = classification[ai_col].astype(bool)
    visual = classification[visual_col].astype(bool)

    return {
        "shared": int((ai & visual).sum()),
        "ai_specific": int((ai & ~visual).sum()),
        "visual_specific": int((~ai & visual).sum()),
        "neither": int((~ai & ~visual).sum()),
    }


def draw_square(
    ax,
    x: float,
    y: float,
    present: bool,
    color: str,
    size: float = 145,
) -> None:
    ax.scatter(
        x,
        y,
        s=size,
        marker="s",
        facecolor=color if present else "white",
        edgecolor=color if present else MID_GREY,
        linewidth=1.0,
        zorder=3,
    )


def make_figure(
    classification: pd.DataFrame,
) -> pd.DataFrame:
    plot_df = (
        classification
        .sort_values(
            [
                "pattern_rank",
                "n_supporting_studies",
                "candidate_gene_id",
            ],
            ascending=[
                True,
                False,
                True,
            ],
        )
        .reset_index(drop=True)
    )

    n = len(plot_df)

    raw_summary = representation_summary(
        plot_df,
        "raw_ai",
        "raw_visual",
    )

    bc_summary = representation_summary(
        plot_df,
        "boxcox_ai",
        "boxcox_visual",
    )

    print("\nRepresentation summary:")
    print(
        "  Untransformed: "
        f"{raw_summary['shared']} shared, "
        f"{raw_summary['ai_specific']} AI support, "
        f"{raw_summary['visual_specific']} Visual support, "
        f"{raw_summary['neither']} neither"
    )
    print(
        "  Box-Cox: "
        f"{bc_summary['shared']} shared, "
        f"{bc_summary['ai_specific']} AI support, "
        f"{bc_summary['visual_specific']} Visual support, "
        f"{bc_summary['neither']} neither"
    )

    fig_height = max(
        7.8,
        0.42 * n + 2.4,
    )

    fig, ax = plt.subplots(
        figsize=(13.4, fig_height)
    )

    x = {
        "raw_ai": 0.0,
        "raw_visual": 1.0,
        "boxcox_ai": 2.6,
        "boxcox_visual": 3.6,
        "SJO19": 5.25,
        "LEM21": 6.05,
        "LEM24": 6.85,
    }

    for i, row in plot_df.iterrows():
        y = n - 1 - i

        if i % 2 == 0:
            ax.add_patch(
                Rectangle(
                    (-0.58, y - 0.45),
                    8.0,
                    0.90,
                    facecolor=LIGHT_GREY,
                    edgecolor="none",
                    zorder=0,
                )
            )

        draw_square(
            ax,
            x["raw_ai"],
            y,
            bool(row["raw_ai"]),
            AI_COLOR,
        )
        draw_square(
            ax,
            x["raw_visual"],
            y,
            bool(row["raw_visual"]),
            VISUAL_COLOR,
        )
        draw_square(
            ax,
            x["boxcox_ai"],
            y,
            bool(row["boxcox_ai"]),
            AI_COLOR,
        )
        draw_square(
            ax,
            x["boxcox_visual"],
            y,
            bool(row["boxcox_visual"]),
            VISUAL_COLOR,
        )

        for code in STUDY_ORDER:
            draw_square(
                ax,
                x[code],
                y,
                bool(row[code]),
                LITERATURE_COLOR,
                size=112,
            )

    reversed_df = (
        plot_df.iloc[::-1]
        .reset_index(drop=True)
    )

    last_pattern = None

    for y, pattern in enumerate(
        reversed_df["detection_pattern"]
    ):
        if (
            last_pattern is not None
            and pattern != last_pattern
        ):
            ax.axhline(
                y - 0.5,
                color=GRID_COLOR,
                linewidth=1.05,
                zorder=1,
            )
        last_pattern = pattern

    ax.axvline(
        1.80,
        color=GRID_COLOR,
        linewidth=0.9,
        zorder=1,
    )
    ax.axvline(
        4.45,
        color=GRID_COLOR,
        linewidth=0.9,
        zorder=1,
    )

    xticks = [
        x["raw_ai"],
        x["raw_visual"],
        x["boxcox_ai"],
        x["boxcox_visual"],
        x["SJO19"],
        x["LEM21"],
        x["LEM24"],
    ]

    xlabels = [
        "AI-derived",
        "Visual",
        "AI-derived",
        "Visual",
        "SJO19",
        "LEM21",
        "LEM24",
    ]

    ax.set_xticks(
        xticks,
        xlabels,
    )
    ax.xaxis.tick_top()
    ax.tick_params(
        axis="x",
        length=0,
        pad=9,
        labelsize=9.3,
    )

    ax.set_yticks(
        np.arange(n),
        list(
            reversed(
                plot_df["plot_label"].tolist()
            )
        ),
    )
    ax.tick_params(
        axis="y",
        length=0,
        labelsize=9.0,
    )

    ax.set_xlim(
        -0.60,
        7.38,
    )
    ax.set_ylim(
        -0.85,
        n - 0.05,
    )

    group_y = 1.09

    ax.text(
        np.mean(
            [x["raw_ai"], x["raw_visual"]]
        ),
        group_y,
        "Untransformed",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=11.2,
        fontweight="semibold",
        color=TEXT_DARK,
        clip_on=False,
    )


    ax.text(
        np.mean(
            [x["boxcox_ai"], x["boxcox_visual"]]
        ),
        group_y,
        "Box-Cox",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=11.2,
        fontweight="semibold",
        color=TEXT_DARK,
        clip_on=False,
    )


    ax.grid(False)

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.text(
        0.0, -0.085,
        "Filled = region-level GWAS support or literature link; open = none recorded",
        transform=ax.transAxes, ha="left", va="top",
        fontsize=9.0, color=TEXT_MID,
    )
    ax.text(
        0.0, -0.132,
        STUDY_LEGEND,
        transform=ax.transAxes, ha="left", va="top",
        fontsize=8.9, color=TEXT_MID,
    )

    fig.subplots_adjust(
        left=0.395,
        right=0.982,
        top=0.86,
        bottom=0.15,
    )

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
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"\nSaved PNG: {png_path}")
    print(f"Saved PDF: {pdf_path}")

    return plot_df


def main() -> None:
    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    selected_font = configure_matplotlib()

    print(f"Plot font: {selected_font}")
    print(f"Literature file: {LITERATURE_FILE}")
    print(f"Candidate-region file: {CANDIDATE_FILE}")

    supported, candidates = load_inputs()

    print(
        "\nDirect literature-supported genes loaded: "
        f"{len(supported)}"
    )

    classification = classify_supported_genes(
        supported,
        candidates,
    )

    missing = classification.loc[
        classification[
            "missing_candidate_ids"
        ].str.len() > 0
    ]

    if len(missing):
        print(
            "\nWARNING: some candidate IDs "
            "could not be matched:"
        )

        print(
            missing[
                [
                    "candidate_gene_id",
                    "candidate_ids",
                    "missing_candidate_ids",
                ]
            ].to_string(index=False)
        )
    else:
        print(
            "All literature-supported candidate IDs "
            "matched candidate regions."
        )

    summary = (
        classification[
            "detection_pattern"
        ]
        .value_counts()
        .rename_axis(
            "detection_pattern"
        )
        .reset_index(
            name="n_genes"
        )
    )

    summary["pattern_rank"] = (
        summary["detection_pattern"]
        .map(PATTERN_ORDER)
        .fillna(99)
    )

    summary = (
        summary.sort_values(
            [
                "pattern_rank",
                "detection_pattern",
            ]
        )
        .drop(
            columns=["pattern_rank"]
        )
    )

    print("\nDetection-pattern summary:")
    print(
        summary.to_string(
            index=False
        )
    )

    classification.to_csv(
        OUTDIR
        / "Figure_05_literature_supported_candidate_classification.csv",
        index=False,
    )

    summary.to_csv(
        OUTDIR
        / "Figure_05_literature_supported_pattern_summary.csv",
        index=False,
    )

    make_figure(
        classification
    )


if __name__ == "__main__":
    main()
