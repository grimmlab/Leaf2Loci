#!/usr/bin/env python3
"""Render representative loci for supplementary Figure S2.

Inputs: Steps 04, 06, 09 and 12 outputs.
Outputs: results/15_figures/Figure_04_representative_loci_and_stability/.
"""
from __future__ import annotations
import math
import re
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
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
            if (candidate / "config.yaml").is_file() and (candidate / "results").exists():
                return candidate
    raise FileNotFoundError(
        "Could not locate repository root (expected config.yaml and results/)."
    )


REPO_ROOT = find_repo_root()
GWAS_DIR = configured_path('results/06_gwas/primary_grm_cross')
CANDIDATE_FILE = configured_path('results/09_overlap/candidate_regions_all.csv')
LITERATURE_FILE = configured_path('results/12_literature_support/primary_candidate_genes_annotated_with_literature.csv')
PLINK_PREFIX = configured_path('results/04_final_genotypes/barley_population_morexV3')
BIM_FILE = PLINK_PREFIX.with_suffix(".bim")
GWAS_FILES = {
    "raw_ai": GWAS_DIR / "p_values_ramularia_ai_median_2025.csv",
    "raw_visual": GWAS_DIR / "p_values_ramularia_visual_midpoint_pct_2025.csv",
    "boxcox_ai": GWAS_DIR / "p_values_ramularia_ai_median_boxcox_2025.csv",
    "boxcox_visual": GWAS_DIR / "p_values_ramularia_visual_midpoint_pct_boxcox_2025.csv",
}
COLUMN_SYNONYMS = {
    "snp": ["snp", "marker", "marker_id", "variant", "variant_id", "rsid", "id"],
    "chr": ["chromosome", "chr", "chrom", "#chrom"],
    "pos": ["position", "pos", "bp", "base_pair", "basepair", "base_pair_position"],
    "p": ["p_value", "pvalue", "p-value", "p", "pval", "p_val"],
}
BONFERRONI_P: float
LOCAL_WINDOW_BP = 2_000_000
MARKER_OFFSET_BP = 20_000
OUTDIR = configured_path('results/15_figures/Figure_04_representative_loci_and_stability')
OUT_BASENAME = "Figure_04_representative_loci_split_v2"

# These IDs are stated in the manuscript's Supplementary Figure S2 caption.
EXPECTED_CANDIDATE_IDS = ("CAND_0053", "auto-validated replacement", "CAND_0067")
AI_COLOR = "#188780"
VISUAL_COLOR = "#B05D80"
TEXT_DARK = "#1F2937"
TEXT_MID = "#4B5563"
GRID_COLOR = "#D1D5DB"

def configure_matplotlib():
    preferred = ("Times New Roman", "Nimbus Roman", "Liberation Serif", "DejaVu Serif")
    selected = "serif"
    for candidate in preferred:
        try:
            font_manager.findfont(candidate, fallback_to_default=False)
            selected = candidate
            break
        except ValueError:
            pass
    plt.rcParams.update({
        "font.family": selected, "font.size": 10.0,
        "axes.labelsize": 10.2, "axes.titlesize": 10.5,
        "axes.linewidth": 0.8, "axes.edgecolor": TEXT_MID,
        "axes.labelcolor": TEXT_DARK,
        "xtick.color": TEXT_MID, "ytick.color": TEXT_MID,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    return selected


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
        "true", "1", "yes", "y", "t"
    }

def normalise_chr(value) -> int | None:
    if pd.isna(value):
        return None

    match = re.search(r"(\d+)", str(value))

    if match is None:
        return None

    return int(match.group(1))

def safe_neglog10(p):
    p = pd.to_numeric(
        p,
        errors="coerce",
    )

    p = p.clip(
        lower=np.finfo(float).tiny,
        upper=1.0,
    )

    return -np.log10(p)

def identify_column(
    columns,
    synonyms,
) -> str | None:
    lower_map = {
        str(col).lower().strip(): col
        for col in columns
    }

    for synonym in synonyms:
        if synonym in lower_map:
            return lower_map[synonym]

    return None

def read_gwas_file(path: Path, bim: pd.DataFrame) -> pd.DataFrame:
    # Step 07 manifest is in the validated GWAS row order. Never join by
    # position alone: multiple markers can have identical coordinates.
    manifest = pd.read_csv(MANIFEST_FILE, dtype={"snp_id": str})
    df = pd.read_csv(path, low_memory=False)
    chrom = manifest.CHR.map(normalise_chr).to_numpy()
    pos = pd.to_numeric(manifest.POS, errors="raise").to_numpy(dtype=np.int64)
    if not manifest.snp_id.is_unique or not bim.snp.is_unique or set(manifest.snp_id) != set(bim.snp):
        raise ValueError("Manifest/BIM SNP identities differ")
    ordered = bim.set_index("snp").loc[manifest.snp_id]
    if (len(df) != len(manifest) or
        not np.array_equal(df.CHR.map(normalise_chr).to_numpy(), chrom) or
        not np.array_equal(pd.to_numeric(df.POS, errors="raise").to_numpy(), pos) or
        not np.array_equal(ordered.chromosome_num.to_numpy(), chrom) or
        not np.array_equal(ordered.position_bp.to_numpy(), pos)):
        raise ValueError(f"GWAS/manifest/BIM order or coordinates differ: {path}")
    p = pd.to_numeric(df.p_value, errors="raise")
    if not np.isfinite(p).all() or not p.between(0, 1).all():
        raise ValueError(f"Invalid p-values: {path}")
    return pd.DataFrame({"snp": manifest.snp_id, "chromosome_num": chrom,
                         "position_bp": pos, "p_value": p, "neglog10p": safe_neglog10(p)})


def load_bim() -> pd.DataFrame:
    bim = pd.read_csv(
        BIM_FILE,
        sep=r"\s+",
        header=None,
        names=[
            "chromosome",
            "snp",
            "cm",
            "position_bp",
            "a1",
            "a2",
        ],
        dtype={
            0: str,
            1: str,
            4: str,
            5: str,
        },
    )

    bim["chromosome_num"] = (
        bim["chromosome"]
        .map(normalise_chr)
    )

    bim["position_bp"] = pd.to_numeric(
        bim["position_bp"],
        errors="coerce",
    )

    bim = bim.dropna(
        subset=[
            "snp",
            "chromosome_num",
            "position_bp",
        ]
    ).copy()

    bim["chromosome_num"] = (
        bim["chromosome_num"]
        .astype(int)
    )

    bim["position_bp"] = (
        bim["position_bp"]
        .astype(int)
    )

    return bim

def load_candidate_regions() -> pd.DataFrame:
    candidates = pd.read_csv(
        CANDIDATE_FILE,
        dtype={
            "candidate_id": str,
        },
        low_memory=False,
    )

    required = {
        "candidate_id",
        "chromosome",
        "candidate_start_bp",
        "candidate_end_bp",
        "supports_ai_raw",
        "supports_visual_raw",
        "supports_ai_boxcox",
        "supports_visual_boxcox",
    }

    missing = required.difference(
        candidates.columns
    )

    if missing:
        raise ValueError(
            "Candidate file is missing columns: "
            f"{sorted(missing)}"
        )

    candidates = candidates.copy()

    candidates["chromosome_num"] = (
        candidates["chromosome"]
        .map(normalise_chr)
    )

    candidates["candidate_start_bp"] = (
        pd.to_numeric(
            candidates["candidate_start_bp"],
            errors="coerce",
        )
    )

    candidates["candidate_end_bp"] = (
        pd.to_numeric(
            candidates["candidate_end_bp"],
            errors="coerce",
        )
    )

    # Map Step 09 support flags to phenotype and representation columns.
    candidates["raw_ai"] = candidates["supports_ai_raw"].map(parse_bool)
    candidates["raw_visual"] = candidates["supports_visual_raw"].map(parse_bool)
    candidates["boxcox_ai"] = candidates["supports_ai_boxcox"].map(parse_bool)
    candidates["boxcox_visual"] = candidates["supports_visual_boxcox"].map(parse_bool)

    candidates["raw_category"] = np.select(
        [
            (
                candidates["raw_ai"]
                & candidates["raw_visual"]
            ),
            (
                candidates["raw_ai"]
                & ~candidates["raw_visual"]
            ),
            (
                ~candidates["raw_ai"]
                & candidates["raw_visual"]
            ),
        ],
        [
            "Shared",
            "AI median only",
            "Visual midpoint only",
        ],
        default="Neither",
    )

    candidates["boxcox_category"] = np.select(
        [
            (
                candidates["boxcox_ai"]
                & candidates["boxcox_visual"]
            ),
            (
                candidates["boxcox_ai"]
                & ~candidates["boxcox_visual"]
            ),
            (
                ~candidates["boxcox_ai"]
                & candidates["boxcox_visual"]
            ),
        ],
        [
            "Shared",
            "AI median only",
            "Visual midpoint only",
        ],
        default="Neither",
    )

    return candidates

def load_literature_support() -> pd.DataFrame:
    genes = pd.read_csv(
        LITERATURE_FILE,
        dtype={
            "candidate_gene_id": str,
            "candidate_ids": str,
        },
        low_memory=False,
    )

    genes["supported_any_bool"] = (
        genes["supported_any"]
        .map(parse_bool)
    )

    genes["n_supporting_studies"] = (
        pd.to_numeric(
            genes["n_supporting_studies"],
            errors="coerce",
        )
        .fillna(0)
        .astype(int)
    )

    return genes.loc[
        genes["supported_any_bool"]
    ].copy()

def expand_literature_candidates(
    literature: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for row in literature.itertuples(index=False):
        candidate_ids = split_semicolon(row.candidate_ids)

        gene_start = pd.to_numeric(
            getattr(row, "gene_start_bp", np.nan),
            errors="coerce",
        )
        gene_end = pd.to_numeric(
            getattr(row, "gene_end_bp", np.nan),
            errors="coerce",
        )
        gene_mid = (float(gene_start) + float(gene_end)) / 2.0 \
            if pd.notna(gene_start) and pd.notna(gene_end) else np.nan

        for candidate_id in candidate_ids:
            rows.append(
                {
                    "candidate_id": candidate_id,
                    "candidate_gene_id": str(row.candidate_gene_id),
                    "description": (
                        "" if pd.isna(row.descriptions)
                        else str(row.descriptions)
                    ),
                    "gene_start_bp": gene_start,
                    "gene_end_bp": gene_end,
                    "gene_mid_bp": gene_mid,
                    "n_supporting_studies": int(row.n_supporting_studies),
                    "supporting_studies": (
                        "" if pd.isna(row.supporting_studies)
                        else str(row.supporting_studies)
                    ),
                }
            )

    return pd.DataFrame(rows)

def _best_snp_in_candidate(
    gwas: pd.DataFrame,
    chromosome_num: int,
    start_bp: int,
    end_bp: int,
) -> pd.Series | None:
    """Return the smallest-p SNP in a candidate region, irrespective of threshold."""
    sub = subset_region(
        gwas,
        chromosome_num,
        start_bp,
        end_bp,
    )

    if sub.empty:
        return None

    return sub.sort_values(
        "p_value"
    ).iloc[0]

def build_candidate_association_scores(
    candidates: pd.DataFrame,
    gwas_data: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Calculate reproducible association-strength summaries for every candidate.

    Each score is based on the smallest SNP p-value inside that candidate
    region for the indicated GWAS dataset.
    """
    rows = []

    for cand in candidates.itertuples(index=False):
        chrom = int(cand.chromosome_num)
        start_bp = int(cand.candidate_start_bp)
        end_bp = int(cand.candidate_end_bp)

        record = {
            "candidate_id": str(cand.candidate_id),
        }

        for key in [
            "raw_ai",
            "raw_visual",
            "boxcox_ai",
            "boxcox_visual",
        ]:
            best = _best_snp_in_candidate(
                gwas_data[key],
                chrom,
                start_bp,
                end_bp,
            )

            if best is None:
                record[f"{key}_min_p"] = np.nan
                record[f"{key}_best_bp"] = np.nan
                record[f"{key}_best_snp"] = ""
                record[f"{key}_score"] = np.nan
            else:
                p = float(best["p_value"])
                record[f"{key}_min_p"] = p
                record[f"{key}_best_bp"] = int(best["position_bp"])
                record[f"{key}_best_snp"] = str(best["snp"])
                record[f"{key}_score"] = -np.log10(
                    max(
                        p,
                        np.finfo(float).tiny,
                    )
                )

        score_values = [
            record.get(f"{key}_score", np.nan)
            for key in [
                "raw_ai",
                "raw_visual",
                "boxcox_ai",
                "boxcox_visual",
            ]
        ]

        if all(np.isfinite(score_values)):
            record["combined_four_gwas_score"] = float(
                np.sum(score_values)
            )
        else:
            record["combined_four_gwas_score"] = np.nan

        if (
            np.isfinite(record["raw_ai_best_bp"])
            and np.isfinite(record["raw_visual_best_bp"])
        ):
            record["raw_peak_distance_bp"] = int(
                abs(
                    record["raw_ai_best_bp"]
                    - record["raw_visual_best_bp"]
                )
            )
        else:
            record["raw_peak_distance_bp"] = np.nan

        rows.append(record)

    return pd.DataFrame(rows)

def rank_and_select_loci(candidates, literature, gwas_data):
    """Keep the two existing examples; select a compact, visible AI transition.

    Require the actual Step 09 transition and its opposite-phenotype Box-Cox
    counterpart leads to be visible, not just merged candidate support flags.
    Literature support is recorded but not required for the replacement.
    """
    transitions = pd.read_csv(TRANSITION_FILE)
    classification = pd.read_csv(CLASSIFICATION_FILE).set_index("locus_id", verify_integrity=True)
    scores = build_candidate_association_scores(candidates, gwas_data)
    merged = candidates.merge(scores, on="candidate_id", validate="one_to_one")
    keys = ["raw_ai", "raw_visual", "boxcox_ai", "boxcox_visual"]
    patterns = [(True, True, True, True), (True, False, True, True), (False, True, True, True)]
    classes = ["Stable shared", "Raw AI-only → Box-Cox shared", "Raw Visual-only → Box-Cox shared"]
    selected, audit = [], []
    for i, pattern in enumerate(patterns):
        pool = merged.loc[merged[keys].eq(pd.Series(dict(zip(keys, pattern)))).all(axis=1)]
        if i != 1:
            pool = pool.loc[pool.candidate_id.eq(("CAND_0053" if i == 0 else "CAND_0067"))]
        eligible = []
        for _, row in pool.iterrows():
            row = row.copy()
            row["figure_class"] = classes[i]
            chrom = int(row.chromosome_num)
            members = split_semicolon(row.member_locus_ids)
            if i == 0:
                source = min(keys[:2], key=lambda k: row[f"{k}_min_p"])
                anchors = [(str(row[f"{source}_best_snp"]), int(row[f"{source}_best_bp"]), float(row[f"{source}_min_p"]), "", [])]
            else:
                source = "raw_ai" if i == 1 else "raw_visual"
                role = "AI" if i == 1 else "Visual"
                hits = transitions.loc[transitions.raw_locus_id.isin(members) & transitions.phenotype_role.eq(role) & transitions.transition_class.eq("became_counterpart_supported")]
                anchors = []
                for t in hits.itertuples(index=False):
                    for bc_id in sorted(split_semicolon(t.transformed_counterpart_locus_ids) & members):
                        bc = classification.loc[bc_id]
                        for other_id in sorted(split_semicolon(bc.qualifying_counterpart_locus_ids) & members):
                            other = classification.loc[other_id]
                            anchors.append((str(t.raw_lead_snp), int(t.raw_lead_bp), float(t.raw_lead_p), str(t.raw_locus_id), [(bc_id, bc), (other_id, other)]))
            for snp, bp, raw_p, raw_id, bc_rows in anchors:
                low, high = max(0, bp-LOCAL_WINDOW_BP), bp+LOCAL_WINDOW_BP
                mins = {}
                for k in keys:
                    region = subset_region(gwas_data[k], chrom, low, high)
                    mins[k] = float(region.p_value.min()) if not region.empty else np.nan
                visible = all(np.isfinite(list(mins.values()))) and tuple(mins[k] <= BONFERRONI_P for k in keys) == pattern
                # The actual qualifying transformed lead markers must be in the window
                # and significant in their respective scans.
                for bc_id, bc in bc_rows:
                    k = "boxcox_ai" if bc.phenotype_role == "AI" else "boxcox_visual"
                    match = gwas_data[k].loc[gwas_data[k].snp.eq(str(bc.lead_snp))]
                    visible = visible and len(match)==1 and low <= int(bc.lead_bp) <= high and float(match.p_value.iloc[0]) <= BONFERRONI_P
                anchor = gwas_data[source].loc[gwas_data[source].snp.eq(snp)]
                visible = visible and len(anchor)==1 and int(anchor.position_bp.iloc[0])==bp and float(anchor.p_value.iloc[0]) <= BONFERRONI_P
                record = {"candidate_id": row.candidate_id, "figure_class": classes[i], "lead_snp": snp, "lead_position_bp": bp, "raw_locus_id": raw_id, "transformed_locus_ids": ";".join(x[0] for x in bc_rows), "eligible": bool(visible), **{f"window_{k}_min_p": v for k,v in mins.items()}}
                audit.append(record)
                if visible:
                    choice = row.copy()
                    for k,v in record.items(): choice[k] = v
                    choice["lead_p_raw"] = raw_p
                    choice["selection_rule"] = "Existing example, validated window" if i != 1 else "Smallest candidate width, then strongest raw AI lead; actual locus transition and all required peaks visible"
                    choice["n_literature_genes"] = int(literature.candidate_ids.map(lambda x: row.candidate_id in split_semicolon(x)).sum())
                    eligible.append(choice)
        if not eligible:
            pd.DataFrame(audit).to_csv(OUTDIR / "Figure_04_selection_audit.csv", index=False)
            raise ValueError(f"No visually validated candidate for {classes[i]}; inspect selection audit. No misleading plot generated.")
        ranked = pd.DataFrame(eligible).sort_values(["candidate_width_bp", "lead_p_raw", "candidate_id", "lead_snp", "transformed_locus_ids"])
        selected.append(ranked.iloc[0])
    pd.DataFrame(audit).to_csv(OUTDIR / "Figure_04_selection_audit.csv", index=False)
    return pd.DataFrame(selected).reset_index(drop=True)


def subset_region(
    gwas: pd.DataFrame,
    chromosome_num: int,
    start_bp: int,
    end_bp: int,
) -> pd.DataFrame:
    return gwas.loc[
        (
            gwas["chromosome_num"]
            == chromosome_num
        )
        & (
            gwas["position_bp"]
            >= start_bp
        )
        & (
            gwas["position_bp"]
            <= end_bp
        )
    ].copy()

def draw_region(ax, ai_df, visual_df, chosen, lead_snp, lead_bp,
                panel_letter, *, column_title="", show_ylabel=True):
    chromosome = int(chosen.chromosome_num)
    low = max(0, int(lead_bp) - LOCAL_WINDOW_BP)
    high = int(lead_bp) + LOCAL_WINDOW_BP
    ai_region = subset_region(ai_df, chromosome, low, high)
    vis_region = subset_region(visual_df, chromosome, low, high)

    ax.scatter(ai_region["position_bp"]/1e6, ai_region["neglog10p"],
               s=13, color=AI_COLOR, alpha=.69, linewidth=0, rasterized=True, zorder=2)
    ax.scatter(vis_region["position_bp"]/1e6, vis_region["neglog10p"],
               s=13, color=VISUAL_COLOR, alpha=.69, linewidth=0, rasterized=True, zorder=3)
    ax.axhline(-math.log10(BONFERRONI_P), color=TEXT_MID,
               linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    ax.axvline(lead_bp / 1e6, color=TEXT_DARK,
               linewidth=.9, linestyle=":", alpha=.72, zorder=4)

    for frame, colour, offset in ((ai_region,AI_COLOR,-MARKER_OFFSET_BP),
                                  (vis_region,VISUAL_COLOR,MARKER_OFFSET_BP)):
        exact = frame.loc[frame["snp"].astype(str).eq(str(lead_snp))]
        if not exact.empty:
            hit = exact.sort_values("p_value").iloc[0]
            ax.scatter((float(hit["position_bp"])+offset)/1e6,hit["neglog10p"],
                       s=68, marker="o", facecolor=colour, edgecolor=TEXT_DARK,
                       linewidth=.8, zorder=6)

    ax.set_xlim(low/1e6, high/1e6)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Genomic position (Mb)")
    if show_ylabel:
        ax.set_ylabel(r"$-\log_{10}(p)$")
    else:
        ax.set_ylabel("")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    if column_title:
        ax.set_title(column_title, fontsize=11, pad=9, color=TEXT_DARK)
    ax.grid(axis="y", color=GRID_COLOR, alpha=.55, linewidth=.6)
    ax.set_axisbelow(True)
    # Panel letters are kept close to their panels but outside the data area.
    ax.text(-.085, 1.055, panel_letter, transform=ax.transAxes,
            ha="left", va="top", fontsize=13, fontweight="bold",
            color=TEXT_DARK)


def plot_figure(selected, gwas_data):
    """Compact 3 × 2 panel grid with row headings in the inter-row whitespace."""
    # Use three plot rows to maintain consistent spacing.
    fig = plt.figure(figsize=(11.6, 10.2))
    gs = fig.add_gridspec(
        3, 2, hspace=0.85, wspace=0.23,
        left=0.088, right=0.985, top=0.845, bottom=0.075,
    )

    panel_letters = iter("ABCDEF")
    headings = {
        "Stable shared": "Shared in both representations",
        "Raw AI-only → Box-Cox shared": "AI support (raw) → both (Box–Cox)",
        "Raw Visual-only → Box-Cox shared": "Visual support (raw) → both (Box–Cox)",
    }

    for idx, locus in enumerate(selected.itertuples(index=False)):
        ax1 = fig.add_subplot(gs[idx, 0])
        ax2 = fig.add_subplot(gs[idx, 1])
        draw_region(
            ax1, gwas_data["raw_ai"], gwas_data["raw_visual"],
            locus, locus.lead_snp, locus.lead_position_bp,
            next(panel_letters),
            column_title="Untransformed" if idx == 0 else "",
            show_ylabel=True,
        )
        draw_region(
            ax2, gwas_data["boxcox_ai"], gwas_data["boxcox_visual"],
            locus, locus.lead_snp, locus.lead_position_bp,
            next(panel_letters),
            column_title="Box–Cox" if idx == 0 else "",
            show_ylabel=False,
        )

        # Matching y-axis scales help compare representation-dependent peaks.
        ymax = max(ax1.get_ylim()[1], ax2.get_ylim()[1])
        ax1.set_ylim(0, ymax)
        ax2.set_ylim(0, ymax)

        # Figure coordinates: heading is above the plots and outside the
        # preceding row's x-tick and x-axis-label region.
        label = headings.get(str(locus.figure_class), str(locus.figure_class))
        heading_y = ax1.get_position().y1 + 0.058
        fig.text(
            ax1.get_position().x0 + 0.010, heading_y,
            f"{label}  ·  {locus.candidate_id} ({int(locus.chromosome_num)}H)",
            ha="left", va="center", fontsize=10.0,
            fontweight="semibold", color=TEXT_DARK,
        )

    legend = [
        Line2D([0], [0], marker="o", linestyle="None",
               markerfacecolor=AI_COLOR, markeredgecolor=AI_COLOR,
               markersize=6, label="AI-derived"),
        Line2D([0], [0], marker="o", linestyle="None",
               markerfacecolor=VISUAL_COLOR, markeredgecolor=VISUAL_COLOR,
               markersize=6, label="Visual"),
        Line2D([0], [0], linestyle=(0, (4, 3)), color=TEXT_MID,
               lw=1.1, label="Bonferroni threshold"),
        Line2D([0], [0], linestyle=":", color=TEXT_DARK,
               lw=1.0, label="Selected lead SNP"),
    ]
    fig.legend(
        handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.985),
        ncol=4, frameon=False, fontsize=9.5,
        handletextpad=0.5, columnspacing=1.5,
    )
    return fig


def main():
    import argparse
    global GWAS_DIR, CANDIDATE_FILE, LITERATURE_FILE, BIM_FILE, GWAS_FILES, OUTDIR, BONFERRONI_P, MANIFEST_FILE, TRANSITION_FILE, CLASSIFICATION_FILE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=configured_path("results"))
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    base = args.results_dir.resolve()
    GWAS_DIR = base / "06_gwas/primary_grm_cross"
    GWAS_FILES = {k: GWAS_DIR / p.name for k,p in GWAS_FILES.items()}
    CANDIDATE_FILE = base / "09_overlap/candidate_regions_all.csv"
    LITERATURE_FILE = base / "12_literature_support/primary_candidate_genes_annotated_with_literature.csv"
    BIM_FILE = base / "04_final_genotypes/barley_population_morexV3.bim"
    MANIFEST_FILE = base / "07_gwas_qc/marker_mac_manifest.csv"
    TRANSITION_FILE = base / "09_overlap/phenotype_specific_transitions_raw_to_boxcox.csv"
    CLASSIFICATION_FILE = base / "09_overlap/ai_visual_locus_classification.csv"
    qc = pd.read_csv(base / "07_gwas_qc/gwas_qc_summary.csv")
    primary = qc.loc[qc.model.eq("primary_grm_cross")]
    if len(primary)!=4 or primary.bonferroni_threshold.nunique()!=1:
        raise ValueError("Inconsistent primary GWAS threshold")
    BONFERRONI_P = float(primary.bonferroni_threshold.iloc[0])
    OUTDIR = (args.output_dir or base / "15_figures/Figure_04_representative_loci_and_stability").resolve()
    OUTDIR.mkdir(parents=True,exist_ok=True)
    configure_matplotlib()
    required=[CANDIDATE_FILE,LITERATURE_FILE,BIM_FILE,MANIFEST_FILE,TRANSITION_FILE,CLASSIFICATION_FILE,*GWAS_FILES.values()]
    missing=[str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing input files:\n"+"\n".join(missing))
    bim=load_bim()
    gwas={key:read_gwas_file(path,bim) for key,path in GWAS_FILES.items()}
    candidates=load_candidate_regions()
    literature=load_literature_support()
    selected=rank_and_select_loci(candidates,literature,gwas)
    observed = tuple(selected["candidate_id"].astype(str))
    selected.to_csv(OUTDIR/"Figure_04_selected_loci.csv",index=False)
    print("Representative regions:",observed)
    regional_export=[]
    for locus in selected.itertuples(index=False):
        for key, data in gwas.items():
            part=subset_region(data,int(locus.chromosome_num),
                               max(0,int(locus.lead_position_bp)-LOCAL_WINDOW_BP),
                               int(locus.lead_position_bp)+LOCAL_WINDOW_BP)
            part["candidate_id"]=locus.candidate_id
            part["gwas_dataset"]=key
            regional_export.append(part)
    if regional_export:
        pd.concat(regional_export,ignore_index=True).to_csv(
            OUTDIR/"Figure_04_regional_gwas_data.csv",index=False
        )
    fig=plot_figure(selected,gwas)
    fig.savefig(OUTDIR/f"{OUT_BASENAME}.png",dpi=400,bbox_inches="tight")
    fig.savefig(OUTDIR/f"{OUT_BASENAME}.pdf",bbox_inches="tight")
    plt.close(fig)
    print("Saved:",OUTDIR/f"{OUT_BASENAME}.pdf")

if __name__ == "__main__":
    main()
