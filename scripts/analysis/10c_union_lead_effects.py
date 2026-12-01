#!/usr/bin/env python3
"""Evaluate SNP effects at the union of identified lead markers.

Inputs: Steps 04–09 prepared genotype, GWAS, and locus files.
Outputs: results/10c_union_lead_effects/ (same-marker effect outputs).
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = SCRIPT_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from pipeline_utils import (
    configured_path,  # noqa: E402
    REPO_ROOT,
    ensure_dir,
    get_config_value,
    load_config,
    print_path,
    print_step_header,
    require_file,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        default="results/10c_union_lead_effects",
    )
    return parser.parse_args()


def normalize_chromosome(value: Any) -> str:
    text = str(value).strip()
    digits = "".join(ch for ch in text if ch.isdigit())
    return str(int(digits)) if digits else text


def phenotype_metadata(config: dict[str, Any]) -> dict[str, dict[str, str]]:
    return {
        "raw": {
            "ai": str(get_config_value(config, "phenotypes.ai.output_name_raw")),
            "visual": str(get_config_value(config, "phenotypes.visual.output_name_raw")),
            "comparison_id": "AI_vs_VIS_raw",
        },
        "boxcox": {
            "ai": str(get_config_value(config, "phenotypes.ai.output_name_boxcox")),
            "visual": str(get_config_value(config, "phenotypes.visual.output_name_boxcox")),
            "comparison_id": "AI_vs_VIS_boxcox",
        },
    }


def decode(values: np.ndarray) -> list[str]:
    return [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in values]


def load_manifest(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, low_memory=False)
    required = {"snp_id", "CHR", "POS"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Marker manifest missing columns: {sorted(missing)}")
    frame = frame.copy()
    frame["snp_id"] = frame["snp_id"].astype(str).str.strip()
    frame["chromosome"] = frame["CHR"].map(normalize_chromosome)
    frame["position_bp"] = pd.to_numeric(frame["POS"], errors="raise").astype(np.int64)
    if frame["snp_id"].duplicated().any():
        raise ValueError("Duplicate SNP IDs in marker manifest.")
    return frame.reset_index(drop=True)


def load_gwas_exact(path: Path, manifest: pd.DataFrame, label: str) -> pd.DataFrame:
    gwas = pd.read_csv(path, low_memory=False)
    required = {"CHR", "POS", "p_value", "effect_size", "SE"}
    missing = required - set(gwas.columns)
    if missing:
        raise ValueError(f"{path.name} missing columns: {sorted(missing)}")
    if len(gwas) != len(manifest):
        raise RuntimeError(f"{path.name}: marker count differs from Step-07 manifest.")
    g_chr = gwas["CHR"].map(normalize_chromosome).to_numpy()
    g_pos = pd.to_numeric(gwas["POS"], errors="raise").astype(np.int64).to_numpy()
    if not np.array_equal(g_chr, manifest["chromosome"].to_numpy()):
        raise RuntimeError(f"{path.name}: chromosome row order mismatch.")
    if not np.array_equal(g_pos, manifest["position_bp"].to_numpy()):
        raise RuntimeError(f"{path.name}: position row order mismatch.")

    return pd.DataFrame(
        {
            "snp_id": manifest["snp_id"].to_numpy(),
            f"p_{label}": pd.to_numeric(gwas["p_value"], errors="raise").to_numpy(float),
            f"beta_{label}": pd.to_numeric(gwas["effect_size"], errors="raise").to_numpy(float),
            f"se_{label}": pd.to_numeric(gwas["SE"], errors="raise").to_numpy(float),
        }
    )


def load_all_gwas(manifest: pd.DataFrame, gwas_dir: Path, meta: dict[str, dict[str, str]]) -> pd.DataFrame:
    out = manifest.copy()
    for rep, info in meta.items():
        for role in ("ai", "visual"):
            exact = load_gwas_exact(
                require_file(gwas_dir / f"p_values_{info[role]}.csv", label=f"{rep} {role} GWAS"),
                manifest,
                f"{rep}_{role}",
            )
            out = out.merge(exact, on="snp_id", how="left", validate="one_to_one")
    return out


def load_phenotypes_and_sds(
    path: Path,
    meta: dict[str, dict[str, str]],
) -> tuple[list[str], dict[str, float]]:
    frame = pd.read_csv(path, low_memory=False)
    if "sample_id" not in frame.columns:
        raise ValueError("Phenotype table missing sample_id.")
    required_pheno = [info[role] for info in meta.values() for role in ("ai", "visual")]
    complete = frame.dropna(subset=required_pheno).copy()
    complete["sample_id"] = complete["sample_id"].astype(str).str.strip()
    if complete["sample_id"].duplicated().any():
        raise ValueError("Phenotype table contains duplicate complete-case sample IDs.")
    result: dict[str, float] = {}
    for rep, info in meta.items():
        for role in ("ai", "visual"):
            col = info[role]
            if col not in frame:
                raise ValueError(f"Phenotype table missing {col}.")
            values = pd.to_numeric(complete[col], errors="coerce").dropna()
            sd = float(values.std(ddof=1))
            if not np.isfinite(sd) or sd <= 0:
                raise ValueError(f"Invalid phenotype SD for {col}: {sd}")
            result[f"{rep}_{role}"] = sd
    return complete["sample_id"].tolist(), result


def load_genotype_sds(
    h5_path: Path,
    wanted_snps: set[str],
    analysis_sample_ids: list[str],
) -> dict[str, float]:
    with h5py.File(h5_path, "r") as h5:
        if "sample_ids" not in h5 or "true_snp_ids" not in h5 or "snps" not in h5:
            raise KeyError("Canonical H5 lacks sample_ids, true_snp_ids or snps.")
        h5_samples = decode(h5["sample_ids"][:])
        ids = decode(h5["true_snp_ids"][:])
        matrix = h5["snps"][:]
    lookup = {s: i for i, s in enumerate(ids)}
    sample_lookup = {s: i for i, s in enumerate(h5_samples)}
    missing = sorted(wanted_snps - set(lookup))
    if missing:
        raise RuntimeError(f"Lead SNPs missing from canonical H5: {missing[:20]}")
    missing_samples = [s for s in analysis_sample_ids if s not in sample_lookup]
    if missing_samples:
        raise RuntimeError(f"Analysis samples missing from canonical H5: {missing_samples[:20]}")
    sample_idx = np.array([sample_lookup[s] for s in analysis_sample_ids], dtype=int)
    result = {}
    for snp in wanted_snps:
        values = matrix[sample_idx, lookup[snp]].astype(float)
        sd = float(np.nanstd(values, ddof=1))
        if not np.isfinite(sd) or sd <= 0:
            raise ValueError(f"Invalid genotype SD for {snp}: {sd}")
        result[snp] = sd
    return result


def load_bonferroni(path: Path, meta: dict[str, dict[str, str]]) -> dict[str, float]:
    qc = pd.read_csv(path, low_memory=False)
    required = {"model", "phenotype", "bonferroni_threshold"}
    missing = required - set(qc.columns)
    if missing:
        raise ValueError(f"GWAS QC summary missing: {sorted(missing)}")
    out = {}
    for rep, info in meta.items():
        for role in ("ai", "visual"):
            rows = qc.loc[
                qc["model"].astype(str).eq("primary_grm_cross")
                & qc["phenotype"].astype(str).eq(info[role])
            ]
            if len(rows) != 1:
                raise RuntimeError(f"Could not resolve Bonferroni threshold for {rep}/{role}.")
            out[f"{rep}_{role}"] = float(rows.iloc[0]["bonferroni_threshold"])
    return out


def coerce_bool_series(series: pd.Series, *, label: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)

    mapped = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({
            "true": True,
            "false": False,
            "1": True,
            "0": False,
        })
    )
    if mapped.isna().any():
        bad = sorted(series.loc[mapped.isna()].astype(str).unique().tolist())
        raise ValueError(f"Could not parse boolean column {label}: {bad[:10]}")
    return mapped.astype(bool)


def load_locus_classes(
    loci_file: Path,
    classification_file: Path,
    meta: dict[str, dict[str, str]],
) -> pd.DataFrame:
    loci = pd.read_csv(loci_file, low_memory=False)
    required_loci = {
        "phenotype",
        "representation",
        "locus_id",
        "lead_snp",
        "chromosome",
        "lead_bp",
    }
    missing = required_loci - set(loci.columns)
    if missing:
        raise ValueError(f"Step-08 all_loci.csv missing: {sorted(missing)}")

    classes = pd.read_csv(classification_file, low_memory=False)
    required_classes = {
        "comparison_id",
        "representation",
        "phenotype_role",
        "locus_id",
        "counterpart_class",
        "has_qualifying_counterpart",
        "n_qualifying_counterparts",
        "is_one_to_one_matched",
        "is_phenotype_specific",
    }
    missing = required_classes - set(classes.columns)
    if missing:
        raise ValueError(
            f"Step-09 AI/Visual locus classification missing: {sorted(missing)}"
        )

    for boolean_column in (
        "has_qualifying_counterpart",
        "is_one_to_one_matched",
        "is_phenotype_specific",
    ):
        classes[boolean_column] = coerce_bool_series(
            classes[boolean_column],
            label=boolean_column,
        )

    if classes["locus_id"].astype(str).duplicated().any():
        dup = classes.loc[
            classes["locus_id"].astype(str).duplicated(keep=False),
            "locus_id",
        ].astype(str).unique().tolist()
        raise RuntimeError(
            "Step-09 AI/Visual classification contains duplicate locus IDs: "
            f"{dup[:20]}"
        )

    pieces = []
    for rep, info in meta.items():
        comparison_id = str(info["comparison_id"])
        cls_rep = classes.loc[
            classes["comparison_id"].astype(str).eq(comparison_id)
        ].copy()

        for role, source_label in (("ai", "AI"), ("visual", "Visual")):
            subset = loci.loc[
                loci["phenotype"].astype(str).eq(info[role])
            ].copy()
            subset["locus_id"] = subset["locus_id"].astype(str)

            cls_role = cls_rep.loc[
                cls_rep["phenotype_role"].astype(str).eq(source_label)
            ].copy()
            cls_role["locus_id"] = cls_role["locus_id"].astype(str)

            if set(subset["locus_id"]) != set(cls_role["locus_id"]):
                missing_class = sorted(set(subset["locus_id"]) - set(cls_role["locus_id"]))
                extra_class = sorted(set(cls_role["locus_id"]) - set(subset["locus_id"]))
                raise RuntimeError(
                    f"Step-09 classification does not exactly cover {rep}/{source_label} loci. "
                    f"Missing={missing_class[:10]}; extra={extra_class[:10]}"
                )

            keep = [
                "locus_id",
                "counterpart_class",
                "has_qualifying_counterpart",
                "n_qualifying_counterparts",
                "qualifying_counterpart_locus_ids",
                "is_one_to_one_matched",
                "one_to_one_partner_locus_id",
                "is_phenotype_specific",
            ]
            subset = subset.merge(
                cls_role[keep],
                on="locus_id",
                how="left",
                validate="one_to_one",
            )
            subset["representation_norm"] = rep
            subset["lead_source"] = source_label

            def manuscript_class(value: str) -> str:
                value = str(value)
                if value == "one_to_one_matched":
                    return "shared_one_to_one"
                if value == "additional_counterpart_supported":
                    return "counterpart_supported_additional"
                if value == "phenotype_specific":
                    return f"{source_label}_specific"
                raise ValueError(
                    f"Unexpected Step-09 counterpart_class for {rep}/{source_label}: {value}"
                )

            subset["locus_class"] = subset["counterpart_class"].map(manuscript_class)
            pieces.append(subset)

    out = pd.concat(pieces, ignore_index=True)
    out["lead_snp"] = out["lead_snp"].astype(str).str.strip()

    # Verify that phenotype-specific loci have no qualifying counterpart.
    bad = out.loc[
        out["locus_class"].isin(["AI_specific", "Visual_specific"])
        & out["has_qualifying_counterpart"].astype(bool)
    ]
    if not bad.empty:
        raise RuntimeError(
            "Phenotype-specific classification invariant failed: at least one "
            "specific locus still has a qualifying counterpart."
        )

    return out


def strength_percentile(p_all: pd.Series) -> pd.Series:
    # 100 = strongest/smallest p-value, 0 = weakest.
    ranks = pd.to_numeric(p_all, errors="raise").rank(method="average", ascending=True)
    n = len(ranks)
    if n <= 1:
        return pd.Series(100.0, index=p_all.index)
    return 100.0 * (1.0 - (ranks - 1.0) / (n - 1.0))


def sign_concordant(a: float, b: float) -> bool | pd._libs.missing.NAType:
    if not np.isfinite(a) or not np.isfinite(b) or a == 0 or b == 0:
        return pd.NA
    return bool(np.sign(a) == np.sign(b))


def build_long(
    loci: pd.DataFrame,
    gwas: pd.DataFrame,
    genotype_sd: dict[str, float],
    phenotype_sd: dict[str, float],
    bonf: dict[str, float],
) -> pd.DataFrame:
    g = gwas.set_index("snp_id", drop=False)
    rows = []
    for locus in loci.itertuples(index=False):
        rep = str(locus.representation_norm)
        source = str(locus.lead_source)
        other = "visual" if source == "AI" else "ai"
        discovery = "ai" if source == "AI" else "visual"
        snp = str(locus.lead_snp)
        marker = g.loc[snp]

        beta_ai = float(marker[f"beta_{rep}_ai"])
        beta_vis = float(marker[f"beta_{rep}_visual"])
        p_ai = float(marker[f"p_{rep}_ai"])
        p_vis = float(marker[f"p_{rep}_visual"])
        sdg = genotype_sd[snp]
        bstd_ai = beta_ai * sdg / phenotype_sd[f"{rep}_ai"]
        bstd_vis = beta_vis * sdg / phenotype_sd[f"{rep}_visual"]
        p_discovery = p_ai if discovery == "ai" else p_vis
        p_other = p_vis if other == "visual" else p_ai
        bonf_other = bonf[f"{rep}_{other}"]
        tiny = np.nextafter(0.0, 1.0)
        margin = -math.log10(max(p_other, tiny)) - (-math.log10(bonf_other))

        rows.append(
            {
                "representation": rep,
                "lead_source": source,
                "locus_id": str(locus.locus_id),
                "locus_class": str(locus.locus_class),
                "counterpart_class": str(locus.counterpart_class),
                "has_qualifying_counterpart": bool(locus.has_qualifying_counterpart),
                "n_qualifying_counterparts": int(locus.n_qualifying_counterparts),
                "qualifying_counterpart_locus_ids": str(locus.qualifying_counterpart_locus_ids),
                "is_one_to_one_matched": bool(locus.is_one_to_one_matched),
                "one_to_one_partner_locus_id": str(locus.one_to_one_partner_locus_id),
                "lead_snp": snp,
                "chromosome": str(marker["chromosome"]),
                "position_bp": int(marker["position_bp"]),
                "genotype_sd": sdg,
                "p_ai": p_ai,
                "p_visual": p_vis,
                "beta_ai": beta_ai,
                "beta_visual": beta_vis,
                "beta_std_ai": bstd_ai,
                "beta_std_visual": bstd_vis,
                "direction_concordant": sign_concordant(beta_ai, beta_vis),
                "significant_ai": p_ai <= bonf[f"{rep}_ai"],
                "significant_visual": p_vis <= bonf[f"{rep}_visual"],
                "p_discovery": p_discovery,
                "p_other": p_other,
                "other_bonferroni_threshold": bonf_other,
                "other_neglog10p_minus_bonferroni": margin,
                "other_is_bonferroni_significant": p_other <= bonf_other,
                "other_p_lt_0_05": p_other < 0.05,
                "other_p_lt_0_001": p_other < 0.001,
            }
        )
    out = pd.DataFrame(rows)

    # Calculate rank percentiles across all GWAS markers.
    for rep in ("raw", "boxcox"):
        for role, label in (("ai", "AI"), ("visual", "Visual")):
            percentiles = strength_percentile(gwas[f"p_{rep}_{role}"])
            pmap = dict(zip(gwas["snp_id"], percentiles))
            mask = out["representation"].eq(rep)
            if role == "ai":
                out.loc[mask, "ai_association_strength_percentile"] = out.loc[mask, "lead_snp"].map(pmap)
            else:
                out.loc[mask, "visual_association_strength_percentile"] = out.loc[mask, "lead_snp"].map(pmap)

    out["other_association_strength_percentile"] = np.where(
        out["lead_source"].eq("AI"),
        out["visual_association_strength_percentile"],
        out["ai_association_strength_percentile"],
    )
    return out


def build_unique(long: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (rep, snp), group in long.groupby(["representation", "lead_snp"], sort=True):
        sources = set(group["lead_source"].astype(str))
        classes = set(group["locus_class"].astype(str))
        if sources == {"AI", "Visual"}:
            selection_class = "exact_shared_lead"
        elif sources == {"AI"}:
            if classes == {"shared_one_to_one"}:
                selection_class = "AI_one_to_one_matched_lead"
            elif classes == {"counterpart_supported_additional"}:
                selection_class = "AI_additional_counterpart_supported_lead"
            elif classes == {"AI_specific"}:
                selection_class = "AI_specific_lead"
            else:
                selection_class = "AI_mixed_or_unexpected"
        elif sources == {"Visual"}:
            if classes == {"shared_one_to_one"}:
                selection_class = "Visual_one_to_one_matched_lead"
            elif classes == {"counterpart_supported_additional"}:
                selection_class = "Visual_additional_counterpart_supported_lead"
            elif classes == {"Visual_specific"}:
                selection_class = "Visual_specific_lead"
            else:
                selection_class = "Visual_mixed_or_unexpected"
        else:
            selection_class = "mixed_or_unexpected"

        first = group.iloc[0]
        rows.append(
            {
                "representation": rep,
                "lead_snp": snp,
                "selection_class": selection_class,
                "selected_as_ai_lead": "AI" in sources,
                "selected_as_visual_lead": "Visual" in sources,
                "source_locus_ids": ";".join(sorted(set(group["locus_id"].astype(str)))),
                "source_locus_classes": ";".join(sorted(classes)),
                "chromosome": first["chromosome"],
                "position_bp": int(first["position_bp"]),
                "p_ai": float(first["p_ai"]),
                "p_visual": float(first["p_visual"]),
                "beta_ai": float(first["beta_ai"]),
                "beta_visual": float(first["beta_visual"]),
                "beta_std_ai": float(first["beta_std_ai"]),
                "beta_std_visual": float(first["beta_std_visual"]),
                "direction_concordant": first["direction_concordant"],
                "significant_ai": bool(first["significant_ai"]),
                "significant_visual": bool(first["significant_visual"]),
                "ai_association_strength_percentile": float(first["ai_association_strength_percentile"]),
                "visual_association_strength_percentile": float(first["visual_association_strength_percentile"]),
            }
        )
    return pd.DataFrame(rows)


def summarize_specific(long: pd.DataFrame) -> pd.DataFrame:
    subset = long.loc[long["locus_class"].isin(["AI_specific", "Visual_specific"])].copy()
    rows = []
    for (rep, cls), group in subset.groupby(["representation", "locus_class"], sort=True):
        concord = group["direction_concordant"].dropna().astype(bool)
        rows.append(
            {
                "representation": rep,
                "locus_class": cls,
                "n_leads": len(group),
                "n_direction_testable": len(concord),
                "n_same_direction": int(concord.sum()),
                "same_direction_fraction": float(concord.mean()) if len(concord) else np.nan,
                "n_other_p_lt_0_05": int(group["other_p_lt_0_05"].sum()),
                "fraction_other_p_lt_0_05": float(group["other_p_lt_0_05"].mean()),
                "n_other_p_lt_0_001": int(group["other_p_lt_0_001"].sum()),
                "fraction_other_p_lt_0_001": float(group["other_p_lt_0_001"].mean()),
                "n_other_bonferroni": int(group["other_is_bonferroni_significant"].sum()),
                "median_other_strength_percentile": float(group["other_association_strength_percentile"].median()),
                "median_other_neglog10p_minus_bonferroni": float(group["other_neglog10p_minus_bonferroni"].median()),
            }
        )
    return pd.DataFrame(rows)


def summarize_unique(unique: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (rep, cls), group in unique.groupby(["representation", "selection_class"], sort=True):
        concord = group["direction_concordant"].dropna().astype(bool)
        pr = stats.pearsonr(group["beta_std_ai"], group["beta_std_visual"]).statistic if len(group) >= 3 else np.nan
        sr = stats.spearmanr(group["beta_std_ai"], group["beta_std_visual"]).statistic if len(group) >= 3 else np.nan
        rows.append(
            {
                "representation": rep,
                "selection_class": cls,
                "n_unique_leads": len(group),
                "same_direction_fraction": float(concord.mean()) if len(concord) else np.nan,
                "pearson_standardized_effects": float(pr) if np.isfinite(pr) else np.nan,
                "spearman_standardized_effects": float(sr) if np.isfinite(sr) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def plot_pvalues(unique: pd.DataFrame, rep: str, bonf: dict[str, float], outdir: Path, dpi: int) -> None:
    data = unique.loc[unique["representation"].eq(rep)].copy()
    tiny = np.nextafter(0.0, 1.0)
    data["x"] = -np.log10(np.clip(data["p_ai"].astype(float), tiny, 1.0))
    data["y"] = -np.log10(np.clip(data["p_visual"].astype(float), tiny, 1.0))
    fig, ax = plt.subplots(figsize=(6.5, 5.8))
    for cls, group in data.groupby("selection_class", sort=True):
        ax.scatter(group["x"], group["y"], s=34, alpha=0.75, label=cls.replace("_", " "))
    ax.axvline(-math.log10(bonf[f"{rep}_ai"]), linestyle="--", linewidth=0.9)
    ax.axhline(-math.log10(bonf[f"{rep}_visual"]), linestyle="--", linewidth=0.9)
    ax.set_xlabel("AI median −log10(p)")
    ax.set_ylabel("Visual midpoint −log10(p)")
    ax.set_title(("Raw" if rep == "raw" else "Box-Cox") + ": union lead SNP evidence")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(outdir / f"{rep}_union_pvalue_scatter.png", dpi=dpi, bbox_inches="tight")
    fig.savefig(outdir / f"{rep}_union_pvalue_scatter.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_effects(unique: pd.DataFrame, rep: str, outdir: Path, dpi: int) -> None:
    data = unique.loc[unique["representation"].eq(rep)].copy()
    lim = max(0.05, float(np.nanmax(np.abs(data[["beta_std_ai", "beta_std_visual"]].to_numpy()))) * 1.05)
    fig, ax = plt.subplots(figsize=(6.3, 5.8))
    for cls, group in data.groupby("selection_class", sort=True):
        ax.scatter(group["beta_std_ai"], group["beta_std_visual"], s=34, alpha=0.75, label=cls.replace("_", " "))
    ax.axhline(0, linewidth=0.8, alpha=0.5)
    ax.axvline(0, linewidth=0.8, alpha=0.5)
    ax.plot([-lim, lim], [-lim, lim], linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("AI standardized SNP effect")
    ax.set_ylabel("Visual standardized SNP effect")
    ax.set_title(("Raw" if rep == "raw" else "Box-Cox") + ": union lead SNP effects")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(outdir / f"{rep}_union_effect_scatter.png", dpi=dpi, bbox_inches="tight")
    fig.savefig(outdir / f"{rep}_union_effect_scatter.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    config = load_config()
    meta = phenotype_metadata(config)
    outdir = ensure_dir((REPO_ROOT / args.output_dir).resolve())
    additive = configured_path('results')

    manifest_file = require_file(additive / "07_gwas_qc" / "marker_mac_manifest.csv", label="Step-07 marker manifest")
    qc_file = require_file(additive / "07_gwas_qc" / "gwas_qc_summary.csv", label="Step-07 GWAS QC summary")
    loci_file = require_file(additive / "08_loci" / "all_loci.csv", label="Step-08 all loci")
    classification_file = require_file(
        additive / "09_overlap" / "ai_visual_locus_classification.csv",
        label="Step-09 AI/Visual locus classification",
    )
    phenotype_file = require_file(additive / "05_analysis_inputs" / "phenotypes_2025.csv", label="Step-05 phenotypes")
    h5_file = require_file(additive / "04_final_genotypes" / "barley_population_morexV3.h5", label="Canonical H5")
    gwas_dir = additive / "06_gwas" / "primary_grm_cross"
    if not gwas_dir.is_dir():
        raise FileNotFoundError(gwas_dir)

    print_step_header("STEP 10c — UNION LEAD-SNP EFFECTS")
    print_path("Step-08 loci:", loci_file)
    print_path("Step-09 counterpart classes:", classification_file)
    print_path("GWAS directory:", gwas_dir)
    print_path("Output directory:", outdir)

    manifest = load_manifest(manifest_file)
    gwas = load_all_gwas(manifest, gwas_dir, meta)
    loci = load_locus_classes(loci_file, classification_file, meta)
    wanted = set(loci["lead_snp"].astype(str))
    analysis_sample_ids, phenotype_sd = load_phenotypes_and_sds(phenotype_file, meta)
    genotype_sd = load_genotype_sds(h5_file, wanted, analysis_sample_ids)
    bonf = load_bonferroni(qc_file, meta)

    long = build_long(loci, gwas, genotype_sd, phenotype_sd, bonf)
    unique = build_unique(long)
    specific_summary = summarize_specific(long)
    class_summary = summarize_unique(unique)

    long.to_csv(outdir / "union_lead_effects_long.csv", index=False)
    unique.to_csv(outdir / "union_lead_effects_unique.csv", index=False)
    specific_summary.to_csv(outdir / "phenotype_specific_lead_summary.csv", index=False)
    class_summary.to_csv(outdir / "union_lead_summary_by_class.csv", index=False)

    dpi = int(config.get("gwas_qc", {}).get("plot_dpi", 300))
    for rep in ("raw", "boxcox"):
        plot_pvalues(unique, rep, bonf, outdir, dpi)
        plot_effects(unique, rep, outdir, dpi)

    lines = [
        "STEP 10c — UNION LEAD-SNP EFFECTS",
        f"step08_locus_rows={len(loci)}",
        f"unique_union_leads_raw={unique.loc[unique['representation'].eq('raw'), 'lead_snp'].nunique()}",
        f"unique_union_leads_boxcox={unique.loc[unique['representation'].eq('boxcox'), 'lead_snp'].nunique()}",
        "",
        "PHENOTYPE-SPECIFIC LEADS",
        specific_summary.to_string(index=False),
        "",
        "ALL UNION LEAD CLASSES",
        class_summary.to_string(index=False),
        "",
        "Phenotype-specific means zero qualifying Step-09 cross-phenotype counterpart; loci merely unmatched in the one-to-one solution are not called specific.",
        "No formal beta-difference heterogeneity p-value is reported because AI and Visual effect estimates are correlated (same RILs).",
    ]
    (outdir / "10c_union_lead_effects.log").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\nPhenotype-specific lead summary")
    print(specific_summary.to_string(index=False))
    print("\nUnion lead summary")
    print(class_summary.to_string(index=False))
    print("\nDONE")


if __name__ == "__main__":
    main()
