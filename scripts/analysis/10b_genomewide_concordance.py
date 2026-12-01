#!/usr/bin/env python3
"""Quantify genome-wide signed association agreement and rank overlap.

Inputs: Steps 04–07 genotype, phenotype and GWAS outputs.
Outputs: results/10b_genomewide_concordance/ (permutation results).
"""
from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# Stabilize numerical near-ties by rounding temporary Spearman rank inputs only.
# GWAS effects, SE, p-values and signed z retain full precision.
SIGNED_Z_RANK_DECIMALS = 8
ASSOCIATION_STRENGTH_RANK_DECIMALS = 6  # For -log10(p), not raw p-values.

SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = SCRIPT_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from pipeline_utils import (
    configured_path,
    REPO_ROOT,
    ensure_dir,
    get_config_value,
    load_config,
    print_path,
    print_step_header,
    require_file,
)


def optional_config_value(config: dict[str, Any], key: str, default: Any) -> Any:
    current: Any = config
    for part in key.split("."):
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return default if current is None else current


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--top-fractions",
        default="0.01,0.02,0.05,0.10,0.20",
        help="Comma-separated top-association fractions used for enrichment.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/10b_genomewide_concordance",
    )
    return parser.parse_args()


def phenotype_metadata(config: dict[str, Any]) -> dict[str, dict[str, str]]:
    return {
        "raw": {
            "ai": str(get_config_value(config, "phenotypes.ai.output_name_raw")),
            "visual": str(get_config_value(config, "phenotypes.visual.output_name_raw")),
        },
        "boxcox": {
            "ai": str(get_config_value(config, "phenotypes.ai.output_name_boxcox")),
            "visual": str(get_config_value(config, "phenotypes.visual.output_name_boxcox")),
        },
    }


def normalize_chromosome(value: Any) -> str:
    text = str(value).strip()
    digits = "".join(ch for ch in text if ch.isdigit())
    return str(int(digits)) if digits else text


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
        raise ValueError("Marker manifest contains duplicate SNP IDs.")
    return frame.reset_index(drop=True)


def load_gwas_exact(path: Path, manifest: pd.DataFrame, label: str) -> pd.DataFrame:
    gwas = pd.read_csv(path, low_memory=False)
    required = {"CHR", "POS", "p_value", "effect_size", "SE"}
    missing = required - set(gwas.columns)
    if missing:
        raise ValueError(f"{path.name} missing columns: {sorted(missing)}")
    if len(gwas) != len(manifest):
        raise RuntimeError(
            f"{path.name}: {len(gwas)} rows, expected {len(manifest)} from marker manifest."
        )

    g_chr = gwas["CHR"].map(normalize_chromosome).to_numpy()
    g_pos = pd.to_numeric(gwas["POS"], errors="raise").astype(np.int64).to_numpy()
    if not np.array_equal(g_chr, manifest["chromosome"].to_numpy()):
        raise RuntimeError(f"{path.name}: chromosome order differs from marker manifest.")
    if not np.array_equal(g_pos, manifest["position_bp"].to_numpy()):
        raise RuntimeError(f"{path.name}: position order differs from marker manifest.")

    p = pd.to_numeric(gwas["p_value"], errors="coerce").to_numpy(float)
    beta = pd.to_numeric(gwas["effect_size"], errors="coerce").to_numpy(float)
    se = pd.to_numeric(gwas["SE"], errors="coerce").to_numpy(float)

    # Rank and enrichment analyses require valid p-values for all SNPs.
    # Missing effects or SE values are tracked separately.
    if np.any(~np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError(f"{path.name}: invalid p-values.")

    # Signed z requires finite beta and finite positive SE.
    # Invalid z values remain NaN without excluding SNPs from p-value analyses.
    valid_z = np.isfinite(beta) & np.isfinite(se) & (se > 0)
    z = np.full(len(gwas), np.nan, dtype=float)
    z[valid_z] = beta[valid_z] / se[valid_z]

    print(
        f"  {label}: valid p={len(p)}/{len(p)}; "
        f"valid beta/SE z={int(valid_z.sum())}/{len(p)}; "
        f"missing/nonfinite beta={int((~np.isfinite(beta)).sum())}; "
        f"missing/nonfinite SE={int((~np.isfinite(se)).sum())}; "
        f"nonpositive SE={int((np.isfinite(se) & (se <= 0)).sum())}"
    )

    return pd.DataFrame(
        {
            "snp_id": manifest["snp_id"].to_numpy(),
            f"p_{label}": p,
            f"beta_{label}": beta,
            f"se_{label}": se,
            f"z_{label}": z,
            f"z_valid_{label}": valid_z,
        }
    )


def run_plink_pruning(
    *,
    config: dict[str, Any],
    bfile: Path,
    sample_ids: list[str],
    outdir: Path,
) -> list[str]:
    plink = str(get_config_value(config, "tools.plink_executable"))
    window = int(get_config_value(config, "genotype_qc.ld_pruning.window_snps"))
    step = int(get_config_value(config, "genotype_qc.ld_pruning.step_snps"))
    r2 = float(get_config_value(config, "genotype_qc.ld_pruning.r2"))

    temp = outdir / "ld_pruning"
    if temp.exists():
        shutil.rmtree(temp)
    temp.mkdir(parents=True, exist_ok=True)

    keep_file = temp / "analysis_samples.keep"
    with keep_file.open("w", encoding="utf-8") as handle:
        for sid in sample_ids:
            handle.write(f"{sid}\t{sid}\n")

    prefix = temp / "genomewide_concordance"
    command = [
        plink,
        "--bfile", str(bfile),
        "--keep", str(keep_file),
        "--indep-pairwise", str(window), str(step), str(r2),
        "--out", str(prefix),
    ]
    completed = subprocess.run(command, capture_output=True, text=True)
    (outdir / "10b_plink_pruning.log").write_text(
        "COMMAND\n" + " ".join(command) + "\n\nSTDOUT\n" + completed.stdout
        + "\n\nSTDERR\n" + completed.stderr + "\n",
        encoding="utf-8",
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr or completed.stdout)

    prune_file = require_file(Path(str(prefix) + ".prune.in"), label="PLINK prune.in")
    snps = [line.strip() for line in prune_file.read_text().splitlines() if line.strip()]
    if len(snps) < 20:
        raise RuntimeError(f"Only {len(snps)} LD-pruned SNPs remained; refusing analysis.")
    return snps


def corr(
    x: np.ndarray, y: np.ndarray, method: str, *, rank_decimals: int | None = None
) -> float:
    """Pairwise-finite correlation; optional near-tie rounding for Spearman only."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    if int(valid.sum()) < 3:
        return float("nan")
    xv = x[valid]
    yv = y[valid]
    if method == "pearson":
        return float(stats.pearsonr(xv, yv).statistic)
    if method == "spearman":
        if rank_decimals is not None:
            xv = np.round(xv, decimals=rank_decimals)
            yv = np.round(yv, decimals=rank_decimals)
        return float(stats.spearmanr(xv, yv).statistic)
    raise ValueError(method)


def pairwise_finite_n(x: np.ndarray, y: np.ndarray) -> int:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return int((np.isfinite(x) & np.isfinite(y)).sum())


def association_strength(p: np.ndarray) -> np.ndarray:
    tiny = np.nextafter(0.0, 1.0)
    return -np.log10(np.clip(p, tiny, 1.0))


def top_overlap(p_ai: np.ndarray, p_visual: np.ndarray, fraction: float) -> dict[str, float]:
    n = len(p_ai)
    k = max(1, int(math.ceil(n * fraction)))
    ai_idx = set(np.argsort(p_ai, kind="stable")[:k].tolist())
    vis_idx = set(np.argsort(p_visual, kind="stable")[:k].tolist())
    observed = len(ai_idx & vis_idx)
    expected = (k * k) / n
    return {
        "fraction": fraction,
        "n_markers": n,
        "top_k": k,
        "observed_overlap": observed,
        "expected_overlap_independence": expected,
        "fold_enrichment_vs_independence": observed / expected if expected > 0 else np.nan,
        "jaccard_top_sets": observed / (2 * k - observed) if (2 * k - observed) else np.nan,
    }


def chromosome_groups(table: pd.DataFrame) -> list[np.ndarray]:
    groups = []
    for _, subset in table.groupby("chromosome", sort=False):
        idx = subset.index.to_numpy(dtype=int)
        if len(idx) > 0:
            groups.append(idx)
    return groups


def shifted_visual_arrays(
    z: np.ndarray,
    p: np.ndarray,
    groups: list[np.ndarray],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    z_out = z.copy()
    p_out = p.copy()
    for idx in groups:
        if len(idx) <= 1:
            continue
        shift = int(rng.integers(0, len(idx)))
        z_out[idx] = np.roll(z[idx], shift)
        p_out[idx] = np.roll(p[idx], shift)
    return z_out, p_out


def empirical_upper(observed: float, null: np.ndarray) -> float:
    null = np.asarray(null, dtype=float)
    valid = np.isfinite(null)
    if not np.isfinite(observed) or int(valid.sum()) == 0:
        return float("nan")
    usable = null[valid]
    return float((1 + np.sum(usable >= observed)) / (len(usable) + 1))


def make_scatter(table: pd.DataFrame, representation: str, outdir: Path, dpi: int) -> None:
    x = table[f"z_{representation}_ai"].to_numpy(float)
    y = table[f"z_{representation}_visual"].to_numpy(float)
    valid = np.isfinite(x) & np.isfinite(y)
    if int(valid.sum()) < 3:
        raise RuntimeError(
            f"{representation}: fewer than three LD-pruned SNPs have valid "
            "beta/SE in both phenotypes."
        )
    xv = x[valid]
    yv = y[valid]
    pr = corr(xv, yv, "pearson")
    sr = corr(xv, yv, "spearman", rank_decimals=SIGNED_Z_RANK_DECIMALS)
    limit = max(1.0, float(np.max(np.abs(np.concatenate([xv, yv])))) * 1.05)

    fig, ax = plt.subplots(figsize=(6.2, 5.8))
    ax.scatter(xv, yv, s=24, alpha=0.70)
    ax.axhline(0, linewidth=0.8, alpha=0.5)
    ax.axvline(0, linewidth=0.8, alpha=0.5)
    ax.plot([-limit, limit], [-limit, limit], linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_xlabel("AI median signed GWAS z")
    ax.set_ylabel("Visual midpoint signed GWAS z")
    title = "Raw" if representation == "raw" else "Box-Cox"
    ax.set_title(f"{title}: threshold-free signed association concordance")
    ax.text(
        0.02, 0.98,
        f"n={int(valid.sum())}; Pearson r={pr:.3f}; Spearman ρ={sr:.3f}",
        transform=ax.transAxes, ha="left", va="top", fontsize=9,
    )
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(outdir / f"{representation}_signed_z_scatter.png", dpi=dpi, bbox_inches="tight")
    fig.savefig(outdir / f"{representation}_signed_z_scatter.pdf", bbox_inches="tight")
    plt.close(fig)


def make_enrichment_plot(curve: pd.DataFrame, representation: str, outdir: Path, dpi: int) -> None:
    subset = curve.loc[curve["representation"].eq(representation)].sort_values("top_fraction")
    x = subset["top_fraction"].to_numpy(float) * 100
    y = subset["fold_enrichment_observed"].to_numpy(float)
    lo = subset["null_fold_enrichment_q025"].to_numpy(float)
    hi = subset["null_fold_enrichment_q975"].to_numpy(float)
    med = subset["null_fold_enrichment_median"].to_numpy(float)

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.plot(x, y, marker="o", label="Observed")
    ax.plot(x, med, linestyle="--", label="Marker-shift null median")
    ax.fill_between(x, lo, hi, alpha=0.18, label="Null 95% interval")
    ax.axhline(1.0, linewidth=0.8, alpha=0.5)
    ax.set_xlabel("Top associations retained in each phenotype (%)")
    ax.set_ylabel("Overlap enrichment vs random independence")
    title = "Raw" if representation == "raw" else "Box-Cox"
    ax.set_title(f"{title}: rank-based AI–Visual concordance")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(outdir / f"{representation}_rank_enrichment.png", dpi=dpi, bbox_inches="tight")
    fig.savefig(outdir / f"{representation}_rank_enrichment.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    config = load_config()
    meta = phenotype_metadata(config)
    seed = int(args.seed if args.seed is not None else optional_config_value(
        config, "reproducibility.random_seed_global", 20260807
    ))
    if args.permutations < 100:
        raise ValueError("Use at least 100 marker-shift permutations.")
    fractions = sorted({float(x.strip()) for x in args.top_fractions.split(",") if x.strip()})
    if not fractions or any(x <= 0 or x >= 1 for x in fractions):
        raise ValueError("Top fractions must lie strictly between 0 and 1.")

    outdir = ensure_dir((REPO_ROOT / args.output_dir).resolve())
    additive = configured_path('results')
    bfile = additive / "04_final_genotypes" / "barley_population_morexV3"
    for suffix in (".bed", ".bim", ".fam"):
        require_file(Path(str(bfile) + suffix), label=f"Final PLINK {suffix}")
    manifest_file = require_file(additive / "07_gwas_qc" / "marker_mac_manifest.csv", label="Step-07 marker manifest")
    sample_file = require_file(additive / "05_analysis_inputs" / "sample_metadata_2025.csv", label="Step-05 sample metadata")
    gwas_dir = additive / "06_gwas" / "primary_grm_cross"
    if not gwas_dir.is_dir():
        raise FileNotFoundError(gwas_dir)

    samples = pd.read_csv(sample_file, low_memory=False)
    if "sample_id" not in samples:
        raise ValueError("sample_metadata_2025.csv lacks sample_id.")
    sample_ids = samples["sample_id"].astype(str).str.strip().tolist()
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Duplicate Step-05 analysis sample IDs.")

    print_step_header("STEP 10b — THRESHOLD-FREE GENOME-WIDE AI–VISUAL CONCORDANCE")
    print_path("Final PLINK:", bfile)
    print_path("GWAS directory:", gwas_dir)
    print_path("Output directory:", outdir)
    print(f"Analysis samples:      {len(sample_ids)}")
    print(f"Marker-shift perms:    {args.permutations}")
    print(f"Random seed:           {seed}")

    manifest = load_manifest(manifest_file)
    table = manifest[["snp_id", "chromosome", "position_bp"]].copy()
    for representation, info in meta.items():
        for role in ("ai", "visual"):
            phenotype = info[role]
            exact = load_gwas_exact(
                require_file(gwas_dir / f"p_values_{phenotype}.csv", label=f"{representation} {role} GWAS"),
                manifest,
                f"{representation}_{role}",
            )
            table = table.merge(exact, on="snp_id", how="left", validate="one_to_one")

    pruned = run_plink_pruning(config=config, bfile=bfile, sample_ids=sample_ids, outdir=outdir)
    missing = sorted(set(pruned) - set(table["snp_id"]))
    if missing:
        raise RuntimeError(f"LD-pruned SNPs absent from exact GWAS table: {missing[:20]}")
    table = table.set_index("snp_id").loc[pruned].reset_index()
    table["_chr_order"] = pd.to_numeric(table["chromosome"], errors="coerce")
    table = table.sort_values(["_chr_order", "position_bp", "snp_id"], kind="stable").drop(columns="_chr_order").reset_index(drop=True)
    if len(table) < 20:
        raise RuntimeError("Too few LD-pruned markers after exact GWAS merge.")

    table.to_csv(outdir / "ld_pruned_marker_statistics.csv", index=False)
    groups = chromosome_groups(table)
    rng = np.random.default_rng(seed)
    summary_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []
    null_rows: list[dict[str, Any]] = []

    for representation in ("raw", "boxcox"):
        z_ai = table[f"z_{representation}_ai"].to_numpy(float)
        z_vis = table[f"z_{representation}_visual"].to_numpy(float)
        p_ai = table[f"p_{representation}_ai"].to_numpy(float)
        p_vis = table[f"p_{representation}_visual"].to_numpy(float)
        s_ai = association_strength(p_ai)
        s_vis = association_strength(p_vis)

        observed_n_z = pairwise_finite_n(z_ai, z_vis)
        if observed_n_z < 20:
            raise RuntimeError(
                f"{representation}: only {observed_n_z} LD-pruned SNPs have valid "
                "beta/SE in both phenotypes; signed-z concordance is not reliable."
            )
        observed_pearson = corr(z_ai, z_vis, "pearson")
        observed_spearman = corr(z_ai, z_vis, "spearman", rank_decimals=SIGNED_Z_RANK_DECIMALS)
        observed_strength_spearman = corr(
            s_ai, s_vis, "spearman", rank_decimals=ASSOCIATION_STRENGTH_RANK_DECIMALS
        )
        observed_top = {f: top_overlap(p_ai, p_vis, f) for f in fractions}

        null_pearson = np.empty(args.permutations, dtype=float)
        null_spearman = np.empty(args.permutations, dtype=float)
        null_n_z = np.empty(args.permutations, dtype=int)
        null_strength_spearman = np.empty(args.permutations, dtype=float)
        null_top = {f: np.empty(args.permutations, dtype=float) for f in fractions}

        for i in range(args.permutations):
            z_shift, p_shift = shifted_visual_arrays(z_vis, p_vis, groups, rng)
            null_n_z[i] = pairwise_finite_n(z_ai, z_shift)
            null_pearson[i] = corr(z_ai, z_shift, "pearson")
            null_spearman[i] = corr(
                z_ai, z_shift, "spearman", rank_decimals=SIGNED_Z_RANK_DECIMALS
            )
            null_strength_spearman[i] = corr(
                s_ai, association_strength(p_shift), "spearman",
                rank_decimals=ASSOCIATION_STRENGTH_RANK_DECIMALS
            )
            for f in fractions:
                null_top[f][i] = top_overlap(p_ai, p_shift, f)["observed_overlap"]

            null_rows.append(
                {
                    "representation": representation,
                    "permutation": i + 1,
                    "n_pairwise_valid_signed_z": int(null_n_z[i]),
                    "pearson_signed_z": null_pearson[i],
                    "spearman_signed_z": null_spearman[i],
                    "spearman_neglog10p": null_strength_spearman[i],
                    **{f"top_overlap_{f:g}": int(null_top[f][i]) for f in fractions},
                }
            )

        summary_rows.append(
            {
                "representation": representation,
                "n_ld_pruned_markers": len(table),
                "n_pairwise_valid_signed_z": observed_n_z,
                "n_signed_z_missing_from_either": int(len(table) - observed_n_z),
                "pearson_signed_z": observed_pearson,
                "pearson_signed_z_empirical_p_upper": empirical_upper(observed_pearson, null_pearson),
                "pearson_null_mean": float(np.nanmean(null_pearson)),
                "pearson_null_q025": float(np.nanquantile(null_pearson, 0.025)),
                "pearson_null_q975": float(np.nanquantile(null_pearson, 0.975)),
                "null_pairwise_valid_signed_z_min": int(null_n_z.min()),
                "null_pairwise_valid_signed_z_max": int(null_n_z.max()),
                "spearman_signed_z": observed_spearman,
                "spearman_signed_z_empirical_p_upper": empirical_upper(observed_spearman, null_spearman),
                "spearman_neglog10p": observed_strength_spearman,
                "spearman_neglog10p_empirical_p_upper": empirical_upper(observed_strength_spearman, null_strength_spearman),
            }
        )

        for f in fractions:
            observed = observed_top[f]
            null_counts = null_top[f]
            expected = observed["expected_overlap_independence"]
            null_fold = null_counts / expected if expected > 0 else np.full_like(null_counts, np.nan)
            curve_rows.append(
                {
                    "representation": representation,
                    "top_fraction": f,
                    "top_percent": 100 * f,
                    "n_ld_pruned_markers": len(table),
                    "top_k": observed["top_k"],
                    "observed_overlap": observed["observed_overlap"],
                    "expected_overlap_independence": expected,
                    "fold_enrichment_observed": observed["fold_enrichment_vs_independence"],
                    "jaccard_top_sets": observed["jaccard_top_sets"],
                    "marker_shift_null_mean_overlap": float(np.mean(null_counts)),
                    "marker_shift_null_q025_overlap": float(np.quantile(null_counts, 0.025)),
                    "marker_shift_null_q975_overlap": float(np.quantile(null_counts, 0.975)),
                    "marker_shift_empirical_p_upper": empirical_upper(observed["observed_overlap"], null_counts),
                    "null_fold_enrichment_median": float(np.median(null_fold)),
                    "null_fold_enrichment_q025": float(np.quantile(null_fold, 0.025)),
                    "null_fold_enrichment_q975": float(np.quantile(null_fold, 0.975)),
                }
            )

    summary = pd.DataFrame(summary_rows)
    curve = pd.DataFrame(curve_rows)
    null = pd.DataFrame(null_rows)
    summary.to_csv(outdir / "genomewide_concordance_summary.csv", index=False)
    curve.to_csv(outdir / "rank_enrichment_curve.csv", index=False)
    null.to_csv(outdir / "marker_shift_null.csv.gz", index=False, compression="gzip")

    dpi = int(optional_config_value(config, "gwas_qc.plot_dpi", 300))
    for representation in ("raw", "boxcox"):
        make_scatter(table, representation, outdir, dpi)
        make_enrichment_plot(curve, representation, outdir, dpi)

    log_lines = [
        "STEP 10b — THRESHOLD-FREE GENOME-WIDE AI–VISUAL CONCORDANCE",
        f"analysis_samples={len(sample_ids)}",
        f"canonical_markers={len(manifest)}",
        f"ld_pruned_markers={len(table)}",
        f"permutations={args.permutations}",
        f"seed={seed}",
        f"spearman_signed_z_rank_decimals={SIGNED_Z_RANK_DECIMALS}",
        f"spearman_neglog10p_rank_decimals={ASSOCIATION_STRENGTH_RANK_DECIMALS}",
        "",
        summary.to_string(index=False),
        "",
        curve.to_string(index=False),
        "",
        "Interpretation note: p-value/rank analyses use all LD-pruned SNPs. Signed-z analyses use only SNP pairs with finite effect_size and positive finite SE; the retained counts are reported explicitly. Empirical p-values test alignment of genome-wide association profiles under chromosome-wise circular marker shifts; they are not phenotype-permutation GWAS p-values.",
    ]
    (outdir / "10b_genomewide_concordance.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    print("\nGenome-wide concordance summary")
    print(summary.to_string(index=False))
    print("\nRank-enrichment summary")
    print(curve.to_string(index=False))
    print("\nDONE")


if __name__ == "__main__":
    main()
