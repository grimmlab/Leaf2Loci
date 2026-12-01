#!/usr/bin/env python3
"""Generate GEMMA inputs and estimate SNP-based PVE.

Inputs: Steps 04–05 final genotype and phenotype inputs.
Outputs: results/13_snp_heritability/ (kinship, estimates and logs).
"""

from __future__ import annotations

import argparse
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import sys

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
from pipeline_utils import configured_path, configured_tool, load_config


SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = SCRIPT_DIR.parent
REPO_ROOT = SCRIPTS_DIR.parent

FINAL_PREFIX = configured_path('results/04_final_genotypes/barley_population_morexV3')
PHENOTYPE_CSV = configured_path('results/05_analysis_inputs/phenotypes_2025.csv')
OUTDIR = configured_path('results/13_snp_heritability')
GEMMA_DIR = OUTDIR / "gemma_inputs"
BFILE_PREFIX = GEMMA_DIR / "barley_gemma"
PHENO_MATRIX = GEMMA_DIR / "phenotypes_2025_four_traits.txt"
COVARIATE_FILE = GEMMA_DIR / "family_covariates.txt"
KINSHIP_FILE = GEMMA_DIR / "output/barley_centered.cXX.txt"
STDOUT_DIR = OUTDIR / "stdout"

CONFIG = load_config()
EXPECTED_TOTAL = CONFIG["release"]["expected_mapping_samples"]
EXPECTED_COMPLETE = EXPECTED_TOTAL
EXPECTED_MARKERS = CONFIG["release"]["expected_final_markers"]
FAMILY_SPLIT_INDEX = 111

TRAITS = [
    (1, "ai_median_raw", "AI median", "raw", "ramularia_ai_median_2025"),
    (2, "visual_raw", "Visual midpoint", "raw", "ramularia_visual_midpoint_pct_2025"),
    (3, "ai_median_boxcox", "AI median", "Box-Cox", "ramularia_ai_median_boxcox_2025"),
    (4, "visual_boxcox", "Visual midpoint", "Box-Cox", "ramularia_visual_midpoint_pct_boxcox_2025"),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--gemma", default=configured_tool("gemma"))
    p.add_argument("--reuse-kinship", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    return p.parse_args()


def require(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)


def run_command(cmd: list[str], *, cwd: Path, stdout_file: Path) -> None:
    print("\n$", " ".join(map(str, cmd)))
    stdout_file.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    stdout_file.write_text(proc.stdout or "", encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed with return code {proc.returncode}:\n"
            + " ".join(map(str, cmd))
            + f"\nSee:\n  {stdout_file}"
        )


def standard_fam() -> pd.DataFrame:
    fam_path = Path(str(FINAL_PREFIX) + ".fam")
    require(fam_path)
    fam = pd.read_csv(
        fam_path,
        sep=r"\s+",
        header=None,
        names=["FID", "IID", "father", "mother", "sex", "plink_pheno"],
        dtype={0: str, 1: str},
    )
    fam["FID"] = fam["FID"].astype(str).str.strip()
    fam["IID"] = fam["IID"].astype(str).str.strip()
    if fam["IID"].duplicated().any():
        raise ValueError("Duplicate IID(s) in final PLINK .fam")
    if len(fam) != EXPECTED_TOTAL:
        raise RuntimeError(f"Expected {EXPECTED_TOTAL} PLINK samples; found {len(fam)}")
    return fam


def suffix_number(iid: str) -> int:
    m = re.search(r"-(\d+)$", str(iid))
    if not m:
        raise ValueError(f"Could not parse IID suffix: {iid}")
    return int(m.group(1))


def prepare_gemma_inputs() -> int:
    bed = Path(str(FINAL_PREFIX) + ".bed")
    bim = Path(str(FINAL_PREFIX) + ".bim")
    fam_path = Path(str(FINAL_PREFIX) + ".fam")
    for path in [bed, bim, fam_path, PHENOTYPE_CSV]:
        require(path)

    fam = standard_fam()
    ph = pd.read_csv(PHENOTYPE_CSV, dtype={"sample_id": str}, low_memory=False)
    if "sample_id" not in ph.columns:
        raise ValueError("Phenotype table has no sample_id column")
    ph["sample_id"] = ph["sample_id"].astype(str).str.strip()
    if ph["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample_id(s) in phenotype table")

    trait_cols = [x[4] for x in TRAITS]
    missing = [col for col in trait_cols if col not in ph.columns]
    if missing:
        raise ValueError(f"Missing phenotype columns: {missing}")

    ph_idx = ph.set_index("sample_id")
    aligned = ph_idx.reindex(fam["IID"])[trait_cols].apply(pd.to_numeric, errors="coerce")

    GEMMA_DIR.mkdir(parents=True, exist_ok=True)
    (GEMMA_DIR / "output").mkdir(parents=True, exist_ok=True)
    STDOUT_DIR.mkdir(parents=True, exist_ok=True)

    # Extended FAM: five metadata fields followed by phenotype columns.
    gemma_fam = fam[["FID", "IID", "father", "mother", "sex"]].copy()
    for col in trait_cols:
        gemma_fam[col] = aligned[col].to_numpy()
    gemma_fam.to_csv(
        Path(str(BFILE_PREFIX) + ".fam"),
        sep="\t",
        header=False,
        index=False,
        na_rep="NA",
        float_format="%.10g",
    )
    shutil.copy2(bed, Path(str(BFILE_PREFIX) + ".bed"))
    shutil.copy2(bim, Path(str(BFILE_PREFIX) + ".bim"))

    # External phenotype matrix for univariate PVE estimation.
    aligned.to_csv(
        PHENO_MATRIX,
        sep="\t",
        header=False,
        index=False,
        na_rep="NA",
        float_format="%.10g",
    )

    id_num = fam["IID"].map(suffix_number)
    cross_code = (id_num >= FAMILY_SPLIT_INDEX).astype(int)

    # Include an explicit intercept and cross-membership indicator.
    cov = pd.DataFrame({"intercept": 1, "cross_membership": cross_code})
    cov.to_csv(COVARIATE_FILE, sep="\t", header=False, index=False)

    trait_map = pd.DataFrame(
        {
            "gemma_n": [x[0] for x in TRAITS],
            "fam_column_number": range(6, 10),
            "phenotype_column": trait_cols,
            "trait": [x[2] for x in TRAITS],
            "representation": [x[3] for x in TRAITS],
        }
    )
    trait_map.to_csv(GEMMA_DIR / "gemma_trait_map.tsv", sep="\t", index=False)

    audit = fam[["FID", "IID"]].copy()
    audit["id_numeric_suffix"] = id_num
    audit["cross_membership"] = cross_code
    audit["cross"] = np.where(
        cross_code.eq(0), "Focus_x_IPZ24727", "Sunshine_x_IPZ24727"
    )
    audit["phenotype_row_found"] = audit["IID"].isin(ph["sample_id"])
    for col in trait_cols:
        audit[col] = aligned[col].to_numpy()
    audit["complete_all_four_2025"] = audit[trait_cols].notna().all(axis=1)
    audit.to_csv(GEMMA_DIR / "gemma_sample_audit.tsv", sep="\t", index=False, na_rep="NA")

    fam_ids = set(fam["IID"])
    pheno_ids = set(ph["sample_id"])
    mismatch = (
        [{"sample_id": x, "status": "genotype_only_no_phenotype_row"} for x in sorted(fam_ids - pheno_ids)]
        + [{"sample_id": x, "status": "phenotype_only_no_genotype"} for x in sorted(pheno_ids - fam_ids)]
    )
    pd.DataFrame(mismatch, columns=["sample_id", "status"]).to_csv(
        GEMMA_DIR / "sample_id_mismatches.tsv", sep="\t", index=False
    )

    complete = int(audit["complete_all_four_2025"].sum())
    print(f"Prepared GEMMA inputs in: {GEMMA_DIR}")
    print(f"PLINK individuals:        {len(fam)}")
    print(f"Phenotype rows:           {len(ph)}")
    print(f"Overlapping IDs:          {len(fam_ids & pheno_ids)}")
    print(f"Complete all four traits: {complete}")
    print(f"Cross 0 Focus x IPZ:      {(cross_code == 0).sum()}")
    print(f"Cross 1 Sunshine x IPZ:   {(cross_code == 1).sum()}")

    if complete != EXPECTED_COMPLETE:
        raise RuntimeError(f"Expected {EXPECTED_COMPLETE} complete 2025 samples; found {complete}")

    return complete


def build_kinship(gemma: str, reuse: bool) -> None:
    if reuse and KINSHIP_FILE.exists():
        K = np.loadtxt(KINSHIP_FILE, dtype=float)
        if K.shape == (EXPECTED_TOTAL, EXPECTED_TOTAL):
            print(f"Reusing centered GRM: {KINSHIP_FILE}")
            return
        raise RuntimeError(
            f"Existing kinship has shape {K.shape}; expected {(EXPECTED_TOTAL, EXPECTED_TOTAL)}"
        )

    # Technical wrapper only: same BED/BIM, non-missing placeholder phenotype
    # so GEMMA -gk 1 keeps all genotyped individuals.
    kin_prefix = GEMMA_DIR / "barley_gemma_kinship"
    shutil.copy2(Path(str(BFILE_PREFIX) + ".bed"), Path(str(kin_prefix) + ".bed"))
    shutil.copy2(Path(str(BFILE_PREFIX) + ".bim"), Path(str(kin_prefix) + ".bim"))

    fam = standard_fam()
    kin_fam = fam[["FID", "IID", "father", "mother", "sex"]].copy()
    # Two non-missing placeholder values avoid both missingness filtering and
    # any implementation-specific constant-phenotype checks. This phenotype is
    # never modeled; -gk depends only on genotypes.
    kin_fam["placeholder"] = np.arange(len(kin_fam)) % 2
    kin_fam.to_csv(
        Path(str(kin_prefix) + ".fam"), sep="\t", header=False, index=False
    )

    cmd = [
        gemma,
        "-bfile",
        str(kin_prefix),
        "-gk",
        "1",
        "-o",
        "barley_centered",
    ]
    run_command(
        cmd,
        cwd=GEMMA_DIR,
        stdout_file=STDOUT_DIR / "barley_centered.stdout.txt",
    )

    require(KINSHIP_FILE)
    K = np.loadtxt(KINSHIP_FILE, dtype=float)
    if K.shape != (EXPECTED_TOTAL, EXPECTED_TOTAL):
        raise RuntimeError(
            f"Centered GRM shape {K.shape}; expected {(EXPECTED_TOTAL, EXPECTED_TOTAL)}"
        )

    # Remove only the temporary kinship prefix; keep the GRM.
    for ext in [".bed", ".bim", ".fam"]:
        try:
            Path(str(kin_prefix) + ext).unlink()
        except OSError:
            pass


def extract_number(text: str, patterns: list[str], label: str) -> float:
    for pattern in patterns:
        m = re.search(pattern, text, flags=re.IGNORECASE)
        if m:
            return float(m.group(1))
    raise ValueError(f"Could not parse {label}")


def maybe_int(text: str, pattern: str) -> int | float:
    m = re.search(pattern, text, flags=re.IGNORECASE)
    return int(m.group(1)) if m else np.nan


def logit_delta_ci(pve: float, se: float, zcrit: float = 1.959963984540054) -> tuple[float, float]:
    if not (0 < pve < 1) or not np.isfinite(se) or se <= 0:
        return np.nan, np.nan
    logit = math.log(pve / (1.0 - pve))
    se_logit = se / (pve * (1.0 - pve))
    lo = logit - zcrit * se_logit
    hi = logit + zcrit * se_logit
    invlogit = lambda x: 1.0 / (1.0 + math.exp(-x))
    return invlogit(lo), invlogit(hi)


def parse_log(path: Path) -> dict:
    text = path.read_text(errors="replace")
    pve = extract_number(
        text,
        [
            r"pve estimate in the null model\s*=\s*([-+0-9.eE]+)",
            r"pve estimate\s*=\s*([-+0-9.eE]+)",
        ],
        "PVE estimate",
    )
    se = extract_number(
        text,
        [
            r"se\(pve\) in the null model\s*=\s*([-+0-9.eE]+)",
            r"se\(pve\)\s*=\s*([-+0-9.eE]+)",
        ],
        "PVE SE",
    )
    vg_match = re.search(r"vg estimate in the null model\s*=\s*([-+0-9.eE]+)", text, flags=re.IGNORECASE)
    ve_match = re.search(r"ve estimate in the null model\s*=\s*([-+0-9.eE]+)", text, flags=re.IGNORECASE)
    return {
        "pve": pve,
        "se_pve": se,
        "vg": float(vg_match.group(1)) if vg_match else np.nan,
        "ve": float(ve_match.group(1)) if ve_match else np.nan,
        "n_total_individuals": maybe_int(text, r"number of total individuals\s*=\s*(\d+)"),
        "n_analyzed_individuals": maybe_int(text, r"number of analyzed individuals\s*=\s*(\d+)"),
        "n_covariates": maybe_int(text, r"number of covariates\s*=\s*(\d+)"),
        "n_total_snps": maybe_int(text, r"number of total SNPs(?:/var)?\s*=\s*(\d+)"),
        "n_analyzed_snps": maybe_int(text, r"number of analyzed SNPs(?:/var)?\s*=\s*(\d+)"),
    }


def run_pve_model(
    gemma: str,
    gemma_n: int,
    trait_key: str,
    use_cross: bool,
) -> tuple[Path, Path]:
    model_key = "grm_plus_cross" if use_cross else "grm_only"
    prefix = f"snp_h2_2025_{trait_key}_{model_key}"
    cmd = [
        gemma,
        "-bfile",
        str(BFILE_PREFIX),
        "-p",
        str(PHENO_MATRIX),
        "-n",
        str(gemma_n),
        "-k",
        str(KINSHIP_FILE),
    ]
    if use_cross:
        cmd.extend(["-c", str(COVARIATE_FILE)])
    cmd.extend(["-lmm", "1", "-o", prefix])

    stdout_file = STDOUT_DIR / f"{prefix}.stdout.txt"
    run_command(cmd, cwd=GEMMA_DIR, stdout_file=stdout_file)
    log_file = GEMMA_DIR / "output" / f"{prefix}.log.txt"
    require(log_file)
    return log_file, stdout_file


def main() -> None:
    args = parse_args()

    print("=" * 80)
    print("STEP 13 — SNP HERITABILITY / GEMMA PVE")
    print("=" * 80)
    print(f"Final PLINK prefix:      {FINAL_PREFIX}")
    print(f"Phenotypes:              {PHENOTYPE_CSV}")
    print(f"Output directory:        {OUTDIR}")
    print(f"GEMMA executable:        {args.gemma}")
    print("Primary model:           GRM + cross membership")
    print("Sensitivity model:       GRM only")
    print("Estimator:               GEMMA null-model PVE")

    OUTDIR.mkdir(parents=True, exist_ok=True)
    complete = prepare_gemma_inputs()
    build_kinship(args.gemma, args.reuse_kinship)

    if args.prepare_only:
        print("PASS: GEMMA inputs + centered GRM prepared; no PVE fits run.")
        return

    rows = []
    for gemma_n, trait_key, trait_label, representation, phenotype_column in TRAITS:
        for use_cross in [True, False]:
            log_file, stdout_file = run_pve_model(
                args.gemma, gemma_n, trait_key, use_cross
            )
            parsed = parse_log(log_file)

            if parsed["n_total_individuals"] != EXPECTED_TOTAL:
                raise RuntimeError(
                    f"{trait_key}: GEMMA total n={parsed['n_total_individuals']}, expected {EXPECTED_TOTAL}"
                )
            if parsed["n_analyzed_individuals"] != EXPECTED_COMPLETE:
                raise RuntimeError(
                    f"{trait_key}: GEMMA analyzed n={parsed['n_analyzed_individuals']}, expected {EXPECTED_COMPLETE}"
                )
            if np.isfinite(parsed["n_total_snps"]) and parsed["n_total_snps"] != EXPECTED_MARKERS:
                raise RuntimeError(
                    f"{trait_key}: GEMMA total SNPs={parsed['n_total_snps']}, expected {EXPECTED_MARKERS}"
                )

            pve = parsed["pve"]
            se = parsed["se_pve"]
            wald_lo = pve - 1.96 * se
            wald_hi = pve + 1.96 * se
            logit_lo, logit_hi = logit_delta_ci(pve, se)
            z_stat = pve / se if se > 0 else np.nan
            p_vs_zero = float(2 * stats.norm.sf(abs(z_stat))) if np.isfinite(z_stat) else np.nan

            rows.append(
                {
                    "trait_key": trait_key,
                    "trait": trait_label,
                    "representation": representation,
                    "phenotype_column": phenotype_column,
                    "gemma_n": gemma_n,
                    "model": "grm_plus_cross" if use_cross else "grm_only",
                    "cross_covariate": bool(use_cross),
                    "log_file": str(log_file),
                    "stdout_file": str(stdout_file),
                    **parsed,
                    "pve_percent": 100.0 * pve,
                    "se_pve_percent": 100.0 * se,
                    "wald95_lower": wald_lo,
                    "wald95_upper": wald_hi,
                    "wald95_lower_percent": 100.0 * wald_lo,
                    "wald95_upper_percent": 100.0 * wald_hi,
                    "logit_delta95_lower": logit_lo,
                    "logit_delta95_upper": logit_hi,
                    "logit_delta95_lower_percent": 100.0 * logit_lo if np.isfinite(logit_lo) else np.nan,
                    "logit_delta95_upper_percent": 100.0 * logit_hi if np.isfinite(logit_hi) else np.nan,
                    "z_vs_zero": z_stat,
                    "approx_p_vs_zero": p_vs_zero,
                }
            )

    df = pd.DataFrame(rows)
    trait_order = {key: i for i, (_, key, *_rest) in enumerate(TRAITS)}
    model_order = {"grm_plus_cross": 0, "grm_only": 1}
    df["_trait_order"] = df["trait_key"].map(trait_order)
    df["_model_order"] = df["model"].map(model_order)
    df = df.sort_values(["_trait_order", "_model_order"]).drop(columns=["_trait_order", "_model_order"])

    summary_file = OUTDIR / "snp_heritability_summary.csv"
    df.to_csv(summary_file, index=False)

    publication_cols = [
        "trait",
        "representation",
        "model",
        "pve",
        "se_pve",
        "pve_percent",
        "se_pve_percent",
        "wald95_lower",
        "wald95_upper",
        "logit_delta95_lower",
        "logit_delta95_upper",
        "n_analyzed_individuals",
        "n_covariates",
        "n_analyzed_snps",
    ]
    pub = df[publication_cols].copy()
    pub.to_csv(OUTDIR / "snp_heritability_publication_table.csv", index=False)

    print("\n" + df[
        [
            "trait",
            "representation",
            "model",
            "pve",
            "se_pve",
            "pve_percent",
            "logit_delta95_lower_percent",
            "logit_delta95_upper_percent",
            "n_analyzed_individuals",
            "n_covariates",
            "n_analyzed_snps",
        ]
    ].to_string(index=False))
    print(f"\nWritten: {summary_file}")
    print(f"Centered GRM: {KINSHIP_FILE}")
    print(f"Common GEMMA prefix for Steps 14/14B/14C/14D: {BFILE_PREFIX}")


if __name__ == "__main__":
    main()
