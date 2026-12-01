#!/usr/bin/env python3
"""Estimate genetic and residual correlations with bivariate GEMMA.

Inputs: Step 13 genotype, kinship, covariates and trait matrix.
Outputs: results/14_genetic_correlation/ (variance components and rg).
"""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

import sys

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
from pipeline_utils import configured_path, configured_tool, load_config


SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = SCRIPT_DIR.parent
REPO_ROOT = SCRIPTS_DIR.parent
STEP13_DIR = configured_path('results/13_snp_heritability/gemma_inputs')
BFILE_PREFIX = STEP13_DIR / "barley_gemma"
KINSHIP_FILE = STEP13_DIR / "output/barley_centered.cXX.txt"
COVARIATE_FILE = STEP13_DIR / "family_covariates.txt"

OUTDIR = configured_path('results/14_genetic_correlation')
OUTPUT_DIR = OUTDIR / "output"
STDOUT_DIR = OUTDIR / "stdout"

CONFIG = load_config()
EXPECTED_TOTAL = CONFIG["release"]["expected_mapping_samples"]
EXPECTED_COMPLETE = EXPECTED_TOTAL
EXPECTED_MARKERS = CONFIG["release"]["expected_final_markers"]
TRAITS = ["AI median", "Visual"]

MODELS = [
    {
        "mode": "raw_grm_cross",
        "temporal_setting": "2025",
        "transformation": "raw",
        "cross_covariate": True,
        "family_covariate": True,
        "gemma_n": (1, 2),
        "prefix": "rg_2025_raw_ai_median_visual_family",
        "model_label": "2025 | Raw | GRM + cross",
    },
    {
        "mode": "raw_grm_only",
        "temporal_setting": "2025",
        "transformation": "raw",
        "cross_covariate": False,
        "family_covariate": False,
        "gemma_n": (1, 2),
        "prefix": "rg_2025_raw_ai_median_visual_nofamily",
        "model_label": "2025 | Raw | GRM only",
    },
    {
        "mode": "boxcox_grm_cross",
        "temporal_setting": "2025",
        "transformation": "boxcox",
        "cross_covariate": True,
        "family_covariate": True,
        "gemma_n": (3, 4),
        "prefix": "rg_2025_boxcox_ai_median_visual_family",
        "model_label": "2025 | Box-Cox | GRM + cross",
    },
    {
        "mode": "boxcox_grm_only",
        "temporal_setting": "2025",
        "transformation": "boxcox",
        "cross_covariate": False,
        "family_covariate": False,
        "gemma_n": (3, 4),
        "prefix": "rg_2025_boxcox_ai_median_visual_nofamily",
        "model_label": "2025 | Box-Cox | GRM only",
    },
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--gemma", default=configured_tool("gemma"))
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--keep-association-files", action="store_true")
    return p.parse_args()


def require(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)


def find_line_index(lines: list[str], required_substrings: list[str], start: int = 0) -> int | None:
    required = [x.lower() for x in required_substrings]
    for i in range(start, len(lines)):
        low = lines[i].strip().lower()
        if all(x in low for x in required):
            return i
    return None


def parse_triangular_block(lines: list[str], start_idx: int, n: int = 2) -> np.ndarray:
    rows = []
    idx = start_idx
    for expected_n in range(1, n + 1):
        while idx < len(lines) and not lines[idx].strip():
            idx += 1
        if idx >= len(lines):
            raise ValueError("Unexpected end of file while parsing triangular matrix.")
        while idx < len(lines):
            vals = lines[idx].strip().split()
            try:
                numeric = [float(x) for x in vals]
                break
            except ValueError:
                idx += 1
        if idx >= len(lines):
            raise ValueError("Could not find numeric triangular matrix block.")
        if len(numeric) != expected_n:
            raise ValueError(
                f"Expected {expected_n} numeric values in triangular row, "
                f"found {len(numeric)}: {lines[idx]!r}"
            )
        rows.append(numeric)
        idx += 1

    mat = np.zeros((n, n), dtype=float)
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            mat[i, j] = value
            mat[j, i] = value
    return mat


def find_component_blocks(lines: list[str]) -> tuple[int, int, int, int]:
    vg_i = find_line_index(lines, ["estimate for vg", "null model"])
    if vg_i is None:
        raise ValueError("Could not locate REML/REMLE Vg estimate block.")
    se_vg_i = find_line_index(lines, ["se(vg)"], start=vg_i + 1)
    if se_vg_i is None:
        raise ValueError("Could not locate REML/REMLE se(Vg) block.")
    ve_i = find_line_index(lines, ["estimate for ve", "null model"], start=se_vg_i + 1)
    if ve_i is None:
        raise ValueError("Could not locate REML/REMLE Ve estimate block.")
    se_ve_i = find_line_index(lines, ["se(ve)"], start=ve_i + 1)
    if se_ve_i is None:
        raise ValueError("Could not locate REML/REMLE se(Ve) block.")
    return vg_i, se_vg_i, ve_i, se_ve_i


def parse_gemma_log(path: Path) -> dict:
    lines = path.read_text(errors="replace").splitlines()
    full_text = "\n".join(lines)
    metadata_patterns = {
        "n_total_individuals": r"number of total individuals\s*=\s*(\d+)",
        "n_analyzed_individuals": r"number of analyzed individuals\s*=\s*(\d+)",
        "n_covariates": r"number of covariates\s*=\s*(\d+)",
        "n_phenotypes": r"number of phenotypes\s*=\s*(\d+)",
        "n_total_snps": r"number of total SNPs(?:/var)?\s*=\s*(\d+)",
        "n_analyzed_snps": r"number of analyzed SNPs(?:/var)?\s*=\s*(\d+)",
    }
    metadata = {}
    for key, pattern in metadata_patterns.items():
        m = re.search(pattern, full_text, flags=re.IGNORECASE)
        metadata[key] = int(m.group(1)) if m else np.nan

    vg_i, se_vg_i, ve_i, se_ve_i = find_component_blocks(lines)
    Vg = parse_triangular_block(lines, vg_i + 1, n=2)
    seVg = parse_triangular_block(lines, se_vg_i + 1, n=2)
    Ve = parse_triangular_block(lines, ve_i + 1, n=2)
    seVe = parse_triangular_block(lines, se_ve_i + 1, n=2)

    like_match = re.search(
        r"REML[E]?\s+likelihood\s*=\s*([-+0-9.eE]+)",
        full_text,
        flags=re.IGNORECASE,
    )
    reml_likelihood = float(like_match.group(1)) if like_match else np.nan

    return {
        **metadata,
        "Vg": Vg,
        "seVg": seVg,
        "Ve": Ve,
        "seVe": seVe,
        "reml_likelihood": reml_likelihood,
    }


def correlation_from_covariance(mat: np.ndarray, i: int, j: int) -> float:
    denom = mat[i, i] * mat[j, j]
    if not np.isfinite(denom) or denom <= 0:
        return np.nan
    return float(mat[i, j] / math.sqrt(denom))


def bounded_for_reporting(r: float, tolerance: float = 0.02) -> tuple[float, str]:
    if not np.isfinite(r):
        return np.nan, "not_estimable"
    if -1 <= r <= 1:
        return float(r), ""
    if abs(abs(r) - 1.0) <= tolerance:
        return float(np.clip(r, -1, 1)), "rounding_pushes_abs_r_above_1"
    return float(r), "abs_r_above_1_check_model"


def run_model(gemma: str, threads: int, spec: dict) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    STDOUT_DIR.mkdir(parents=True, exist_ok=True)

    p1, p2 = spec["gemma_n"]
    cmd = [
        gemma,
        "-bfile",
        str(BFILE_PREFIX),
        "-k",
        str(KINSHIP_FILE),
    ]
    if spec["cross_covariate"]:
        cmd.extend(["-c", str(COVARIATE_FILE)])
    cmd.extend([
        "-n", str(p1), str(p2),
        "-lmm", "1",
        "-o", spec["prefix"],
    ])

    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = str(threads)
    env["OMP_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)

    print("\n$", " ".join(cmd))
    proc = subprocess.run(
        cmd,
        cwd=OUTDIR,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    stdout_file = STDOUT_DIR / f"{spec['prefix']}.stdout.txt"
    stdout_file.write_text(proc.stdout or "", encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(
            f"GEMMA failed for {spec['mode']} with return code {proc.returncode}. "
            f"See {stdout_file}"
        )

    log_file = OUTPUT_DIR / f"{spec['prefix']}.log.txt"
    require(log_file)
    return log_file


def clean_association_outputs(prefix: str) -> None:
    if not OUTPUT_DIR.exists():
        return
    for path in OUTPUT_DIR.glob(prefix + "*"):
        if path.name.endswith(".log.txt"):
            continue
        if path.is_file():
            try:
                path.unlink()
            except OSError:
                pass


def main() -> None:
    args = parse_args()
    if args.threads < 1:
        raise ValueError("--threads must be >=1")

    for ext in [".bed", ".bim", ".fam"]:
        require(Path(str(BFILE_PREFIX) + ext))
    require(KINSHIP_FILE)
    require(COVARIATE_FILE)

    K = np.loadtxt(KINSHIP_FILE, dtype=float)
    if K.shape != (EXPECTED_TOTAL, EXPECTED_TOTAL):
        raise RuntimeError(
            f"Kinship shape {K.shape}; expected {(EXPECTED_TOTAL, EXPECTED_TOTAL)}"
        )

    OUTDIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    STDOUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("STEP 14 — BIVARIATE GEMMA GENETIC CORRELATION")
    print("=" * 80)
    print(f"Shared GEMMA prefix: {BFILE_PREFIX}")
    print(f"Centered GRM:       {KINSHIP_FILE}")
    print(f"Cross covariate:    {COVARIATE_FILE}")
    print("Primary:            GRM + cross membership")
    print("Sensitivity:        GRM only")

    pair_rows = []
    trait_rows = []
    matrix_rows = []
    model_rows = []

    for spec in MODELS:
        log_path = run_model(args.gemma, args.threads, spec)
        parsed = parse_gemma_log(log_path)

        if parsed["n_total_individuals"] != EXPECTED_TOTAL:
            raise RuntimeError(
                f"{spec['mode']}: total n={parsed['n_total_individuals']}, expected {EXPECTED_TOTAL}"
            )
        if parsed["n_analyzed_individuals"] != EXPECTED_COMPLETE:
            raise RuntimeError(
                f"{spec['mode']}: analyzed n={parsed['n_analyzed_individuals']}, expected {EXPECTED_COMPLETE}"
            )
        if np.isfinite(parsed["n_total_snps"]) and parsed["n_total_snps"] != EXPECTED_MARKERS:
            raise RuntimeError(
                f"{spec['mode']}: total SNPs={parsed['n_total_snps']}, expected {EXPECTED_MARKERS}"
            )

        Vg, seVg, Ve, seVe = parsed["Vg"], parsed["seVg"], parsed["Ve"], parsed["seVe"]
        base = {
            "model": spec["mode"],
            "model_prefix": spec["prefix"],
            "temporal_setting": spec["temporal_setting"],
            "transformation": spec["transformation"],
            "cross_covariate": spec["cross_covariate"],
            "family_covariate": spec["family_covariate"],
            "model_label": spec["model_label"],
            "gemma_n_1": spec["gemma_n"][0],
            "gemma_n_2": spec["gemma_n"][1],
            "log_file": str(log_path),
            # Include GEMMA QC metadata in all output tables.
            "n_total_individuals": parsed["n_total_individuals"],
            "n_analyzed_individuals": parsed["n_analyzed_individuals"],
            "n_covariates": parsed["n_covariates"],
            "n_phenotypes": parsed["n_phenotypes"],
            "n_total_snps": parsed["n_total_snps"],
            "n_analyzed_snps": parsed["n_analyzed_snps"],
        }

        model_rows.append({
            **base,
            "n_total_individuals": parsed["n_total_individuals"],
            "n_analyzed_individuals": parsed["n_analyzed_individuals"],
            "n_covariates": parsed["n_covariates"],
            "n_phenotypes": parsed["n_phenotypes"],
            "n_total_snps": parsed["n_total_snps"],
            "n_analyzed_snps": parsed["n_analyzed_snps"],
            "reml_likelihood": parsed["reml_likelihood"],
        })

        for matrix_name, mat, semat in [("Vg", Vg, seVg), ("Ve", Ve, seVe)]:
            for i, trait_i in enumerate(TRAITS):
                for j, trait_j in enumerate(TRAITS):
                    matrix_rows.append({
                        **base,
                        "matrix": matrix_name,
                        "trait_1": trait_i,
                        "trait_2": trait_j,
                        "estimate": float(mat[i, j]),
                        "se_component": float(semat[i, j]),
                    })

        for i, trait in enumerate(TRAITS):
            total = Vg[i, i] + Ve[i, i]
            trait_rows.append({
                **base,
                "trait": trait,
                "Vg": float(Vg[i, i]),
                "se_Vg": float(seVg[i, i]),
                "Ve": float(Ve[i, i]),
                "se_Ve": float(seVe[i, i]),
                "genomic_variance_fraction": (
                    float(Vg[i, i] / total)
                    if np.isfinite(total) and total > 0 else np.nan
                ),
                "Vg_over_SE": (
                    float(Vg[i, i] / seVg[i, i]) if seVg[i, i] > 0 else np.nan
                ),
            })

        rg_raw = correlation_from_covariance(Vg, 0, 1)
        rg_report, rg_flag = bounded_for_reporting(rg_raw)
        re_raw = correlation_from_covariance(Ve, 0, 1)
        re_report, re_flag = bounded_for_reporting(re_raw)

        pair_rows.append({
            **base,
            "trait_1": TRAITS[0],
            "trait_2": TRAITS[1],
            "pair": f"{TRAITS[0]} – {TRAITS[1]}",
            "Vg_covariance": float(Vg[0, 1]),
            "se_Vg_covariance": float(seVg[0, 1]),
            "Vg_trait1": float(Vg[0, 0]),
            "Vg_trait2": float(Vg[1, 1]),
            "rg_raw_from_printed_components": rg_raw,
            "rg_report": rg_report,
            "genetic_correlation": rg_report,
            "rg_flag": rg_flag,
            "Ve_covariance": float(Ve[0, 1]),
            "se_Ve_covariance": float(seVe[0, 1]),
            "Ve_trait1": float(Ve[0, 0]),
            "Ve_trait2": float(Ve[1, 1]),
            "residual_correlation_raw": re_raw,
            "residual_correlation_report": re_report,
            "residual_correlation_flag": re_flag,
        })

        if not args.keep_association_files:
            clean_association_outputs(spec["prefix"])

    pairs = pd.DataFrame(pair_rows)
    traits = pd.DataFrame(trait_rows)
    matrices = pd.DataFrame(matrix_rows)
    models = pd.DataFrame(model_rows)

    pairs.to_csv(OUTDIR / "genetic_correlations_pairwise.csv", index=False)
    traits.to_csv(OUTDIR / "trait_variance_summary.csv", index=False)
    matrices.to_csv(OUTDIR / "variance_components_long.csv", index=False)
    models.to_csv(OUTDIR / "gemma_model_metadata.csv", index=False)

    print("\nGenetic-correlation summary:")
    print(pairs[[
        "transformation",
        "cross_covariate",
        "Vg_trait1",
        "Vg_covariance",
        "Vg_trait2",
        "rg_report",
        "Ve_covariance",
        "residual_correlation_report",
        "n_analyzed_individuals",
        "n_covariates",
        "n_analyzed_snps",
    ]].to_string(index=False))

    print(f"\nWritten results to: {OUTDIR}")
    print("NOTE: no rG CI is inferred from se(Vg) or se(CovG).")


if __name__ == "__main__":
    main()
