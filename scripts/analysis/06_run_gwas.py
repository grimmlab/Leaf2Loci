#!/usr/bin/env python3
"""Run four primary GWAS scans and four GRM-only sensitivity scans.

Inputs: Steps 04–05 genotype/phenotype files; pinned permGWAS2 source.
Outputs: results/06_gwas/ (per-phenotype p-values, diagnostics and logs).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

# This script imports shared repository configuration from scripts/pipeline_utils.py.
SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = SCRIPT_DIR.parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from pipeline_utils import (
    configured_path,
    config_path,
    ensure_dir,
    get_config_value,
    load_config,
    print_path,
    print_step_header,
    require_file,
    write_parameter_snapshot,
)

# Helpers

def require_columns(
    df: pd.DataFrame,
    required: list[str],
    label: str,
) -> None:
    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{label} is missing required columns:\n"
            + "\n".join(
                f"  - {column}"
                for column in missing
            )
        )


def decode_h5_strings(
    values: np.ndarray,
) -> list[str]:
    decoded = []

    for value in values:
        if isinstance(value, bytes):
            decoded.append(
                value.decode("utf-8")
            )
        else:
            decoded.append(
                str(value)
            )

    return decoded


def reset_dir(
    path: Path,
) -> Path:
    if path.exists():
        shutil.rmtree(
            path
        )

    path.mkdir(
        parents=True,
        exist_ok=True,
    )

    return path


def get_git_commit(
    repo_dir: Path,
) -> str:
    try:
        completed = subprocess.run(
            [
                "git",
                "-C",
                str(repo_dir),
                "rev-parse",
                "HEAD",
            ],
            capture_output=True,
            text=True,
            check=False,
        )

        if completed.returncode == 0:
            commit = completed.stdout.strip()

            if commit:
                return commit

    except OSError:
        pass

    return "unknown"


def find_pvalue_file(
    output_dir: Path,
    phenotype: str,
) -> Path:
    expected = (
        output_dir
        / f"p_values_{phenotype}.csv"
    )

    if expected.exists():
        return expected

    candidates = [
        path
        for path in output_dir.iterdir()
        if (
            path.is_file()
            and phenotype in path.name
            and path.suffix.lower() == ".csv"
            and "p_value" in path.name.lower()
            and "min_p" not in path.name.lower()
        )
    ]

    if len(candidates) != 1:
        raise FileNotFoundError(
            "Could not identify exactly one full permGWAS p-value table "
            f"for {phenotype!r} in {output_dir}."
        )

    return candidates[0]


def validate_pvalue_file(
    *,
    path: Path,
    expected_rows: int,
) -> dict[str, Any]:
    """
    Validate GWAS output columns, row counts and p-values.

    Dosage 2 represents the Step-02 minor allele. No additional MAF
    filtering is applied during validation.
    """
    table = pd.read_csv(
        path,
        low_memory=False,
    )

    required = {
        "CHR",
        "POS",
        "p_value",
        "test_stat",
        "maf",
        "SE",
        "effect_size",
    }

    missing = (
        required
        - set(table.columns)
    )

    if missing:
        raise ValueError(
            f"{path.name} is missing required columns: {sorted(missing)}"
        )

    if len(table) != expected_rows:
        raise RuntimeError(
            f"{path.name}: expected {expected_rows} SNP rows, "
            f"observed {len(table)}."
        )

    p_values = pd.to_numeric(
        table["p_value"],
        errors="coerce",
    )

    if p_values.isna().any():
        raise ValueError(
            f"{path.name}: p_value contains missing/non-numeric values."
        )

    if (
        (p_values < 0)
        | (p_values > 1)
    ).any():
        raise ValueError(
            f"{path.name}: p-values outside [0,1]."
        )

    return {
        "result_rows": int(
            len(table)
        ),
        "minimum_p_value": float(
            p_values.min()
        ),
        "n_p_equal_1": int(
            np.isclose(
                p_values,
                1.0,
                rtol=0.0,
                atol=1e-12,
            ).sum()
        ),
        "n_negative_test_stat": int(
            (
                pd.to_numeric(
                    table["test_stat"],
                    errors="coerce",
                )
                < 0
            ).sum()
        ),
        "n_missing_se": int(
            pd.to_numeric(
                table["SE"],
                errors="coerce",
            ).isna().sum()
        ),
    }


def count_plot_files(
    output_dir: Path,
    phenotype: str,
) -> dict[str, int]:
    """
    Record plot presence without assuming an exact permGWAS filename convention.
    """
    files = [
        path
        for path in output_dir.iterdir()
        if (
            path.is_file()
            and phenotype in path.name
        )
    ]

    qq_count = sum(
        1
        for path in files
        if "qq" in path.name.lower()
    )

    manhattan_count = sum(
        1
        for path in files
        if (
            "manhattan" in path.name.lower()
            or "mplot" in path.name.lower()
        )
    )

    return {
        "qq_plot_files_detected": qq_count,
        "manhattan_plot_files_detected": manhattan_count,
    }


def run_one_scan(
    *,
    permgwas_script: Path,
    genotype_file: Path,
    phenotype_file: Path,
    phenotype: str,
    model_name: str,
    output_dir: Path,
    expected_rows: int,
    covariate_file: Path | None,
    covariate_column: str | None,
) -> tuple[dict[str, Any], str]:
    """
    Run one permGWAS scan.
    """

    command = [
        sys.executable,
        str(permgwas_script),
        "-x",
        str(genotype_file),
        "-y",
        str(phenotype_file),
        "-trait",
        phenotype,
        "-model",
        "lmm",
        # No additional MAF filtering.
        "-maf",
        "0",
        # Disable permutations.
        "-perm",
        "0",
        # Generate Manhattan and QQ plots.
        "-mplot",
        "-qqplot",
    ]

    if covariate_file is not None:
        if covariate_column is None:
            raise ValueError(
                "A covariate file was supplied without a covariate column."
            )

        command += [
            "-cov",
            str(covariate_file),
            "-cov_list",
            covariate_column,
        ]

    command += [
        "-out_dir",
        str(output_dir),
        "-out_file",
        phenotype,
    ]

    print(
        f"\n[{model_name}] {phenotype}",
        flush=True,
    )

    print(
        " ".join(command),
        flush=True,
    )

    started = time.time()

    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
    )

    elapsed = (
        time.time()
        - started
    )

    log_text = (
        "=" * 100
        + "\n"
        + f"MODEL: {model_name}\n"
        + f"PHENOTYPE: {phenotype}\n"
        + "COMMAND\n"
        + " ".join(command)
        + "\n\nSTDOUT\n"
        + completed.stdout
        + "\n\nSTDERR\n"
        + completed.stderr
        + "\n"
    )

    success = (
        completed.returncode
        == 0
    )

    pvalue_file = None
    validation: dict[str, Any] = {}
    plot_counts = {
        "qq_plot_files_detected": 0,
        "manhattan_plot_files_detected": 0,
    }

    if success:
        try:
            pvalue_file = find_pvalue_file(
                output_dir,
                phenotype,
            )

            validation = validate_pvalue_file(
                path=pvalue_file,
                expected_rows=expected_rows,
            )

            plot_counts = count_plot_files(
                output_dir,
                phenotype,
            )

        except Exception as exc:
            success = False

            log_text += (
                "\nPOST-RUN VALIDATION ERROR\n"
                + repr(exc)
                + "\n"
            )

            print(
                f"  POST-RUN VALIDATION FAILED: {exc}",
                flush=True,
            )

    if success:
        print(
            f"  PASS in {elapsed:.1f}s | "
            f"{validation['result_rows']} tested SNPs",
            flush=True,
        )

        print(
            "  Native permGWAS plots detected: "
            f"QQ={plot_counts['qq_plot_files_detected']}, "
            f"Manhattan={plot_counts['manhattan_plot_files_detected']}",
            flush=True,
        )

    else:
        print(
            f"  FAILED after {elapsed:.1f}s",
            flush=True,
        )

        if completed.returncode != 0:
            preview = (
                completed.stderr
                or completed.stdout
            )

            if preview:
                print(
                    preview[:2500],
                    flush=True,
                )

    result = {
        "model": model_name,
        "phenotype": phenotype,
        "success": success,
        "return_code": int(
            completed.returncode
        ),
        "runtime_seconds": float(
            elapsed
        ),
        "maf_filter": 0.0,
        "permutations": 0,
        "covariate": (
            covariate_column
            if covariate_file is not None
            else ""
        ),
        "pvalue_file": (
            str(pvalue_file)
            if pvalue_file is not None
            else ""
        ),
        **validation,
        **plot_counts,
    }

    return (
        result,
        log_text,
    )

# Main

def main() -> None:
    config = load_config()

    # Resolve repository paths

    permgwas_script = require_file(
        config_path(
            config,
            "paths.permgwas_entrypoint",
        ),
        label="permGWAS entrypoint",
    )

    permgwas_root = config_path(
        config,
        "paths.permgwas_root",
    )

    genotype_file = require_file(
        configured_path('results/04_final_genotypes/barley_population_morexV3.h5'),
        label="Canonical Step-04 additive-encoding genotype H5",
    )

    phenotype_file = require_file(
        configured_path('results/05_analysis_inputs/phenotypes_2025.csv'),
        label="Step-05 final phenotype file",
    )

    metadata_file = require_file(
        configured_path('results/05_analysis_inputs/sample_metadata_2025.csv'),
        label="Step-05 final sample metadata",
    )

    outdir = reset_dir(
        configured_path('results/06_gwas')
    )

    primary_dir = ensure_dir(
        outdir
        / "primary_grm_cross"
    )

    sensitivity_dir = ensure_dir(
        outdir
        / "sensitivity_grm_only"
    )

    temporary_dir = ensure_dir(
        outdir
        / "_temporary"
    )

    covariate_file = (
        temporary_dir
        / "cross_covariate.csv"
    )

    # Check that additional MAF filtering is disabled

    configured_maf = float(
        get_config_value(
            config,
            "gwas.maf_threshold",
        )
    )

    if not np.isclose(
        configured_maf,
        0.0,
        atol=1e-12,
    ):
        raise ValueError(
            "Step 06 requires no additional MAF "
            "filtering. "
            f"config.yaml currently has gwas.maf_threshold={configured_maf}. "
            "Set gwas.maf_threshold: 0.0 before running Step 06."
        )

    # Load four configured phenotypes

    phenotypes = [
        str(
            get_config_value(
                config,
                "phenotypes.ai.output_name_raw",
            )
        ),
        str(
            get_config_value(
                config,
                "phenotypes.visual.output_name_raw",
            )
        ),
        str(
            get_config_value(
                config,
                "phenotypes.ai.output_name_boxcox",
            )
        ),
        str(
            get_config_value(
                config,
                "phenotypes.visual.output_name_boxcox",
            )
        ),
    ]

    if len(
        set(
            phenotypes
        )
    ) != 4:
        raise ValueError(
            "The four configured final GWAS phenotype names are not unique."
        )

    # Validate phenotype / cross metadata

    phenotype_df = pd.read_csv(
        phenotype_file,
        low_memory=False,
    )

    require_columns(
        phenotype_df,
        [
            "sample_id",
            *phenotypes,
        ],
        "Final phenotype file",
    )

    phenotype_df["sample_id"] = (
        phenotype_df["sample_id"]
        .astype(str)
        .str.strip()
    )

    if phenotype_df["sample_id"].duplicated().any():
        raise ValueError(
            "Final phenotype file contains duplicate sample IDs."
        )

    for phenotype in phenotypes:
        values = pd.to_numeric(
            phenotype_df[
                phenotype
            ],
            errors="coerce",
        )

        if values.isna().any():
            raise ValueError(
                f"{phenotype} contains missing/non-numeric values."
            )

        if values.nunique() < 2:
            raise ValueError(
                f"{phenotype} is constant."
            )

    metadata = pd.read_csv(
        metadata_file,
        low_memory=False,
    )

    require_columns(
        metadata,
        [
            "sample_id",
            "cross_membership",
            "cross_covariate",
        ],
        "Final sample metadata",
    )

    metadata["sample_id"] = (
        metadata["sample_id"]
        .astype(str)
        .str.strip()
    )

    if (
        metadata["sample_id"].tolist()
        != phenotype_df["sample_id"].tolist()
    ):
        raise RuntimeError(
            "Final phenotype and sample-metadata sample IDs/order differ."
        )

    metadata["cross_covariate"] = pd.to_numeric(
        metadata[
            "cross_covariate"
        ],
        errors="coerce",
    )

    if metadata["cross_covariate"].isna().any():
        raise ValueError(
            "cross_covariate contains missing/non-numeric values."
        )

    if set(
        metadata[
            "cross_covariate"
        ]
        .astype(int)
        .unique()
    ) != {0, 1}:
        raise ValueError(
            "cross_covariate must contain exactly the levels 0 and 1."
        )

    metadata[
        [
            "sample_id",
            "cross_covariate",
        ]
    ].to_csv(
        covariate_file,
        index=False,
    )

    # Validate the canonical Step-04 H5

    with h5py.File(
        genotype_file,
        "r",
    ) as handle:
        required_h5 = {
            "sample_ids",
            "true_snp_ids",
            "snps",
        }

        missing_h5 = (
            required_h5
            - set(
                handle.keys()
            )
        )

        if missing_h5:
            raise ValueError(
                "Canonical H5 is missing required datasets:\n"
                + "\n".join(
                    f"  - {name}"
                    for name in sorted(
                        missing_h5
                    )
                )
            )

        genotype_samples = decode_h5_strings(
            handle[
                "sample_ids"
            ][:]
        )

        genotype_markers = decode_h5_strings(
            handle[
                "true_snp_ids"
            ][:]
        )

        genotype_shape = tuple(
            handle[
                "snps"
            ].shape
        )

    if genotype_shape != (
        len(
            genotype_samples
        ),
        len(
            genotype_markers
        ),
    ):
        raise RuntimeError(
            "Canonical H5 genotype matrix dimensions disagree with its "
            "sample/marker IDs."
        )

    analysis_samples = (
        phenotype_df[
            "sample_id"
        ]
        .astype(str)
        .tolist()
    )

    missing_analysis_samples = sorted(
        set(
            analysis_samples
        )
        - set(
            genotype_samples
        )
    )

    if missing_analysis_samples:
        raise RuntimeError(
            "Some Step-05 analysis samples are absent from the canonical H5:\n"
            + "\n".join(
                f"  - {sample_id}"
                for sample_id
                in missing_analysis_samples
            )
        )

    # Validate primary/sensitivity model semantics from config

    configured_primary_covariates = list(
        get_config_value(
            config,
            "gwas.fixed_covariates",
        )
    )

    accepted_primary_labels = {
        "cross_membership",
        "cross_covariate",
    }

    if (
        len(
            configured_primary_covariates
        ) != 1
        or configured_primary_covariates[
            0
        ] not in accepted_primary_labels
    ):
        raise ValueError(
            "Primary GWAS config must contain exactly one connected-RIL "
            "cross covariate (cross_membership or cross_covariate). "
            f"Observed: {configured_primary_covariates}"
        )

    configured_sensitivity_covariates = list(
        get_config_value(
            config,
            "gwas.sensitivity_model.fixed_covariates",
        )
    )

    if configured_sensitivity_covariates:
        raise ValueError(
            "GRM-only sensitivity model must not contain fixed covariates. "
            f"Observed: {configured_sensitivity_covariates}"
        )

    # Provenance

    permgwas_commit = get_git_commit(
        permgwas_root
    )

    write_parameter_snapshot(
        config,
        outdir
        / "parameters_used.json",
        sections=[
            "project",
            "paths",
            "phenotypes",
            "population",
            "transformation",
            "genotype_qc",
            "gwas",
            "tools",
            "reproducibility",
        ],
    )

    # Header

    print_step_header(
        "STEP 06 — RUN 2025 GWAS"
    )

    print_path(
        "permGWAS:",
        permgwas_script,
    )

    print_path(
        "Canonical genotypes:",
        genotype_file,
    )

    print_path(
        "Phenotypes:",
        phenotype_file,
    )

    print_path(
        "Sample metadata:",
        metadata_file,
    )

    print_path(
        "Output directory:",
        outdir,
    )

    print(
        f"permGWAS git commit:      {permgwas_commit}"
    )

    print(
        f"Canonical H5 dimensions:  "
        f"{len(genotype_samples)} samples x "
        f"{len(genotype_markers)} SNPs"
    )

    print(
        f"Analysis samples:          {len(analysis_samples)}"
    )

    print(
        f"GWAS-tested SNPs:          {len(genotype_markers)}"
    )

    print(
        "Additional MAF filter:    none (-maf 0)"
    )

    print(
        "GWAS genotype encoding:   0=major/major, 1=heterozygous, 2=minor/minor"
    )

    print(
        "Primary model:            LMM + GRM + cross membership"
    )

    print(
        "Sensitivity model:        LMM + GRM only"
    )

    print(
        "Native plots:             Manhattan + QQ"
    )

    print("\nCross counts:")

    for label, count in (
        metadata[
            "cross_membership"
        ]
        .value_counts()
        .to_dict()
        .items()
    ):
        print(
            f"  {label}: {count}"
        )

    print("\nPhenotypes:")

    for phenotype in phenotypes:
        print(
            f"  - {phenotype}"
        )

    # Run 4 primary + 4 sensitivity scans

    results: list[
        dict[str, Any]
    ] = []

    log_sections: list[
        str
    ] = []

    for phenotype in phenotypes:
        result, log_text = run_one_scan(
            permgwas_script=permgwas_script,
            genotype_file=genotype_file,
            phenotype_file=phenotype_file,
            phenotype=phenotype,
            model_name="primary_grm_cross",
            output_dir=primary_dir,
            expected_rows=len(
                genotype_markers
            ),
            covariate_file=covariate_file,
            covariate_column="cross_covariate",
        )

        results.append(
            result
        )

        log_sections.append(
            log_text
        )

    for phenotype in phenotypes:
        result, log_text = run_one_scan(
            permgwas_script=permgwas_script,
            genotype_file=genotype_file,
            phenotype_file=phenotype_file,
            phenotype=phenotype,
            model_name="sensitivity_grm_only",
            output_dir=sensitivity_dir,
            expected_rows=len(
                genotype_markers
            ),
            covariate_file=None,
            covariate_column=None,
        )

        results.append(
            result
        )

        log_sections.append(
            log_text
        )

    summary = pd.DataFrame(
        results
    )

    summary.insert(
        0,
        "permgwas_git_commit",
        permgwas_commit,
    )

    summary.insert(
        1,
        "analysis_samples",
        len(
            analysis_samples
        ),
    )

    summary.insert(
        2,
        "canonical_genotype_samples",
        len(
            genotype_samples
        ),
    )

    summary.insert(
        3,
        "tested_markers",
        len(
            genotype_markers
        ),
    )

    summary.to_csv(
        outdir
        / "gwas_run_summary.csv",
        index=False,
    )

    (
        outdir
        / "06_run_gwas.log"
    ).write_text(
        "\n\n".join(
            log_sections
        )
        + "\n",
        encoding="utf-8",
    )

    # The covariate is fully derivable from Step-05 metadata.
    shutil.rmtree(
        temporary_dir,
        ignore_errors=True,
    )

    # Final summary

    n_success = int(
        summary[
            "success"
        ].sum()
    )

    n_failed = int(
        (
            ~summary[
                "success"
            ]
        ).sum()
    )

    print("\n" + "-" * 80)
    print("STEP 06 SUMMARY")
    print("-" * 80)

    print(
        f"Requested scans:           {len(summary)}"
    )

    print(
        f"Successful scans:          {n_success}"
    )

    print(
        f"Failed scans:              {n_failed}"
    )

    print(
        f"Tested SNPs per scan:      {len(genotype_markers)}"
    )

    print(
        "MAF filtering:             none"
    )

    print("\nBy model:")

    for model_name, group in summary.groupby(
        "model",
        sort=False,
    ):
        print(
            f"  {model_name}: "
            f"{int(group['success'].sum())}/{len(group)} successful"
        )

    print("\nNative permGWAS plotting:")

    for row in summary.itertuples(
        index=False
    ):
        print(
            f"  {row.model} | {row.phenotype}: "
            f"QQ={row.qq_plot_files_detected}, "
            f"Manhattan={row.manhattan_plot_files_detected}"
        )

    print("\nRetained outputs:")

    print(
        f"  {outdir / 'gwas_run_summary.csv'}"
    )

    print(
        f"  {outdir / 'parameters_used.json'}"
    )

    print(
        f"  {outdir / '06_run_gwas.log'}"
    )

    print(
        f"  {primary_dir}/"
    )

    print(
        f"  {sensitivity_dir}/"
    )

    if n_failed:
        failed = summary.loc[
            ~summary[
                "success"
            ],
            [
                "model",
                "phenotype",
            ],
        ]

        raise RuntimeError(
            "One or more GWAS scans or validations failed.\n"
            + failed.to_string(
                index=False
            )
        )

    print(
        "\nPASS: all eight GWAS scans completed "
        "using the canonical 15,918-SNP genotype matrix."
    )


if __name__ == "__main__":
    main()
