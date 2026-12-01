#!/usr/bin/env python3
"""Align genotype and phenotype records and calculate Box-Cox traits.

Inputs: Steps 01, 03 and 04 phenotype, sample and QC outputs.
Outputs: results/05_analysis_inputs/ (four traits and sample metadata).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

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
    parse_sample_suffix,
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
    """Fail clearly when a required column is missing."""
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


def clean_id(series: pd.Series) -> pd.Series:
    """Normalize sample/genotype identifiers while preserving missing values."""
    return (
        series.astype("string")
        .str.strip()
        .replace(
            {
                "": pd.NA,
                "nan": pd.NA,
                "None": pd.NA,
                "<NA>": pd.NA,
            }
        )
    )


def boxcox_transform(
    values: pd.Series,
    offset: float,
    phenotype_name: str,
) -> tuple[pd.Series, float]:
    """
    Fit and apply a Box-Cox transformation.

    The transformation is estimated on the exact final GWAS sample set.

    A fixed positive offset is added before fitting because disease
    percentages can contain zero.
    """
    numeric = pd.to_numeric(
        values,
        errors="coerce",
    )

    if numeric.isna().any():
        raise ValueError(
            f"{phenotype_name} contains missing/non-numeric values "
            "in the final analysis sample set."
        )

    shifted = numeric.to_numpy(
        dtype=float
    ) + float(offset)

    if np.any(shifted <= 0):
        raise ValueError(
            f"{phenotype_name} contains values that remain non-positive "
            f"after adding Box-Cox offset {offset}."
        )

    if np.unique(shifted).size < 2:
        raise ValueError(
            f"{phenotype_name} is constant; Box-Cox cannot be estimated."
        )

    transformed, lambda_value = stats.boxcox(
        shifted
    )

    return (
        pd.Series(
            transformed,
            index=values.index,
            dtype=float,
        ),
        float(lambda_value),
    )


def assign_cross(
    sample_id: str,
    boundary: int,
    focus_label: str,
    sunshine_label: str,
) -> tuple[str, int]:
    """
    Assign connected-RIL population membership.

    suffix < boundary  -> Focus x IPZ-24727, covariate 0
    suffix >= boundary -> Sunshine x IPZ-24727, covariate 1
    """
    suffix = parse_sample_suffix(
        sample_id
    )

    if suffix < boundary:
        return focus_label, 0

    return sunshine_label, 1

# Main

def main() -> None:
    config = load_config()

    analysis_year = int(
        get_config_value(
            config,
            "project.analysis_year",
        )
    )

    if analysis_year != 2025:
        raise ValueError(
            "Analysis requires year 2025, "
            f"but config specifies {analysis_year}."
        )

    # Load raw phenotypes from Step 01.
    phenotype_input = require_file(
        config_path(
            config,
            "paths.phenotype_results",
        )
        / "phenotypes_2025_raw.csv",
        label="Step-01 raw phenotype table",
    )

    # Load genotype and QC inputs.
    step04_dir = (
        configured_path('results/04_final_genotypes')
    )
    final_samples_input = require_file(
        step04_dir / "final_samples.csv",
        label="Step-04 final genotype sample list",
    )

    qc_table_path = (
        configured_path('results/03_genotype_qc/sample_qc.csv')
    )

    outdir = ensure_dir(
        configured_path('results/05_analysis_inputs')
    )

    final_phenotype_path = (
        outdir / "phenotypes_2025.csv"
    )

    final_metadata_path = (
        outdir / "sample_metadata_2025.csv"
    )

    ai_raw = str(
        get_config_value(
            config,
            "phenotypes.ai.output_name_raw",
        )
    )

    ai_boxcox = str(
        get_config_value(
            config,
            "phenotypes.ai.output_name_boxcox",
        )
    )

    visual_raw = str(
        get_config_value(
            config,
            "phenotypes.visual.output_name_raw",
        )
    )

    visual_boxcox = str(
        get_config_value(
            config,
            "phenotypes.visual.output_name_boxcox",
        )
    )

    transform_method = str(
        get_config_value(
            config,
            "transformation.method",
        )
    ).lower()

    boxcox_offset = float(
        get_config_value(
            config,
            "transformation.offset",
        )
    )

    fit_final_only = bool(
        get_config_value(
            config,
            "transformation.fit_on_final_gwas_samples_only",
        )
    )

    if transform_method != "boxcox":
        raise ValueError(
            "Set transformation.method to boxcox."
        )

    if not fit_final_only:
        raise ValueError(
            "Box-Cox parameters must be "
            "estimated only on the exact final GWAS sample set."
        )

    boundary = int(
        get_config_value(
            config,
            "population.split_sample_number",
        )
    )

    focus_label = str(
        get_config_value(
            config,
            "population.cross_labels.focus",
        )
    )

    sunshine_label = str(
        get_config_value(
            config,
            "population.cross_labels.sunshine",
        )
    )

    parent_ids = set(
        map(
            str,
            get_config_value(
                config,
                "population.parent_samples",
            ).keys(),
        )
    )

    # Header / snapshot

    print_step_header(
        "STEP 05 — PREPARE 2025 ANALYSIS INPUTS"
    )

    print_path(
        "Raw phenotypes:",
        phenotype_input,
    )
    print_path(
        "Final genotype samples:",
        final_samples_input,
    )
    print_path(
        "Final phenotypes:",
        final_phenotype_path,
    )
    print_path(
        "Sample metadata:",
        final_metadata_path,
    )

    print(
        f"Box-Cox offset:          {boxcox_offset}"
    )
    print(
        "Box-Cox fitting set:    exact final GWAS samples"
    )
    print(
        f"Cross boundary:          suffix < {boundary} = {focus_label}"
    )
    print(
        f"                         suffix >= {boundary} = {sunshine_label}"
    )

    write_parameter_snapshot(
        config,
        outdir / "parameters_used.json",
        sections=[
            "project",
            "paths",
            "phenotypes",
            "population",
            "transformation",
            "genotype_qc",
            "gwas",
            "reproducibility",
        ],
    )

    # 1. Load raw phenotype and final genotype sample sets

    phenotype = pd.read_csv(
        phenotype_input,
        low_memory=False,
    )

    phenotype.columns = (
        phenotype.columns
        .astype(str)
        .str.strip()
    )

    require_columns(
        phenotype,
        [
            "sample_id",
            "genotype_id",
            ai_raw,
            visual_raw,
        ],
        "Step-01 phenotype table",
    )

    phenotype["sample_id"] = clean_id(
        phenotype["sample_id"]
    )

    phenotype["genotype_id"] = clean_id(
        phenotype["genotype_id"]
    )

    if phenotype["sample_id"].isna().any():
        raise ValueError(
            "Step-01 phenotype table contains missing sample IDs."
        )

    if phenotype["sample_id"].duplicated().any():
        duplicates = phenotype.loc[
            phenotype["sample_id"].duplicated(
                keep=False
            ),
            "sample_id",
        ].tolist()

        raise ValueError(
            "Duplicate sample IDs in Step-01 phenotype table:\n"
            + "\n".join(
                f"  - {x}"
                for x in duplicates[:20]
            )
        )

    for column in (
        ai_raw,
        visual_raw,
    ):
        phenotype[column] = pd.to_numeric(
            phenotype[column],
            errors="coerce",
        )

        if phenotype[column].isna().any():
            raise ValueError(
                f"Raw phenotype {column!r} contains missing/non-numeric "
                "values before final sample intersection."
            )

    final_samples = pd.read_csv(
        final_samples_input,
        dtype={"sample_id": str},
    )

    require_columns(
        final_samples,
        ["sample_id"],
        "Step-04 final sample table",
    )

    final_samples["sample_id"] = clean_id(
        final_samples["sample_id"]
    )

    if final_samples["sample_id"].isna().any():
        raise ValueError(
            "Step-04 final sample table contains missing sample IDs."
        )

    if final_samples["sample_id"].duplicated().any():
        raise ValueError(
            "Step-04 final sample table contains duplicate sample IDs."
        )

    final_genotype_order = (
        final_samples["sample_id"]
        .astype(str)
        .tolist()
    )

    # Parent references must already be absent after Step 03.
    unexpected_parents = sorted(
        set(final_genotype_order)
        & parent_ids
    )

    if unexpected_parents:
        raise RuntimeError(
            "Parent reference samples unexpectedly remain in the "
            "final genotype dataset:\n"
            + "\n".join(
                f"  - {x}"
                for x in unexpected_parents
            )
        )

    phenotype_ids = set(
        phenotype["sample_id"].astype(str)
    )

    genotype_ids = set(
        final_genotype_order
    )

    analysis_ids = [
        sample_id
        for sample_id in final_genotype_order
        if sample_id in phenotype_ids
    ]

    if not analysis_ids:
        raise RuntimeError(
            "No samples overlap between final genotype and phenotype data."
        )

    # 2. Build a compact intersection audit

    qc_reason_map: dict[str, str] = {}

    if qc_table_path.exists():
        qc_table = pd.read_csv(
            qc_table_path,
            dtype={"sample_id": str},
        )

        if {
            "sample_id",
            "status",
            "exclusion_reason",
        }.issubset(qc_table.columns):
            qc_reason_map = dict(
                zip(
                    qc_table["sample_id"].astype(str),
                    qc_table[
                        "exclusion_reason"
                    ].fillna("").astype(str),
                )
            )

    union_ids = sorted(
        phenotype_ids | genotype_ids
    )

    audit_rows = []

    for sample_id in union_ids:
        in_phenotype = (
            sample_id in phenotype_ids
        )
        in_genotype = (
            sample_id in genotype_ids
        )
        included = (
            in_phenotype
            and in_genotype
        )

        if included:
            reason = ""
        elif in_phenotype and not in_genotype:
            reason = qc_reason_map.get(
                sample_id,
                "",
            )

            if not reason:
                reason = (
                    "not_retained_in_final_genotype_dataset"
                )
        else:
            reason = (
                "no_complete_2025_AI_visual_phenotype"
            )

        audit_rows.append(
            {
                "sample_id": sample_id,
                "has_complete_2025_phenotype": in_phenotype,
                "in_final_genotype_dataset": in_genotype,
                "included_in_final_analysis": included,
                "exclusion_reason": reason,
            }
        )

    intersection_audit = pd.DataFrame(
        audit_rows
    )

    intersection_audit.to_csv(
        outdir
        / "sample_intersection_audit.csv",
        index=False,
    )

    # 3. Construct exact analysis sample set in authoritative genotype order

    phenotype_lookup = (
        phenotype
        .set_index("sample_id")
    )

    analysis = (
        phenotype_lookup
        .loc[analysis_ids]
        .reset_index()
        .copy()
    )

    if analysis["sample_id"].tolist() != analysis_ids:
        raise RuntimeError(
            "Internal error: analysis sample order differs from "
            "the final genotype order."
        )

    # 4. Assign cross membership

    cross_labels = []
    cross_covariates = []

    for sample_id in analysis["sample_id"]:
        label, code = assign_cross(
            sample_id=str(sample_id),
            boundary=boundary,
            focus_label=focus_label,
            sunshine_label=sunshine_label,
        )

        cross_labels.append(
            label
        )
        cross_covariates.append(
            code
        )

    analysis["cross_membership"] = (
        cross_labels
    )
    analysis["cross_covariate"] = (
        np.asarray(
            cross_covariates,
            dtype=np.int8,
        )
    )

    # Optional consistency check against Step-03 metadata.
    if qc_table_path.exists():
        qc_table = pd.read_csv(
            qc_table_path,
            dtype={"sample_id": str},
        )

        if {
            "sample_id",
            "cross_membership",
        }.issubset(qc_table.columns):
            expected_cross = (
                qc_table[
                    ["sample_id", "cross_membership"]
                ]
                .drop_duplicates("sample_id")
                .set_index("sample_id")[
                    "cross_membership"
                ]
                .astype(str)
                .to_dict()
            )

            mismatches = []

            for row in analysis[
                ["sample_id", "cross_membership"]
            ].itertuples(index=False):
                old_label = expected_cross.get(
                    str(row.sample_id)
                )

                if (
                    old_label is not None
                    and old_label != str(
                        row.cross_membership
                    )
                ):
                    mismatches.append(
                        {
                            "sample_id": row.sample_id,
                            "assigned": row.cross_membership,
                            "step03": old_label,
                        }
                    )

            if mismatches:
                raise RuntimeError(
                    "Cross-membership assignment disagrees with "
                    f"Step-03 metadata:\n{mismatches[:20]}"
                )

    # 5. Fit Box-Cox transformations on exact final sample set

    ai_transformed, ai_lambda = (
        boxcox_transform(
            analysis[ai_raw],
            offset=boxcox_offset,
            phenotype_name=ai_raw,
        )
    )

    visual_transformed, visual_lambda = (
        boxcox_transform(
            analysis[visual_raw],
            offset=boxcox_offset,
            phenotype_name=visual_raw,
        )
    )

    analysis[ai_boxcox] = (
        ai_transformed
    )

    analysis[visual_boxcox] = (
        visual_transformed
    )

    # 6. Write analysis input files

    final_phenotypes = analysis[
        [
            "sample_id",
            ai_raw,
            visual_raw,
            ai_boxcox,
            visual_boxcox,
        ]
    ].copy()

    if final_phenotypes.isna().any().any():
        raise RuntimeError(
            "Final phenotype table contains missing values."
        )

    final_phenotypes.to_csv(
        final_phenotype_path,
        index=False,
    )

    final_metadata = analysis[
        [
            "sample_id",
            "genotype_id",
            "cross_membership",
            "cross_covariate",
        ]
    ].copy()

    final_metadata.to_csv(
        final_metadata_path,
        index=False,
    )

    # 7. Minimal summary including transformation parameters

    n_focus = int(
        (
            analysis["cross_membership"]
            == focus_label
        ).sum()
    )

    n_sunshine = int(
        (
            analysis["cross_membership"]
            == sunshine_label
        ).sum()
    )

    n_phenotype_only = int(
        len(
            phenotype_ids
            - genotype_ids
        )
    )

    n_genotype_only = int(
        len(
            genotype_ids
            - phenotype_ids
        )
    )

    summary = pd.DataFrame(
        [
            {
                "phenotype_complete_samples": len(
                    phenotype_ids
                ),
                "final_genotype_samples": len(
                    genotype_ids
                ),
                "final_analysis_samples": len(
                    analysis
                ),
                "phenotype_only_samples": (
                    n_phenotype_only
                ),
                "genotype_only_samples": (
                    n_genotype_only
                ),
                "focus_x_ipz_samples": n_focus,
                "sunshine_x_ipz_samples": (
                    n_sunshine
                ),
                "boxcox_offset": boxcox_offset,
                "ai_boxcox_lambda": ai_lambda,
                "visual_boxcox_lambda": (
                    visual_lambda
                ),
                "sample_order_source": (
                    "final_genotype_FAM_order"
                ),
            }
        ]
    )

    summary.to_csv(
        outdir
        / "analysis_input_summary.csv",
        index=False,
    )

    # 8. Final validation

    if (
        final_phenotypes["sample_id"]
        .astype(str)
        .tolist()
        !=
        final_metadata["sample_id"]
        .astype(str)
        .tolist()
    ):
        raise RuntimeError(
            "Final phenotype and metadata sample orders differ."
        )

    if (
        final_phenotypes["sample_id"]
        .astype(str)
        .tolist()
        != analysis_ids
    ):
        raise RuntimeError(
            "Final analysis files are not in authoritative "
            "final-genotype sample order."
        )

    if n_focus + n_sunshine != len(
        analysis
    ):
        raise RuntimeError(
            "Cross-membership counts do not sum to "
            "the final analysis sample count."
        )

    # Terminal summary

    print("\n" + "-" * 80)
    print("STEP 05 SUMMARY")
    print("-" * 80)

    print(
        f"Phenotype-complete 2025 samples:       {len(phenotype_ids)}"
    )
    print(
        f"Final genotype samples:                {len(genotype_ids)}"
    )
    print(
        f"Final analysis samples:                {len(analysis)}"
    )
    print(
        f"Phenotype-only samples excluded:       {n_phenotype_only}"
    )
    print(
        f"Genotype-only samples excluded:        {n_genotype_only}"
    )

    print("\nCross membership:")
    print(
        f"  {focus_label}: {n_focus}"
    )
    print(
        f"  {sunshine_label}: {n_sunshine}"
    )

    print("\nBox-Cox parameters:")
    print(
        f"  {ai_raw}: lambda = {ai_lambda:.8f}"
    )
    print(
        f"  {visual_raw}: lambda = {visual_lambda:.8f}"
    )
    print(
        f"  offset = {boxcox_offset}"
    )

    print("\nFinal phenotype columns:")
    for column in final_phenotypes.columns:
        print(
            f"  - {column}"
        )

    print("\nRetained outputs:")
    for filename in [
        "phenotypes_2025.csv",
        "sample_metadata_2025.csv",
        "sample_intersection_audit.csv",
        "analysis_input_summary.csv",
        "parameters_used.json",
    ]:
        print(
            f"  {outdir / filename}"
        )

    print(
        "\nPASS: 2025 analysis inputs created."
    )
    print(
        "All downstream GWAS analyses should use these files "
        "without further sample filtering."
    )


if __name__ == "__main__":
    main()
