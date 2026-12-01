#!/usr/bin/env python3
"""Construct 2025 AI median and visual midpoint phenotype inputs.

Inputs: Leaf-level Ramularia and visual-score CSVs configured in config.yaml.
Outputs: results/01_phenotypes/ (phenotypes_2025_raw.csv and audits).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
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


# Generic helpers

def require_columns(
    df: pd.DataFrame,
    required: list[str],
    label: str,
) -> None:
    """Raise a clear error when expected columns are absent."""
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(
            f"{label} is missing required columns:\n"
            + "\n".join(f"  - {col}" for col in missing)
        )


def clean_id(series: pd.Series) -> pd.Series:
    """Standardize identifier columns while preserving missing values."""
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


def load_visual_midpoint_scale(
    config: dict,
) -> tuple[dict[int, tuple[float, float]], dict[int, float]]:
    """
    Read the official visual-score percentage ranges from config.yaml.

    Returns
    -------
    range_scale
        score -> (low_pct, high_pct)

    midpoint_scale
        score -> midpoint_pct
    """
    raw_scale = get_config_value(
        config,
        "phenotypes.visual.midpoint_scale",
    )

    if not isinstance(raw_scale, dict):
        raise TypeError(
            "phenotypes.visual.midpoint_scale must be a YAML mapping."
        )

    range_scale: dict[int, tuple[float, float]] = {}

    for raw_score, bounds in raw_scale.items():
        score = int(raw_score)

        if (
            not isinstance(bounds, (list, tuple))
            or len(bounds) != 2
        ):
            raise ValueError(
                "Each visual midpoint-scale entry must contain "
                f"[low, high]. Problem at score {score}: {bounds}"
            )

        low = float(bounds[0])
        high = float(bounds[1])

        if low > high:
            raise ValueError(
                f"Invalid visual-score range at score {score}: "
                f"{low} > {high}"
            )

        range_scale[score] = (low, high)

    expected_scores = set(range(10))

    if set(range_scale) != expected_scores:
        raise ValueError(
            "Visual midpoint scale must define exactly scores 0 through 9.\n"
            f"Observed: {sorted(range_scale)}"
        )

    midpoint_scale = {
        score: (low + high) / 2.0
        for score, (low, high) in range_scale.items()
    }

    return range_scale, midpoint_scale


def create_visual_mapping_table(
    range_scale: dict[int, tuple[float, float]],
    midpoint_scale: dict[int, float],
) -> pd.DataFrame:
    """Create the auditable ordinal-score -> percentage conversion table."""
    rows = []

    for score in sorted(range_scale):
        low, high = range_scale[score]

        rows.append(
            {
                "visual_score": score,
                "range_low_pct": low,
                "range_high_pct": high,
                "midpoint_pct": midpoint_scale[score],
            }
        )

    return pd.DataFrame(rows)


# Main analysis

def main() -> None:
    config = load_config()

    # Configuration

    analysis_year = int(
        get_config_value(config, "project.analysis_year")
    )

    if analysis_year != 2025:
        raise ValueError(
            "Phenotype preparation requires analysis year 2025, "
            f"but config specifies {analysis_year}."
        )

    leaf_file = require_file(
        config_path(config, "paths.leaf_phenotypes_2025"),
        label="2025 leaf-level phenotype file",
    )

    visual_file = require_file(
        config_path(config, "paths.visual_scores_2025"),
        label="2025 visual-score file",
    )

    outdir = ensure_dir(
        config_path(config, "paths.phenotype_results")
    )

    ai_value_col = str(
        get_config_value(
            config,
            "phenotypes.ai.leaf_value_column",
        )
    )

    ai_genotype_col = str(
        get_config_value(
            config,
            "phenotypes.ai.genotype_column",
        )
    )

    ai_aggregation = str(
        get_config_value(
            config,
            "phenotypes.ai.aggregation",
        )
    ).lower()

    ai_output_raw = str(
        get_config_value(
            config,
            "phenotypes.ai.output_name_raw",
        )
    )

    visual_sample_col = str(
        get_config_value(
            config,
            "phenotypes.visual.sample_id_column",
        )
    )

    visual_genotype_col = str(
        get_config_value(
            config,
            "phenotypes.visual.genotype_column",
        )
    )

    visual_score_col = str(
        get_config_value(
            config,
            "phenotypes.visual.score_column",
        )
    )

    visual_output_raw = str(
        get_config_value(
            config,
            "phenotypes.visual.output_name_raw",
        )
    )

    if ai_aggregation != "median":
        raise ValueError(
            "AI aggregation must be 'median'. "
            f"Config currently specifies {ai_aggregation!r}."
        )

    visual_range_scale, visual_midpoint_scale = (
        load_visual_midpoint_scale(config)
    )

    # Configuration summary and parameter snapshot

    print_step_header(
        "STEP 01 — PREPARE RAW 2025 RAMULARIA PHENOTYPES"
    )

    print(f"Analysis year:           {analysis_year}")
    print(f"AI aggregation:          {ai_aggregation}")
    print("Visual conversion:       ordinal score -> official midpoint %")
    print_path("Leaf input:", leaf_file)
    print_path("Visual input:", visual_file)
    print_path("Output directory:", outdir)

    write_parameter_snapshot(
        config=config,
        output_file=outdir / "parameters_used.json",
        sections=[
            "project",
            "paths",
            "phenotypes",
            "transformation",
            "reproducibility",
        ],
    )

    # 1. Leaf-level AI data

    leaf = pd.read_csv(
        leaf_file,
        low_memory=False,
    )
    leaf.columns = (
        leaf.columns.astype(str).str.strip()
    )

    require_columns(
        leaf,
        [ai_genotype_col, ai_value_col],
        "Leaf-level phenotype file",
    )

    leaf[ai_genotype_col] = clean_id(
        leaf[ai_genotype_col]
    )

    leaf[ai_value_col] = pd.to_numeric(
        leaf[ai_value_col],
        errors="coerce",
    )

    if leaf[ai_genotype_col].isna().any():
        raise ValueError(
            "Missing genotype IDs in leaf-level phenotype data."
        )

    if leaf[ai_value_col].isna().any():
        n_bad = int(
            leaf[ai_value_col].isna().sum()
        )
        raise ValueError(
            f"{n_bad} leaf rows contain missing/non-numeric "
            f"{ai_value_col!r} values."
        )

    outside_percentage_range = (
        (leaf[ai_value_col] < 0)
        | (leaf[ai_value_col] > 100)
    )

    if outside_percentage_range.any():
        bad = leaf.loc[
            outside_percentage_range,
            [ai_genotype_col, ai_value_col],
        ].head(20)

        raise ValueError(
            "Leaf-level Ramularia percentages outside [0, 100] "
            "were found.\n\n"
            + bad.to_string(index=False)
        )

    ai = (
        leaf
        .groupby(ai_genotype_col, as_index=False)
        .agg(
            **{
                ai_output_raw: (
                    ai_value_col,
                    "median",
                ),
                "n_leaves": (
                    ai_value_col,
                    "size",
                ),
            }
        )
        .rename(
            columns={
                ai_genotype_col: "genotype_id"
            }
        )
    )

    if ai["genotype_id"].duplicated().any():
        raise ValueError(
            "Internal error: duplicate genotype IDs after AI aggregation."
        )

    # 2. Visual-score data

    visual = pd.read_csv(
        visual_file,
        low_memory=False,
    )
    visual.columns = (
        visual.columns.astype(str).str.strip()
    )

    require_columns(
        visual,
        [
            visual_sample_col,
            visual_genotype_col,
            visual_score_col,
        ],
        "Visual-score file",
    )

    visual = visual[
        [
            visual_sample_col,
            visual_genotype_col,
            visual_score_col,
        ]
    ].copy()

    visual = visual.rename(
        columns={
            visual_sample_col: "sample_id",
            visual_genotype_col: "genotype_id",
            visual_score_col: "visual_score",
        }
    )

    visual["sample_id"] = clean_id(
        visual["sample_id"]
    )
    visual["genotype_id"] = clean_id(
        visual["genotype_id"]
    )
    visual["visual_score"] = pd.to_numeric(
        visual["visual_score"],
        errors="coerce",
    )

    if visual["sample_id"].isna().any():
        raise ValueError(
            "Missing sample IDs in visual-score data."
        )

    if visual["genotype_id"].isna().any():
        raise ValueError(
            "Missing genotype IDs in visual-score data."
        )

    if visual["sample_id"].duplicated().any():
        duplicates = (
            visual.loc[
                visual["sample_id"].duplicated(
                    keep=False
                ),
                "sample_id",
            ]
            .unique()
            .tolist()
        )

        raise ValueError(
            "Duplicate sample IDs in visual-score data:\n"
            + "\n".join(
                f"  - {x}"
                for x in duplicates[:20]
            )
        )

    if visual["genotype_id"].duplicated().any():
        duplicates = (
            visual.loc[
                visual["genotype_id"].duplicated(
                    keep=False
                ),
                "genotype_id",
            ]
            .unique()
            .tolist()
        )

        raise ValueError(
            "Duplicate genotype IDs in visual-score data:\n"
            + "\n".join(
                f"  - {x}"
                for x in duplicates[:20]
            )
        )

    invalid_score = (
        visual["visual_score"].isna()
        | ((visual["visual_score"] % 1) != 0)
        | ~visual["visual_score"].isin(
            sorted(visual_midpoint_scale)
        )
    )

    if invalid_score.any():
        bad = visual.loc[
            invalid_score,
            [
                "sample_id",
                "genotype_id",
                "visual_score",
            ],
        ]

        raise ValueError(
            "Invalid visual scores found. Expected integer scores "
            "defined by config.yaml.\n\n"
            + bad.to_string(index=False)
        )

    visual["visual_score"] = (
        visual["visual_score"].astype(int)
    )

    visual[visual_output_raw] = (
        visual["visual_score"]
        .map(visual_midpoint_scale)
        .astype(float)
    )

    if visual[visual_output_raw].isna().any():
        raise ValueError(
            "At least one visual score could not be converted "
            "to midpoint percentage."
        )

    # 3. Unmatched-record audit

    ai_genotypes = set(
        ai["genotype_id"].dropna()
    )
    visual_genotypes = set(
        visual["genotype_id"].dropna()
    )

    unmatched_rows: list[dict] = []

    for genotype_id in sorted(
        ai_genotypes - visual_genotypes
    ):
        unmatched_rows.append(
            {
                "source": "AI_only",
                "sample_id": pd.NA,
                "genotype_id": genotype_id,
                "reason": (
                    "AI genotype has no visual-score mapping"
                ),
            }
        )

    for genotype_id in sorted(
        visual_genotypes - ai_genotypes
    ):
        row = visual.loc[
            visual["genotype_id"] == genotype_id,
            ["sample_id", "genotype_id"],
        ].iloc[0]

        unmatched_rows.append(
            {
                "source": "visual_only",
                "sample_id": row["sample_id"],
                "genotype_id": genotype_id,
                "reason": (
                    "visual genotype has no AI leaf phenotype"
                ),
            }
        )

    unmatched = pd.DataFrame(
        unmatched_rows,
        columns=[
            "source",
            "sample_id",
            "genotype_id",
            "reason",
        ],
    )

    unmatched.to_csv(
        outdir / "unmatched_records.csv",
        index=False,
    )

    # 4. Construct matched raw phenotype table

    merged = visual.merge(
        ai,
        on="genotype_id",
        how="inner",
        validate="one_to_one",
    )

    if merged["sample_id"].duplicated().any():
        raise ValueError(
            "Internal error: duplicate sample IDs after "
            "AI/visual merge."
        )

    merged = (
        merged
        .sort_values("sample_id")
        .reset_index(drop=True)
    )

    phenotype_out = merged[
        [
            "sample_id",
            "genotype_id",
            ai_output_raw,
            visual_output_raw,
        ]
    ].copy()

    phenotype_out.to_csv(
        outdir / "phenotypes_2025_raw.csv",
        index=False,
    )

    # 5. Audit outputs

    audit = merged[
        [
            "sample_id",
            "genotype_id",
            "n_leaves",
            ai_output_raw,
            "visual_score",
            visual_output_raw,
        ]
    ].copy()

    audit.to_csv(
        outdir / "phenotype_audit_2025.csv",
        index=False,
    )

    create_visual_mapping_table(
        range_scale=visual_range_scale,
        midpoint_scale=visual_midpoint_scale,
    ).to_csv(
        outdir / "visual_score_mapping.csv",
        index=False,
    )

    summary_rows: list[dict] = []

    for col in [
        ai_output_raw,
        visual_output_raw,
    ]:
        x = pd.to_numeric(
            merged[col],
            errors="coerce",
        )

        summary_rows.append(
            {
                "phenotype": col,
                "n": int(x.notna().sum()),
                "mean": float(x.mean()),
                "sd": float(x.std()),
                "min": float(x.min()),
                "median": float(x.median()),
                "max": float(x.max()),
            }
        )

    pd.DataFrame(
        summary_rows
    ).to_csv(
        outdir / "phenotype_summary.csv",
        index=False,
    )

    # 6. Terminal audit

    print("\n" + "-" * 78)
    print("STEP 01 SUMMARY")
    print("-" * 78)

    print(
        f"Leaf rows:                 {len(leaf)}"
    )
    print(
        f"AI genotypes:              {len(ai)}"
    )
    print(
        f"Visual rows/genotypes:     {len(visual)}"
    )
    print(
        f"Matched phenotype records: {len(merged)}"
    )
    print(
        "AI-only genotypes:         "
        f"{len(ai_genotypes - visual_genotypes)}"
    )
    print(
        "Visual-only genotypes:     "
        f"{len(visual_genotypes - ai_genotypes)}"
    )

    if len(merged) > 0:
        print("\nLeaf count per matched genotype:")
        print(
            f"  min={int(merged['n_leaves'].min())}, "
            f"median={float(merged['n_leaves'].median()):.1f}, "
            f"max={int(merged['n_leaves'].max())}"
        )

    print("\nOutputs:")
    for filename in [
        "phenotypes_2025_raw.csv",
        "phenotype_audit_2025.csv",
        "visual_score_mapping.csv",
        "unmatched_records.csv",
        "phenotype_summary.csv",
        "parameters_used.json",
    ]:
        print(
            f"  {outdir / filename}"
        )

    print(
        "\nPASS: raw 2025 phenotype preparation completed."
    )
    print(
        "NOTE: Box-Cox transformation is deferred "
        "until the exact GWAS sample set is established."
    )


if __name__ == "__main__":
    main()
