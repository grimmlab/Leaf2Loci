#!/usr/bin/env python3
"""Compare allelic effects at identical lead markers across phenotypes.

Inputs: Steps 04–09 aligned genotype, GWAS and locus tables.
Outputs: results/10_same_snp_effects/ (effect comparisons and figures).
"""

from __future__ import annotations

import argparse
import json
import re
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

# Import shared pipeline utilities.
SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = SCRIPT_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from pipeline_utils import (
    configured_path,
    REPO_ROOT,
    config_path,
    ensure_dir,
    get_config_value,
    load_config,
    print_path,
    print_step_header,
    require_file,
    write_parameter_snapshot,
)


MODEL_INFO = {
    "primary_grm_cross": {
        "label": "GRM + cross membership",
        "role": "primary",
        "gwas_subdir": "primary_grm_cross",
        "overlap_path_key": "paths.overlap_results",
        "effect_path_key": "paths.effect_results",
        "default_overlap_dir": "results/09_overlap",
        "default_effect_dir": "results/10_same_snp_effects",
    },
    "sensitivity_grm_only": {
        "label": "GRM only",
        "role": "sensitivity",
        "gwas_subdir": "sensitivity_grm_only",
        "overlap_path_key": "paths.grm_only_overlap_results",
        "effect_path_key": "paths.grm_only_effect_results",
        "default_overlap_dir": "results/grm_only/09_overlap",
        "default_effect_dir": "results/grm_only/10_same_snp_effects",
    },
}

# Generic helpers


def optional_config_value(
    config: dict[str, Any],
    dotted_key: str,
    default: Any,
) -> Any:
    current: Any = config

    for part in dotted_key.split("."):
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]

    return default if current is None else current


def resolve_repo_relative(value: str) -> Path:
    path = Path(str(value))

    if path.is_absolute():
        raise ValueError(
            f"Expected repository-relative path, observed absolute path: {path}"
        )

    return configured_path(path)


def resolve_config_path_or_default(
    config: dict[str, Any],
    key: str,
    default: str,
) -> Path:
    return resolve_repo_relative(
        str(
            optional_config_value(
                config,
                key,
                default,
            )
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=sorted(MODEL_INFO),
        default="primary_grm_cross",
    )

    parser.add_argument(
        "--overlap-dir",
        default=None,
        help="Optional repository-relative Step-09 overlap directory.",
    )

    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional repository-relative Step-10 output directory.",
    )

    return parser.parse_args()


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
            f"{label} is missing required columns: {missing}"
        )


def normalize_chromosome(value: Any) -> str:
    text = str(value).strip()
    match = re.search(r"(\d+)", text)

    if match:
        return str(int(match.group(1)))

    return text


def decode_h5_strings(values: Any) -> list[str]:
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


def sign_label(beta: Any) -> str:
    value = pd.to_numeric(
        pd.Series(
            [beta]
        ),
        errors="coerce",
    ).iloc[0]

    if pd.isna(value):
        return "missing"

    value = float(value)

    if value > 0:
        return "positive"

    if value < 0:
        return "negative"

    return "zero"


def direction_concordant(
    beta_ai: Any,
    beta_visual: Any,
) -> bool | pd._libs.missing.NAType:
    a = pd.to_numeric(
        pd.Series(
            [beta_ai]
        ),
        errors="coerce",
    ).iloc[0]

    b = pd.to_numeric(
        pd.Series(
            [beta_visual]
        ),
        errors="coerce",
    ).iloc[0]

    if pd.isna(a) or pd.isna(b):
        return pd.NA

    a = float(a)
    b = float(b)

    if a == 0.0 or b == 0.0:
        return pd.NA

    return bool(
        np.sign(a)
        == np.sign(b)
    )

# Analysis metadata


def phenotype_metadata(
    config: dict[str, Any],
) -> dict[str, dict[str, str]]:
    return {
        "raw": {
            "ai": str(
                get_config_value(
                    config,
                    "phenotypes.ai.output_name_raw",
                )
            ),
            "visual": str(
                get_config_value(
                    config,
                    "phenotypes.visual.output_name_raw",
                )
            ),
            "comparison_id": "AI_vs_VIS_raw",
        },
        "boxcox": {
            "ai": str(
                get_config_value(
                    config,
                    "phenotypes.ai.output_name_boxcox",
                )
            ),
            "visual": str(
                get_config_value(
                    config,
                    "phenotypes.visual.output_name_boxcox",
                )
            ),
            "comparison_id": "AI_vs_VIS_boxcox",
        },
    }

# Step-09 shared loci


def load_primary_matches(
    path: Path,
    metadata: dict[str, dict[str, str]],
) -> dict[str, pd.DataFrame]:
    matches = pd.read_csv(
        path,
        low_memory=False,
    )

    require_columns(
        matches,
        [
            "comparison_id",
            "left_locus_id",
            "right_locus_id",
            "left_lead_snp",
            "right_lead_snp",
            "left_lead_p",
            "right_lead_p",
            "same_lead_snp",
            "overlap_bp",
            "overlap_fraction_smaller",
        ],
        "Step-09 pairwise_primary_matches.csv",
    )

    result = {}

    for representation, info in metadata.items():
        subset = matches.loc[
            matches[
                "comparison_id"
            ].astype(str)
            == info[
                "comparison_id"
            ]
        ].copy()

        if subset.empty:
            raise ValueError(
                f"No Step-09 matches found for {info['comparison_id']}."
            )

        subset[
            "ai_locus_id"
        ] = (
            subset[
                "left_locus_id"
            ]
            .astype(str)
        )

        subset[
            "visual_locus_id"
        ] = (
            subset[
                "right_locus_id"
            ]
            .astype(str)
        )

        subset[
            "ai_lead_snp"
        ] = (
            subset[
                "left_lead_snp"
            ]
            .astype(str)
            .str.strip()
        )

        subset[
            "visual_lead_snp"
        ] = (
            subset[
                "right_lead_snp"
            ]
            .astype(str)
            .str.strip()
        )

        subset[
            "same_lead_snp"
        ] = (
            subset[
                "ai_lead_snp"
            ]
            == subset[
                "visual_lead_snp"
            ]
        )

        subset[
            "shared_locus_index"
        ] = np.arange(
            1,
            len(subset)
            + 1,
            dtype=int,
        )

        result[
            representation
        ] = subset.reset_index(
            drop=True
        )

    return result


def validate_match_counts(
    matches: dict[str, pd.DataFrame],
    summary_file: Path,
    metadata: dict[str, dict[str, str]],
) -> None:
    summary = pd.read_csv(
        summary_file,
        low_memory=False,
    )

    require_columns(
        summary,
        [
            "comparison_id",
            "n_matched_shared_loci",
            "jaccard",
        ],
        "Step-09 pairwise_overlap_summary.csv",
    )

    for representation, info in metadata.items():
        rows = summary.loc[
            summary[
                "comparison_id"
            ].astype(str)
            == info[
                "comparison_id"
            ]
        ]

        if len(rows) != 1:
            raise RuntimeError(
                f"Could not resolve Step-09 summary row {info['comparison_id']}."
            )

        expected = int(
            rows.iloc[
                0
            ][
                "n_matched_shared_loci"
            ]
        )

        observed = len(
            matches[
                representation
            ]
        )

        if observed != expected:
            raise RuntimeError(
                f"Step-09 match count mismatch for {representation}: "
                f"matches file={observed}, summary={expected}."
            )

# Exact SNP-ID mapping


def load_marker_manifest(
    path: Path,
) -> pd.DataFrame:
    manifest = pd.read_csv(
        path,
        low_memory=False,
    )

    require_columns(
        manifest,
        [
            "snp_id",
            "CHR",
            "POS",
        ],
        "Step-07 marker_mac_manifest.csv",
    )

    manifest = manifest.copy()

    manifest[
        "snp_id"
    ] = (
        manifest[
            "snp_id"
        ]
        .astype(str)
        .str.strip()
    )

    manifest[
        "chromosome_norm"
    ] = (
        manifest[
            "CHR"
        ]
        .map(
            normalize_chromosome
        )
    )

    manifest[
        "position_bp"
    ] = pd.to_numeric(
        manifest[
            "POS"
        ],
        errors="coerce",
    )

    if manifest[
        "position_bp"
    ].isna().any():
        raise ValueError(
            "Step-07 marker manifest contains invalid positions."
        )

    manifest[
        "position_bp"
    ] = manifest[
        "position_bp"
    ].astype(
        np.int64
    )

    if manifest[
        "snp_id"
    ].duplicated().any():
        raise ValueError(
            "Step-07 marker manifest contains duplicate SNP IDs."
        )

    manifest[
        "_marker_row"
    ] = np.arange(
        len(
            manifest
        ),
        dtype=np.int64,
    )

    return manifest


def load_gwas_exact(
    path: Path,
    manifest: pd.DataFrame,
    label: str,
) -> pd.DataFrame:
    gwas = pd.read_csv(
        path,
        low_memory=False,
    )

    require_columns(
        gwas,
        [
            "CHR",
            "POS",
            "p_value",
            "effect_size",
        ],
        path.name,
    )

    if len(
        gwas
    ) != len(
        manifest
    ):
        raise ValueError(
            f"{path.name}: {len(gwas)} GWAS rows but "
            f"{len(manifest)} final markers."
        )

    gwas_chr = (
        gwas[
            "CHR"
        ]
        .map(
            normalize_chromosome
        )
        .to_numpy()
    )

    gwas_pos = (
        pd.to_numeric(
            gwas[
                "POS"
            ],
            errors="raise",
        )
        .astype(
            np.int64
        )
        .to_numpy()
    )

    manifest_chr = (
        manifest[
            "chromosome_norm"
        ]
        .astype(str)
        .to_numpy()
    )

    manifest_pos = (
        manifest[
            "position_bp"
        ]
        .to_numpy(
            dtype=np.int64
        )
    )

    if not np.array_equal(
        gwas_chr,
        manifest_chr,
    ):
        mismatch = np.flatnonzero(
            gwas_chr
            != manifest_chr
        )[
            :10
        ]

        raise ValueError(
            f"{path.name}: chromosome row order does not match "
            f"Step-07 marker manifest. Example mismatch rows: "
            f"{mismatch.tolist()}"
        )

    if not np.array_equal(
        gwas_pos,
        manifest_pos,
    ):
        mismatch = np.flatnonzero(
            gwas_pos
            != manifest_pos
        )[
            :10
        ]

        raise ValueError(
            f"{path.name}: position row order does not match "
            f"Step-07 marker manifest. Example mismatch rows: "
            f"{mismatch.tolist()}"
        )

    print(
        f"  PASS exact GWAS row-order SNP-ID audit: {label}"
    )

    return pd.DataFrame(
        {
            "snp_id": manifest[
                "snp_id"
            ].to_numpy(),
            f"p_{label}": pd.to_numeric(
                gwas[
                    "p_value"
                ],
                errors="coerce",
            ).to_numpy(),
            f"beta_{label}": pd.to_numeric(
                gwas[
                    "effect_size"
                ],
                errors="coerce",
            ).to_numpy(),
        }
    )


def build_gwas_table(
    *,
    manifest: pd.DataFrame,
    gwas_dir: Path,
    metadata: dict[str, dict[str, str]],
) -> pd.DataFrame:
    table = manifest.copy()

    for representation, info in metadata.items():
        for phenotype_role in (
            "ai",
            "visual",
        ):
            phenotype = info[
                phenotype_role
            ]

            file = require_file(
                gwas_dir
                / f"p_values_{phenotype}.csv",
                label=(
                    f"{representation} {phenotype_role} GWAS"
                ),
            )

            label = (
                f"{representation}_{phenotype_role}"
            )

            exact = load_gwas_exact(
                file,
                manifest,
                label,
            )

            table = table.merge(
                exact,
                on="snp_id",
                how="left",
                validate="one_to_one",
            )

    return table

# H5 / phenotype standardization


def load_h5(
    path: Path,
    manifest: pd.DataFrame,
) -> tuple[
    list[str],
    list[str],
    np.ndarray,
]:
    with h5py.File(
        path,
        "r",
    ) as h5:
        required = [
            "sample_ids",
            "true_snp_ids",
            "snps",
        ]

        for key in required:
            if key not in h5:
                raise KeyError(
                    f"Canonical H5 is missing dataset '{key}'."
                )

        sample_ids = decode_h5_strings(
            h5[
                "sample_ids"
            ][
                :
            ]
        )

        snp_ids = decode_h5_strings(
            h5[
                "true_snp_ids"
            ][
                :
            ]
        )

        genotypes = h5[
            "snps"
        ][
            :
        ]

    if genotypes.shape != (
        len(
            sample_ids
        ),
        len(
            snp_ids
        ),
    ):
        raise ValueError(
            "Canonical H5 genotype matrix dimensions do not match IDs."
        )

    manifest_ids = (
        manifest[
            "snp_id"
        ]
        .astype(str)
        .tolist()
    )

    if snp_ids != manifest_ids:
        raise ValueError(
            "Canonical H5 true_snp_ids do not exactly match the "
            "Step-07 marker manifest order."
        )

    return (
        sample_ids,
        snp_ids,
        genotypes,
    )


def load_phenotypes(
    path: Path,
    metadata: dict[str, dict[str, str]],
    h5_sample_ids: list[str],
) -> tuple[
    pd.DataFrame,
    np.ndarray,
    dict[str, float],
]:
    phenotypes = pd.read_csv(
        path,
        low_memory=False,
    )

    required_columns = [
        "sample_id",
        metadata[
            "raw"
        ][
            "ai"
        ],
        metadata[
            "raw"
        ][
            "visual"
        ],
        metadata[
            "boxcox"
        ][
            "ai"
        ],
        metadata[
            "boxcox"
        ][
            "visual"
        ],
    ]

    require_columns(
        phenotypes,
        required_columns,
        "Final 2025 phenotype table",
    )

    phenotypes = (
        phenotypes[
            required_columns
        ]
        .copy()
    )

    phenotypes[
        "sample_id"
    ] = (
        phenotypes[
            "sample_id"
        ]
        .astype(str)
        .str.strip()
    )

    if phenotypes[
        "sample_id"
    ].duplicated().any():
        raise ValueError(
            "Final phenotype table contains duplicate sample IDs."
        )

    phenotype_columns = [
        column
        for column in required_columns
        if column != "sample_id"
    ]

    for column in phenotype_columns:
        phenotypes[
            column
        ] = pd.to_numeric(
            phenotypes[
                column
            ],
            errors="coerce",
        )

    complete = phenotypes.dropna(
        subset=phenotype_columns
    ).copy()

    h5_lookup = {
        sample_id: index
        for index, sample_id
        in enumerate(
            h5_sample_ids
        )
    }

    missing_h5 = [
        sample_id
        for sample_id in complete[
            "sample_id"
        ]
        if sample_id not in h5_lookup
    ]

    if missing_h5:
        raise ValueError(
            f"{len(missing_h5)} final phenotype samples are absent from H5."
        )

    sample_indices = np.array(
        [
            h5_lookup[
                sample_id
            ]
            for sample_id in complete[
                "sample_id"
            ]
        ],
        dtype=int,
    )

    phenotype_sd = {
        "raw_ai": float(
            complete[
                metadata[
                    "raw"
                ][
                    "ai"
                ]
            ].std(
                ddof=1
            )
        ),
        "raw_visual": float(
            complete[
                metadata[
                    "raw"
                ][
                    "visual"
                ]
            ].std(
                ddof=1
            )
        ),
        "boxcox_ai": float(
            complete[
                metadata[
                    "boxcox"
                ][
                    "ai"
                ]
            ].std(
                ddof=1
            )
        ),
        "boxcox_visual": float(
            complete[
                metadata[
                    "boxcox"
                ][
                    "visual"
                ]
            ].std(
                ddof=1
            )
        ),
    }

    if any(
        (
            not np.isfinite(
                value
            )
            or value <= 0
        )
        for value in phenotype_sd.values()
    ):
        raise ValueError(
            "At least one 2025 phenotype has invalid SD."
        )

    return (
        complete,
        sample_indices,
        phenotype_sd,
    )

# Bonferroni threshold


def load_bonferroni_thresholds(
    path: Path,
    *,
    model: str,
    metadata: dict[str, dict[str, str]],
) -> dict[str, float]:
    qc = pd.read_csv(
        path,
        low_memory=False,
    )

    require_columns(
        qc,
        [
            "model",
            "phenotype",
            "bonferroni_threshold",
        ],
        "Step-07 gwas_qc_summary.csv",
    )

    thresholds = {}

    for representation, info in metadata.items():
        for role in (
            "ai",
            "visual",
        ):
            phenotype = info[
                role
            ]

            rows = qc.loc[
                (
                    qc[
                        "model"
                    ].astype(str)
                    == model
                )
                & (
                    qc[
                        "phenotype"
                    ].astype(str)
                    == phenotype
                )
            ]

            if len(
                rows
            ) != 1:
                raise RuntimeError(
                    f"Could not resolve Step-07 Bonferroni threshold for "
                    f"{model}, {phenotype}."
                )

            thresholds[
                f"{representation}_{role}"
            ] = float(
                rows.iloc[
                    0
                ][
                    "bonferroni_threshold"
                ]
            )

    rounded = {
        round(
            value,
            18,
        )
        for value in thresholds.values()
    }

    if len(
        rounded
    ) != 1:
        raise RuntimeError(
            f"Bonferroni thresholds differ across the four scans: {thresholds}"
        )

    return thresholds

# Reciprocal same-SNP table


def build_reciprocal_effects(
    *,
    representation: str,
    matches: pd.DataFrame,
    gwas: pd.DataFrame,
    genotype_matrix: np.ndarray,
    h5_snp_ids: list[str],
    sample_indices: np.ndarray,
    phenotype_sd: dict[str, float],
    bonferroni: dict[str, float],
) -> pd.DataFrame:
    gwas_by_snp = (
        gwas.set_index(
            "snp_id",
            drop=False,
        )
    )

    h5_snp_lookup = {
        snp_id: index
        for index, snp_id
        in enumerate(
            h5_snp_ids
        )
    }

    rows = []

    for match in matches.itertuples(
        index=False
    ):
        lead_specs = [
            (
                "AI_lead",
                str(
                    match.ai_lead_snp
                ),
            ),
            (
                "Visual_lead",
                str(
                    match.visual_lead_snp
                ),
            ),
        ]

        for lead_source, snp_id in lead_specs:
            snp_id = snp_id.strip()

            if snp_id not in gwas_by_snp.index:
                raise ValueError(
                    f"Lead SNP {snp_id} is absent from exact GWAS table."
                )

            if snp_id not in h5_snp_lookup:
                raise ValueError(
                    f"Lead SNP {snp_id} is absent from canonical H5."
                )

            marker = gwas_by_snp.loc[
                snp_id
            ]

            dosage = genotype_matrix[
                sample_indices,
                h5_snp_lookup[
                    snp_id
                ],
            ].astype(float)

            genotype_sd = float(
                np.std(
                    dosage,
                    ddof=1,
                )
            )

            if (
                not np.isfinite(
                    genotype_sd
                )
                or genotype_sd <= 0
            ):
                raise ValueError(
                    f"Lead SNP {snp_id} has invalid genotype SD={genotype_sd}."
                )

            beta_ai = float(
                marker[
                    f"beta_{representation}_ai"
                ]
            )

            beta_visual = float(
                marker[
                    f"beta_{representation}_visual"
                ]
            )

            p_ai = float(
                marker[
                    f"p_{representation}_ai"
                ]
            )

            p_visual = float(
                marker[
                    f"p_{representation}_visual"
                ]
            )

            record = {
                "representation": representation,
                "shared_locus_index": int(
                    match.shared_locus_index
                ),
                "ai_locus_id": str(
                    match.ai_locus_id
                ),
                "visual_locus_id": str(
                    match.visual_locus_id
                ),
                "same_lead_snp_within_locus": bool(
                    match.same_lead_snp
                ),
                "lead_source": lead_source,
                "lead_snp": snp_id,
                "chromosome": str(
                    marker[
                        "chromosome_norm"
                    ]
                ),
                "position_bp": int(
                    marker[
                        "position_bp"
                    ]
                ),
                "genotype_sd": genotype_sd,
                "p_ai": p_ai,
                "p_visual": p_visual,
                "beta_ai": beta_ai,
                "beta_visual": beta_visual,
                "beta_std_ai": (
                    beta_ai
                    * genotype_sd
                    / phenotype_sd[
                        f"{representation}_ai"
                    ]
                ),
                "beta_std_visual": (
                    beta_visual
                    * genotype_sd
                    / phenotype_sd[
                        f"{representation}_visual"
                    ]
                ),
                "direction_ai": sign_label(
                    beta_ai
                ),
                "direction_visual": sign_label(
                    beta_visual
                ),
                "direction_concordant": direction_concordant(
                    beta_ai,
                    beta_visual,
                ),
                "significant_in_ai": bool(
                    p_ai
                    < bonferroni[
                        f"{representation}_ai"
                    ]
                ),
                "significant_in_visual": bool(
                    p_visual
                    < bonferroni[
                        f"{representation}_visual"
                    ]
                ),
                "bonferroni_ai": float(
                    bonferroni[
                        f"{representation}_ai"
                    ]
                ),
                "bonferroni_visual": float(
                    bonferroni[
                        f"{representation}_visual"
                    ]
                ),
            }

            # Include Step-07 MAC metadata when available.
            for source_column, output_column in [
                (
                    "minor_allele",
                    "analysis_minor_allele",
                ),
                (
                    "minor_allele_count",
                    "minor_allele_count",
                ),
                (
                    "true_maf",
                    "true_maf",
                ),
                (
                    "minor_allele_carrier_count",
                    "minor_allele_carrier_count",
                ),
                (
                    "minor_homozygote_count",
                    "minor_homozygote_count",
                ),
            ]:
                if source_column in marker.index:
                    record[
                        output_column
                    ] = marker[
                        source_column
                    ]

            rows.append(
                record
            )

    return pd.DataFrame(
        rows
    )

# Summaries


def correlation_stats(
    x: pd.Series,
    y: pd.Series,
) -> dict[str, Any]:
    x_values = pd.to_numeric(
        x,
        errors="coerce",
    ).to_numpy(
        dtype=float
    )

    y_values = pd.to_numeric(
        y,
        errors="coerce",
    ).to_numpy(
        dtype=float
    )

    mask = (
        np.isfinite(
            x_values
        )
        & np.isfinite(
            y_values
        )
    )

    x_values = x_values[
        mask
    ]

    y_values = y_values[
        mask
    ]

    if len(
        x_values
    ) < 3:
        return {
            "n_effect_correlation": int(
                len(
                    x_values
                )
            ),
            "pearson_r_standardized_effects": np.nan,
            "pearson_p_standardized_effects": np.nan,
            "spearman_rho_standardized_effects": np.nan,
            "spearman_p_standardized_effects": np.nan,
        }

    pearson = stats.pearsonr(
        x_values,
        y_values,
    )

    spearman = stats.spearmanr(
        x_values,
        y_values,
    )

    return {
        "n_effect_correlation": int(
            len(
                x_values
            )
        ),
        "pearson_r_standardized_effects": float(
            pearson.statistic
        ),
        "pearson_p_standardized_effects": float(
            pearson.pvalue
        ),
        "spearman_rho_standardized_effects": float(
            spearman.statistic
        ),
        "spearman_p_standardized_effects": float(
            spearman.pvalue
        ),
    }


def concordance_summary(
    subset: pd.DataFrame,
) -> dict[str, Any]:
    concordance = (
        subset[
            "direction_concordant"
        ]
        .dropna()
        .astype(bool)
    )

    n = int(
        len(
            concordance
        )
    )

    k = int(
        concordance.sum()
    )

    fraction = (
        k
        / n
        if n
        else np.nan
    )

    if n:
        binomial = stats.binomtest(
            k,
            n,
            p=0.5,
            alternative="greater",
        )

        ci = binomial.proportion_ci(
            confidence_level=0.95,
            method="exact",
        )

        p_value = float(
            binomial.pvalue
        )

        ci_low = float(
            ci.low
        )

        ci_high = float(
            ci.high
        )

    else:
        p_value = np.nan
        ci_low = np.nan
        ci_high = np.nan

    correlation = correlation_stats(
        subset[
            "beta_std_ai"
        ],
        subset[
            "beta_std_visual"
        ],
    )

    return {
        "n_direction_testable": n,
        "n_direction_concordant": k,
        "direction_concordance_fraction": fraction,
        "direction_concordance_95ci_low_exact": ci_low,
        "direction_concordance_95ci_high_exact": ci_high,
        "binomial_p_concordance_gt_0.5": p_value,
        **correlation,
    }


def summarize_by_lead_source(
    effects: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for representation in [
        "raw",
        "boxcox",
    ]:
        for lead_source in [
            "AI_lead",
            "Visual_lead",
        ]:
            subset = effects.loc[
                (
                    effects[
                        "representation"
                    ]
                    == representation
                )
                & (
                    effects[
                        "lead_source"
                    ]
                    == lead_source
                )
            ].copy()

            summary = concordance_summary(
                subset
            )

            if lead_source == "AI_lead":
                n_recip_sig = int(
                    subset[
                        "significant_in_visual"
                    ].sum()
                )

                reciprocal_role = (
                    "AI leads significant in Visual"
                )
            else:
                n_recip_sig = int(
                    subset[
                        "significant_in_ai"
                    ].sum()
                )

                reciprocal_role = (
                    "Visual leads significant in AI"
                )

            rows.append(
                {
                    "representation": representation,
                    "lead_source": lead_source,
                    "n_shared_loci": int(
                        len(
                            subset
                        )
                    ),
                    **summary,
                    "reciprocal_significance_definition": reciprocal_role,
                    "n_reciprocally_bonferroni_significant": n_recip_sig,
                    "reciprocal_bonferroni_significance_fraction": (
                        n_recip_sig
                        / len(
                            subset
                        )
                        if len(
                            subset
                        )
                        else np.nan
                    ),
                }
            )

    return pd.DataFrame(
        rows
    )


def build_unique_checks(
    effects: pd.DataFrame,
) -> pd.DataFrame:
    """
    Collapse duplicated AI/Visual lead rows when a shared locus has the same
    lead SNP in both phenotypes.
    """

    unique = (
        effects.sort_values(
            [
                "representation",
                "shared_locus_index",
                "lead_source",
            ],
            kind="stable",
        )
        .drop_duplicates(
            subset=[
                "representation",
                "shared_locus_index",
                "lead_snp",
            ],
            keep="first",
        )
        .copy()
        .reset_index(
            drop=True
        )
    )

    return unique


def summarize_unique_checks(
    unique: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for representation in [
        "raw",
        "boxcox",
    ]:
        subset = unique.loc[
            unique[
                "representation"
            ]
            == representation
        ].copy()

        rows.append(
            {
                "representation": representation,
                "n_unique_reciprocal_lead_checks": int(
                    len(
                        subset
                    )
                ),
                **concordance_summary(
                    subset
                ),
            }
        )

    return pd.DataFrame(
        rows
    )


def build_locus_level_summary(
    effects: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for (
        representation,
        locus_index,
    ), group in effects.groupby(
        [
            "representation",
            "shared_locus_index",
        ],
        sort=True,
    ):
        ai_row = group.loc[
            group[
                "lead_source"
            ]
            == "AI_lead"
        ]

        visual_row = group.loc[
            group[
                "lead_source"
            ]
            == "Visual_lead"
        ]

        if (
            len(
                ai_row
            )
            != 1
            or len(
                visual_row
            )
            != 1
        ):
            raise RuntimeError(
                f"Expected exactly one AI and one Visual lead row for "
                f"{representation}, locus {locus_index}."
            )

        ai_row = ai_row.iloc[
            0
        ]

        visual_row = visual_row.iloc[
            0
        ]

        unique = (
            group.drop_duplicates(
                subset=[
                    "lead_snp"
                ],
                keep="first",
            )
        )

        concordance = (
            unique[
                "direction_concordant"
            ]
        )

        testable = bool(
            concordance.notna().all()
        )

        both_concordant = (
            bool(
                concordance.astype(bool).all()
            )
            if testable
            else pd.NA
        )

        rows.append(
            {
                "representation": representation,
                "shared_locus_index": int(
                    locus_index
                ),
                "ai_locus_id": str(
                    ai_row[
                        "ai_locus_id"
                    ]
                ),
                "visual_locus_id": str(
                    ai_row[
                        "visual_locus_id"
                    ]
                ),
                "ai_lead_snp": str(
                    ai_row[
                        "lead_snp"
                    ]
                ),
                "visual_lead_snp": str(
                    visual_row[
                        "lead_snp"
                    ]
                ),
                "same_lead_snp": bool(
                    ai_row[
                        "lead_snp"
                    ]
                    == visual_row[
                        "lead_snp"
                    ]
                ),
                "n_unique_lead_snps_tested": int(
                    len(
                        unique
                    )
                ),
                "direction_testable_at_all_unique_leads": testable,
                "direction_concordant_at_all_unique_leads": both_concordant,
                "ai_lead_significant_in_visual": bool(
                    ai_row[
                        "significant_in_visual"
                    ]
                ),
                "visual_lead_significant_in_ai": bool(
                    visual_row[
                        "significant_in_ai"
                    ]
                ),
            }
        )

    return pd.DataFrame(
        rows
    )


def build_reciprocal_significance_summary(
    locus_summary: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for representation in [
        "raw",
        "boxcox",
    ]:
        subset = locus_summary.loc[
            locus_summary[
                "representation"
            ]
            == representation
        ]

        n = int(
            len(
                subset
            )
        )

        ai_to_visual = int(
            subset[
                "ai_lead_significant_in_visual"
            ].sum()
        )

        visual_to_ai = int(
            subset[
                "visual_lead_significant_in_ai"
            ].sum()
        )

        both = int(
            (
                subset[
                    "ai_lead_significant_in_visual"
                ]
                & subset[
                    "visual_lead_significant_in_ai"
                ]
            ).sum()
        )

        rows.append(
            {
                "representation": representation,
                "n_shared_loci": n,
                "n_ai_leads_significant_in_visual": ai_to_visual,
                "fraction_ai_leads_significant_in_visual": (
                    ai_to_visual
                    / n
                    if n
                    else np.nan
                ),
                "n_visual_leads_significant_in_ai": visual_to_ai,
                "fraction_visual_leads_significant_in_ai": (
                    visual_to_ai
                    / n
                    if n
                    else np.nan
                ),
                "n_loci_both_reciprocal_leads_significant": both,
                "fraction_loci_both_reciprocal_leads_significant": (
                    both
                    / n
                    if n
                    else np.nan
                ),
            }
        )

    return pd.DataFrame(
        rows
    )

# Plotting


def make_scatter(
    effects: pd.DataFrame,
    *,
    representation: str,
    lead_source: str,
    png: Path,
    pdf: Path,
    dpi: int,
) -> None:
    subset = effects.loc[
        (
            effects[
                "representation"
            ]
            == representation
        )
        & (
            effects[
                "lead_source"
            ]
            == lead_source
        )
    ].copy()

    x = pd.to_numeric(
        subset[
            "beta_std_ai"
        ],
        errors="coerce",
    ).to_numpy(
        dtype=float
    )

    y = pd.to_numeric(
        subset[
            "beta_std_visual"
        ],
        errors="coerce",
    ).to_numpy(
        dtype=float
    )

    concordance = (
        subset[
            "direction_concordant"
        ]
        .fillna(False)
        .astype(bool)
        .to_numpy()
    )

    finite = (
        np.isfinite(
            x
        )
        & np.isfinite(
            y
        )
    )

    x = x[
        finite
    ]

    y = y[
        finite
    ]

    concordance = concordance[
        finite
    ]

    if len(
        x
    ) == 0:
        return

    correlation = correlation_stats(
        pd.Series(
            x
        ),
        pd.Series(
            y
        ),
    )

    limit = max(
        0.05,
        float(
            np.max(
                np.abs(
                    np.r_[
                        x,
                        y,
                    ]
                )
            )
        )
        * 1.12,
    )

    fig, ax = plt.subplots(
        figsize=(
            6.2,
            5.6,
        )
    )

    ax.scatter(
        x[
            concordance
        ],
        y[
            concordance
        ],
        s=48,
        marker="o",
        alpha=0.82,
        label="Concordant direction",
    )

    if (
        ~concordance
    ).any():
        ax.scatter(
            x[
                ~concordance
            ],
            y[
                ~concordance
            ],
            s=60,
            marker="x",
            alpha=0.9,
            label="Discordant / untestable direction",
        )

    ax.axhline(
        0,
        linewidth=0.8,
        alpha=0.45,
    )

    ax.axvline(
        0,
        linewidth=0.8,
        alpha=0.45,
    )

    ax.plot(
        [
            -limit,
            limit,
        ],
        [
            -limit,
            limit,
        ],
        linestyle="--",
        linewidth=0.9,
        alpha=0.45,
    )

    ax.set_xlim(
        -limit,
        limit,
    )

    ax.set_ylim(
        -limit,
        limit,
    )

    ax.set_xlabel(
        "AI median standardized SNP effect"
    )

    ax.set_ylabel(
        "Visual midpoint standardized SNP effect"
    )

    representation_label = (
        "Raw"
        if representation == "raw"
        else "Box-Cox"
    )

    source_label = (
        "AI-median lead SNPs"
        if lead_source == "AI_lead"
        else "Visual-midpoint lead SNPs"
    )

    ax.set_title(
        f"{representation_label} 2025: {source_label}"
    )

    annotation = (
        f"n={correlation['n_effect_correlation']}; "
        f"Pearson r={correlation['pearson_r_standardized_effects']:.3f}"
    )

    p_value = correlation[
        "pearson_p_standardized_effects"
    ]

    if np.isfinite(
        p_value
    ):
        annotation += (
            f", p={p_value:.3g}"
        )

    ax.text(
        0.02,
        0.98,
        annotation,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
    )

    ax.legend(
        frameon=False
    )

    ax.grid(
        alpha=0.2
    )

    fig.tight_layout()

    fig.savefig(
        png,
        dpi=dpi,
        bbox_inches="tight",
    )

    fig.savefig(
        pdf,
        bbox_inches="tight",
    )

    plt.close(
        fig
    )

# Main


def main() -> None:
    args = parse_args()
    config = load_config()

    model = args.model
    model_info = MODEL_INFO[
        model
    ]

    metadata = phenotype_metadata(
        config
    )

    if args.overlap_dir is None:
        overlap_dir = resolve_repo_relative(
            model_info[
                "default_overlap_dir"
            ]
        )
    else:
        overlap_dir = resolve_repo_relative(
            args.overlap_dir
        )

    if args.output_dir is None:
        output_dir = ensure_dir(
            resolve_repo_relative(
                model_info[
                    "default_effect_dir"
                ]
            )
        )
    else:
        output_dir = ensure_dir(
            resolve_repo_relative(
                args.output_dir
            )
        )

    matches_file = require_file(
        overlap_dir
        / "pairwise_primary_matches.csv",
        label="Step-09 primary locus matches",
    )

    overlap_summary_file = require_file(
        overlap_dir
        / "pairwise_overlap_summary.csv",
        label="Step-09 overlap summary",
    )

    additive_root = (
        configured_path('results')
    )

    marker_manifest_file = require_file(
        additive_root
        / "07_gwas_qc"
        / "marker_mac_manifest.csv",
        label="Step-07 additive marker MAC manifest",
    )

    qc_summary_file = require_file(
        additive_root
        / "07_gwas_qc"
        / "gwas_qc_summary.csv",
        label="Step-07 additive GWAS QC summary",
    )

    phenotype_file = require_file(
        additive_root
        / "05_analysis_inputs"
        / "phenotypes_2025.csv",
        label="Final 2025 phenotype table",
    )

    h5_file = require_file(
        additive_root
        / "04_final_genotypes"
        / "barley_population_morexV3.h5",
        label="Canonical additive-encoding final H5",
    )

    gwas_root = (
        additive_root
        / "06_gwas"
    )

    gwas_dir = (
        gwas_root
        / model_info[
            "gwas_subdir"
        ]
    )

    # Validate the GWAS directory explicitly.
    if not gwas_dir.exists():
        raise FileNotFoundError(
            f"Missing GWAS model directory: {gwas_dir}"
        )

    if not gwas_dir.is_dir():
        raise NotADirectoryError(
            f"Expected GWAS model directory: {gwas_dir}"
        )

    matches = load_primary_matches(
        matches_file,
        metadata,
    )

    validate_match_counts(
        matches,
        overlap_summary_file,
        metadata,
    )

    manifest = load_marker_manifest(
        marker_manifest_file
    )

    gwas = build_gwas_table(
        manifest=manifest,
        gwas_dir=Path(
            gwas_dir
        ),
        metadata=metadata,
    )

    h5_sample_ids, h5_snp_ids, genotype_matrix = load_h5(
        h5_file,
        manifest,
    )

    (
        complete_phenotypes,
        sample_indices,
        phenotype_sd,
    ) = load_phenotypes(
        phenotype_file,
        metadata,
        h5_sample_ids,
    )

    bonferroni = load_bonferroni_thresholds(
        qc_summary_file,
        model=model,
        metadata=metadata,
    )

    print_step_header(
        f"STEP 10 — SAME-SNP EFFECTS ({model_info['label']})"
    )

    print_path(
        "Step-09 matches:",
        matches_file,
    )

    print_path(
        "Step-07 marker manifest:",
        marker_manifest_file,
    )

    print_path(
        "GWAS directory:",
        Path(
            gwas_dir
        ),
    )

    print_path(
        "Canonical H5:",
        h5_file,
    )

    print_path(
        "Phenotypes:",
        phenotype_file,
    )

    print_path(
        "Output directory:",
        output_dir,
    )

    print(
        f"Model:                     {model_info['label']}"
    )

    print(
        f"Samples for standardization:{len(complete_phenotypes):>5d}"
    )

    print(
        f"Canonical markers:          {len(manifest):>5d}"
    )

    print(
        f"Raw shared loci:            {len(matches['raw']):>5d}"
    )

    print(
        f"Box-Cox shared loci:        {len(matches['boxcox']):>5d}"
    )

    print(
        "Allele orientation:        consistent Step-04 additive coding"
    )

    print(
        "Exact CHR/POS SNP-ID audit: YES"
    )

    all_effects = []

    for representation in [
        "raw",
        "boxcox",
    ]:
        effects = build_reciprocal_effects(
            representation=representation,
            matches=matches[
                representation
            ],
            gwas=gwas,
            genotype_matrix=genotype_matrix,
            h5_snp_ids=h5_snp_ids,
            sample_indices=sample_indices,
            phenotype_sd=phenotype_sd,
            bonferroni=bonferroni,
        )

        all_effects.append(
            effects
        )

    effects = pd.concat(
        all_effects,
        ignore_index=True,
    )

    unique = build_unique_checks(
        effects
    )

    source_summary = summarize_by_lead_source(
        effects
    )

    unique_summary = summarize_unique_checks(
        unique
    )

    locus_summary = build_locus_level_summary(
        effects
    )

    reciprocal_significance = (
        build_reciprocal_significance_summary(
            locus_summary
        )
    )

    effects_file = (
        output_dir
        / "reciprocal_lead_snp_effects.csv"
    )

    unique_file = (
        output_dir
        / "unique_reciprocal_lead_checks.csv"
    )

    source_summary_file = (
        output_dir
        / "lead_source_effect_summary.csv"
    )

    unique_summary_file = (
        output_dir
        / "unique_lead_effect_summary.csv"
    )

    locus_file = (
        output_dir
        / "locus_level_concordance.csv"
    )

    reciprocal_file = (
        output_dir
        / "reciprocal_significance_summary.csv"
    )

    effects.to_csv(
        effects_file,
        index=False,
    )

    unique.to_csv(
        unique_file,
        index=False,
    )

    source_summary.to_csv(
        source_summary_file,
        index=False,
    )

    unique_summary.to_csv(
        unique_summary_file,
        index=False,
    )

    locus_summary.to_csv(
        locus_file,
        index=False,
    )

    reciprocal_significance.to_csv(
        reciprocal_file,
        index=False,
    )

    write_parameter_snapshot(
        config,
        output_dir
        / "parameters_used.json",
        sections=[
            "project",
            "paths",
            "phenotypes",
            "gwas",
            "gwas_qc",
            "locus_overlap",
            "same_snp_effects",
            "reproducibility",
        ],
    )

    parameters_file = (
        output_dir
        / "parameters_used.json"
    )

    try:
        snapshot = json.loads(
            parameters_file.read_text(
                encoding="utf-8"
            )
        )
    except Exception:
        snapshot = {}

    snapshot[
        "resolved_step10"
    ] = {
        "model": model,
        "model_label": model_info[
            "label"
        ],
        "raw_shared_loci": int(
            len(
                matches[
                    "raw"
                ]
            )
        ),
        "boxcox_shared_loci": int(
            len(
                matches[
                    "boxcox"
                ]
            )
        ),
        "same_snp_strategy": (
            "reciprocal lead testing: AI locus lead evaluated in both "
            "phenotypes and Visual locus lead evaluated in both phenotypes"
        ),
        "raw_and_boxcox_use_their_own_shared_locus_matches": True,
        "snp_id_mapping": (
            "exact row-by-row CHR/POS audit against Step-07 marker manifest"
        ),
        "allele_orientation": (
            "0=Step-02 major/major, 1=heterozygous, "
            "2=Step-02 minor/minor; unchanged across all scans"
        ),
        "effect_sign_interpretation": (
            "positive beta = phenotype increases with additional copies of "
            "Step-02 allele_2; negative beta = phenotype decreases with "
            "additional copies of Step-02 allele_2"
        ),
        "final_sample_minor_allele_note": (
            "Step-07 reconstructs the minor allele in the exact final analysis "
            "sample subset; this may theoretically differ from Step-02 allele_2"
        ),
        "standardized_effect_definition": (
            "beta_std = permGWAS beta * SD(genotype dosage) / SD(phenotype)"
        ),
        "primary_effect_result": (
            "same-SNP direction concordance"
        ),
        "effect_correlation_interpretation": (
            "descriptive; reciprocal lead SNPs are GWAS-selected"
        ),
        "direction_concordance_binomial_test": (
            "one-sided exact binomial test against 0.5; supporting/descriptive"
        ),
    }

    parameters_file.write_text(
        json.dumps(
            snapshot,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    dpi = int(
        optional_config_value(
            config,
            "gwas_qc.plot_dpi",
            300,
        )
    )

    plots = [
        (
            "raw",
            "AI_lead",
            "raw_ai_lead_effect_scatter",
        ),
        (
            "raw",
            "Visual_lead",
            "raw_visual_lead_effect_scatter",
        ),
        (
            "boxcox",
            "AI_lead",
            "boxcox_ai_lead_effect_scatter",
        ),
        (
            "boxcox",
            "Visual_lead",
            "boxcox_visual_lead_effect_scatter",
        ),
    ]

    for representation, lead_source, stem in plots:
        make_scatter(
            effects,
            representation=representation,
            lead_source=lead_source,
            png=(
                output_dir
                / f"{stem}.png"
            ),
            pdf=(
                output_dir
                / f"{stem}.pdf"
            ),
            dpi=dpi,
        )

    # Console / log summary


    print(
        "\n"
        + "-" * 80
    )

    print(
        "LEAD-SOURCE EFFECT CONCORDANCE"
    )

    print(
        "-" * 80
    )

    display_columns = [
        "representation",
        "lead_source",
        "n_shared_loci",
        "n_direction_concordant",
        "n_direction_testable",
        "direction_concordance_fraction",
        "binomial_p_concordance_gt_0.5",
        "pearson_r_standardized_effects",
        "spearman_rho_standardized_effects",
        "n_reciprocally_bonferroni_significant",
        "reciprocal_bonferroni_significance_fraction",
    ]

    print(
        source_summary[
            display_columns
        ].to_string(
            index=False
        )
    )

    print(
        "\n"
        + "-" * 80
    )

    print(
        "UNIQUE RECIPROCAL LEAD CHECKS"
    )

    print(
        "-" * 80
    )

    print(
        unique_summary[
            [
                "representation",
                "n_unique_reciprocal_lead_checks",
                "n_direction_concordant",
                "n_direction_testable",
                "direction_concordance_fraction",
                "direction_concordance_95ci_low_exact",
                "direction_concordance_95ci_high_exact",
                "binomial_p_concordance_gt_0.5",
                "pearson_r_standardized_effects",
                "spearman_rho_standardized_effects",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\n"
        + "-" * 80
    )

    print(
        "LOCUS-LEVEL BOTH-LEADS CONCORDANCE"
    )

    print(
        "-" * 80
    )

    for representation in [
        "raw",
        "boxcox",
    ]:
        subset = locus_summary.loc[
            locus_summary[
                "representation"
            ]
            == representation
        ]

        testable = (
            subset[
                "direction_concordant_at_all_unique_leads"
            ]
            .dropna()
            .astype(bool)
        )

        print(
            (
                f"{representation:7s}: "
                f"{int(testable.sum())}/{len(testable)} shared loci "
                "concordant at all unique reciprocal lead SNPs"
            )
        )

    print(
        "\n"
        + "-" * 80
    )

    print(
        "RECIPROCAL BONFERRONI SIGNIFICANCE"
    )

    print(
        "-" * 80
    )

    print(
        reciprocal_significance.to_string(
            index=False
        )
    )

    log_file = (
        output_dir
        / "10_same_snp_effects.log"
    )

    log_file.write_text(
        (
            f"STEP 10 — SAME-SNP EFFECTS ({model_info['label']})\n\n"
            "Lead-source effect concordance\n"
            + source_summary.to_string(
                index=False
            )
            + "\n\nUnique reciprocal lead checks\n"
            + unique_summary.to_string(
                index=False
            )
            + "\n\nReciprocal Bonferroni significance\n"
            + reciprocal_significance.to_string(
                index=False
            )
            + "\n"
        ),
        encoding="utf-8",
    )

    print(
        "\nRetained outputs:"
    )

    for path in [
        effects_file,
        unique_file,
        source_summary_file,
        unique_summary_file,
        locus_file,
        reciprocal_file,
        parameters_file,
        log_file,
    ]:
        print(
            f"  {path}"
        )

    print(
        f"  {output_dir}/raw_ai_lead_effect_scatter.png/pdf"
    )

    print(
        f"  {output_dir}/raw_visual_lead_effect_scatter.png/pdf"
    )

    print(
        f"  {output_dir}/boxcox_ai_lead_effect_scatter.png/pdf"
    )

    print(
        f"  {output_dir}/boxcox_visual_lead_effect_scatter.png/pdf"
    )

    print(
        "\nPASS: reciprocal same-SNP effects were compared using exact SNP-ID "
        "mapping and consistent Step-04 additive allele-dosage orientation."
    )


if __name__ == "__main__":
    main()
