#!/usr/bin/env python3
"""Summarise GWAS calibration and apply post-hoc MAC sensitivity checks.

Inputs: Steps 04–06, including GWAS results.
Outputs: results/07_gwas_qc/ (QC, MAC and SNP catalogues).
"""

from __future__ import annotations

import json
import math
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
from scipy.stats import chi2

# This script imports shared repository configuration from scripts/pipeline_utils.py.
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

# Configuration helpers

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

    return current


def resolve_bonferroni_alpha(
    config: dict[str, Any],
) -> float:
    candidates = [
        optional_config_value(config, "gwas.bonferroni_alpha", None),
        optional_config_value(config, "gwas.alpha", None),
        optional_config_value(config, "gwas_qc.bonferroni_alpha", None),
    ]

    value = next(
        (item for item in candidates if item is not None),
        0.05,
    )

    alpha = float(value)

    if not 0 < alpha < 1:
        raise ValueError(
            f"Bonferroni alpha must be in (0,1); observed {alpha}."
        )

    return alpha


def resolve_mac_thresholds(
    config: dict[str, Any],
) -> list[int]:
    raw = optional_config_value(
        config,
        "gwas_qc.mac_thresholds",
        [5, 10],
    )

    if not isinstance(raw, (list, tuple)):
        raise ValueError(
            "gwas_qc.mac_thresholds must be a list, e.g. [5, 10]."
        )

    thresholds = sorted({int(x) for x in raw})

    if not thresholds or any(x < 1 for x in thresholds):
        raise ValueError(
            "MAC thresholds must contain positive integers."
        )

    return thresholds

# General helpers

def decode_h5_strings(
    values: np.ndarray,
) -> list[str]:
    return [
        value.decode("utf-8") if isinstance(value, bytes) else str(value)
        for value in values
    ]


def repo_relative(
    path: Path,
) -> str:
    resolved = path.resolve()

    try:
        return str(
            resolved.relative_to(
                REPO_ROOT.resolve()
            )
        )
    except ValueError:
        return str(resolved)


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


def parse_bool_series(
    series: pd.Series,
    label: str,
) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)

    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "yes": True,
        "no": False,
    }

    parsed = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map(mapping)
    )

    if parsed.isna().any():
        bad = sorted(
            series.loc[parsed.isna()]
            .astype(str)
            .unique()
            .tolist()
        )

        raise ValueError(
            f"Could not parse {label} as boolean. Invalid values: {bad}"
        )

    return parsed.astype(bool)


def chromosome_sort_key(
    label: str,
) -> tuple[int, int | str, str]:
    text = str(label).strip()

    match = re.search(
        r"(\d+)",
        text,
    )

    if match:
        return (
            0,
            int(match.group(1)),
            text,
        )

    return (
        1,
        text,
        text,
    )

# Analysis metadata

def phenotype_metadata(
    config: dict[str, Any],
) -> dict[str, dict[str, str]]:
    ai_raw = str(
        get_config_value(
            config,
            "phenotypes.ai.output_name_raw",
        )
    )

    visual_raw = str(
        get_config_value(
            config,
            "phenotypes.visual.output_name_raw",
        )
    )

    ai_boxcox = str(
        get_config_value(
            config,
            "phenotypes.ai.output_name_boxcox",
        )
    )

    visual_boxcox = str(
        get_config_value(
            config,
            "phenotypes.visual.output_name_boxcox",
        )
    )

    metadata = {
        ai_raw: {
            "phenotype_label": "AI median",
            "representation": "raw",
        },
        visual_raw: {
            "phenotype_label": "Visual midpoint",
            "representation": "raw",
        },
        ai_boxcox: {
            "phenotype_label": "AI median",
            "representation": "Box-Cox",
        },
        visual_boxcox: {
            "phenotype_label": "Visual midpoint",
            "representation": "Box-Cox",
        },
    }

    if len(metadata) != 4:
        raise ValueError(
            "The four configured phenotype names are not unique."
        )

    return metadata


MODEL_METADATA = {
    "primary_grm_cross": {
        "model_role": "primary",
        "model_label": "GRM + cross membership",
    },
    "sensitivity_grm_only": {
        "model_role": "sensitivity",
        "model_label": "GRM only",
    },
}

# Step-06 summary validation

def load_run_summary(
    path: Path,
    phenotype_meta: dict[str, dict[str, str]],
) -> pd.DataFrame:
    summary = pd.read_csv(
        path,
        low_memory=False,
    )

    require_columns(
        summary,
        [
            "model",
            "phenotype",
            "success",
        ],
        "Step-06 GWAS run summary",
    )

    summary = summary.copy()

    summary["model"] = (
        summary["model"]
        .astype(str)
        .str.strip()
    )

    summary["phenotype"] = (
        summary["phenotype"]
        .astype(str)
        .str.strip()
    )

    summary["success"] = parse_bool_series(
        summary["success"],
        "Step-06 success",
    )

    if not summary["success"].all():
        failed = summary.loc[
            ~summary["success"],
            [
                "model",
                "phenotype",
            ],
        ]

        raise RuntimeError(
            "Step 06 contains failed GWAS scans:\n"
            + failed.to_string(index=False)
        )

    expected_pairs = {
        (
            model,
            phenotype,
        )
        for model in MODEL_METADATA
        for phenotype in phenotype_meta
    }

    observed_pairs = {
        (
            row.model,
            row.phenotype,
        )
        for row in summary.itertuples(index=False)
    }

    if observed_pairs != expected_pairs or len(summary) != 8:
        missing = sorted(
            expected_pairs
            - observed_pairs
        )

        extra = sorted(
            observed_pairs
            - expected_pairs
        )

        message = [
            "Step-06 run summary must contain exactly 2 models x 4 phenotypes."
        ]

        if missing:
            message.append("Missing:")
            message.extend(
                f"  - {model} | {phenotype}"
                for model, phenotype in missing
            )

        if extra:
            message.append("Unexpected:")
            message.extend(
                f"  - {model} | {phenotype}"
                for model, phenotype in extra
            )

        raise RuntimeError(
            "\n".join(message)
        )

    phenotype_order = {
        phenotype: index
        for index, phenotype
        in enumerate(
            phenotype_meta.keys()
        )
    }

    model_order = {
        "primary_grm_cross": 0,
        "sensitivity_grm_only": 1,
    }

    summary["_model_order"] = (
        summary["model"]
        .map(model_order)
    )

    summary["_phenotype_order"] = (
        summary["phenotype"]
        .map(phenotype_order)
    )

    return (
        summary
        .sort_values(
            [
                "_model_order",
                "_phenotype_order",
            ]
        )
        .reset_index(drop=True)
    )

# True MAC / MAF reconstruction from canonical H5

def build_mac_manifest(
    *,
    h5_file: Path,
    phenotype_file: Path,
    mac_thresholds: list[int],
) -> pd.DataFrame:
    phenotype_ids = (
        pd.read_csv(
            phenotype_file,
            usecols=["sample_id"],
            dtype={"sample_id": str},
        )["sample_id"]
        .astype(str)
        .str.strip()
        .tolist()
    )

    if len(phenotype_ids) != len(set(phenotype_ids)):
        raise ValueError(
            "Final phenotype file contains duplicate sample IDs."
        )

    with h5py.File(
        h5_file,
        "r",
    ) as handle:
        required = {
            "sample_ids",
            "true_snp_ids",
            "chr_index",
            "position_index",
            "snps",
        }

        missing = (
            required
            - set(handle.keys())
        )

        if missing:
            raise ValueError(
                "Canonical H5 is missing required datasets:\n"
                + "\n".join(
                    f"  - {name}"
                    for name in sorted(missing)
                )
            )

        sample_ids = decode_h5_strings(
            handle["sample_ids"][:]
        )

        snp_ids = decode_h5_strings(
            handle["true_snp_ids"][:]
        )

        chromosomes = decode_h5_strings(
            handle["chr_index"][:]
        )

        positions = (
            handle["position_index"][:]
            .astype(np.int64)
        )

        genotypes = (
            handle["snps"][:]
            .astype(np.int8)
        )

    n_samples = len(sample_ids)
    n_markers = len(snp_ids)

    if genotypes.shape != (
        n_samples,
        n_markers,
    ):
        raise RuntimeError(
            "Canonical H5 matrix dimensions disagree with IDs."
        )

    if (
        len(chromosomes) != n_markers
        or len(positions) != n_markers
    ):
        raise RuntimeError(
            "Canonical H5 marker metadata dimensions are inconsistent."
        )

    if not np.all(
        np.isin(
            genotypes,
            [0, 1, 2],
        )
    ):
        raise RuntimeError(
            "Canonical H5 contains genotype values outside 0/1/2."
        )

    sample_to_index = {
        sample_id: index
        for index, sample_id
        in enumerate(sample_ids)
    }

    missing_analysis = [
        sample_id
        for sample_id in phenotype_ids
        if sample_id not in sample_to_index
    ]

    if missing_analysis:
        raise RuntimeError(
            "Analysis samples absent from canonical H5:\n"
            + "\n".join(
                f"  - {sample_id}"
                for sample_id in missing_analysis
            )
        )

    analysis_indices = np.asarray(
        [
            sample_to_index[sample_id]
            for sample_id in phenotype_ids
        ],
        dtype=int,
    )

    x = genotypes[
        analysis_indices,
        :
    ]

    n_analysis = (
        x.shape[0]
    )

    total_allele_copies = (
        2
        * n_analysis
    )

    # Additive Step-04 coding:
    # dosage = number of Step-02 allele_2 copies. Step 02 defines allele_2 as
    # the minor allele in its offspring reference population, but Step 07 still
    # recomputes the true minor allele in the exact final analysis subset.
    allele2_count = (
        x.sum(axis=0)
        .astype(np.int64)
    )

    allele0_count = (
        total_allele_copies
        - allele2_count
    )

    mac = np.minimum(
        allele2_count,
        allele0_count,
    ).astype(np.int64)

    true_maf = (
        mac
        / total_allele_copies
    )

    minor_is_allele2 = (
        allele2_count
        <= allele0_count
    )

    heterozygote_count = (
        (x == 1)
        .sum(axis=0)
        .astype(np.int64)
    )

    minor_homozygote_count = np.where(
        minor_is_allele2,
        (x == 2).sum(axis=0),
        (x == 0).sum(axis=0),
    ).astype(np.int64)

    minor_allele_carrier_count = np.where(
        minor_is_allele2,
        (x > 0).sum(axis=0),
        (x < 2).sum(axis=0),
    ).astype(np.int64)

    manifest = pd.DataFrame(
        {
            "marker_index": np.arange(
                n_markers,
                dtype=int,
            ),
            "snp_id": snp_ids,
            "CHR": chromosomes,
            "POS": positions,
            "analysis_sample_count": n_analysis,
            "allele2_count": allele2_count,
            "allele0_count": allele0_count,
            "minor_allele": np.where(
                minor_is_allele2,
                "allele_2",
                "allele_0",
            ),
            "minor_allele_count": mac,
            "true_maf": true_maf,
            "minor_allele_carrier_count": (
                minor_allele_carrier_count
            ),
            "minor_homozygote_count": (
                minor_homozygote_count
            ),
            "heterozygote_count": (
                heterozygote_count
            ),
        }
    )

    for threshold in mac_thresholds:
        manifest[
            f"passes_mac_{threshold}"
        ] = (
            manifest[
                "minor_allele_count"
            ]
            >= threshold
        )

    return manifest

# GWAS result validation / annotation

def load_and_validate_gwas(
    *,
    path: Path,
    marker_manifest: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    dict[str, Any],
]:
    table = pd.read_csv(
        path,
        low_memory=False,
    )

    require_columns(
        table,
        [
            "CHR",
            "POS",
            "p_value",
            "test_stat",
            "maf",
            "SE",
            "effect_size",
        ],
        f"GWAS result {path.name}",
    )

    if len(table) != len(marker_manifest):
        raise RuntimeError(
            f"{path.name}: expected {len(marker_manifest)} SNP rows, "
            f"observed {len(table)}."
        )

    table = table.copy()

    table["CHR"] = (
        table["CHR"]
        .astype(str)
        .str.strip()
    )

    for column in (
        "POS",
        "p_value",
        "test_stat",
        "maf",
        "SE",
        "effect_size",
    ):
        table[column] = pd.to_numeric(
            table[column],
            errors="coerce",
        )

    if table["POS"].isna().any():
        raise ValueError(
            f"{path.name}: missing/non-numeric positions."
        )

    table["POS"] = (
        table["POS"]
        .astype(np.int64)
    )

    expected_chr = (
        marker_manifest["CHR"]
        .astype(str)
        .to_numpy()
    )

    observed_chr = (
        table["CHR"]
        .astype(str)
        .to_numpy()
    )

    expected_pos = (
        marker_manifest["POS"]
        .astype(np.int64)
        .to_numpy()
    )

    observed_pos = (
        table["POS"]
        .astype(np.int64)
        .to_numpy()
    )

    if not (
        np.array_equal(
            expected_chr,
            observed_chr,
        )
        and np.array_equal(
            expected_pos,
            observed_pos,
        )
    ):
        mismatch = np.flatnonzero(
            (
                expected_chr
                != observed_chr
            )
            | (
                expected_pos
                != observed_pos
            )
        )

        first = (
            int(mismatch[0])
            if len(mismatch)
            else -1
        )

        raise RuntimeError(
            f"{path.name}: permGWAS marker order does not exactly match "
            f"the canonical H5 marker order. First mismatch index={first}. "
            "Do not attach SNP IDs/MAC values by CHR+POS alone because "
            "physical coordinates can be duplicated."
        )

    p = table["p_value"]

    if p.isna().any():
        raise ValueError(
            f"{path.name}: missing/non-numeric p-values."
        )

    if (
        (p < 0)
        | (p > 1)
    ).any():
        raise ValueError(
            f"{path.name}: p-values outside [0,1]."
        )

    diagnostics = {
        "n_tested_snps": int(
            len(table)
        ),
        "minimum_p_value": float(
            p.min()
        ),
        "n_p_equal_1": int(
            np.isclose(
                p,
                1.0,
                rtol=0.0,
                atol=1e-12,
            ).sum()
        ),
        "n_negative_test_stat": int(
            (
                table["test_stat"]
                < 0
            ).sum()
        ),
        "n_missing_test_stat": int(
            table["test_stat"]
            .isna()
            .sum()
        ),
        "n_missing_se": int(
            table["SE"]
            .isna()
            .sum()
        ),
        "n_missing_effect_size": int(
            table["effect_size"]
            .isna()
            .sum()
        ),
    }

    annotated = (
        table.copy()
    )

    annotated.insert(
        0,
        "snp_id",
        marker_manifest[
            "snp_id"
        ].to_numpy(),
    )

    annotated[
        "minor_allele_count"
    ] = (
        marker_manifest[
            "minor_allele_count"
        ].to_numpy()
    )

    annotated[
        "true_maf"
    ] = (
        marker_manifest[
            "true_maf"
        ].to_numpy()
    )

    annotated[
        "minor_allele_carrier_count"
    ] = (
        marker_manifest[
            "minor_allele_carrier_count"
        ].to_numpy()
    )

    annotated[
        "minor_homozygote_count"
    ] = (
        marker_manifest[
            "minor_homozygote_count"
        ].to_numpy()
    )

    return (
        annotated,
        diagnostics,
    )


def calculate_lambda_gc(
    p_values: np.ndarray,
) -> float:
    p = np.asarray(
        p_values,
        dtype=float,
    )

    p = p[
        np.isfinite(p)
    ]

    if len(p) == 0:
        return float("nan")

    p = np.clip(
        p,
        np.nextafter(
            0.0,
            1.0,
        ),
        1.0,
    )

    observed = chi2.isf(
        p,
        df=1,
    )

    observed = observed[
        np.isfinite(
            observed
        )
    ]

    if len(observed) == 0:
        return float("nan")

    null_median = float(
        chi2.ppf(
            0.5,
            df=1,
        )
    )

    return float(
        np.median(
            observed
        )
        / null_median
    )

# Plotting

def make_qq_plot(
    *,
    p_values: np.ndarray,
    lambda_gc: float,
    title: str,
    outfile: Path,
    dpi: int,
) -> None:
    values = np.asarray(
        p_values,
        dtype=float,
    )

    values = values[
        np.isfinite(
            values
        )
    ]

    values = np.clip(
        values,
        np.nextafter(
            0.0,
            1.0,
        ),
        1.0,
    )

    values = np.sort(
        values
    )

    n = len(values)

    expected_p = (
        np.arange(
            1,
            n + 1,
            dtype=float,
        )
        - 0.5
    ) / n

    expected = (
        -np.log10(
            expected_p
        )
    )

    observed = (
        -np.log10(
            values
        )
    )

    axis_max = float(
        max(
            expected.max(),
            observed.max(),
        )
        + 0.5
    )

    fig, ax = plt.subplots(
        figsize=(
            6.0,
            6.0,
        )
    )

    ax.scatter(
        expected,
        observed,
        s=9,
        alpha=0.70,
    )

    ax.plot(
        [
            0,
            axis_max,
        ],
        [
            0,
            axis_max,
        ],
        linewidth=1.0,
    )

    ax.set_xlabel(
        r"Expected $-\log_{10}(p)$"
    )

    ax.set_ylabel(
        r"Observed $-\log_{10}(p)$"
    )

    ax.set_title(
        title
    )

    ax.text(
        0.04,
        0.96,
        rf"$\lambda_{{GC}}$ = {lambda_gc:.3f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
    )

    ax.set_xlim(
        0,
        axis_max,
    )

    ax.set_ylim(
        0,
        axis_max,
    )

    fig.tight_layout()

    fig.savefig(
        outfile,
        dpi=dpi,
        bbox_inches="tight",
    )

    plt.close(
        fig
    )


def cumulative_manhattan_positions(
    table: pd.DataFrame,
    *,
    chromosome_gap_bp: int,
) -> tuple[
    pd.DataFrame,
    list[float],
    list[str],
]:
    working = (
        table.copy()
    )

    chromosome_order = sorted(
        working["CHR"].unique(),
        key=chromosome_sort_key,
    )

    pieces = []
    tick_positions: list[float] = []
    tick_labels: list[str] = []

    offset = 0

    for chromosome in chromosome_order:
        subset = (
            working.loc[
                working["CHR"] == chromosome
            ]
            .copy()
            .sort_values(
                "POS",
                kind="stable",
            )
        )

        subset[
            "cumulative_position"
        ] = (
            subset["POS"]
            + offset
        )

        minimum = float(
            subset[
                "cumulative_position"
            ].min()
        )

        maximum = float(
            subset[
                "cumulative_position"
            ].max()
        )

        tick_positions.append(
            (
                minimum
                + maximum
            )
            / 2.0
        )

        tick_labels.append(
            chromosome
        )

        pieces.append(
            subset
        )

        offset = (
            int(maximum)
            + chromosome_gap_bp
        )

    return (
        pd.concat(
            pieces,
            ignore_index=True,
        ),
        tick_positions,
        tick_labels,
    )


def make_manhattan_plot(
    *,
    table: pd.DataFrame,
    bonferroni_threshold: float,
    title: str,
    outfile: Path,
    dpi: int,
    chromosome_gap_bp: int,
) -> None:
    (
        working,
        tick_positions,
        tick_labels,
    ) = cumulative_manhattan_positions(
        table,
        chromosome_gap_bp=chromosome_gap_bp,
    )

    working[
        "minus_log10_p"
    ] = -np.log10(
        np.clip(
            working[
                "p_value"
            ].to_numpy(
                dtype=float
            ),
            np.nextafter(
                0.0,
                1.0,
            ),
            1.0,
        )
    )

    chromosome_order = sorted(
        working["CHR"].unique(),
        key=chromosome_sort_key,
    )

    fig, ax = plt.subplots(
        figsize=(
            12.0,
            5.2,
        )
    )

    for chromosome in chromosome_order:
        subset = working.loc[
            working["CHR"] == chromosome
        ]

        ax.scatter(
            subset[
                "cumulative_position"
            ],
            subset[
                "minus_log10_p"
            ],
            s=8,
            alpha=0.75,
        )

    threshold_y = (
        -math.log10(
            bonferroni_threshold
        )
    )

    ax.axhline(
        threshold_y,
        linestyle="--",
        linewidth=1.2,
    )

    ax.set_xticks(
        tick_positions
    )

    ax.set_xticklabels(
        tick_labels
    )

    ax.set_xlabel(
        "Chromosome"
    )

    ax.set_ylabel(
        r"$-\log_{10}(p)$"
    )

    ax.set_title(
        title
    )

    ax.text(
        0.995,
        threshold_y,
        (
            "  Bonferroni "
            f"p = {bonferroni_threshold:.3e}"
        ),
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="bottom",
        fontsize=9,
    )

    fig.tight_layout()

    fig.savefig(
        outfile,
        dpi=dpi,
        bbox_inches="tight",
    )

    plt.close(
        fig
    )


# Supplementary Data S1: descriptive primary-model marker catalogue.

def export_primary_significant_snp_catalogue(
    primary_tables: dict[str, pd.DataFrame],
    marker_manifest: pd.DataFrame,
    bonferroni_threshold: float,
    output_file: Path,
) -> pd.DataFrame:
    expected = ('ai_raw', 'visual_raw', 'ai_boxcox', 'visual_boxcox')
    if set(primary_tables) != set(expected):
        raise ValueError(f'Expected four primary scans, got {sorted(primary_tables)}')
    required = ('snp_id', 'CHR', 'POS', 'p_value', 'effect_size', 'SE')
    combined = marker_manifest[['snp_id', 'CHR', 'POS', 'minor_allele_count',
                                'true_maf', 'minor_allele_carrier_count']].copy()
    if not combined['snp_id'].is_unique:
        raise ValueError('Step-07 primary marker IDs must be unique')
    for scan in expected:
        frame = primary_tables[scan]
        missing = set(required) - set(frame)
        if missing:
            raise ValueError(f'{scan}: missing {sorted(missing)}')
        if frame['snp_id'].tolist() != combined['snp_id'].tolist():
            raise ValueError(f'{scan}: marker ordering does not match manifest')
        if not (frame['CHR'].astype(str).to_numpy() == combined['CHR'].astype(str).to_numpy()).all() or not (frame['POS'].to_numpy() == combined['POS'].to_numpy()).all():
            raise ValueError(f'{scan}: marker coordinates do not match manifest')
        combined[f'p_{scan}'] = frame['p_value'].to_numpy()
        combined[f'effect_{scan}'] = frame['effect_size'].to_numpy()
        combined[f'se_{scan}'] = frame['SE'].to_numpy()
        combined[f'significant_{scan}'] = frame['p_value'].le(bonferroni_threshold).to_numpy()
    combined['shared_significant_raw'] = (
        combined['significant_ai_raw'] & combined['significant_visual_raw']
    )
    combined['shared_significant_boxcox'] = (
        combined['significant_ai_boxcox'] & combined['significant_visual_boxcox']
    )
    combined['significant_in_any_scan'] = combined[
        [f'significant_{s}' for s in expected]
    ].any(axis=1)
    result = combined.loc[combined['significant_in_any_scan']].copy()
    result.insert(3, 'bonferroni_threshold', float(bonferroni_threshold))
    result.to_csv(output_file, index=False)
    return result

# Main

def main() -> None:
    config = load_config()

    # Check that Step 06 uses no additional MAF filtering.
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
            "Step 07 requires results from the no-additional-MAF "
            "Step-06 GWAS. Set config gwas.maf_threshold: 0.0 before running. "
            f"Observed {configured_maf}."
        )

    additive_root = (
        configured_path('results')
    )

    gwas_dir = (
        additive_root
        / "06_gwas"
    )

    qc_dir = ensure_dir(
        additive_root
        / "07_gwas_qc"
    )

    qq_dir = ensure_dir(
        qc_dir
        / "qq"
    )

    manhattan_dir = ensure_dir(
        qc_dir
        / "manhattan"
    )

    h5_file = require_file(
        additive_root
        / "04_final_genotypes"
        / "barley_population_morexV3.h5",
        label="Canonical Step-04 additive-encoding H5",
    )

    phenotype_file = require_file(
        additive_root
        / "05_analysis_inputs"
        / "phenotypes_2025.csv",
        label="Step-05 phenotype file",
    )

    run_summary_file = require_file(
        gwas_dir
        / "gwas_run_summary.csv",
        label="Step-06 GWAS run summary",
    )

    phenotype_meta = phenotype_metadata(
        config
    )

    run_summary = load_run_summary(
        run_summary_file,
        phenotype_meta,
    )

    alpha = resolve_bonferroni_alpha(
        config
    )

    mac_thresholds = resolve_mac_thresholds(
        config
    )

    plot_dpi = int(
        optional_config_value(
            config,
            "gwas_qc.plot_dpi",
            300,
        )
    )

    chromosome_gap_bp = int(
        optional_config_value(
            config,
            "gwas_qc.chromosome_gap_bp",
            10_000_000,
        )
    )

    if plot_dpi <= 0:
        raise ValueError(
            f"gwas_qc.plot_dpi must be positive; observed {plot_dpi}."
        )

    if chromosome_gap_bp < 0:
        raise ValueError(
            "gwas_qc.chromosome_gap_bp must be >= 0."
        )

    marker_manifest = build_mac_manifest(
        h5_file=h5_file,
        phenotype_file=phenotype_file,
        mac_thresholds=mac_thresholds,
    )

    n_tested = (
        len(marker_manifest)
    )

    if n_tested <= 0:
        raise RuntimeError(
            "Canonical genotype dataset contains no markers."
        )

    bonferroni_threshold = (
        alpha
        / n_tested
    )

    marker_manifest_file = (
        qc_dir
        / "marker_mac_manifest.csv"
    )

    marker_manifest.to_csv(
        marker_manifest_file,
        index=False,
    )

    parameters_file = (
        qc_dir
        / "parameters_used.json"
    )

    write_parameter_snapshot(
        config,
        parameters_file,
        sections=[
            "project",
            "paths",
            "phenotypes",
            "population",
            "genotype_qc",
            "gwas",
            "gwas_qc",
            "reproducibility",
        ],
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
        "resolved_step07"
    ] = {
        "primary_gwas_additional_maf_filter": 0.0,
        "analysis_sample_count": int(
            marker_manifest[
                "analysis_sample_count"
            ].iloc[0]
        ),
        "tested_marker_count": int(
            n_tested
        ),
        "bonferroni_alpha": float(
            alpha
        ),
        "bonferroni_threshold": float(
            bonferroni_threshold
        ),
        "mac_robustness_thresholds": (
            mac_thresholds
        ),
        "robustness_threshold_policy": (
            "The original 15,918-marker Bonferroni threshold is retained "
            "for all MAC robustness comparisons."
        ),
        "plot_dpi": int(
            plot_dpi
        ),
        "chromosome_gap_bp": int(
            chromosome_gap_bp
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

    print_step_header(
        "STEP 07 — GWAS QC + MAC ROBUSTNESS"
    )

    print_path(
        "Step-06 GWAS:",
        gwas_dir,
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
        "QC output:",
        qc_dir,
    )

    print(
        f"Analysis samples:          "
        f"{int(marker_manifest['analysis_sample_count'].iloc[0])}"
    )

    print(
        f"Primary tested SNPs:       {n_tested}"
    )

    print(
        "Additional MAF filter:     none"
    )

    print(
        f"Bonferroni alpha:          {alpha:.3f}"
    )

    print(
        f"Bonferroni threshold:      "
        f"{bonferroni_threshold:.10e}"
    )

    print(
        f"MAC robustness thresholds: {mac_thresholds}"
    )

    print(
        f"Plot DPI:                  {plot_dpi}"
    )

    print("\nMarker MAC distribution:")

    for threshold in mac_thresholds:
        passing = int(
            (
                marker_manifest[
                    "minor_allele_count"
                ]
                >= threshold
            ).sum()
        )

        removed = (
            n_tested
            - passing
        )

        print(
            f"  MAC >= {threshold}: "
            f"{passing} retained, "
            f"{removed} below threshold "
            f"({removed / n_tested:.2%} of markers)"
        )

    print(
        f"  Minimum observed MAC:    "
        f"{int(marker_manifest['minor_allele_count'].min())}"
    )

    print(
        f"  Median observed MAC:     "
        f"{float(marker_manifest['minor_allele_count'].median()):.1f}"
    )

    print(
        f"  Maximum observed MAC:    "
        f"{int(marker_manifest['minor_allele_count'].max())}"
    )

    qc_rows: list[
        dict[str, Any]
    ] = []

    robustness_rows: list[
        dict[str, Any]
    ] = []

    significant_audit_rows: list[
        pd.DataFrame
    ] = []

    # Collect primary-model GWAS columns for the SNP catalogue.
    primary_scan_tables: dict[str, pd.DataFrame] = {}

    log_lines = [
        "STEP 07 — GWAS QC + MAC ROBUSTNESS",
        f"Primary tested SNPs: {n_tested}",
        f"Bonferroni alpha: {alpha}",
        f"Bonferroni threshold: {bonferroni_threshold:.12e}",
        f"MAC thresholds: {mac_thresholds}",
        "",
    ]

    for row in run_summary.itertuples(
        index=False
    ):
        model = str(
            row.model
        )

        phenotype = str(
            row.phenotype
        )

        result_file = require_file(
            gwas_dir
            / model
            / f"p_values_{phenotype}.csv",
            label=(
                f"GWAS result "
                f"{model} | {phenotype}"
            ),
        )

        (
            table,
            diagnostics,
        ) = load_and_validate_gwas(
            path=result_file,
            marker_manifest=marker_manifest,
        )

        p = (
            table[
                "p_value"
            ]
            .to_numpy(
                dtype=float
            )
        )

        lambda_gc = calculate_lambda_gc(
            p
        )

        significant = (
            table[
                "p_value"
            ]
            <= bonferroni_threshold
        )

        n_significant = int(
            significant.sum()
        )

        model_meta = (
            MODEL_METADATA[
                model
            ]
        )

        pheno_meta = (
            phenotype_meta[
                phenotype
            ]
        )

        if model == 'primary_grm_cross':
            scan = (
                ('ai' if pheno_meta['phenotype_label'] == 'AI median' else 'visual')
                + ('_boxcox' if str(pheno_meta['representation']).lower() != 'raw' else '_raw')
            )
            if scan in primary_scan_tables:
                raise ValueError(f'Duplicate primary scan {scan}')
            primary_scan_tables[scan] = table[
                ['snp_id', 'CHR', 'POS', 'p_value', 'effect_size', 'SE']
            ].copy()

        title = (
            f"{pheno_meta['phenotype_label']} "
            f"({pheno_meta['representation']}) — "
            f"{model_meta['model_label']}"
        )

        stem = (
            f"{model}__{phenotype}"
        )

        qq_file = (
            qq_dir
            / f"{stem}.png"
        )

        manhattan_file = (
            manhattan_dir
            / f"{stem}.png"
        )

        make_qq_plot(
            p_values=p,
            lambda_gc=lambda_gc,
            title=title,
            outfile=qq_file,
            dpi=plot_dpi,
        )

        make_manhattan_plot(
            table=table,
            bonferroni_threshold=bonferroni_threshold,
            title=title,
            outfile=manhattan_file,
            dpi=plot_dpi,
            chromosome_gap_bp=chromosome_gap_bp,
        )

        qc_rows.append(
            {
                "model": model,
                "model_role": (
                    model_meta[
                        "model_role"
                    ]
                ),
                "model_label": (
                    model_meta[
                        "model_label"
                    ]
                ),
                "phenotype": phenotype,
                "phenotype_label": (
                    pheno_meta[
                        "phenotype_label"
                    ]
                ),
                "representation": (
                    pheno_meta[
                        "representation"
                    ]
                ),
                "n_tested_snps": n_tested,
                "additional_maf_filter": 0.0,
                "bonferroni_alpha": alpha,
                "bonferroni_threshold": (
                    bonferroni_threshold
                ),
                "bonferroni_minus_log10": (
                    -math.log10(
                        bonferroni_threshold
                    )
                ),
                "lambda_gc": lambda_gc,
                "n_bonferroni_significant_snps": (
                    n_significant
                ),
                **diagnostics,
                "result_file": repo_relative(
                    result_file
                ),
                "qq_plot": repo_relative(
                    qq_file
                ),
                "manhattan_plot": repo_relative(
                    manhattan_file
                ),
            }
        )

        if n_significant:
            sig = table.loc[
                significant,
                [
                    "snp_id",
                    "CHR",
                    "POS",
                    "p_value",
                    "test_stat",
                    "effect_size",
                    "SE",
                    "minor_allele_count",
                    "true_maf",
                    "minor_allele_carrier_count",
                    "minor_homozygote_count",
                ],
            ].copy()

            sig.insert(
                0,
                "phenotype",
                phenotype,
            )

            sig.insert(
                0,
                "model",
                model,
            )

            for threshold in mac_thresholds:
                sig[
                    f"passes_mac_{threshold}"
                ] = (
                    sig[
                        "minor_allele_count"
                    ]
                    >= threshold
                )

            significant_audit_rows.append(
                sig
            )

        per_scan_records = []

        for threshold in mac_thresholds:
            passes = (
                table[
                    "minor_allele_count"
                ]
                >= threshold
            )

            n_markers_passing = int(
                passes.sum()
            )

            n_sig_retained = int(
                (
                    significant
                    & passes
                ).sum()
            )

            n_sig_removed = int(
                (
                    significant
                    & ~passes
                ).sum()
            )

            record = {
                "model": model,
                "model_role": (
                    model_meta[
                        "model_role"
                    ]
                ),
                "phenotype": phenotype,
                "phenotype_label": (
                    pheno_meta[
                        "phenotype_label"
                    ]
                ),
                "representation": (
                    pheno_meta[
                        "representation"
                    ]
                ),
                "mac_threshold": threshold,
                "n_primary_tested_snps": n_tested,
                "n_markers_passing_mac": (
                    n_markers_passing
                ),
                "fraction_markers_passing_mac": (
                    n_markers_passing
                    / n_tested
                ),
                "primary_bonferroni_threshold": (
                    bonferroni_threshold
                ),
                "n_primary_significant_snps": (
                    n_significant
                ),
                "n_primary_significant_snps_retained": (
                    n_sig_retained
                ),
                "n_primary_significant_snps_removed_low_mac": (
                    n_sig_removed
                ),
                "fraction_primary_significant_snps_retained": (
                    n_sig_retained
                    / n_significant
                    if n_significant
                    else float("nan")
                ),
            }

            robustness_rows.append(
                record
            )

            per_scan_records.append(
                record
            )

        line = (
            f"{model} | {phenotype} | "
            f"lambda_GC={lambda_gc:.4f} | "
            f"Bonferroni SNPs={n_significant} | "
            f"negative test_stat={diagnostics['n_negative_test_stat']} | "
            f"missing SE={diagnostics['n_missing_se']}"
        )

        print(
            "\n" + line
        )

        log_lines.append(
            line
        )

        for record in per_scan_records:
            threshold = (
                record[
                    "mac_threshold"
                ]
            )

            print(
                f"    MAC >= {threshold}: "
                f"{record['n_primary_significant_snps_retained']}/"
                f"{record['n_primary_significant_snps']} "
                f"significant SNPs retained"
            )

    qc_summary = pd.DataFrame(
        qc_rows
    )

    robustness_summary = pd.DataFrame(
        robustness_rows
    )

    qc_summary_file = (
        qc_dir
        / "gwas_qc_summary.csv"
    )

    robustness_file = (
        qc_dir
        / "mac_robustness_summary.csv"
    )

    significant_audit_file = (
        qc_dir
        / "significant_snp_mac_audit.csv"
    )

    qc_summary.to_csv(
        qc_summary_file,
        index=False,
    )

    robustness_summary.to_csv(
        robustness_file,
        index=False,
    )

    if significant_audit_rows:
        significant_audit = pd.concat(
            significant_audit_rows,
            ignore_index=True,
        )
    else:
        significant_audit = pd.DataFrame(
            columns=[
                "model",
                "phenotype",
                "snp_id",
                "CHR",
                "POS",
                "p_value",
                "test_stat",
                "effect_size",
                "SE",
                "minor_allele_count",
                "true_maf",
                "minor_allele_carrier_count",
                "minor_homozygote_count",
                *[
                    f"passes_mac_{threshold}"
                    for threshold in mac_thresholds
                ],
            ]
        )

    significant_audit.to_csv(
        significant_audit_file,
        index=False,
    )

    # Export Supplementary Data S1.
    supplementary_s1 = export_primary_significant_snp_catalogue(
        primary_scan_tables, marker_manifest, bonferroni_threshold,
        qc_dir / 'supplementary_S1_significant_SNPs.csv',
    )
    print(f'S1: {len(supplementary_s1)} unique primary significant SNPs')

    log_file = (
        qc_dir
        / "07_gwas_qc.log"
    )

    log_file.write_text(
        "\n".join(
            log_lines
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        "\n"
        + "-" * 80
    )

    print(
        "STEP 07 SUMMARY"
    )

    print(
        "-" * 80
    )

    print(
        f"Validated GWAS scans:      {len(qc_summary)}"
    )

    print(
        f"Primary tested SNPs:       {n_tested}"
    )

    print(
        f"Bonferroni threshold:      "
        f"{bonferroni_threshold:.10e}"
    )

    print(
        "\nPrimary-model MAC robustness:"
    )

    primary_robustness = robustness_summary.loc[
        robustness_summary[
            "model_role"
        ]
        == "primary"
    ].copy()

    display_cols = [
        "phenotype",
        "mac_threshold",
        "n_primary_significant_snps",
        "n_primary_significant_snps_retained",
        "n_primary_significant_snps_removed_low_mac",
        "fraction_primary_significant_snps_retained",
    ]

    print(
        primary_robustness[
            display_cols
        ].to_string(
            index=False
        )
    )

    print(
        "\nRetained outputs:"
    )

    print(
        f"  {marker_manifest_file}"
    )

    print(
        f"  {qc_summary_file}"
    )

    print(
        f"  {robustness_file}"
    )

    print(
        f"  {significant_audit_file}"
    )

    print(
        f"  {parameters_file}"
    )

    print(
        f"  {log_file}"
    )

    print(
        f"  {qq_dir}/"
    )

    print(
        f"  {manhattan_dir}/"
    )

    print(
        "\nPASS: GWAS results retained without additional MAF filtering; "
        "all eight scans were checked and plotted; "
        "MAC >= 5 and MAC >= 10 were evaluated as robustness criteria."
    )


if __name__ == "__main__":
    main()
