#!/usr/bin/env python3
"""Test cross-phenotype regional overlap by marker-space shifts.

Inputs: Step 08 clump members, Step 09 comparisons and Step 04 BIM.
Outputs: results/09_overlap/permutation_test/ (null distributions).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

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


MODEL_INFO = {
    "primary_grm_cross": {
        "label": "GRM + cross membership",
        "role": "primary",
        "locus_path_key": "paths.locus_results",
        "overlap_path_key": "paths.overlap_results",
        "default_locus_dir": "results/08_loci",
        "default_overlap_dir": "results/09_overlap",
    },
    "sensitivity_grm_only": {
        "label": "GRM only",
        "role": "sensitivity",
        "locus_path_key": "paths.grm_only_locus_results",
        "overlap_path_key": "paths.grm_only_overlap_results",
        "default_locus_dir": "results/grm_only/08_loci",
        "default_overlap_dir": "results/grm_only/09_overlap",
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
        "--locus-dir",
        default=None,
        help="Optional repository-relative Step-08 locus directory.",
    )

    parser.add_argument(
        "--overlap-dir",
        default=None,
        help="Optional repository-relative Step-09 overlap directory.",
    )

    parser.add_argument(
        "--permutations",
        type=int,
        default=None,
        help="Override config marker_space_permutation.n_permutations.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override config marker_space_permutation.seed.",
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


def chromosome_sort_key(value: Any) -> tuple[int, int | str]:
    text = normalize_chromosome(value)

    try:
        return (0, int(text))
    except ValueError:
        return (1, text)


def bh_fdr(values: pd.Series) -> pd.Series:
    result = pd.Series(
        np.nan,
        index=values.index,
        dtype=float,
    )

    valid = pd.to_numeric(
        values,
        errors="coerce",
    ).dropna()

    if valid.empty:
        return result

    arr = valid.to_numpy(float)
    order = np.argsort(arr)
    ranked = arr[order]
    m = len(ranked)

    adjusted = ranked * m / np.arange(
        1,
        m + 1,
    )

    adjusted = np.minimum.accumulate(
        adjusted[::-1]
    )[::-1]

    adjusted = np.clip(
        adjusted,
        0,
        1,
    )

    result.loc[
        valid.index.to_numpy()[order]
    ] = adjusted

    return result

# Analysis metadata


def scan_names(
    config: dict[str, Any],
) -> dict[str, str]:
    return {
        "AI_RAW": str(
            get_config_value(
                config,
                "phenotypes.ai.output_name_raw",
            )
        ),
        "VIS_RAW": str(
            get_config_value(
                config,
                "phenotypes.visual.output_name_raw",
            )
        ),
        "AI_BC": str(
            get_config_value(
                config,
                "phenotypes.ai.output_name_boxcox",
            )
        ),
        "VIS_BC": str(
            get_config_value(
                config,
                "phenotypes.visual.output_name_boxcox",
            )
        ),
    }


def overlap_rules(
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Return one copy of each configured sensitivity rule, marking the
    prespecified 50% physical-overlap definition as primary.

    The configured overlap rules are:
        same_lead_only
        overlap_75pct
        overlap_50pct
        overlap_25pct
        any_interval_overlap
    """

    primary_same_lead = bool(
        get_config_value(
            config,
            "locus_overlap.primary_rule.same_lead_allowed",
        )
    )

    primary_fraction = float(
        get_config_value(
            config,
            "locus_overlap.primary_rule.minimum_overlap_fraction_smaller_interval",
        )
    )

    if not (0 <= primary_fraction <= 1):
        raise ValueError(
            "Primary overlap fraction must be between 0 and 1."
        )

    configured = get_config_value(
        config,
        "locus_overlap.sensitivity_rules",
    )

    if not isinstance(configured, list):
        raise ValueError(
            "locus_overlap.sensitivity_rules must be a list."
        )

    rules: list[dict[str, Any]] = []

    for raw_rule in configured:
        if not isinstance(raw_rule, dict):
            raise ValueError(
                "Every locus-overlap sensitivity rule must be a mapping."
            )

        rule_id = str(
            raw_rule.get("id", "")
        ).strip()

        mode = str(
            raw_rule.get("mode", "")
        ).strip()

        if not rule_id or not mode:
            raise ValueError(
                "Every overlap sensitivity rule requires id and mode."
            )

        rule: dict[str, Any] = {
            "rule_id": rule_id,
            "mode": mode,
            "same_lead_allowed": True,
            "threshold": np.nan,
            "primary": False,
        }

        if mode == "fraction":
            threshold = float(
                raw_rule[
                    "minimum_overlap_fraction_smaller_interval"
                ]
            )

            if not (0 <= threshold <= 1):
                raise ValueError(
                    f"Invalid overlap fraction in rule {rule_id}: {threshold}"
                )

            rule[
                "threshold"
            ] = threshold

            rule[
                "primary"
            ] = bool(
                np.isclose(
                    threshold,
                    primary_fraction,
                )
                and primary_same_lead
            )

        elif mode in {
            "same_lead_only",
            "any_overlap",
        }:
            pass

        else:
            raise ValueError(
                f"Unknown overlap-rule mode: {mode}"
            )

        rules.append(rule)

    primary_rules = [
        rule
        for rule in rules
        if rule["primary"]
    ]

    if len(primary_rules) != 1:
        raise ValueError(
            "Expected exactly one sensitivity rule matching the primary "
            f"{primary_fraction:.0%} overlap definition; found "
            f"{len(primary_rules)}."
        )

    matching_method = str(
        get_config_value(
            config,
            "locus_overlap.one_to_one_matching.method",
        )
    )

    if matching_method != "maximum_cardinality_bipartite_matching":
        raise ValueError(
            "Step 09b expects maximum_cardinality_bipartite_matching."
        )

    return rules

# Input loading


def load_bim(path: Path) -> pd.DataFrame:
    """
    Preserve the exact final BIM marker order.

    We only require physical positions to be non-decreasing within each
    chromosome. Duplicate positions are allowed and retain their BIM order.
    """

    bim = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        names=[
            "chromosome",
            "snp_id",
            "genetic_distance",
            "position",
            "A1",
            "A2",
        ],
        dtype={
            "chromosome": str,
            "snp_id": str,
        },
    )

    bim["snp_id"] = (
        bim["snp_id"]
        .astype(str)
        .str.strip()
    )

    bim["position"] = pd.to_numeric(
        bim["position"],
        errors="coerce",
    )

    if bim["position"].isna().any():
        raise ValueError(
            "Final BIM contains invalid physical positions."
        )

    bim["position"] = bim["position"].astype(
        np.int64
    )

    bim["chromosome_norm"] = (
        bim["chromosome"]
        .map(
            normalize_chromosome
        )
    )

    if bim["snp_id"].duplicated().any():
        examples = (
            bim.loc[
                bim["snp_id"].duplicated(
                    keep=False
                ),
                "snp_id",
            ]
            .head(20)
            .tolist()
        )

        raise ValueError(
            f"Final BIM contains duplicate SNP IDs, e.g. {examples}"
        )

    # Confirm chromosome blocks are contiguous in the final BIM.
    chromosome_sequence = (
        bim["chromosome_norm"]
        .astype(str)
        .tolist()
    )

    seen = set()
    previous = None

    for chromosome in chromosome_sequence:
        if chromosome != previous:
            if chromosome in seen:
                raise ValueError(
                    "A chromosome appears in multiple non-contiguous blocks "
                    "in the final BIM."
                )
            seen.add(chromosome)
            previous = chromosome

    # Confirm physical order within each chromosome.
    for chromosome, sub in bim.groupby(
        "chromosome_norm",
        sort=False,
    ):
        positions = sub["position"].to_numpy(
            dtype=np.int64
        )

        if len(positions) > 1 and np.any(
            np.diff(positions) < 0
        ):
            raise ValueError(
                f"Final BIM is not in non-decreasing physical order on "
                f"chromosome {chromosome}."
            )

    bim["_bim_row"] = np.arange(
        len(bim),
        dtype=np.int64,
    )

    bim["marker_index_chr"] = (
        bim.groupby(
            "chromosome_norm",
            sort=False,
        )
        .cumcount()
        .astype(np.int64)
    )

    return bim


def load_loci(
    path: Path,
    *,
    model: str,
    scans: dict[str, str],
) -> pd.DataFrame:
    loci = pd.read_csv(
        path,
        low_memory=False,
    )

    require_columns(
        loci,
        [
            "model",
            "phenotype",
            "locus_id",
            "chromosome",
            "lead_snp",
            "lead_p",
            "locus_start_bp",
            "locus_end_bp",
            "n_clump_members",
        ],
        "Step-08 all_loci.csv",
    )

    if not (
        loci["model"]
        .astype(str)
        .eq(model)
        .all()
    ):
        raise RuntimeError(
            f"Step-08 all_loci.csv contains a model other than {model}."
        )

    phenotype_to_scan = {
        phenotype: scan_id
        for scan_id, phenotype in scans.items()
    }

    loci = loci.copy()

    loci["scan_id"] = loci[
        "phenotype"
    ].map(
        phenotype_to_scan
    )

    if loci["scan_id"].isna().any():
        unexpected = sorted(
            loci.loc[
                loci["scan_id"].isna(),
                "phenotype",
            ]
            .astype(str)
            .unique()
            .tolist()
        )

        raise ValueError(
            f"Unexpected Step-08 phenotypes: {unexpected}"
        )

    for column in (
        "lead_p",
        "locus_start_bp",
        "locus_end_bp",
        "n_clump_members",
    ):
        loci[column] = pd.to_numeric(
            loci[column],
            errors="coerce",
        )

    if loci[
        [
            "lead_p",
            "locus_start_bp",
            "locus_end_bp",
            "n_clump_members",
        ]
    ].isna().any().any():
        raise ValueError(
            "Step-08 all_loci.csv contains invalid numeric values."
        )

    loci["locus_start_bp"] = loci[
        "locus_start_bp"
    ].astype(np.int64)

    loci["locus_end_bp"] = loci[
        "locus_end_bp"
    ].astype(np.int64)

    loci["n_clump_members"] = loci[
        "n_clump_members"
    ].astype(int)

    loci["chromosome_norm"] = (
        loci["chromosome"]
        .map(
            normalize_chromosome
        )
    )

    if loci["locus_id"].astype(str).duplicated().any():
        raise ValueError(
            "Step-08 locus_id values are not unique."
        )

    return loci


def load_locus_members(
    path: Path,
    *,
    model: str,
    scans: dict[str, str],
) -> pd.DataFrame:
    members = pd.read_csv(
        path,
        low_memory=False,
    )

    require_columns(
        members,
        [
            "model",
            "phenotype",
            "locus_id",
            "lead_snp",
            "member_snp",
            "chromosome",
            "member_bp",
            "is_lead",
        ],
        "Step-08 locus_members.csv",
    )

    if not (
        members["model"]
        .astype(str)
        .eq(model)
        .all()
    ):
        raise RuntimeError(
            f"Step-08 locus_members.csv contains a model other than {model}."
        )

    phenotype_to_scan = {
        phenotype: scan_id
        for scan_id, phenotype in scans.items()
    }

    members = members.copy()

    members["scan_id"] = members[
        "phenotype"
    ].map(
        phenotype_to_scan
    )

    if members["scan_id"].isna().any():
        raise ValueError(
            "Unexpected phenotype in Step-08 locus_members.csv."
        )

    members["member_bp"] = pd.to_numeric(
        members["member_bp"],
        errors="coerce",
    )

    if members["member_bp"].isna().any():
        raise ValueError(
            "Invalid member_bp values in Step-08 locus_members.csv."
        )

    members["member_bp"] = members[
        "member_bp"
    ].astype(np.int64)

    members["chromosome_norm"] = (
        members["chromosome"]
        .map(
            normalize_chromosome
        )
    )

    # Robust Boolean conversion for CSV round-trips.
    members["is_lead"] = (
        members["is_lead"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(
            {
                "true": True,
                "false": False,
                "1": True,
                "0": False,
            }
        )
    )

    if members["is_lead"].isna().any():
        raise ValueError(
            "Could not parse is_lead in Step-08 locus_members.csv."
        )

    duplicate_members = members.duplicated(
        subset=[
            "locus_id",
            "member_snp",
        ]
    )

    if duplicate_members.any():
        raise ValueError(
            "A Step-08 locus contains duplicate member SNP IDs."
        )

    return members

# Exact clump-member marker-space reconstruction


def build_marker_windows(
    loci: pd.DataFrame,
    members: pd.DataFrame,
    bim: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Reconstruct each PLINK locus's marker-space span from its actual clump
    members and validate it against Step-08 physical boundaries.
    """

    bim_lookup = (
        bim.set_index(
            "snp_id",
            drop=False,
        )
    )

    locus_lookup = (
        loci.set_index(
            "locus_id",
            drop=False,
        )
    )

    window_rows = []
    audit_rows = []

    loci_with_members = set(
        members["locus_id"]
        .astype(str)
        .unique()
        .tolist()
    )

    missing_loci = (
        set(
            loci["locus_id"]
            .astype(str)
        )
        - loci_with_members
    )

    if missing_loci:
        raise RuntimeError(
            f"{len(missing_loci)} Step-08 loci have no locus_members rows."
        )

    for locus_id, group in members.groupby(
        "locus_id",
        sort=False,
    ):
        locus_id = str(locus_id)

        if locus_id not in locus_lookup.index:
            raise RuntimeError(
                f"locus_members.csv contains unknown locus {locus_id}."
            )

        locus = locus_lookup.loc[
            locus_id
        ]

        member_snps = group[
            "member_snp"
        ].astype(str).tolist()

        missing_bim = [
            snp
            for snp in member_snps
            if snp not in bim_lookup.index
        ]

        if missing_bim:
            raise RuntimeError(
                f"Locus {locus_id} contains SNPs missing from final BIM: "
                f"{missing_bim[:20]}"
            )

        member_bim = (
            bim_lookup.loc[
                member_snps
            ]
            .copy()
        )

        expected_chr = str(
            locus[
                "chromosome_norm"
            ]
        )

        chromosome_ok = bool(
            member_bim[
                "chromosome_norm"
            ]
            .astype(str)
            .eq(
                expected_chr
            )
            .all()
        )

        member_bp_ok = bool(
            np.array_equal(
                group[
                    "member_bp"
                ].to_numpy(
                    dtype=np.int64
                ),
                member_bim[
                    "position"
                ].to_numpy(
                    dtype=np.int64
                ),
            )
        )

        lead_rows = group.loc[
            group["is_lead"]
        ]

        exactly_one_lead = (
            len(
                lead_rows
            )
            == 1
        )

        lead_snp = str(
            locus[
                "lead_snp"
            ]
        )

        lead_matches = bool(
            exactly_one_lead
            and str(
                lead_rows.iloc[
                    0
                ][
                    "member_snp"
                ]
            )
            == lead_snp
        )

        if lead_snp not in bim_lookup.index:
            raise RuntimeError(
                f"Lead SNP {lead_snp} is absent from final BIM."
            )

        start_bp = int(
            member_bim[
                "position"
            ].min()
        )

        end_bp = int(
            member_bim[
                "position"
            ].max()
        )

        boundary_ok = bool(
            start_bp
            == int(
                locus[
                    "locus_start_bp"
                ]
            )
            and end_bp
            == int(
                locus[
                    "locus_end_bp"
                ]
            )
        )

        member_count_ok = bool(
            len(
                group
            )
            == int(
                locus[
                    "n_clump_members"
                ]
            )
        )

        marker_indices = (
            member_bim[
                "marker_index_chr"
            ].to_numpy(
                dtype=np.int64
            )
        )

        lead_marker_index = int(
            bim_lookup.loc[
                lead_snp,
                "marker_index_chr",
            ]
        )

        status = (
            "ok"
            if (
                chromosome_ok
                and member_bp_ok
                and exactly_one_lead
                and lead_matches
                and boundary_ok
                and member_count_ok
            )
            else "validation_failed"
        )

        audit_rows.append(
            {
                "locus_id": locus_id,
                "scan_id": locus[
                    "scan_id"
                ],
                "chromosome": expected_chr,
                "n_members_step08": int(
                    locus[
                        "n_clump_members"
                    ]
                ),
                "n_members_observed": int(
                    len(
                        group
                    )
                ),
                "chromosome_ok": chromosome_ok,
                "member_bp_matches_bim": member_bp_ok,
                "exactly_one_lead": exactly_one_lead,
                "lead_matches": lead_matches,
                "physical_boundary_matches_step08": boundary_ok,
                "member_count_matches_step08": member_count_ok,
                "status": status,
            }
        )

        if status != "ok":
            continue

        window_rows.append(
            {
                "locus_id": locus_id,
                "scan_id": str(
                    locus[
                        "scan_id"
                    ]
                ),
                "phenotype": str(
                    locus[
                        "phenotype"
                    ]
                ),
                "chromosome_norm": expected_chr,
                "lead_snp": lead_snp,
                "lead_p": float(
                    locus[
                        "lead_p"
                    ]
                ),
                "locus_start_bp": int(
                    locus[
                        "locus_start_bp"
                    ]
                ),
                "locus_end_bp": int(
                    locus[
                        "locus_end_bp"
                    ]
                ),
                "start_marker_index": int(
                    marker_indices.min()
                ),
                "end_marker_index": int(
                    marker_indices.max()
                ),
                "lead_marker_index": lead_marker_index,
                "marker_span_inclusive": int(
                    marker_indices.max()
                    - marker_indices.min()
                    + 1
                ),
                "n_clump_members": int(
                    len(
                        group
                    )
                ),
            }
        )

    windows = pd.DataFrame(
        window_rows
    )

    audit = pd.DataFrame(
        audit_rows
    )

    if len(windows) != len(loci):
        bad = int(
            (audit["status"] != "ok").sum()
        )

        raise RuntimeError(
            f"Exact clump-member marker-space validation failed for "
            f"{bad} loci. Inspect the validation CSV."
        )

    return (
        windows,
        audit,
    )

# Physical overlap and matching


def interval_overlap(
    start1: int,
    end1: int,
    start2: int,
    end2: int,
) -> tuple[int, float]:
    start = max(
        int(start1),
        int(start2),
    )

    end = min(
        int(end1),
        int(end2),
    )

    if start > end:
        return (
            0,
            0.0,
        )

    overlap_bp = (
        end
        - start
        + 1
    )

    width1 = (
        int(end1)
        - int(start1)
        + 1
    )

    width2 = (
        int(end2)
        - int(start2)
        + 1
    )

    return (
        int(
            overlap_bp
        ),
        float(
            overlap_bp
            / min(
                width1,
                width2,
            )
        ),
    )


def qualifies_rule(
    *,
    same_lead: bool,
    overlap_bp: int,
    overlap_fraction_smaller: float,
    rule: dict[str, Any],
) -> bool:
    mode = str(
        rule["mode"]
    )

    if mode == "same_lead_only":
        return bool(
            same_lead
        )

    if mode == "fraction":
        return bool(
            same_lead
            or overlap_fraction_smaller
            >= float(
                rule[
                    "threshold"
                ]
            )
        )

    if mode == "any_overlap":
        return bool(
            same_lead
            or overlap_bp > 0
        )

    raise ValueError(
        f"Unknown overlap mode: {mode}"
    )


def maximum_matching_count(
    edge_matrix: np.ndarray,
) -> int:
    if (
        edge_matrix.size == 0
        or not edge_matrix.any()
    ):
        return 0

    match = maximum_bipartite_matching(
        csr_matrix(
            edge_matrix.astype(
                np.int8
            )
        ),
        perm_type="column",
    )

    return int(
        np.sum(
            match >= 0
        )
    )


def observed_shared_count(
    ai: pd.DataFrame,
    visual: pd.DataFrame,
    rule: dict[str, Any],
) -> int:
    if ai.empty or visual.empty:
        return 0

    edge_matrix = np.zeros(
        (
            len(ai),
            len(visual),
        ),
        dtype=bool,
    )

    for i, a in enumerate(
        ai.itertuples(
            index=False
        )
    ):
        for j, b in enumerate(
            visual.itertuples(
                index=False
            )
        ):
            if (
                str(
                    a.chromosome_norm
                )
                != str(
                    b.chromosome_norm
                )
            ):
                continue

            overlap_bp, fraction = (
                interval_overlap(
                    a.locus_start_bp,
                    a.locus_end_bp,
                    b.locus_start_bp,
                    b.locus_end_bp,
                )
            )

            same_lead = (
                str(
                    a.lead_snp
                )
                == str(
                    b.lead_snp
                )
            )

            edge_matrix[
                i,
                j,
            ] = qualifies_rule(
                same_lead=same_lead,
                overlap_bp=overlap_bp,
                overlap_fraction_smaller=fraction,
                rule=rule,
            )

    return maximum_matching_count(
        edge_matrix
    )

# Step-09 consistency audit


def expected_step09_row(
    sensitivity_summary: pd.DataFrame,
    *,
    comparison_id: str,
    rule: dict[str, Any],
) -> pd.Series:
    if bool(
        rule["primary"]
    ):
        expected_rule_id = (
            "primary_50pct"
        )
    else:
        expected_rule_id = str(
            rule[
                "rule_id"
            ]
        )

    rows = sensitivity_summary.loc[
        (
            sensitivity_summary[
                "comparison_id"
            ].astype(str)
            == comparison_id
        )
        & (
            sensitivity_summary[
                "rule_id"
            ].astype(str)
            == expected_rule_id
        )
    ]

    # Fall back to the configured rule ID if the primary row is absent.
    if (
        rows.empty
        and bool(
            rule["primary"]
        )
    ):
        rows = sensitivity_summary.loc[
            (
                sensitivity_summary[
                    "comparison_id"
                ].astype(str)
                == comparison_id
            )
            & (
                sensitivity_summary[
                    "rule_id"
                ].astype(str)
                == str(
                    rule[
                        "rule_id"
                    ]
                )
            )
        ]

    if len(rows) != 1:
        raise RuntimeError(
            "Could not resolve exactly one Step-09 sensitivity row for "
            f"{comparison_id}, rule {rule['rule_id']}."
        )

    return rows.iloc[
        0
    ]


def audit_observed_against_step09(
    *,
    ai: pd.DataFrame,
    visual: pd.DataFrame,
    rules: list[dict[str, Any]],
    sensitivity_summary: pd.DataFrame,
    comparison_id: str,
) -> list[dict[str, Any]]:
    records = []

    n_ai = len(ai)
    n_visual = len(
        visual
    )

    for rule in rules:
        shared = observed_shared_count(
            ai,
            visual,
            rule,
        )

        union = (
            n_ai
            + n_visual
            - shared
        )

        jaccard = (
            shared
            / union
            if union
            else np.nan
        )

        step09 = expected_step09_row(
            sensitivity_summary,
            comparison_id=comparison_id,
            rule=rule,
        )

        step09_shared = int(
            step09[
                "n_matched_shared_loci"
            ]
        )

        step09_jaccard = float(
            step09[
                "jaccard"
            ]
        )

        if shared != step09_shared:
            raise RuntimeError(
                f"Observed shared-locus count does not reproduce Step 09 for "
                f"{comparison_id}, {rule['rule_id']}: "
                f"09b={shared}, Step09={step09_shared}."
            )

        if not np.isclose(
            jaccard,
            step09_jaccard,
            atol=1e-12,
            rtol=1e-10,
        ):
            raise RuntimeError(
                f"Observed Jaccard does not reproduce Step 09 for "
                f"{comparison_id}, {rule['rule_id']}: "
                f"09b={jaccard}, Step09={step09_jaccard}."
            )

        records.append(
            {
                "rule_id": str(
                    rule[
                        "rule_id"
                    ]
                ),
                "is_primary": bool(
                    rule[
                        "primary"
                    ]
                ),
                "observed_shared_loci": int(
                    shared
                ),
                "observed_jaccard": float(
                    jaccard
                ),
            }
        )

    return records

# Marker-space permutation


def chromosome_positions(
    bim: pd.DataFrame,
) -> dict[str, np.ndarray]:
    return {
        str(chromosome): sub[
            "position"
        ].to_numpy(
            dtype=np.int64
        )
        for chromosome, sub
        in bim.groupby(
            "chromosome_norm",
            sort=False,
        )
    }


def prepare_scan_by_chromosome(
    windows: pd.DataFrame,
) -> dict[str, dict[str, np.ndarray]]:
    prepared = {}

    for chromosome, group in windows.groupby(
        "chromosome_norm",
        sort=False,
    ):
        prepared[
            str(
                chromosome
            )
        ] = {
            "start_marker_index": (
                group[
                    "start_marker_index"
                ].to_numpy(
                    dtype=np.int64
                )
            ),
            "end_marker_index": (
                group[
                    "end_marker_index"
                ].to_numpy(
                    dtype=np.int64
                )
            ),
            "lead_marker_index": (
                group[
                    "lead_marker_index"
                ].to_numpy(
                    dtype=np.int64
                )
            ),
            "start_bp": (
                group[
                    "locus_start_bp"
                ].to_numpy(
                    dtype=np.int64
                )
            ),
            "end_bp": (
                group[
                    "locus_end_bp"
                ].to_numpy(
                    dtype=np.int64
                )
            ),
            "row_index": (
                group[
                    "_comparison_row"
                ].to_numpy(
                    dtype=np.int64
                )
            ),
        }

    return prepared


def shifted_geometry(
    *,
    start_marker_index: np.ndarray,
    end_marker_index: np.ndarray,
    lead_marker_index: np.ndarray,
    positions: np.ndarray,
    shift: int,
) -> dict[str, np.ndarray]:
    """
    Circularly shift marker-index boundaries and map them back to physical bp.
    """

    n_markers = len(
        positions
    )

    shifted_start_idx = (
        start_marker_index
        + shift
    ) % n_markers

    shifted_end_idx = (
        end_marker_index
        + shift
    ) % n_markers

    shifted_lead_idx = (
        lead_marker_index
        + shift
    ) % n_markers

    shifted_start_bp = positions[
        shifted_start_idx
    ]

    shifted_end_bp = positions[
        shifted_end_idx
    ]

    wraps = (
        shifted_start_idx
        > shifted_end_idx
    )

    min_bp = int(
        positions[
            0
        ]
    )

    max_bp = int(
        positions[
            -1
        ]
    )

    shifted_width_bp = np.where(
        wraps,
        (
            max_bp
            - shifted_start_bp
            + 1
        )
        + (
            shifted_end_bp
            - min_bp
            + 1
        ),
        shifted_end_bp
        - shifted_start_bp
        + 1,
    ).astype(
        np.int64
    )

    return {
        "start_idx": shifted_start_idx,
        "end_idx": shifted_end_idx,
        "lead_idx": shifted_lead_idx,
        "start_bp": shifted_start_bp,
        "end_bp": shifted_end_bp,
        "wraps": wraps,
        "width_bp": shifted_width_bp,
    }


def overlap_fixed_vs_shifted(
    *,
    fixed_start_bp: np.ndarray,
    fixed_end_bp: np.ndarray,
    shifted: dict[str, np.ndarray],
    chromosome_min_bp: int,
    chromosome_max_bp: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Physical-bp overlap between ordinary fixed intervals and circularly shifted
    intervals that may wrap across the chromosome end.
    """

    a_start = fixed_start_bp[
        :,
        None,
    ]

    a_end = fixed_end_bp[
        :,
        None,
    ]

    b_start = shifted[
        "start_bp"
    ][
        None,
        :
    ]

    b_end = shifted[
        "end_bp"
    ][
        None,
        :
    ]

    wraps = shifted[
        "wraps"
    ][
        None,
        :
    ]

    normal_overlap = np.maximum(
        0,
        np.minimum(
            a_end,
            b_end,
        )
        - np.maximum(
            a_start,
            b_start,
        )
        + 1,
    )

    right_piece = np.maximum(
        0,
        np.minimum(
            a_end,
            chromosome_max_bp,
        )
        - np.maximum(
            a_start,
            b_start,
        )
        + 1,
    )

    left_piece = np.maximum(
        0,
        np.minimum(
            a_end,
            b_end,
        )
        - np.maximum(
            a_start,
            chromosome_min_bp,
        )
        + 1,
    )

    overlap_bp = np.where(
        wraps,
        right_piece
        + left_piece,
        normal_overlap,
    )

    fixed_width = (
        fixed_end_bp
        - fixed_start_bp
        + 1
    )[
        :,
        None,
    ]

    shifted_width = shifted[
        "width_bp"
    ][
        None,
        :
    ]

    denominator = np.minimum(
        fixed_width,
        shifted_width,
    )

    overlap_fraction = np.divide(
        overlap_bp,
        denominator,
        out=np.zeros_like(
            overlap_bp,
            dtype=float,
        ),
        where=(
            denominator > 0
        ),
    )

    return (
        overlap_bp,
        overlap_fraction,
    )


def permutation_shared_counts(
    *,
    ai_windows: pd.DataFrame,
    visual_windows: pd.DataFrame,
    positions_by_chr: dict[str, np.ndarray],
    rules: list[dict[str, Any]],
    offsets_by_chr: dict[str, np.ndarray],
    n_permutations: int,
) -> dict[str, np.ndarray]:
    """
    Evaluate every overlap rule using the SAME sequence of chromosome shifts.
    """

    ai_windows = (
        ai_windows.copy()
        .reset_index(
            drop=True
        )
    )

    visual_windows = (
        visual_windows.copy()
        .reset_index(
            drop=True
        )
    )

    ai_windows[
        "_comparison_row"
    ] = np.arange(
        len(
            ai_windows
        ),
        dtype=np.int64,
    )

    visual_windows[
        "_comparison_row"
    ] = np.arange(
        len(
            visual_windows
        ),
        dtype=np.int64,
    )

    ai_by_chr = prepare_scan_by_chromosome(
        ai_windows
    )

    visual_by_chr = prepare_scan_by_chromosome(
        visual_windows
    )

    rule_ids = [
        str(
            rule[
                "rule_id"
            ]
        )
        for rule in rules
    ]

    null = {
        rule_id: np.empty(
            n_permutations,
            dtype=np.int64,
        )
        for rule_id in rule_ids
    }

    common_chromosomes = sorted(
        set(
            ai_by_chr
        )
        & set(
            visual_by_chr
        ),
        key=chromosome_sort_key,
    )

    for permutation_index in range(
        n_permutations
    ):
        edge_matrices = {
            rule_id: np.zeros(
                (
                    len(
                        ai_windows
                    ),
                    len(
                        visual_windows
                    ),
                ),
                dtype=bool,
            )
            for rule_id in rule_ids
        }

        for chromosome in common_chromosomes:
            ai_chr = ai_by_chr[
                chromosome
            ]

            visual_chr = visual_by_chr[
                chromosome
            ]

            positions = positions_by_chr[
                chromosome
            ]

            shift = int(
                offsets_by_chr[
                    chromosome
                ][
                    permutation_index
                ]
            )

            shifted = shifted_geometry(
                start_marker_index=visual_chr[
                    "start_marker_index"
                ],
                end_marker_index=visual_chr[
                    "end_marker_index"
                ],
                lead_marker_index=visual_chr[
                    "lead_marker_index"
                ],
                positions=positions,
                shift=shift,
            )

            overlap_bp, overlap_fraction = (
                overlap_fixed_vs_shifted(
                    fixed_start_bp=ai_chr[
                        "start_bp"
                    ],
                    fixed_end_bp=ai_chr[
                        "end_bp"
                    ],
                    shifted=shifted,
                    chromosome_min_bp=int(
                        positions[
                            0
                        ]
                    ),
                    chromosome_max_bp=int(
                        positions[
                            -1
                        ]
                    ),
                )
            )

            same_lead = (
                ai_chr[
                    "lead_marker_index"
                ][
                    :,
                    None,
                ]
                == shifted[
                    "lead_idx"
                ][
                    None,
                    :
                ]
            )

            ai_rows = ai_chr[
                "row_index"
            ]

            visual_rows = visual_chr[
                "row_index"
            ]

            row_ix = np.ix_(
                ai_rows,
                visual_rows,
            )

            for rule in rules:
                mode = str(
                    rule[
                        "mode"
                    ]
                )

                if mode == "same_lead_only":
                    qualifies = (
                        same_lead
                    )

                elif mode == "fraction":
                    qualifies = (
                        same_lead
                        | (
                            overlap_fraction
                            >= float(
                                rule[
                                    "threshold"
                                ]
                            )
                        )
                    )

                elif mode == "any_overlap":
                    qualifies = (
                        same_lead
                        | (
                            overlap_bp
                            > 0
                        )
                    )

                else:
                    raise ValueError(
                        f"Unknown overlap mode: {mode}"
                    )

                edge_matrices[
                    str(
                        rule[
                            "rule_id"
                        ]
                    )
                ][
                    row_ix
                ] = qualifies

        for rule_id in rule_ids:
            null[
                rule_id
            ][
                permutation_index
            ] = maximum_matching_count(
                edge_matrices[
                    rule_id
                ]
            )

    return null

# Statistical summaries


def empirical_p_greater(
    observed: int,
    null: np.ndarray,
) -> float:
    return float(
        (
            1
            + np.sum(
                null
                >= observed
            )
        )
        / (
            len(
                null
            )
            + 1
        )
    )


def empirical_p_less(
    observed: int,
    null: np.ndarray,
) -> float:
    return float(
        (
            1
            + np.sum(
                null
                <= observed
            )
        )
        / (
            len(
                null
            )
            + 1
        )
    )


def summarize_permutation(
    *,
    comparison_label: str,
    comparison_id: str,
    rule: dict[str, Any],
    n_ai: int,
    n_visual: int,
    observed_shared: int,
    observed_jaccard: float,
    null_shared: np.ndarray,
    report_two_sided: bool,
) -> dict[str, Any]:
    null_jaccard = (
        null_shared
        / (
            n_ai
            + n_visual
            - null_shared
        )
    )

    p_greater = empirical_p_greater(
        observed_shared,
        null_shared,
    )

    p_less = empirical_p_less(
        observed_shared,
        null_shared,
    )

    p_two_sided = (
        min(
            1.0,
            2.0
            * min(
                p_greater,
                p_less,
            ),
        )
        if report_two_sided
        else np.nan
    )

    null_mean = float(
        np.mean(
            null_shared
        )
    )

    null_sd = float(
        np.std(
            null_shared,
            ddof=1,
        )
    )

    z_vs_null = (
        (
            observed_shared
            - null_mean
        )
        / null_sd
        if null_sd > 0
        else np.nan
    )

    return {
        "comparison": comparison_label,
        "comparison_id": comparison_id,
        "overlap_rule_id": str(
            rule[
                "rule_id"
            ]
        ),
        "is_primary_overlap_definition": bool(
            rule[
                "primary"
            ]
        ),
        "overlap_mode": str(
            rule[
                "mode"
            ]
        ),
        "minimum_overlap_fraction_smaller": (
            float(
                rule[
                    "threshold"
                ]
            )
            if (
                str(
                    rule[
                        "mode"
                    ]
                )
                == "fraction"
            )
            else np.nan
        ),
        "n_ai_loci": int(
            n_ai
        ),
        "n_visual_loci": int(
            n_visual
        ),
        "observed_shared_loci": int(
            observed_shared
        ),
        "observed_jaccard": float(
            observed_jaccard
        ),
        "null_shared_mean": null_mean,
        "null_shared_median": float(
            np.median(
                null_shared
            )
        ),
        "null_shared_sd": null_sd,
        "null_shared_q025": float(
            np.quantile(
                null_shared,
                0.025,
            )
        ),
        "null_shared_q975": float(
            np.quantile(
                null_shared,
                0.975,
            )
        ),
        "null_jaccard_mean": float(
            np.mean(
                null_jaccard
            )
        ),
        "null_jaccard_q025": float(
            np.quantile(
                null_jaccard,
                0.025,
            )
        ),
        "null_jaccard_q975": float(
            np.quantile(
                null_jaccard,
                0.975,
            )
        ),
        "observed_minus_null_mean_shared": float(
            observed_shared
            - null_mean
        ),
        "observed_minus_null_mean_jaccard": float(
            observed_jaccard
            - np.mean(
                null_jaccard
            )
        ),
        "z_vs_null_shared": z_vs_null,
        "empirical_p_greater_overlap": p_greater,
        "empirical_p_less_overlap": p_less,
        "empirical_p_two_sided": p_two_sided,
    }

# Figure


def plot_primary_null(
    null_distribution: pd.DataFrame,
    summary: pd.DataFrame,
    *,
    png: Path,
    pdf: Path,
    dpi: int,
    model_label: str,
) -> None:
    primary = summary.loc[
        summary[
            "is_primary_overlap_definition"
        ].astype(bool)
    ].copy()

    if len(primary) != 2:
        raise RuntimeError(
            "Expected exactly two primary permutation-test rows "
            "(raw and Box-Cox)."
        )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(
            10,
            4.5,
        ),
    )

    for axis, comparison in zip(
        axes,
        [
            "raw",
            "Box-Cox",
        ],
    ):
        row = primary.loc[
            primary[
                "comparison"
            ]
            == comparison
        ]

        if len(row) != 1:
            raise RuntimeError(
                f"Could not resolve primary {comparison} result."
            )

        row = row.iloc[
            0
        ]

        null = null_distribution.loc[
            (
                null_distribution[
                    "comparison"
                ]
                == comparison
            )
            & (
                null_distribution[
                    "overlap_rule_id"
                ]
                == row[
                    "overlap_rule_id"
                ]
            ),
            "shared_loci",
        ].to_numpy(
            dtype=float
        )

        observed = int(
            row[
                "observed_shared_loci"
            ]
        )

        p_value = float(
            row[
                "empirical_p_greater_overlap"
            ]
        )

        bins = np.arange(
            int(
                np.min(
                    null
                )
            )
            - 0.5,
            int(
                np.max(
                    null
                )
            )
            + 1.5,
            1,
        )

        axis.hist(
            null,
            bins=bins,
        )

        axis.axvline(
            observed,
            linestyle="--",
            linewidth=1.5,
        )

        axis.set_title(
            (
                f"{comparison}\n"
                f"observed shared loci = {observed}; "
                f"empirical p = {p_value:.3g}"
            )
        )

        axis.set_xlabel(
            "Shared loci under marker-space null"
        )

        axis.set_ylabel(
            "Permutations"
        )

    fig.suptitle(
        (
            "AI median vs Visual locus overlap permutation test\n"
            f"{model_label}; primary 50% overlap definition"
        )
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

    scans = scan_names(
        config
    )

    rules = overlap_rules(
        config
    )

    if args.locus_dir is None:
        locus_dir = resolve_repo_relative(
            model_info[
                "default_locus_dir"
            ]
        )
    else:
        locus_dir = resolve_repo_relative(
            args.locus_dir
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

    output_dir = ensure_dir(
        overlap_dir
        / "permutation_test"
    )

    loci_file = require_file(
        locus_dir
        / "all_loci.csv",
        label="Step-08 all-loci table",
    )

    members_file = require_file(
        locus_dir
        / "locus_members.csv",
        label="Step-08 locus-member table",
    )

    step09_sensitivity_file = require_file(
        overlap_dir
        / "overlap_sensitivity_summary.csv",
        label="Step-09 overlap sensitivity summary",
    )

    plink_prefix = (
        configured_path('results/04_final_genotypes/barley_population_morexV3')
    )

    bim_file = require_file(
        Path(
            f"{plink_prefix}.bim"
        ),
        label="Final additive-encoding PLINK BIM",
    )

    n_permutations = (
        int(
            args.permutations
        )
        if args.permutations is not None
        else int(
            get_config_value(
                config,
                "marker_space_permutation.n_permutations",
            )
        )
    )

    seed = (
        int(
            args.seed
        )
        if args.seed is not None
        else int(
            get_config_value(
                config,
                "marker_space_permutation.seed",
            )
        )
    )

    if n_permutations < 1:
        raise ValueError(
            "Number of permutations must be >= 1."
        )

    null_method = str(
        get_config_value(
            config,
            "marker_space_permutation.null_model.method",
        )
    )

    permutation_space = str(
        get_config_value(
            config,
            "marker_space_permutation.null_model.permutation_space",
        )
    )

    if null_method != "chromosome_wise_circular_shift":
        raise ValueError(
            "Step 09b expects chromosome_wise_circular_shift."
        )

    if permutation_space != "ordered_markers_in_final_bim":
        raise ValueError(
            "Step 09b expects ordered_markers_in_final_bim."
        )

    report_two_sided = bool(
        get_config_value(
            config,
            "marker_space_permutation.test.report_two_sided",
        )
    )

    loci = load_loci(
        loci_file,
        model=model,
        scans=scans,
    )

    members = load_locus_members(
        members_file,
        model=model,
        scans=scans,
    )

    bim = load_bim(
        bim_file
    )

    windows, validation = build_marker_windows(
        loci,
        members,
        bim,
    )

    validation_file = (
        output_dir
        / "clump_member_marker_space_validation.csv"
    )

    validation.to_csv(
        validation_file,
        index=False,
    )

    step09_sensitivity = pd.read_csv(
        step09_sensitivity_file,
        low_memory=False,
    )

    require_columns(
        step09_sensitivity,
        [
            "comparison_id",
            "rule_id",
            "n_matched_shared_loci",
            "jaccard",
        ],
        "Step-09 overlap_sensitivity_summary.csv",
    )

    comparisons = {
        "raw": {
            "comparison_id": "AI_vs_VIS_raw",
            "ai_scan": "AI_RAW",
            "visual_scan": "VIS_RAW",
        },
        "Box-Cox": {
            "comparison_id": "AI_vs_VIS_boxcox",
            "ai_scan": "AI_BC",
            "visual_scan": "VIS_BC",
        },
    }

    # One common prespecified sequence of chromosome shifts is reused across
    # raw/Box-Cox and all overlap definitions.
    rng = np.random.default_rng(
        seed
    )

    positions_by_chr = chromosome_positions(
        bim
    )

    offsets_by_chr = {
        chromosome: rng.integers(
            0,
            len(
                positions
            ),
            size=n_permutations,
            endpoint=False,
            dtype=np.int64,
        )
        for chromosome, positions
        in positions_by_chr.items()
    }

    print_step_header(
        f"STEP 09b — AI-vs-VISUAL OVERLAP SIGNIFICANCE ({model_info['label']})"
    )

    print_path(
        "Step-08 loci:",
        loci_file,
    )

    print_path(
        "Step-08 clump members:",
        members_file,
    )

    print_path(
        "Step-09 sensitivity summary:",
        step09_sensitivity_file,
    )

    print_path(
        "Final BIM:",
        bim_file,
    )

    print_path(
        "Output directory:",
        output_dir,
    )

    print(
        f"Model:                     {model_info['label']}"
    )

    print(
        f"Permutations:              {n_permutations}"
    )

    print(
        f"Random seed:               {seed}"
    )

    print(
        "Null model:                chromosome-wise circular marker shift"
    )

    print(
        "Shifted architecture:      Visual"
    )

    print(
        "Exact clump-member spans:  YES"
    )

    print(
        "2 Mb proximity rule:       NO"
    )

    print(
        "\nOverlap rules:"
    )

    for rule in rules:
        if rule[
            "mode"
        ] == "fraction":
            description = (
                f"same lead OR >= {float(rule['threshold']):.0%} overlap"
            )
        elif rule[
            "mode"
        ] == "same_lead_only":
            description = (
                "same lead only"
            )
        else:
            description = (
                "same lead OR any physical overlap"
            )

        if rule[
            "primary"
        ]:
            description += (
                "  [PRIMARY]"
            )

        print(
            f"  {rule['rule_id']}: {description}"
        )

    summary_rows = []
    null_rows = []

    for comparison_label, metadata in comparisons.items():
        ai = windows.loc[
            windows[
                "scan_id"
            ]
            == metadata[
                "ai_scan"
            ]
        ].copy()

        visual = windows.loc[
            windows[
                "scan_id"
            ]
            == metadata[
                "visual_scan"
            ]
        ].copy()

        observed_records = audit_observed_against_step09(
            ai=ai,
            visual=visual,
            rules=rules,
            sensitivity_summary=step09_sensitivity,
            comparison_id=metadata[
                "comparison_id"
            ],
        )

        observed_lookup = {
            record[
                "rule_id"
            ]: record
            for record in observed_records
        }

        null_by_rule = permutation_shared_counts(
            ai_windows=ai,
            visual_windows=visual,
            positions_by_chr=positions_by_chr,
            rules=rules,
            offsets_by_chr=offsets_by_chr,
            n_permutations=n_permutations,
        )

        print(
            "\n"
            + "-" * 80
        )

        print(
            f"{comparison_label}: AI loci={len(ai)}, Visual loci={len(visual)}"
        )

        print(
            "-" * 80
        )

        for rule in rules:
            rule_id = str(
                rule[
                    "rule_id"
                ]
            )

            observed = observed_lookup[
                rule_id
            ]

            null_shared = null_by_rule[
                rule_id
            ]

            summary = summarize_permutation(
                comparison_label=comparison_label,
                comparison_id=metadata[
                    "comparison_id"
                ],
                rule=rule,
                n_ai=len(
                    ai
                ),
                n_visual=len(
                    visual
                ),
                observed_shared=int(
                    observed[
                        "observed_shared_loci"
                    ]
                ),
                observed_jaccard=float(
                    observed[
                        "observed_jaccard"
                    ]
                ),
                null_shared=null_shared,
                report_two_sided=report_two_sided,
            )

            summary_rows.append(
                summary
            )

            for permutation_index, shared in enumerate(
                null_shared,
                start=1,
            ):
                n_ai = len(
                    ai
                )

                n_visual = len(
                    visual
                )

                null_rows.append(
                    {
                        "comparison": comparison_label,
                        "comparison_id": metadata[
                            "comparison_id"
                        ],
                        "overlap_rule_id": rule_id,
                        "is_primary_overlap_definition": bool(
                            rule[
                                "primary"
                            ]
                        ),
                        "permutation_index": permutation_index,
                        "shared_loci": int(
                            shared
                        ),
                        "jaccard": float(
                            shared
                            / (
                                n_ai
                                + n_visual
                                - shared
                            )
                        ),
                    }
                )

            marker = (
                " [PRIMARY]"
                if rule[
                    "primary"
                ]
                else ""
            )

            print(
                (
                    f"{rule_id:24s} "
                    f"observed={summary['observed_shared_loci']:3d}, "
                    f"J={summary['observed_jaccard']:.3f}, "
                    f"null mean={summary['null_shared_mean']:.2f}, "
                    f"95%=[{summary['null_shared_q025']:.1f}, "
                    f"{summary['null_shared_q975']:.1f}], "
                    f"p={summary['empirical_p_greater_overlap']:.6g}"
                    f"{marker}"
                )
            )

    summary_df = pd.DataFrame(
        summary_rows
    )

    # Descriptive robustness correction across the five overlap definitions
    # WITHIN each representation. The prespecified 50% test remains the
    # primary unadjusted test.
    summary_df[
        "p_greater_bh_across_overlap_rules"
    ] = np.nan

    summary_df[
        "p_two_sided_bh_across_overlap_rules"
    ] = np.nan

    for comparison_label in comparisons:
        mask = (
            summary_df[
                "comparison"
            ]
            == comparison_label
        )

        summary_df.loc[
            mask,
            "p_greater_bh_across_overlap_rules",
        ] = bh_fdr(
            summary_df.loc[
                mask,
                "empirical_p_greater_overlap",
            ]
        ).to_numpy()

        summary_df.loc[
            mask,
            "p_two_sided_bh_across_overlap_rules",
        ] = bh_fdr(
            summary_df.loc[
                mask,
                "empirical_p_two_sided",
            ]
        ).to_numpy()

    summary_df[
        "interpretation"
    ] = np.where(
        summary_df[
            "empirical_p_greater_overlap"
        ]
        < 0.05,
        "more_overlap_than_expected_under_marker_space_null",
        "not_significantly_more_overlap_than_marker_space_null",
    )

    null_df = pd.DataFrame(
        null_rows
    )

    summary_file = (
        output_dir
        / "ai_visual_overlap_permutation_summary.csv"
    )

    null_file = (
        output_dir
        / "ai_visual_overlap_permutation_null.csv.gz"
    )

    summary_df.to_csv(
        summary_file,
        index=False,
    )

    null_df.to_csv(
        null_file,
        index=False,
        compression="gzip",
    )

    write_parameter_snapshot(
        config,
        output_dir
        / "parameters_used.json",
        sections=[
            "project",
            "paths",
            "phenotypes",
            "loci",
            "locus_overlap",
            "marker_space_permutation",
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
        "resolved_step09b"
    ] = {
        "model": model,
        "model_label": model_info[
            "label"
        ],
        "n_permutations": n_permutations,
        "seed": seed,
        "observed_overlap_space": (
            "physical bp, exactly reproducing Step-09 rules"
        ),
        "marker_space_window_definition": (
            "min/max final-BIM marker indices of actual Step-08 PLINK "
            "clump members; exact lead-marker index retained"
        ),
        "null_model": (
            "AI fixed; all Visual loci on each chromosome shifted by "
            "one common circular offset in ordered final-BIM marker space"
        ),
        "shift_sequence_reused_across_representations_and_rules": True,
        "matching": (
            "one-to-one maximum-cardinality bipartite matching"
        ),
        "primary_rule": (
            "same lead SNP OR >=50% overlap of smaller physical interval"
        ),
        "sensitivity_rules": [
            {
                "rule_id": rule[
                    "rule_id"
                ],
                "mode": rule[
                    "mode"
                ],
                "threshold": (
                    None
                    if not np.isfinite(
                        float(
                            rule[
                                "threshold"
                            ]
                        )
                    )
                    else float(
                        rule[
                            "threshold"
                        ]
                    )
                ),
                "primary": bool(
                    rule[
                        "primary"
                    ]
                ),
            }
            for rule in rules
        ],
        "primary_hypothesis_test": (
            "empirical upper-tail p-value for more shared loci than expected"
        ),
        "two_sided_p_value": (
            "2 * min(empirical upper-tail p, empirical lower-tail p), "
            "capped at 1"
        ),
        "multiple_testing_note": (
            "The prespecified 50% rule is the primary test. BH-adjusted "
            "values across five overlap definitions are reported only as "
            "descriptive sensitivity statistics."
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

    png = (
        output_dir
        / "ai_visual_overlap_permutation_primary.png"
    )

    pdf = (
        output_dir
        / "ai_visual_overlap_permutation_primary.pdf"
    )

    plot_primary_null(
        null_df,
        summary_df,
        png=png,
        pdf=pdf,
        dpi=dpi,
        model_label=model_info[
            "label"
        ],
    )

    log_file = (
        output_dir
        / "09b_test_ai_visual_overlap.log"
    )

    log_file.write_text(
        (
            f"STEP 09b — AI-vs-VISUAL OVERLAP SIGNIFICANCE "
            f"({model_info['label']})\n\n"
            + summary_df.to_string(
                index=False
            )
            + "\n"
        ),
        encoding="utf-8",
    )

    print(
        "\n"
        + "=" * 80
    )

    print(
        "STEP 09b SUMMARY"
    )

    print(
        "=" * 80
    )

    print(
        summary_df[
            [
                "comparison",
                "overlap_rule_id",
                "is_primary_overlap_definition",
                "n_ai_loci",
                "n_visual_loci",
                "observed_shared_loci",
                "observed_jaccard",
                "null_shared_mean",
                "null_shared_q025",
                "null_shared_q975",
                "empirical_p_greater_overlap",
                "p_greater_bh_across_overlap_rules",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\nPrimary 50% results:"
    )

    primary = summary_df.loc[
        summary_df[
            "is_primary_overlap_definition"
        ].astype(bool)
    ]

    for row in primary.itertuples(
        index=False
    ):
        print(
            (
                f"  {row.comparison}: "
                f"{row.observed_shared_loci} shared loci, "
                f"Jaccard={row.observed_jaccard:.4f}; "
                f"null mean={row.null_shared_mean:.2f}, "
                f"95%=[{row.null_shared_q025:.1f}, "
                f"{row.null_shared_q975:.1f}], "
                f"empirical p={row.empirical_p_greater_overlap:.6g}"
            )
        )

    print(
        "\nRetained outputs:"
    )

    for path in [
        summary_file,
        null_file,
        validation_file,
        png,
        pdf,
        parameters_file,
        log_file,
    ]:
        print(
            f"  {path}"
        )

    print(
        "\nPASS: Step-09 observed overlap was reproduced exactly, actual "
        "PLINK clump members were validated in marker space, and AI-vs-Visual "
        "overlap significance was tested across all configured definitions."
    )


if __name__ == "__main__":
    main()
