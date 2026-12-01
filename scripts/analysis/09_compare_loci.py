#!/usr/bin/env python3
"""Compare AI/visual loci, transformations and candidate regions.

Inputs: Step 08 clumps and associated Step 06–07 results.
Outputs: results/09_overlap/ or results/grm_only/09_overlap/.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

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
        "role": "primary",
        "label": "GRM + cross membership",
        "locus_path_key": "paths.locus_results",
        "overlap_path_key": "paths.overlap_results",
        "default_locus_dir": "results/08_loci",
        "default_overlap_dir": "results/09_overlap",
    },
    "sensitivity_grm_only": {
        "role": "sensitivity",
        "label": "GRM only",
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

    return current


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
        "--output-dir",
        default=None,
        help="Optional repository-relative Step-09 output directory.",
    )

    return parser.parse_args()


def resolve_repo_relative(
    value: str,
) -> Path:
    path = Path(str(value))

    if path.is_absolute():
        raise ValueError(
            f"Expected repository-relative path; observed absolute path: {path}"
        )

    return configured_path(path)


def resolve_path_from_config_or_default(
    config: dict[str, Any],
    key: str,
    default: str,
) -> Path:
    raw = optional_config_value(
        config,
        key,
        default,
    )

    return resolve_repo_relative(
        str(raw)
    )


def reset_dir(
    path: Path,
) -> Path:
    if path.exists():
        shutil.rmtree(path)

    path.mkdir(
        parents=True,
        exist_ok=True,
    )

    return path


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


def normalize_chromosome(
    value: Any,
) -> str:
    text = str(value).strip()
    match = re.search(r"(\d+)", text)

    if match:
        return str(
            int(
                match.group(1)
            )
        )

    return text


def chromosome_sort_key(
    value: Any,
) -> tuple[int, int | str, str]:
    text = str(value).strip()
    match = re.search(r"(\d+)", text)

    if match:
        return (
            0,
            int(
                match.group(1)
            ),
            text,
        )

    return (
        1,
        text,
        text,
    )


def direction_consensus(
    values: list[Any],
) -> str:
    directions = []

    for value in values:
        text = str(value).strip().lower()

        if text == "positive":
            directions.append(
                "positive"
            )
        elif text == "negative":
            directions.append(
                "negative"
            )

    unique = sorted(
        set(
            directions
        )
    )

    if not unique:
        return "unclear"

    if len(unique) == 1:
        return unique[0]

    return "mixed"


def directions_compatible(
    left: Any,
    right: Any,
) -> bool:
    a = str(left).strip().lower()
    b = str(right).strip().lower()

    interpretable = {
        "positive",
        "negative",
    }

    if (
        a in interpretable
        and b in interpretable
    ):
        return a == b

    # Missing/zero/unclear direction is not used as a hard exclusion.
    return True


def effect_direction_from_value(
    value: Any,
) -> str:
    """Convert a same-marker GWAS effect estimate to a direction label."""
    try:
        effect = float(value)
    except (TypeError, ValueError):
        return "unclear"

    if not np.isfinite(effect) or effect == 0.0:
        return "unclear"

    return "positive" if effect > 0 else "negative"


def load_scan_effect_lookups(
    *,
    model: str,
    scans: dict[str, dict[str, str]],
) -> tuple[dict[str, dict[str, float]], dict[str, Path], Path]:
    """
    Load per-marker effect estimates for all four GWAS scans using exact SNP IDs.

    The GWAS result CSVs do not contain SNP IDs, so they are mapped to the
    canonical Step-07 marker manifest by exact row order after auditing CHR/POS.
    This deliberately does NOT use chromosome + position as the marker key,
    because distinct canonical SNP IDs can share the same physical position.
    """
    gwas_dir = (
        configured_path('results/06_gwas')
        / model
    ).resolve()

    manifest_file = require_file(
        configured_path('results/07_gwas_qc/marker_mac_manifest.csv'),
        label="Step-07 marker manifest",
    )

    manifest = pd.read_csv(
        manifest_file,
        low_memory=False,
    )
    require_columns(
        manifest,
        ["snp_id", "CHR", "POS"],
        manifest_file.name,
    )

    manifest = manifest.copy()
    manifest["snp_id"] = (
        manifest["snp_id"]
        .astype(str)
        .str.strip()
    )
    manifest["chromosome_norm"] = (
        manifest["CHR"]
        .map(normalize_chromosome)
    )
    manifest["position_bp"] = pd.to_numeric(
        manifest["POS"],
        errors="raise",
    ).astype(np.int64)

    if manifest["snp_id"].duplicated().any():
        duplicates = (
            manifest.loc[
                manifest["snp_id"].duplicated(keep=False),
                "snp_id",
            ]
            .drop_duplicates()
            .head(10)
            .tolist()
        )
        raise ValueError(
            "Step-07 marker manifest contains duplicate SNP IDs. "
            f"Examples: {duplicates}"
        )

    lookups: dict[str, dict[str, float]] = {}
    files: dict[str, Path] = {}

    manifest_chr = manifest["chromosome_norm"].astype(str).to_numpy()
    manifest_pos = manifest["position_bp"].to_numpy(dtype=np.int64)

    for scan_id in SCAN_ORDER:
        phenotype = scans[scan_id]["phenotype"]
        path = require_file(
            gwas_dir / f"p_values_{phenotype}.csv",
            label=f"{scan_id} GWAS result",
        )
        frame = pd.read_csv(path, low_memory=False)
        require_columns(
            frame,
            ["CHR", "POS", "effect_size"],
            path.name,
        )

        if len(frame) != len(manifest):
            raise RuntimeError(
                f"{path.name}: {len(frame)} GWAS rows but "
                f"{len(manifest)} Step-07 markers."
            )

        gwas_chr = (
            frame["CHR"]
            .map(normalize_chromosome)
            .astype(str)
            .to_numpy()
        )
        gwas_pos = pd.to_numeric(
            frame["POS"],
            errors="raise",
        ).astype(np.int64).to_numpy()

        if not np.array_equal(gwas_chr, manifest_chr):
            mismatch = np.flatnonzero(gwas_chr != manifest_chr)[:10]
            raise RuntimeError(
                f"{path.name}: chromosome row order does not match the "
                f"Step-07 marker manifest. Example mismatch rows: "
                f"{mismatch.tolist()}"
            )

        if not np.array_equal(gwas_pos, manifest_pos):
            mismatch = np.flatnonzero(gwas_pos != manifest_pos)[:10]
            raise RuntimeError(
                f"{path.name}: position row order does not match the "
                f"Step-07 marker manifest. Example mismatch rows: "
                f"{mismatch.tolist()}"
            )

        effects = pd.to_numeric(
            frame["effect_size"],
            errors="coerce",
        ).to_numpy(float)

        lookups[scan_id] = dict(
            zip(
                manifest["snp_id"].tolist(),
                effects.tolist(),
            )
        )
        files[scan_id] = path

        print(
            f"  PASS exact GWAS row-order SNP-ID audit: {scan_id}"
        )

    return lookups, files, manifest_file


def same_marker_direction_details(
    left_locus: pd.Series,
    right_locus: pd.Series,
    effect_lookups: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """
    Assess cross-transformation direction at identical markers.

    The raw lead and Box-Cox lead are both checked reciprocally when they are
    different. A pair is compatible when every testable same-marker comparison
    is concordant. A pair with no testable same-marker comparison is treated
    as compatible but is
    explicitly marked as untestable/permissive in the audit fields.
    """
    left_scan = str(left_locus["scan_id"])
    right_scan = str(right_locus["scan_id"])

    markers: list[dict[str, Any]] = []
    seen_snps: set[str] = set()

    for source, locus in (("left_lead", left_locus), ("right_lead", right_locus)):
        snp_id = str(locus["lead_snp"]).strip()
        if snp_id in seen_snps:
            continue
        seen_snps.add(snp_id)

        if snp_id not in effect_lookups[left_scan]:
            raise RuntimeError(
                f"Lead SNP {snp_id!r} from {left_scan}/{right_scan} is missing "
                "from the canonical Step-07 SNP-ID mapping."
            )
        if snp_id not in effect_lookups[right_scan]:
            raise RuntimeError(
                f"Lead SNP {snp_id!r} from {left_scan}/{right_scan} is missing "
                "from the canonical Step-07 SNP-ID mapping."
            )

        left_effect = effect_lookups[left_scan][snp_id]
        right_effect = effect_lookups[right_scan][snp_id]
        left_direction = effect_direction_from_value(left_effect)
        right_direction = effect_direction_from_value(right_effect)
        testable = (
            left_direction in {"positive", "negative"}
            and right_direction in {"positive", "negative"}
        )
        concordant = bool(testable and left_direction == right_direction)

        markers.append(
            {
                "source": source,
                "snp": snp_id,
                "chromosome": normalize_chromosome(locus["chromosome"]),
                "position_bp": int(locus["lead_bp"]),
                "left_effect": left_effect,
                "right_effect": right_effect,
                "left_direction": left_direction,
                "right_direction": right_direction,
                "testable": testable,
                "concordant": concordant,
            }
        )

    testable_markers = [marker for marker in markers if marker["testable"]]
    compatible = (
        all(marker["concordant"] for marker in testable_markers)
        if testable_markers
        else True
    )

    check_text = ";".join(
        (
            f"{marker['source']}:{marker['snp']}@chr{marker['chromosome']}:"
            f"{marker['position_bp']}|left={marker['left_effect']:.12g}"
            f"({marker['left_direction']})|right={marker['right_effect']:.12g}"
            f"({marker['right_direction']})|testable={marker['testable']}|"
            f"concordant={marker['concordant']}"
        )
        for marker in markers
    )

    return {
        "direction_compatible": bool(compatible),
        "direction_method": "reciprocal_same_marker_lead_effects",
        "n_same_marker_checks": len(markers),
        "n_same_marker_direction_testable": len(testable_markers),
        "n_same_marker_direction_concordant": int(
            sum(marker["concordant"] for marker in testable_markers)
        ),
        "direction_evidence_status": (
            "testable" if testable_markers else "untestable_permissive"
        ),
        "same_marker_direction_checks": check_text,
    }


def interval_relation(
    a: pd.Series,
    b: pd.Series,
) -> dict[str, Any]:
    if (
        normalize_chromosome(
            a["chromosome"]
        )
        != normalize_chromosome(
            b["chromosome"]
        )
    ):
        return {
            "same_chromosome": False,
            "same_lead_snp": False,
            "overlaps": False,
            "overlap_bp": 0,
            "overlap_fraction_smaller": 0.0,
        }

    start = max(
        int(
            a["locus_start_bp"]
        ),
        int(
            b["locus_start_bp"]
        ),
    )

    end = min(
        int(
            a["locus_end_bp"]
        ),
        int(
            b["locus_end_bp"]
        ),
    )

    overlaps = (
        start
        <= end
    )

    width_a = (
        int(
            a["locus_end_bp"]
        )
        - int(
            a["locus_start_bp"]
        )
        + 1
    )

    width_b = (
        int(
            b["locus_end_bp"]
        )
        - int(
            b["locus_start_bp"]
        )
        + 1
    )

    if overlaps:
        overlap_bp = (
            end
            - start
            + 1
        )

        overlap_fraction = (
            overlap_bp
            / min(
                width_a,
                width_b,
            )
        )
    else:
        overlap_bp = 0
        overlap_fraction = 0.0

    return {
        "same_chromosome": True,
        "same_lead_snp": (
            str(
                a["lead_snp"]
            )
            == str(
                b["lead_snp"]
            )
        ),
        "overlaps": overlaps,
        "overlap_bp": int(
            overlap_bp
        ),
        "overlap_fraction_smaller": float(
            overlap_fraction
        ),
    }

# Analysis metadata


def scan_metadata(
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

    scans = {
        "AI_RAW": {
            "phenotype": ai_raw,
            "phenotype_family": "AI median",
            "representation": "raw",
            "label": "AI median raw",
        },
        "VIS_RAW": {
            "phenotype": visual_raw,
            "phenotype_family": "Visual midpoint",
            "representation": "raw",
            "label": "Visual raw",
        },
        "AI_BC": {
            "phenotype": ai_boxcox,
            "phenotype_family": "AI median",
            "representation": "Box-Cox",
            "label": "AI median Box-Cox",
        },
        "VIS_BC": {
            "phenotype": visual_boxcox,
            "phenotype_family": "Visual midpoint",
            "representation": "Box-Cox",
            "label": "Visual Box-Cox",
        },
    }

    if len(
        {
            item[
                "phenotype"
            ]
            for item in scans.values()
        }
    ) != 4:
        raise ValueError(
            "The four definitive phenotype names are not unique."
        )

    return scans


SCAN_ORDER = [
    "AI_RAW",
    "VIS_RAW",
    "AI_BC",
    "VIS_BC",
]


PAIRWISE_COMPARISONS = [
    {
        "comparison_id": "AI_vs_VIS_raw",
        "left": "AI_RAW",
        "right": "VIS_RAW",
        "require_direction": False,
        "comparison_type": "AI_vs_Visual",
    },
    {
        "comparison_id": "AI_vs_VIS_boxcox",
        "left": "AI_BC",
        "right": "VIS_BC",
        "require_direction": False,
        "comparison_type": "AI_vs_Visual",
    },
    {
        "comparison_id": "AI_raw_vs_boxcox",
        "left": "AI_RAW",
        "right": "AI_BC",
        "require_direction": True,
        "comparison_type": "raw_vs_BoxCox",
    },
    {
        "comparison_id": "VIS_raw_vs_boxcox",
        "left": "VIS_RAW",
        "right": "VIS_BC",
        "require_direction": True,
        "comparison_type": "raw_vs_BoxCox",
    },
]

# Config rules


def primary_overlap_rule(
    config: dict[str, Any],
) -> dict[str, Any]:
    same_lead_allowed = bool(
        get_config_value(
            config,
            "locus_overlap.primary_rule.same_lead_allowed",
        )
    )

    min_fraction = float(
        get_config_value(
            config,
            "locus_overlap.primary_rule.minimum_overlap_fraction_smaller_interval",
        )
    )

    if not 0 <= min_fraction <= 1:
        raise ValueError(
            "Primary overlap fraction must be between 0 and 1."
        )

    return {
        "id": "primary_50pct",
        "mode": "fraction",
        "same_lead_allowed": same_lead_allowed,
        "minimum_overlap_fraction_smaller_interval": min_fraction,
    }


def sensitivity_rules(
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    raw = get_config_value(
        config,
        "locus_overlap.sensitivity_rules",
    )

    if not isinstance(
        raw,
        list,
    ):
        raise ValueError(
            "locus_overlap.sensitivity_rules must be a list."
        )

    rules: list[
        dict[str, Any]
    ] = []

    for item in raw:
        if not isinstance(
            item,
            dict,
        ):
            raise ValueError(
                "Each sensitivity rule must be a mapping."
            )

        rule = dict(
            item
        )

        if (
            "id" not in rule
            or "mode" not in rule
        ):
            raise ValueError(
                "Each sensitivity rule requires id and mode."
            )

        rules.append(
            rule
        )

    return rules


def raw_boxcox_requires_direction(
    config: dict[str, Any],
) -> bool:
    return bool(
        get_config_value(
            config,
            "loci.raw_boxcox_pairing.require_direction_compatibility",
        )
    )

# Step-08 input


def load_loci(
    path: Path,
    *,
    model: str,
    scans: dict[str, dict[str, str]],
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
            "phenotype_label",
            "representation",
            "locus_id",
            "chromosome",
            "lead_snp",
            "lead_bp",
            "lead_p",
            "lead_effect_direction",
            "locus_start_bp",
            "locus_end_bp",
            "locus_width_bp",
        ],
        "Step-08 all_loci.csv",
    )

    loci = loci.copy()

    if not (
        loci[
            "model"
        ]
        .astype(str)
        .eq(
            model
        )
        .all()
    ):
        raise RuntimeError(
            f"Step-08 all_loci.csv contains loci from a model other than {model}."
        )

    for column in (
        "lead_bp",
        "lead_p",
        "locus_start_bp",
        "locus_end_bp",
        "locus_width_bp",
    ):
        loci[
            column
        ] = pd.to_numeric(
            loci[
                column
            ],
            errors="coerce",
        )

    if loci[
        [
            "lead_bp",
            "lead_p",
            "locus_start_bp",
            "locus_end_bp",
            "locus_width_bp",
        ]
    ].isna().any().any():
        raise ValueError(
            "Step-08 locus table contains invalid locus coordinates/p-values."
        )

    phenotype_to_scan = {
        metadata[
            "phenotype"
        ]: scan_id
        for scan_id, metadata
        in scans.items()
    }

    loci[
        "scan_id"
    ] = (
        loci[
            "phenotype"
        ]
        .map(
            phenotype_to_scan
        )
    )

    if loci[
        "scan_id"
    ].isna().any():
        unexpected = sorted(
            loci.loc[
                loci[
                    "scan_id"
                ].isna(),
                "phenotype",
            ]
            .astype(str)
            .unique()
            .tolist()
        )

        raise ValueError(
            f"Unexpected Step-08 phenotypes: {unexpected}"
        )

    if loci[
        "locus_id"
    ].astype(str).duplicated().any():
        raise ValueError(
            "Step-08 locus_id values are not unique."
        )

    loci[
        "chromosome_norm"
    ] = (
        loci[
            "chromosome"
        ]
        .map(
            normalize_chromosome
        )
    )

    loci[
        "_chr_order"
    ] = (
        loci[
            "chromosome"
        ]
        .map(
            lambda value:
            chromosome_sort_key(
                value
            )[1]
            if chromosome_sort_key(
                value
            )[0]
            == 0
            else 10**9
        )
    )

    return (
        loci.sort_values(
            [
                "scan_id",
                "_chr_order",
                "locus_start_bp",
                "lead_p",
            ],
            kind="stable",
        )
        .reset_index(
            drop=True
        )
    )

# Pairwise locus matching


def relation_passes_rule(
    relation: dict[str, Any],
    rule: dict[str, Any],
) -> bool:
    if not relation[
        "same_chromosome"
    ]:
        return False

    mode = str(
        rule[
            "mode"
        ]
    )

    if mode == "same_lead_only":
        return bool(
            relation[
                "same_lead_snp"
            ]
        )

    if mode == "fraction":
        minimum = float(
            rule[
                "minimum_overlap_fraction_smaller_interval"
            ]
        )

        same_lead_allowed = bool(
            rule.get(
                "same_lead_allowed",
                True,
            )
        )

        return bool(
            (
                same_lead_allowed
                and relation[
                    "same_lead_snp"
                ]
            )
            or (
                relation[
                    "overlap_fraction_smaller"
                ]
                >= minimum
            )
        )

    if mode == "any_overlap":
        return bool(
            relation[
                "same_lead_snp"
            ]
            or relation[
                "overlaps"
            ]
        )

    raise ValueError(
        f"Unknown locus-overlap mode: {mode}"
    )


def build_edges(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    rule: dict[str, Any],
    require_direction: bool,
    effect_lookups: dict[str, dict[str, float]] | None = None,
    comparison_id: str | None = None,
    direction_audit_rows: list[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for _, a in left.iterrows():
        for _, b in right.iterrows():
            relation = interval_relation(a, b)

            if not relation_passes_rule(relation, rule):
                continue

            if require_direction:
                if effect_lookups is None:
                    raise ValueError(
                        "Same-marker effect lookups are required when direction "
                        "compatibility is used as a hard filter."
                    )
                direction_details = same_marker_direction_details(
                    a,
                    b,
                    effect_lookups,
                )
                compatible = bool(direction_details["direction_compatible"])
            else:
                compatible = directions_compatible(
                    a["lead_effect_direction"],
                    b["lead_effect_direction"],
                )
                direction_details = {
                    "direction_compatible": compatible,
                    "direction_method": "lead_direction_diagnostic_only",
                    "n_same_marker_checks": 0,
                    "n_same_marker_direction_testable": 0,
                    "n_same_marker_direction_concordant": 0,
                    "direction_evidence_status": "not_used_as_filter",
                    "same_marker_direction_checks": "",
                }

            base_record = {
                "left_locus_id": a["locus_id"],
                "right_locus_id": b["locus_id"],
                "left_lead_snp": a["lead_snp"],
                "right_lead_snp": b["lead_snp"],
                "left_lead_p": float(a["lead_p"]),
                "right_lead_p": float(b["lead_p"]),
                "same_lead_snp": relation["same_lead_snp"],
                "overlap_bp": relation["overlap_bp"],
                "overlap_fraction_smaller": relation["overlap_fraction_smaller"],
                **direction_details,
            }

            if require_direction and direction_audit_rows is not None:
                direction_audit_rows.append(
                    {
                        "comparison_id": comparison_id or "",
                        **base_record,
                        "accepted_after_direction_filter": compatible,
                    }
                )

            if require_direction and not compatible:
                continue

            rows.append(base_record)

    return pd.DataFrame(rows)


def maximum_cardinality_matching(
    left: pd.DataFrame,
    right: pd.DataFrame,
    edges: pd.DataFrame,
) -> pd.DataFrame:
    """
    Deterministic bipartite maximum-cardinality matching.

    A standard augmenting-path algorithm is used. Adjacencies are sorted so
    same-lead and larger-overlap matches are preferred when several maximum-
    cardinality solutions exist. Cardinality, not overlap weight, is the hard
    optimization target.
    """

    if edges.empty:
        return edges.copy()

    left_order = (
        left.sort_values(
            [
                "lead_p",
                "_chr_order",
                "locus_start_bp",
                "locus_id",
            ],
            kind="stable",
        )[
            "locus_id"
        ]
        .astype(str)
        .tolist()
    )

    edge_lookup: dict[
        tuple[str, str],
        dict[str, Any],
    ] = {}

    adjacency: dict[
        str,
        list[str],
    ] = defaultdict(
        list
    )

    for row in edges.to_dict(
        "records"
    ):
        left_id = str(
            row[
                "left_locus_id"
            ]
        )

        right_id = str(
            row[
                "right_locus_id"
            ]
        )

        adjacency[
            left_id
        ].append(
            right_id
        )

        edge_lookup[
            (
                left_id,
                right_id,
            )
        ] = row

    def edge_priority(
        left_id: str,
        right_id: str,
    ) -> tuple[
        int,
        float,
        int,
        float,
        str,
    ]:
        edge = edge_lookup[
            (
                left_id,
                right_id,
            )
        ]

        return (
            1
            if bool(
                edge[
                    "same_lead_snp"
                ]
            )
            else 0,
            float(
                edge[
                    "overlap_fraction_smaller"
                ]
            ),
            int(
                edge[
                    "overlap_bp"
                ]
            ),
            -float(
                edge[
                    "right_lead_p"
                ]
            ),
            right_id,
        )

    for left_id in adjacency:
        adjacency[
            left_id
        ] = sorted(
            adjacency[
                left_id
            ],
            key=lambda right_id:
            edge_priority(
                left_id,
                right_id,
            ),
            reverse=True,
        )

    right_to_left: dict[
        str,
        str,
    ] = {}

    def augment(
        left_id: str,
        seen_right: set[str],
    ) -> bool:
        for right_id in adjacency.get(
            left_id,
            [],
        ):
            if right_id in seen_right:
                continue

            seen_right.add(
                right_id
            )

            previous_left = (
                right_to_left.get(
                    right_id
                )
            )

            if (
                previous_left is None
                or augment(
                    previous_left,
                    seen_right,
                )
            ):
                right_to_left[
                    right_id
                ] = left_id

                return True

        return False

    for left_id in left_order:
        augment(
            left_id,
            set(),
        )

    matched_rows = []

    for right_id, left_id in right_to_left.items():
        matched_rows.append(
            edge_lookup[
                (
                    left_id,
                    right_id,
                )
            ]
        )

    matched = pd.DataFrame(
        matched_rows
    )

    if matched.empty:
        return matched

    return (
        matched.sort_values(
            [
                "left_lead_p",
                "right_lead_p",
                "left_locus_id",
                "right_locus_id",
            ],
            kind="stable",
        )
        .reset_index(
            drop=True
        )
    )


def compare_two_sets(
    *,
    left: pd.DataFrame,
    right: pd.DataFrame,
    left_name: str,
    right_name: str,
    comparison_id: str,
    comparison_type: str,
    rule: dict[str, Any],
    require_direction: bool,
    effect_lookups: dict[str, dict[str, float]],
    direction_audit_rows: list[dict[str, Any]] | None = None,
) -> tuple[
    dict[str, Any],
    pd.DataFrame,
    pd.DataFrame,
]:
    edges = build_edges(
        left,
        right,
        rule=rule,
        require_direction=require_direction,
        effect_lookups=effect_lookups,
        comparison_id=comparison_id,
        direction_audit_rows=direction_audit_rows,
    )

    matches = maximum_cardinality_matching(
        left,
        right,
        edges,
    )

    n_left = int(
        len(
            left
        )
    )

    n_right = int(
        len(
            right
        )
    )

    n_matched = int(
        len(
            matches
        )
    )

    union = (
        n_left
        + n_right
        - n_matched
    )

    jaccard = (
        n_matched
        / union
        if union
        else float(
            "nan"
        )
    )

    if not matches.empty:
        matches = (
            matches.copy()
        )

        matches.insert(
            0,
            "comparison_id",
            comparison_id,
        )

        matches.insert(
            1,
            "left_set",
            left_name,
        )

        matches.insert(
            2,
            "right_set",
            right_name,
        )

        matches[
            "rule_id"
        ] = str(
            rule[
                "id"
            ]
        )

        matches[
            "require_direction_compatibility"
        ] = bool(
            require_direction
        )

    left_with_counterpart = set(
        edges["left_locus_id"].astype(str)
    ) if not edges.empty else set()
    right_with_counterpart = set(
        edges["right_locus_id"].astype(str)
    ) if not edges.empty else set()
    matched_left = set(
        matches["left_locus_id"].astype(str)
    ) if not matches.empty else set()
    matched_right = set(
        matches["right_locus_id"].astype(str)
    ) if not matches.empty else set()

    n_left_with_counterpart = len(left_with_counterpart)
    n_right_with_counterpart = len(right_with_counterpart)
    n_left_additional_counterpart = len(left_with_counterpart - matched_left)
    n_right_additional_counterpart = len(right_with_counterpart - matched_right)
    n_left_no_counterpart = n_left - n_left_with_counterpart
    n_right_no_counterpart = n_right - n_right_with_counterpart

    summary = {
        "comparison_id": comparison_id,
        "comparison_type": (
            comparison_type
        ),
        "left_set": left_name,
        "right_set": right_name,
        "rule_id": str(
            rule[
                "id"
            ]
        ),
        "require_direction_compatibility": bool(
            require_direction
        ),
        "n_left_loci": n_left,
        "n_right_loci": n_right,
        "n_candidate_edges": int(
            len(
                edges
            )
        ),
        "n_matched_shared_loci": (
            n_matched
        ),
        # Unmatched after one-to-one matching, not necessarily phenotype-specific.
        "n_left_unique": (
            n_left
            - n_matched
        ),
        "n_right_unique": (
            n_right
            - n_matched
        ),
        "n_left_unmatched_one_to_one": (
            n_left
            - n_matched
        ),
        "n_right_unmatched_one_to_one": (
            n_right
            - n_matched
        ),
        "n_left_with_any_counterpart": n_left_with_counterpart,
        "n_right_with_any_counterpart": n_right_with_counterpart,
        "n_left_additional_counterpart_supported": n_left_additional_counterpart,
        "n_right_additional_counterpart_supported": n_right_additional_counterpart,
        "n_left_no_qualifying_counterpart": n_left_no_counterpart,
        "n_right_no_qualifying_counterpart": n_right_no_counterpart,
        "left_counterpart_coverage": (
            n_left_with_counterpart / n_left if n_left else float("nan")
        ),
        "right_counterpart_coverage": (
            n_right_with_counterpart / n_right if n_right else float("nan")
        ),
        "n_union_loci": union,
        "jaccard": jaccard,
    }

    return (
        summary,
        matches,
        edges,
    )

# AI-vs-Visual counterpart classification


def classify_ai_visual_loci(
    *,
    left: pd.DataFrame,
    right: pd.DataFrame,
    edges: pd.DataFrame,
    matches: pd.DataFrame,
    comparison_id: str,
    representation: str,
) -> pd.DataFrame:
    """
    Classify every scan-specific locus without conflating one-to-one matching
    with biological counterpart support.

    Categories are mutually exclusive:
      1. one_to_one_matched
      2. additional_counterpart_supported
      3. phenotype_specific  (zero qualifying counterpart)

    A qualifying counterpart uses exactly the same primary Step-09 locus rule
    used to construct candidate edges. Therefore a locus with at least one
    qualifying edge can never be labelled phenotype-specific merely because
    another locus consumed its counterpart in the one-to-one matching.
    """

    edge_left: dict[str, set[str]] = defaultdict(set)
    edge_right: dict[str, set[str]] = defaultdict(set)

    for row in edges.to_dict("records"):
        left_id = str(row["left_locus_id"])
        right_id = str(row["right_locus_id"])
        edge_left[left_id].add(right_id)
        edge_right[right_id].add(left_id)

    matched_left: dict[str, str] = {}
    matched_right: dict[str, str] = {}

    for row in matches.to_dict("records"):
        left_id = str(row["left_locus_id"])
        right_id = str(row["right_locus_id"])
        matched_left[left_id] = right_id
        matched_right[right_id] = left_id

    rows: list[dict[str, Any]] = []

    def add_side(
        frame: pd.DataFrame,
        *,
        role: str,
        counterpart_map: dict[str, set[str]],
        matched_map: dict[str, str],
    ) -> None:
        for _, locus in frame.iterrows():
            locus_id = str(locus["locus_id"])
            counterpart_ids = sorted(counterpart_map.get(locus_id, set()))
            has_counterpart = bool(counterpart_ids)
            is_matched = locus_id in matched_map

            if is_matched:
                classification = "one_to_one_matched"
            elif has_counterpart:
                classification = "additional_counterpart_supported"
            else:
                classification = "phenotype_specific"

            rows.append(
                {
                    "comparison_id": comparison_id,
                    "representation": representation,
                    "phenotype_role": role,
                    "locus_id": locus_id,
                    "scan_id": str(locus.get("scan_id", "")),
                    "phenotype": str(locus.get("phenotype", "")),
                    "chromosome": str(locus.get("chromosome", "")),
                    "locus_start_bp": int(locus["locus_start_bp"]),
                    "locus_end_bp": int(locus["locus_end_bp"]),
                    "lead_snp": str(locus["lead_snp"]),
                    "lead_bp": int(locus["lead_bp"]),
                    "lead_p": float(locus["lead_p"]),
                    "counterpart_class": classification,
                    "has_qualifying_counterpart": has_counterpart,
                    "n_qualifying_counterparts": len(counterpart_ids),
                    "qualifying_counterpart_locus_ids": ";".join(counterpart_ids),
                    "is_one_to_one_matched": is_matched,
                    "one_to_one_partner_locus_id": matched_map.get(locus_id, ""),
                    "is_phenotype_specific": not has_counterpart,
                }
            )

    add_side(
        left,
        role="AI",
        counterpart_map=edge_left,
        matched_map=matched_left,
    )
    add_side(
        right,
        role="Visual",
        counterpart_map=edge_right,
        matched_map=matched_right,
    )

    out = pd.DataFrame(rows)

    if out.empty:
        return out

    # Internal invariants: the three classes form a complete partition and
    # phenotype_specific is exactly equivalent to having zero qualifying edge.
    if out["locus_id"].duplicated().any():
        raise RuntimeError(
            f"{comparison_id}: duplicate locus IDs in counterpart classification."
        )

    bad_specific = out.loc[
        out["is_phenotype_specific"].astype(bool)
        != (~out["has_qualifying_counterpart"].astype(bool))
    ]
    if not bad_specific.empty:
        raise RuntimeError(
            f"{comparison_id}: specificity invariant failed."
        )

    bad_matched = out.loc[
        out["is_one_to_one_matched"].astype(bool)
        & ~out["has_qualifying_counterpart"].astype(bool)
    ]
    if not bad_matched.empty:
        raise RuntimeError(
            f"{comparison_id}: matched locus lacks a qualifying counterpart."
        )

    return out


def summarize_ai_visual_counterparts(
    classification: pd.DataFrame,
    *,
    n_one_to_one_pairs: int,
) -> dict[str, Any]:
    if classification.empty:
        raise ValueError("Cannot summarize empty AI-vs-Visual classification.")

    comparison_ids = classification["comparison_id"].astype(str).unique()
    representations = classification["representation"].astype(str).unique()
    if len(comparison_ids) != 1 or len(representations) != 1:
        raise RuntimeError("Counterpart summary expects one comparison/representation.")

    row: dict[str, Any] = {
        "comparison_id": str(comparison_ids[0]),
        "representation": str(representations[0]),
        "n_one_to_one_pairs": int(n_one_to_one_pairs),
    }

    for role, prefix in (("AI", "ai"), ("Visual", "visual")):
        group = classification.loc[
            classification["phenotype_role"].astype(str).eq(role)
        ]
        total = int(len(group))
        one = int(group["counterpart_class"].eq("one_to_one_matched").sum())
        additional = int(
            group["counterpart_class"].eq("additional_counterpart_supported").sum()
        )
        specific = int(group["counterpart_class"].eq("phenotype_specific").sum())
        with_any = one + additional

        if one != int(n_one_to_one_pairs):
            raise RuntimeError(
                f"{comparison_ids[0]}: {role} one-to-one locus count ({one}) "
                f"!= matched-pair count ({n_one_to_one_pairs})."
            )
        if total != one + additional + specific:
            raise RuntimeError(
                f"{comparison_ids[0]}: {role} counterpart classes do not sum to total."
            )

        row[f"n_{prefix}_loci"] = total
        row[f"n_{prefix}_one_to_one_matched"] = one
        row[f"n_{prefix}_additional_counterpart_supported"] = additional
        row[f"n_{prefix}_with_any_counterpart"] = with_any
        row[f"n_{prefix}_phenotype_specific"] = specific
        row[f"{prefix}_counterpart_coverage"] = (
            float(with_any / total) if total else float("nan")
        )

    return row

# True phenotype-specific raw -> Box-Cox transitions


def build_true_specific_transitions(
    *,
    classification: pd.DataFrame,
    primary_edges: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Track ONLY genuinely phenotype-specific raw loci (zero qualifying
    AI-vs-Visual counterpart) into the Box-Cox representation.

    A raw locus is considered to have a transformed counterpart when it has
    at least one qualifying raw-vs-Box-Cox edge within the same phenotype.
    This deliberately uses ALL qualifying transformation edges rather than
    only the one-to-one raw-vs-Box-Cox match, so one-to-many/many-to-one
    relationships cannot be misclassified as "no transformed counterpart".

    Transition classes
    ------------------
    became_counterpart_supported
        At least one qualifying Box-Cox counterpart is itself AI-vs-Visual
        counterpart-supported (one_to_one_matched or
        additional_counterpart_supported).

    remained_phenotype_specific
        One or more qualifying Box-Cox counterparts exist, but all of them are
        phenotype_specific (zero qualifying counterparts).

    no_transformed_counterpart
        No qualifying same-phenotype raw-vs-Box-Cox counterpart exists under
        the primary rule + configured effect-direction compatibility.
    """

    required_classification = {
        "representation",
        "phenotype_role",
        "locus_id",
        "counterpart_class",
        "is_phenotype_specific",
        "chromosome",
        "lead_snp",
        "lead_bp",
        "lead_p",
    }
    missing = required_classification.difference(classification.columns)
    if missing:
        raise ValueError(
            "AI-vs-Visual classification is missing columns required for "
            f"transition tracking: {sorted(missing)}"
        )

    required_edges = {
        "comparison_id",
        "left_locus_id",
        "right_locus_id",
    }
    missing = required_edges.difference(primary_edges.columns)
    if missing:
        raise ValueError(
            "Primary candidate-edge table is missing columns required for "
            f"transition tracking: {sorted(missing)}"
        )

    raw_specific = classification.loc[
        classification["representation"].astype(str).str.lower().eq("raw")
        & classification["is_phenotype_specific"].astype(bool)
    ].copy()

    boxcox = classification.loc[
        classification["representation"].astype(str).str.lower().eq("boxcox")
    ].copy()

    if raw_specific.empty:
        empty_long = pd.DataFrame(
            columns=[
                "phenotype_role",
                "raw_locus_id",
                "transition_class",
            ]
        )
        empty_summary = pd.DataFrame(
            columns=[
                "phenotype_role",
                "n_raw_phenotype_specific",
                "n_became_counterpart_supported",
                "n_remained_phenotype_specific",
                "n_no_transformed_counterpart",
                "fraction_became_counterpart_supported",
            ]
        )
        return empty_long, empty_summary

    box_lookup = boxcox.set_index(
        boxcox["locus_id"].astype(str),
        drop=False,
    )

    comparison_by_role = {
        "AI": "AI_raw_vs_boxcox",
        "Visual": "VIS_raw_vs_boxcox",
    }

    rows: list[dict[str, Any]] = []

    for raw in raw_specific.itertuples(index=False):
        role = str(raw.phenotype_role)
        if role not in comparison_by_role:
            raise RuntimeError(
                f"Unexpected phenotype role in raw-specific classification: {role!r}"
            )

        raw_id = str(raw.locus_id)
        comparison_id = comparison_by_role[role]

        candidate_edges = primary_edges.loc[
            primary_edges["comparison_id"].astype(str).eq(comparison_id)
            & primary_edges["left_locus_id"].astype(str).eq(raw_id)
        ].copy()

        transformed_ids = sorted(
            set(candidate_edges["right_locus_id"].astype(str).tolist())
        )

        transformed_records = []
        for transformed_id in transformed_ids:
            if transformed_id not in box_lookup.index:
                raise RuntimeError(
                    f"{raw_id}: transformed counterpart {transformed_id} is "
                    "missing from Box-Cox AI-vs-Visual classification."
                )

            bc = box_lookup.loc[transformed_id]
            bc_class = str(bc["counterpart_class"])
            transformed_records.append(
                {
                    "locus_id": transformed_id,
                    "counterpart_class": bc_class,
                    "has_crossphenotype_counterpart": bool(
                        bc["has_qualifying_counterpart"]
                    ),
                    "lead_snp": str(bc["lead_snp"]),
                    "lead_p": float(bc["lead_p"]),
                }
            )

        supported = [
            record
            for record in transformed_records
            if record["counterpart_class"] != "phenotype_specific"
        ]
        specific = [
            record
            for record in transformed_records
            if record["counterpart_class"] == "phenotype_specific"
        ]

        if not transformed_records:
            transition_class = "no_transformed_counterpart"
        elif supported:
            transition_class = "became_counterpart_supported"
        else:
            transition_class = "remained_phenotype_specific"

        rows.append(
            {
                "phenotype_role": role,
                "raw_locus_id": raw_id,
                "raw_chromosome": str(raw.chromosome),
                "raw_lead_snp": str(raw.lead_snp),
                "raw_lead_bp": int(raw.lead_bp),
                "raw_lead_p": float(raw.lead_p),
                "raw_counterpart_class": str(raw.counterpart_class),
                "n_qualifying_transformed_counterparts": len(transformed_records),
                "transformed_counterpart_locus_ids": ";".join(
                    record["locus_id"] for record in transformed_records
                ),
                "transformed_counterpart_classes": ";".join(
                    record["counterpart_class"] for record in transformed_records
                ),
                "transformed_counterpart_lead_snps": ";".join(
                    record["lead_snp"] for record in transformed_records
                ),
                "n_transformed_counterpart_supported": len(supported),
                "n_transformed_phenotype_specific": len(specific),
                "transition_class": transition_class,
                "became_counterpart_supported": (
                    transition_class == "became_counterpart_supported"
                ),
                "remained_phenotype_specific": (
                    transition_class == "remained_phenotype_specific"
                ),
                "no_transformed_counterpart": (
                    transition_class == "no_transformed_counterpart"
                ),
            }
        )

    transitions = pd.DataFrame(rows)

    expected_total = int(len(raw_specific))
    if len(transitions) != expected_total:
        raise RuntimeError(
            "Raw-specific transition table does not contain exactly one row per "
            "genuinely phenotype-specific raw locus."
        )

    summary_rows: list[dict[str, Any]] = []
    for role in ["AI", "Visual", "All"]:
        group = (
            transitions
            if role == "All"
            else transitions.loc[
                transitions["phenotype_role"].astype(str).eq(role)
            ]
        )

        total = int(len(group))
        became = int(
            group["transition_class"]
            .astype(str)
            .eq("became_counterpart_supported")
            .sum()
        )
        remained = int(
            group["transition_class"]
            .astype(str)
            .eq("remained_phenotype_specific")
            .sum()
        )
        no_transformed = int(
            group["transition_class"]
            .astype(str)
            .eq("no_transformed_counterpart")
            .sum()
        )

        if total != became + remained + no_transformed:
            raise RuntimeError(
                f"{role}: transition classes do not partition raw-specific loci."
            )

        summary_rows.append(
            {
                "phenotype_role": role,
                "n_raw_phenotype_specific": total,
                "n_became_counterpart_supported": became,
                "n_remained_phenotype_specific": remained,
                "n_no_transformed_counterpart": no_transformed,
                "fraction_became_counterpart_supported": (
                    became / total if total else float("nan")
                ),
            }
        )

    summary = pd.DataFrame(summary_rows)
    return transitions, summary

# Representation-level union regions


def connected_components_for_loci(
    loci: pd.DataFrame,
    *,
    allowed_cross_scan_edges: pd.DataFrame,
) -> list[
    list[str]
]:
    locus_ids = (
        loci[
            "locus_id"
        ]
        .astype(str)
        .tolist()
    )

    graph: dict[
        str,
        set[str],
    ] = {
        locus_id: set()
        for locus_id in locus_ids
    }

    for edge in allowed_cross_scan_edges.to_dict(
        "records"
    ):
        left = str(
            edge[
                "left_locus_id"
            ]
        )
        right = str(
            edge[
                "right_locus_id"
            ]
        )

        if (
            left in graph
            and right in graph
        ):
            graph[
                left
            ].add(
                right
            )

            graph[
                right
            ].add(
                left
            )

    components: list[
        list[str]
    ] = []

    visited: set[
        str
    ] = set()

    for start in locus_ids:
        if start in visited:
            continue

        queue = deque(
            [
                start
            ]
        )

        visited.add(
            start
        )

        component = []

        while queue:
            node = queue.popleft()

            component.append(
                node
            )

            for neighbor in sorted(
                graph[
                    node
                ]
            ):
                if neighbor not in visited:
                    visited.add(
                        neighbor
                    )

                    queue.append(
                        neighbor
                    )

        components.append(
            component
        )

    return components


def build_union_regions(
    loci: pd.DataFrame,
    *,
    scan_a: str,
    scan_b: str,
    representation_label: str,
    region_prefix: str,
    primary_rule: dict[str, Any],
) -> pd.DataFrame:
    subset = loci.loc[
        loci[
            "scan_id"
        ].isin(
            [
                scan_a,
                scan_b,
            ]
        )
    ].copy()

    a = subset.loc[
        subset[
            "scan_id"
        ]
        == scan_a
    ].copy()

    b = subset.loc[
        subset[
            "scan_id"
        ]
        == scan_b
    ].copy()

    edges = build_edges(
        a,
        b,
        rule=primary_rule,
        require_direction=False,
    )

    components = connected_components_for_loci(
        subset,
        allowed_cross_scan_edges=edges,
    )

    locus_lookup = (
        subset.set_index(
            "locus_id",
            drop=False,
        )
    )

    provisional = []

    for component in components:
        rows = (
            locus_lookup.loc[
                component
            ]
            .copy()
        )

        provisional.append(
            {
                "chromosome": str(
                    rows.iloc[
                        0
                    ][
                        "chromosome"
                    ]
                ),
                "region_start_bp": int(
                    rows[
                        "locus_start_bp"
                    ].min()
                ),
                "region_end_bp": int(
                    rows[
                        "locus_end_bp"
                    ].max()
                ),
                "n_component_loci": int(
                    len(
                        rows
                    )
                ),
                "member_locus_ids": ";".join(
                    rows[
                        "locus_id"
                    ]
                    .astype(str)
                    .tolist()
                ),
                "support_scan_ids": ";".join(
                    sorted(
                        rows[
                            "scan_id"
                        ]
                        .astype(str)
                        .unique()
                        .tolist(),
                        key=lambda value:
                        SCAN_ORDER.index(
                            value
                        ),
                    )
                ),
                "best_p": float(
                    rows[
                        "lead_p"
                    ].min()
                ),
                "best_lead_snp": str(
                    rows.sort_values(
                        "lead_p"
                    )
                    .iloc[0][
                        "lead_snp"
                    ]
                ),
            }
        )

    result = pd.DataFrame(
        provisional
    )

    if result.empty:
        return result

    result[
        "_chr_order"
    ] = (
        result[
            "chromosome"
        ]
        .map(
            lambda value:
            chromosome_sort_key(
                value
            )[1]
            if chromosome_sort_key(
                value
            )[0]
            == 0
            else 10**9
        )
    )

    result = (
        result.sort_values(
            [
                "_chr_order",
                "region_start_bp",
                "region_end_bp",
                "best_p",
            ],
            kind="stable",
        )
        .drop(
            columns="_chr_order"
        )
        .reset_index(
            drop=True
        )
    )

    result.insert(
        0,
        "representation",
        representation_label,
    )

    result.insert(
        1,
        "union_region_id",
        [
            f"{region_prefix}_U{index:04d}"
            for index in range(
                1,
                len(
                    result
                )
                + 1
            )
        ],
    )

    result[
        "region_width_bp"
    ] = (
        result[
            "region_end_bp"
        ]
        - result[
            "region_start_bp"
        ]
        + 1
    )

    return result


def union_region_relation(
    a: pd.Series,
    b: pd.Series,
) -> dict[str, Any]:
    fake_a = pd.Series(
        {
            "chromosome": a[
                "chromosome"
            ],
            "lead_snp": (
                a[
                    "best_lead_snp"
                ]
            ),
            "locus_start_bp": (
                a[
                    "region_start_bp"
                ]
            ),
            "locus_end_bp": (
                a[
                    "region_end_bp"
                ]
            ),
        }
    )

    fake_b = pd.Series(
        {
            "chromosome": b[
                "chromosome"
            ],
            "lead_snp": (
                b[
                    "best_lead_snp"
                ]
            ),
            "locus_start_bp": (
                b[
                    "region_start_bp"
                ]
            ),
            "locus_end_bp": (
                b[
                    "region_end_bp"
                ]
            ),
        }
    )

    return interval_relation(
        fake_a,
        fake_b,
    )


def compare_union_regions(
    raw_regions: pd.DataFrame,
    boxcox_regions: pd.DataFrame,
    *,
    rule: dict[str, Any],
) -> tuple[
    dict[str, Any],
    pd.DataFrame,
]:
    edges = []

    for _, raw in raw_regions.iterrows():
        for _, bc in boxcox_regions.iterrows():
            relation = union_region_relation(
                raw,
                bc,
            )

            if not relation_passes_rule(
                relation,
                rule,
            ):
                continue

            edges.append(
                {
                    "left_locus_id": (
                        raw[
                            "union_region_id"
                        ]
                    ),
                    "right_locus_id": (
                        bc[
                            "union_region_id"
                        ]
                    ),
                    "left_lead_snp": (
                        raw[
                            "best_lead_snp"
                        ]
                    ),
                    "right_lead_snp": (
                        bc[
                            "best_lead_snp"
                        ]
                    ),
                    "left_lead_p": float(
                        raw[
                            "best_p"
                        ]
                    ),
                    "right_lead_p": float(
                        bc[
                            "best_p"
                        ]
                    ),
                    "same_lead_snp": (
                        relation[
                            "same_lead_snp"
                        ]
                    ),
                    "overlap_bp": (
                        relation[
                            "overlap_bp"
                        ]
                    ),
                    "overlap_fraction_smaller": (
                        relation[
                            "overlap_fraction_smaller"
                        ]
                    ),
                    "direction_compatible": True,
                }
            )

    edge_df = pd.DataFrame(
        edges
    )

    left_for_match = (
        raw_regions.rename(
            columns={
                "union_region_id": "locus_id",
                "best_p": "lead_p",
                "region_start_bp": "locus_start_bp",
            }
        )
        .copy()
    )

    right_for_match = (
        boxcox_regions.rename(
            columns={
                "union_region_id": "locus_id",
                "best_p": "lead_p",
                "region_start_bp": "locus_start_bp",
            }
        )
        .copy()
    )

    if not left_for_match.empty:
        left_for_match[
            "_chr_order"
        ] = (
            left_for_match[
                "chromosome"
            ]
            .map(
                lambda value:
                chromosome_sort_key(
                    value
                )[1]
                if chromosome_sort_key(
                    value
                )[0]
                == 0
                else 10**9
            )
        )

    if not right_for_match.empty:
        right_for_match[
            "_chr_order"
        ] = (
            right_for_match[
                "chromosome"
            ]
            .map(
                lambda value:
                chromosome_sort_key(
                    value
                )[1]
                if chromosome_sort_key(
                    value
                )[0]
                == 0
                else 10**9
            )
        )

    if edge_df.empty:
        matches = edge_df.copy()
    else:
        matches = maximum_cardinality_matching(
            left_for_match,
            right_for_match,
            edge_df,
        )

    n_raw = len(
        raw_regions
    )

    n_bc = len(
        boxcox_regions
    )

    n_shared = len(
        matches
    )

    union = (
        n_raw
        + n_bc
        - n_shared
    )

    summary = {
        "comparison_id": (
            "raw_union_vs_boxcox_union"
        ),
        "comparison_type": (
            "representation_union"
        ),
        "left_set": (
            "raw phenotype-union regions"
        ),
        "right_set": (
            "Box-Cox phenotype-union regions"
        ),
        "rule_id": str(
            rule[
                "id"
            ]
        ),
        "require_direction_compatibility": False,
        "n_left_loci": n_raw,
        "n_right_loci": n_bc,
        "n_candidate_edges": len(
            edge_df
        ),
        "n_matched_shared_loci": (
            n_shared
        ),
        "n_left_unique": (
            n_raw
            - n_shared
        ),
        "n_right_unique": (
            n_bc
            - n_shared
        ),
        "n_union_loci": union,
        "jaccard": (
            n_shared
            / union
            if union
            else float(
                "nan"
            )
        ),
    }

    if not matches.empty:
        matches = (
            matches.copy()
        )

        matches.insert(
            0,
            "comparison_id",
            "raw_union_vs_boxcox_union",
        )

    return (
        summary,
        matches,
    )

# Cross-scan candidate-region groups


def all_cross_scan_edges(
    loci: pd.DataFrame,
    *,
    primary_rule: dict[str, Any],
) -> pd.DataFrame:
    rows = []

    for left_index in range(
        len(
            loci
        )
    ):
        a = loci.iloc[
            left_index
        ]

        for right_index in range(
            left_index
            + 1,
            len(
                loci
            ),
        ):
            b = loci.iloc[
                right_index
            ]

            if (
                a[
                    "scan_id"
                ]
                == b[
                    "scan_id"
                ]
            ):
                # Distinct PLINK clumps from the same scan remain distinct.
                continue

            relation = interval_relation(
                a,
                b,
            )

            if not relation_passes_rule(
                relation,
                primary_rule,
            ):
                continue

            rows.append(
                {
                    "left_locus_id": (
                        a[
                            "locus_id"
                        ]
                    ),
                    "right_locus_id": (
                        b[
                            "locus_id"
                        ]
                    ),
                    "left_scan_id": (
                        a[
                            "scan_id"
                        ]
                    ),
                    "right_scan_id": (
                        b[
                            "scan_id"
                        ]
                    ),
                    "same_lead_snp": (
                        relation[
                            "same_lead_snp"
                        ]
                    ),
                    "overlap_bp": (
                        relation[
                            "overlap_bp"
                        ]
                    ),
                    "overlap_fraction_smaller": (
                        relation[
                            "overlap_fraction_smaller"
                        ]
                    ),
                    "direction_compatible": (
                        directions_compatible(
                            a[
                                "lead_effect_direction"
                            ],
                            b[
                                "lead_effect_direction"
                            ],
                        )
                    ),
                }
            )

    return pd.DataFrame(
        rows
    )


def raw_boxcox_valid_pair_exists(
    rows: pd.DataFrame,
    *,
    raw_scan: str,
    bc_scan: str,
    primary_rule: dict[str, Any],
    require_direction: bool,
    effect_lookups: dict[str, dict[str, float]],
    mac_threshold: int | None = None,
) -> bool:
    raw = rows.loc[
        rows[
            "scan_id"
        ]
        == raw_scan
    ]

    bc = rows.loc[
        rows[
            "scan_id"
        ]
        == bc_scan
    ]

    if (
        raw.empty
        or bc.empty
    ):
        return False

    for _, a in raw.iterrows():
        for _, b in bc.iterrows():
            relation = interval_relation(
                a,
                b,
            )

            if not relation_passes_rule(
                relation,
                primary_rule,
            ):
                continue

            if require_direction:
                direction_details = same_marker_direction_details(
                    a,
                    b,
                    effect_lookups,
                )
                if not bool(direction_details["direction_compatible"]):
                    continue

            if mac_threshold is not None:
                column = (
                    f"locus_supported_mac_{mac_threshold}"
                )

                if (
                    column not in rows.columns
                    or not bool(
                        a[
                            column
                        ]
                    )
                    or not bool(
                        b[
                            column
                        ]
                    )
                ):
                    continue

            return True

    return False


def build_candidate_regions(
    loci: pd.DataFrame,
    *,
    primary_rule: dict[str, Any],
    require_raw_boxcox_direction: bool,
    effect_lookups: dict[str, dict[str, float]],
    mac_thresholds: list[int],
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
]:
    edges = all_cross_scan_edges(
        loci,
        primary_rule=primary_rule,
    )

    components = connected_components_for_loci(
        loci,
        allowed_cross_scan_edges=edges,
    )

    lookup = (
        loci.set_index(
            "locus_id",
            drop=False,
        )
    )

    provisional = []

    for component_index, component in enumerate(
        components,
        start=1,
    ):
        rows = (
            lookup.loc[
                component
            ]
            .copy()
        )

        ai_robust = (
            raw_boxcox_valid_pair_exists(
                rows,
                raw_scan="AI_RAW",
                bc_scan="AI_BC",
                primary_rule=primary_rule,
                require_direction=(
                    require_raw_boxcox_direction
                ),
                effect_lookups=effect_lookups,
            )
        )

        vis_robust = (
            raw_boxcox_valid_pair_exists(
                rows,
                raw_scan="VIS_RAW",
                bc_scan="VIS_BC",
                primary_rule=primary_rule,
                require_direction=(
                    require_raw_boxcox_direction
                ),
                effect_lookups=effect_lookups,
            )
        )

        best = (
            rows.sort_values(
                "lead_p"
            )
            .iloc[0]
        )

        record: dict[
            str,
            Any,
        ] = {
            "_component_number": (
                component_index
            ),
            "chromosome": str(
                best[
                    "chromosome"
                ]
            ),
            "candidate_start_bp": int(
                rows[
                    "locus_start_bp"
                ].min()
            ),
            "candidate_end_bp": int(
                rows[
                    "locus_end_bp"
                ].max()
            ),
            "n_member_loci": int(
                len(
                    rows
                )
            ),
            "member_locus_ids": ";".join(
                rows[
                    "locus_id"
                ]
                .astype(str)
                .tolist()
            ),
            "support_scan_ids": ";".join(
                [
                    scan_id
                    for scan_id in SCAN_ORDER
                    if scan_id
                    in set(
                        rows[
                            "scan_id"
                        ]
                        .astype(str)
                    )
                ]
            ),
            "supports_ai_raw": bool(
                (
                    rows[
                        "scan_id"
                    ]
                    == "AI_RAW"
                ).any()
            ),
            "supports_visual_raw": bool(
                (
                    rows[
                        "scan_id"
                    ]
                    == "VIS_RAW"
                ).any()
            ),
            "supports_ai_boxcox": bool(
                (
                    rows[
                        "scan_id"
                    ]
                    == "AI_BC"
                ).any()
            ),
            "supports_visual_boxcox": bool(
                (
                    rows[
                        "scan_id"
                    ]
                    == "VIS_BC"
                ).any()
            ),
            "ai_raw_boxcox_robust": bool(
                ai_robust
            ),
            "visual_raw_boxcox_robust": bool(
                vis_robust
            ),
            "n_robust_phenotypes": int(
                ai_robust
            )
            + int(
                vis_robust
            ),
            "robust_phenotypes": ";".join(
                [
                    label
                    for flag, label in [
                        (
                            ai_robust,
                            "AI median",
                        ),
                        (
                            vis_robust,
                            "Visual midpoint",
                        ),
                    ]
                    if flag
                ]
            ),
            "best_p": float(
                best[
                    "lead_p"
                ]
            ),
            "best_lead_snp": str(
                best[
                    "lead_snp"
                ]
            ),
        }

        for scan_id in SCAN_ORDER:
            subset = rows.loc[
                rows[
                    "scan_id"
                ]
                == scan_id
            ]

            record[
                f"n_loci_{scan_id.lower()}"
            ] = int(
                len(
                    subset
                )
            )

            record[
                f"direction_{scan_id.lower()}"
            ] = direction_consensus(
                subset[
                    "lead_effect_direction"
                ].tolist()
            )

        for mac in mac_thresholds:
            record[
                f"ai_raw_boxcox_robust_mac_{mac}"
            ] = raw_boxcox_valid_pair_exists(
                rows,
                raw_scan="AI_RAW",
                bc_scan="AI_BC",
                primary_rule=primary_rule,
                require_direction=(
                    require_raw_boxcox_direction
                ),
                effect_lookups=effect_lookups,
                mac_threshold=mac,
            )

            record[
                f"visual_raw_boxcox_robust_mac_{mac}"
            ] = raw_boxcox_valid_pair_exists(
                rows,
                raw_scan="VIS_RAW",
                bc_scan="VIS_BC",
                primary_rule=primary_rule,
                require_direction=(
                    require_raw_boxcox_direction
                ),
                effect_lookups=effect_lookups,
                mac_threshold=mac,
            )

            record[
                f"any_robust_phenotype_mac_{mac}"
            ] = bool(
                record[
                    f"ai_raw_boxcox_robust_mac_{mac}"
                ]
                or record[
                    f"visual_raw_boxcox_robust_mac_{mac}"
                ]
            )

        provisional.append(
            record
        )

    all_components = pd.DataFrame(
        provisional
    )

    if all_components.empty:
        return (
            all_components,
            all_components,
        )

    all_components[
        "candidate_width_bp"
    ] = (
        all_components[
            "candidate_end_bp"
        ]
        - all_components[
            "candidate_start_bp"
        ]
        + 1
    )

    all_components[
        "_chr_order"
    ] = (
        all_components[
            "chromosome"
        ]
        .map(
            lambda value:
            chromosome_sort_key(
                value
            )[1]
            if chromosome_sort_key(
                value
            )[0]
            == 0
            else 10**9
        )
    )

    all_components = (
        all_components.sort_values(
            [
                "_chr_order",
                "candidate_start_bp",
                "candidate_end_bp",
                "best_p",
            ],
            kind="stable",
        )
        .drop(
            columns="_chr_order"
        )
        .reset_index(
            drop=True
        )
    )

    all_components.insert(
        0,
        "comparison_component_id",
        [
            f"COMP_{index:04d}"
            for index in range(
                1,
                len(
                    all_components
                )
                + 1
            )
        ],
    )

    robust = (
        all_components.loc[
            all_components[
                "n_robust_phenotypes"
            ]
            >= 1
        ]
        .copy()
        .reset_index(
            drop=True
        )
    )

    robust.insert(
        0,
        "candidate_id",
        [
            f"CAND_{index:04d}"
            for index in range(
                1,
                len(
                    robust
                )
                + 1
            )
        ],
    )

    support_columns = [
        "supports_ai_raw",
        "supports_visual_raw",
        "supports_ai_boxcox",
        "supports_visual_boxcox",
    ]

    robust[
        "support_pattern"
    ] = robust.apply(
        lambda row:
        " + ".join(
            [
                label
                for column, label in [
                    (
                        "supports_ai_raw",
                        "AI raw",
                    ),
                    (
                        "supports_visual_raw",
                        "Visual raw",
                    ),
                    (
                        "supports_ai_boxcox",
                        "AI Box-Cox",
                    ),
                    (
                        "supports_visual_boxcox",
                        "Visual Box-Cox",
                    ),
                ]
                if bool(
                    row[
                        column
                    ]
                )
            ]
        ),
        axis=1,
    )

    robust[
        "n_supported_scans"
    ] = (
        robust[
            support_columns
        ]
        .astype(int)
        .sum(axis=1)
    )

    return (
        all_components,
        robust,
    )

# Candidate support matrix / heatmap


def build_support_matrix(
    candidates: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    support_map = {
        "AI_RAW": (
            "supports_ai_raw",
            "direction_ai_raw",
        ),
        "VIS_RAW": (
            "supports_visual_raw",
            "direction_vis_raw",
        ),
        "AI_BC": (
            "supports_ai_boxcox",
            "direction_ai_bc",
        ),
        "VIS_BC": (
            "supports_visual_boxcox",
            "direction_vis_bc",
        ),
    }

    for _, candidate in candidates.iterrows():
        row: dict[
            str,
            Any,
        ] = {
            "candidate_id": (
                candidate[
                    "candidate_id"
                ]
            )
        }

        for scan_id in SCAN_ORDER:
            support_column, direction_column = (
                support_map[
                    scan_id
                ]
            )

            if not bool(
                candidate[
                    support_column
                ]
            ):
                row[
                    scan_id
                ] = np.nan
                continue

            direction = str(
                candidate[
                    direction_column
                ]
            ).strip().lower()

            if direction == "positive":
                row[
                    scan_id
                ] = 1.0
            elif direction == "negative":
                row[
                    scan_id
                ] = -1.0
            else:
                row[
                    scan_id
                ] = 0.0

        rows.append(
            row
        )

    return pd.DataFrame(
        rows
    )


def plot_candidate_heatmap(
    candidates: pd.DataFrame,
    matrix: pd.DataFrame,
    *,
    outfile_png: Path,
    outfile_pdf: Path,
    dpi: int,
    model_label: str,
) -> None:
    if candidates.empty:
        print(
            "No robust candidate regions; heatmap not created."
        )
        return

    # Order heatmap rows by strongest candidate first.
    order = (
        candidates.sort_values(
            [
                "best_p",
                "candidate_id",
            ],
            kind="stable",
        )[
            "candidate_id"
        ]
        .astype(str)
        .tolist()
    )

    candidate_lookup = (
        candidates.set_index(
            "candidate_id",
            drop=False,
        )
    )

    matrix_lookup = (
        matrix.set_index(
            "candidate_id",
            drop=False,
        )
    )

    ordered_candidates = (
        candidate_lookup.loc[
            order
        ]
        .reset_index(
            drop=True
        )
    )

    ordered_matrix = (
        matrix_lookup.loc[
            order,
            SCAN_ORDER,
        ]
        .to_numpy(
            dtype=float
        )
    )

    display = np.zeros(
        ordered_matrix.shape,
        dtype=float,
    )

    display[
        np.isnan(
            ordered_matrix
        )
    ] = 0

    display[
        ordered_matrix
        == -1
    ] = 1

    display[
        ordered_matrix
        == 0
    ] = 2

    display[
        ordered_matrix
        == 1
    ] = 3

    colormap = ListedColormap(
        [
            "white",
            "#4C78A8",
            "#BDBDBD",
            "#E45756",
        ]
    )

    normalization = BoundaryNorm(
        [
            -0.5,
            0.5,
            1.5,
            2.5,
            3.5,
        ],
        colormap.N,
    )

    figure_width = 8.5
    figure_height = max(
        6.0,
        0.34
        * len(
            ordered_candidates
        ),
    )

    fig, ax = plt.subplots(
        figsize=(
            figure_width,
            figure_height,
        )
    )

    ax.imshow(
        display,
        aspect="auto",
        cmap=colormap,
        norm=normalization,
        interpolation="nearest",
    )

    ax.set_xticks(
        np.arange(
            len(
                SCAN_ORDER
            )
        )
    )

    ax.set_xticklabels(
        [
            "AI median\nraw",
            "Visual\nraw",
            "AI median\nBox-Cox",
            "Visual\nBox-Cox",
        ],
        rotation=45,
        ha="right",
    )

    labels = []

    for _, row in ordered_candidates.iterrows():
        chromosome = normalize_chromosome(
            row[
                "chromosome"
            ]
        )

        labels.append(
            (
                f"{row['candidate_id']} | "
                f"chr{chromosome}:"
                f"{row['candidate_start_bp']/1e6:.1f}-"
                f"{row['candidate_end_bp']/1e6:.1f} Mb | "
                f"p={row['best_p']:.1e}"
            )
        )

    ax.set_yticks(
        np.arange(
            len(
                ordered_candidates
            )
        )
    )

    ax.set_yticklabels(
        labels,
        fontsize=8,
    )

    ax.set_xticks(
        np.arange(
            -0.5,
            len(
                SCAN_ORDER
            ),
            1,
        ),
        minor=True,
    )

    ax.set_yticks(
        np.arange(
            -0.5,
            len(
                ordered_candidates
            ),
            1,
        ),
        minor=True,
    )

    ax.grid(
        which="minor",
        color="black",
        linewidth=0.3,
    )

    ax.tick_params(
        which="minor",
        bottom=False,
        left=False,
    )

    # Visual separator between raw and Box-Cox blocks.
    ax.axvline(
        1.5,
        color="black",
        linewidth=1.2,
    )

    ax.set_xlabel(
        "2025 GWAS locus support"
    )

    ax.set_ylabel(
        "Robust candidate region"
    )

    ax.set_title(
        (
            "Ramularia candidate-region support across phenotype representations\n"
            f"{model_label}"
        ),
        pad=14,
    )

    legend = [
        Patch(
            facecolor="#E45756",
            edgecolor="black",
            label="Positive effect direction",
        ),
        Patch(
            facecolor="#4C78A8",
            edgecolor="black",
            label="Negative effect direction",
        ),
        Patch(
            facecolor="#BDBDBD",
            edgecolor="black",
            label="Support, direction unclear/mixed",
        ),
        Patch(
            facecolor="white",
            edgecolor="black",
            label="No locus support",
        ),
    ]

    ax.legend(
        handles=legend,
        loc="upper left",
        bbox_to_anchor=(
            1.01,
            1.0,
        ),
        frameon=False,
        fontsize=8,
    )

    fig.tight_layout()

    fig.savefig(
        outfile_png,
        dpi=dpi,
        bbox_inches="tight",
    )

    fig.savefig(
        outfile_pdf,
        bbox_inches="tight",
    )

    plt.close(
        fig
    )


def support_pattern_summary(
    candidates: pd.DataFrame,
) -> pd.DataFrame:
    if candidates.empty:
        return pd.DataFrame(
            columns=[
                "support_pattern",
                "n_candidate_regions",
                "fraction_candidate_regions",
            ]
        )

    summary = (
        candidates[
            "support_pattern"
        ]
        .value_counts(
            dropna=False
        )
        .rename_axis(
            "support_pattern"
        )
        .reset_index(
            name="n_candidate_regions"
        )
    )

    summary[
        "fraction_candidate_regions"
    ] = (
        summary[
            "n_candidate_regions"
        ]
        / len(
            candidates
        )
    )

    return summary

# Main


def main() -> None:
    args = parse_args()
    config = load_config()

    model = args.model
    model_info = MODEL_INFO[
        model
    ]

    scans = scan_metadata(
        config
    )

    primary_rule = primary_overlap_rule(
        config
    )

    sensitivity = sensitivity_rules(
        config
    )

    require_raw_bc_direction = (
        raw_boxcox_requires_direction(
            config
        )
    )

    if args.locus_dir is not None:
        locus_dir = resolve_repo_relative(
            args.locus_dir
        )
    else:
        locus_dir = resolve_repo_relative(
            model_info[
                "default_locus_dir"
            ]
        )

    if args.output_dir is not None:
        output_dir = reset_dir(
            resolve_repo_relative(
                args.output_dir
            )
        )
    else:
        output_dir = reset_dir(
            resolve_repo_relative(
                model_info[
                    "default_overlap_dir"
                ]
            )
        )

    all_loci_file = require_file(
        locus_dir
        / "all_loci.csv",
        label="Step-08 all-loci table",
    )

    loci = load_loci(
        all_loci_file,
        model=model,
        scans=scans,
    )

    effect_lookups, effect_files, marker_manifest_file = load_scan_effect_lookups(
        model=model,
        scans=scans,
    )

    mac_thresholds = sorted(
        int(
            column.replace(
                "locus_supported_mac_",
                "",
            )
        )
        for column in loci.columns
        if column.startswith(
            "locus_supported_mac_"
        )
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
        "resolved_step09"
    ] = {
        "model": model,
        "model_role": (
            model_info[
                "role"
            ]
        ),
        "model_label": (
            model_info[
                "label"
            ]
        ),
        "primary_overlap_rule": (
            primary_rule
        ),
        "raw_boxcox_direction_compatibility": (
            require_raw_bc_direction
        ),
        "raw_boxcox_direction_method": (
            "reciprocal same-marker effect comparison at the raw and Box-Cox "
            "lead markers; when the two leads differ, each lead marker is evaluated "
            "in both scans; all testable same-marker comparisons must be concordant"
        ),
        "raw_boxcox_untestable_direction_policy": (
            "preserve historical permissive behaviour: if no same-marker effect "
            "comparison is testable, do not exclude the locus pair"
        ),
        "gwas_effect_files": {
            scan_id: str(path)
            for scan_id, path in effect_files.items()
        },
        "same_marker_snp_id_source": str(marker_manifest_file),
        "one_to_one_matching": (
            "maximum_cardinality_bipartite_matching"
        ),
        "phenotype_specific_definition": (
            "AI/Visual locus has zero qualifying counterpart under the primary "
            "same-lead-or-overlap rule; one-to-one unmatched status alone is "
            "not sufficient"
        ),
        "phenotype_specific_transition_definition": (
            "start from raw loci with zero AI/Visual counterpart; a transformed "
            "counterpart exists if ANY qualifying same-phenotype raw/Box-Cox edge "
            "exists under the primary rule and configured same-marker direction compatibility; "
            "became counterpart-supported if ANY such Box-Cox locus has an "
            "AI/Visual counterpart"
        ),
        "candidate_region_grouping": (
            "connected components of cross-scan loci linked only by "
            "same-lead or primary interval-overlap relation; "
            "no 2 Mb lead-distance rule"
        ),
        "candidate_region_filter": (
            "retain components with a valid raw/Box-Cox pair for "
            "AI median and/or Visual midpoint"
        ),
        "mac_thresholds_carried_forward": (
            mac_thresholds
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
        f"STEP 09 — COMPARE LOCI ({model_info['label']})"
    )

    print_path(
        "Step-08 loci:",
        all_loci_file,
    )

    print_path(
        "Output directory:",
        output_dir,
    )

    print(
        f"Model:                     {model_info['label']}"
    )

    print(
        "Primary overlap rule:      "
        f"same lead OR >= "
        f"{primary_rule['minimum_overlap_fraction_smaller_interval']:.0%} "
        "of smaller interval"
    )

    print(
        "Raw/Box-Cox direction:     "
        + (
            "required; reciprocal same-marker effects"
            if require_raw_bc_direction
            else "not required"
        )
    )

    print(
        "AI/Visual direction:       not a hard filter"
    )

    print(
        "2 Mb proximity merge:      NO"
    )

    print(
        "\nLoci by scan:"
    )

    for scan_id in SCAN_ORDER:
        subset = loci.loc[
            loci[
                "scan_id"
            ]
            == scan_id
        ]

        print(
            f"  {scan_id:8s}: {len(subset)}"
        )

    primary_summaries = []
    primary_matches = []
    primary_edges = []
    same_marker_direction_audit_rows: list[dict[str, Any]] = []
    ai_visual_classifications = []
    ai_visual_counterpart_summaries = []

    # Four direct comparisons


    for comparison in PAIRWISE_COMPARISONS:
        left_scan = comparison[
            "left"
        ]

        right_scan = comparison[
            "right"
        ]

        left = loci.loc[
            loci[
                "scan_id"
            ]
            == left_scan
        ].copy()

        right = loci.loc[
            loci[
                "scan_id"
            ]
            == right_scan
        ].copy()

        require_direction = bool(
            comparison[
                "require_direction"
            ]
            and require_raw_bc_direction
        )

        (
            summary,
            matches,
            edges,
        ) = compare_two_sets(
            left=left,
            right=right,
            left_name=scans[
                left_scan
            ][
                "label"
            ],
            right_name=scans[
                right_scan
            ][
                "label"
            ],
            comparison_id=(
                comparison[
                    "comparison_id"
                ]
            ),
            comparison_type=(
                comparison[
                    "comparison_type"
                ]
            ),
            rule=primary_rule,
            require_direction=require_direction,
            effect_lookups=effect_lookups,
            direction_audit_rows=(
                same_marker_direction_audit_rows
                if require_direction
                else None
            ),
        )

        primary_summaries.append(
            summary
        )

        if not matches.empty:
            primary_matches.append(
                matches
            )

        if not edges.empty:
            tagged_edges = (
                edges.copy()
            )

            tagged_edges.insert(
                0,
                "comparison_id",
                comparison[
                    "comparison_id"
                ],
            )

            primary_edges.append(
                tagged_edges
            )

        if comparison["comparison_type"] == "AI_vs_Visual":
            representation = (
                "raw"
                if comparison["comparison_id"] == "AI_vs_VIS_raw"
                else "boxcox"
            )

            classification = classify_ai_visual_loci(
                left=left,
                right=right,
                edges=edges,
                matches=matches,
                comparison_id=comparison["comparison_id"],
                representation=representation,
            )
            ai_visual_classifications.append(classification)
            ai_visual_counterpart_summaries.append(
                summarize_ai_visual_counterparts(
                    classification,
                    n_one_to_one_pairs=int(summary["n_matched_shared_loci"]),
                )
            )

    # Sensitivity overlap rules


    sensitivity_rows = []

    all_rules = [
        primary_rule,
        *sensitivity,
    ]

    for comparison in PAIRWISE_COMPARISONS:
        left_scan = comparison[
            "left"
        ]

        right_scan = comparison[
            "right"
        ]

        left = loci.loc[
            loci[
                "scan_id"
            ]
            == left_scan
        ].copy()

        right = loci.loc[
            loci[
                "scan_id"
            ]
            == right_scan
        ].copy()

        require_direction = bool(
            comparison[
                "require_direction"
            ]
            and require_raw_bc_direction
        )

        seen_rule_ids = set()

        for rule in all_rules:
            rule_id = str(
                rule[
                    "id"
                ]
            )

            if rule_id in seen_rule_ids:
                continue

            seen_rule_ids.add(
                rule_id
            )

            (
                summary,
                _,
                _,
            ) = compare_two_sets(
                left=left,
                right=right,
                left_name=scans[
                    left_scan
                ][
                    "label"
                ],
                right_name=scans[
                    right_scan
                ][
                    "label"
                ],
                comparison_id=(
                    comparison[
                        "comparison_id"
                    ]
                ),
                comparison_type=(
                    comparison[
                        "comparison_type"
                    ]
                ),
                rule=rule,
                require_direction=require_direction,
                effect_lookups=effect_lookups,
            )

            sensitivity_rows.append(
                summary
            )

    # Raw-union vs Box-Cox-union


    raw_union = build_union_regions(
        loci,
        scan_a="AI_RAW",
        scan_b="VIS_RAW",
        representation_label="raw",
        region_prefix="RAW",
        primary_rule=primary_rule,
    )

    bc_union = build_union_regions(
        loci,
        scan_a="AI_BC",
        scan_b="VIS_BC",
        representation_label="Box-Cox",
        region_prefix="BC",
        primary_rule=primary_rule,
    )

    representation_union = pd.concat(
        [
            raw_union,
            bc_union,
        ],
        ignore_index=True,
    )

    (
        union_summary,
        union_matches,
    ) = compare_union_regions(
        raw_union,
        bc_union,
        rule=primary_rule,
    )

    primary_summaries.append(
        union_summary
    )

    # Candidate-region reporting groups


    (
        all_components,
        candidate_regions,
    ) = build_candidate_regions(
        loci,
        primary_rule=primary_rule,
        require_raw_boxcox_direction=(
            require_raw_bc_direction
        ),
        effect_lookups=effect_lookups,
        mac_thresholds=mac_thresholds,
    )

    support_matrix = build_support_matrix(
        candidate_regions
    )

    pattern_summary = support_pattern_summary(
        candidate_regions
    )

    # Outputs


    primary_summary_df = pd.DataFrame(
        primary_summaries
    )

    primary_match_df = (
        pd.concat(
            primary_matches,
            ignore_index=True,
        )
        if primary_matches
        else pd.DataFrame()
    )

    primary_edge_df = (
        pd.concat(
            primary_edges,
            ignore_index=True,
        )
        if primary_edges
        else pd.DataFrame()
    )

    sensitivity_df = pd.DataFrame(
        sensitivity_rows
    )

    same_marker_direction_audit_df = pd.DataFrame(
        same_marker_direction_audit_rows
    )

    ai_visual_classification_df = (
        pd.concat(
            ai_visual_classifications,
            ignore_index=True,
        )
        if ai_visual_classifications
        else pd.DataFrame()
    )

    ai_visual_counterpart_summary_df = pd.DataFrame(
        ai_visual_counterpart_summaries
    )

    (
        phenotype_specific_transitions_df,
        phenotype_specific_transition_summary_df,
    ) = build_true_specific_transitions(
        classification=ai_visual_classification_df,
        primary_edges=primary_edge_df,
    )

    primary_summary_file = (
        output_dir
        / "pairwise_overlap_summary.csv"
    )

    primary_matches_file = (
        output_dir
        / "pairwise_primary_matches.csv"
    )

    primary_edges_file = (
        output_dir
        / "pairwise_primary_candidate_edges.csv"
    )

    same_marker_direction_audit_file = (
        output_dir
        / "raw_boxcox_same_marker_direction_audit.csv"
    )

    ai_visual_classification_file = (
        output_dir
        / "ai_visual_locus_classification.csv"
    )

    ai_visual_counterpart_summary_file = (
        output_dir
        / "ai_visual_counterpart_summary.csv"
    )

    phenotype_specific_transitions_file = (
        output_dir
        / "phenotype_specific_transitions_raw_to_boxcox.csv"
    )

    phenotype_specific_transition_summary_file = (
        output_dir
        / "phenotype_specific_transition_summary.csv"
    )

    sensitivity_file = (
        output_dir
        / "overlap_sensitivity_summary.csv"
    )

    representation_union_file = (
        output_dir
        / "representation_union_regions.csv"
    )

    representation_union_matches_file = (
        output_dir
        / "representation_union_matches.csv"
    )

    components_file = (
        output_dir
        / "comparison_region_components_all.csv"
    )

    candidate_file = (
        output_dir
        / "candidate_regions_all.csv"
    )

    support_matrix_file = (
        output_dir
        / "candidate_region_support_matrix.csv"
    )

    pattern_file = (
        output_dir
        / "candidate_region_support_patterns.csv"
    )

    primary_summary_df.to_csv(
        primary_summary_file,
        index=False,
    )

    primary_match_df.to_csv(
        primary_matches_file,
        index=False,
    )

    primary_edge_df.to_csv(
        primary_edges_file,
        index=False,
    )

    same_marker_direction_audit_df.to_csv(
        same_marker_direction_audit_file,
        index=False,
    )

    ai_visual_classification_df.to_csv(
        ai_visual_classification_file,
        index=False,
    )

    ai_visual_counterpart_summary_df.to_csv(
        ai_visual_counterpart_summary_file,
        index=False,
    )

    phenotype_specific_transitions_df.to_csv(
        phenotype_specific_transitions_file,
        index=False,
    )

    phenotype_specific_transition_summary_df.to_csv(
        phenotype_specific_transition_summary_file,
        index=False,
    )

    sensitivity_df.to_csv(
        sensitivity_file,
        index=False,
    )

    representation_union.to_csv(
        representation_union_file,
        index=False,
    )

    union_matches.to_csv(
        representation_union_matches_file,
        index=False,
    )

    all_components.to_csv(
        components_file,
        index=False,
    )

    candidate_regions.to_csv(
        candidate_file,
        index=False,
    )

    support_matrix.to_csv(
        support_matrix_file,
        index=False,
    )

    pattern_summary.to_csv(
        pattern_file,
        index=False,
    )

    plot_dpi = int(
        optional_config_value(
            config,
            "gwas_qc.plot_dpi",
            300,
        )
    )

    heatmap_png = (
        output_dir
        / "candidate_regions_heatmap.png"
    )

    heatmap_pdf = (
        output_dir
        / "candidate_regions_heatmap.pdf"
    )

    plot_candidate_heatmap(
        candidate_regions,
        support_matrix,
        outfile_png=heatmap_png,
        outfile_pdf=heatmap_pdf,
        dpi=plot_dpi,
        model_label=(
            model_info[
                "label"
            ]
        ),
    )

    log_lines = [
        f"STEP 09 — COMPARE LOCI ({model_info['label']})",
        "",
        "Primary pairwise overlap summary:",
        primary_summary_df.to_string(
            index=False
        ),
        "",
        "Raw-vs-Box-Cox same-marker direction audit:",
        same_marker_direction_audit_df.to_string(index=False)
        if not same_marker_direction_audit_df.empty
        else "No raw-vs-Box-Cox direction-audit rows.",
        "",
        "AI-vs-Visual counterpart classification summary:",
        ai_visual_counterpart_summary_df.to_string(
            index=False
        )
        if not ai_visual_counterpart_summary_df.empty
        else "No AI-vs-Visual counterpart classifications.",
        "",
        "True phenotype-specific raw -> Box-Cox transitions:",
        phenotype_specific_transition_summary_df.to_string(
            index=False
        )
        if not phenotype_specific_transition_summary_df.empty
        else "No genuinely phenotype-specific raw loci.",
        "",
        "Candidate-region support patterns:",
        pattern_summary.to_string(
            index=False
        )
        if not pattern_summary.empty
        else "No robust candidate regions.",
        "",
    ]

    log_file = (
        output_dir
        / "09_compare_loci.log"
    )

    log_file.write_text(
        "\n".join(
            log_lines
        )
        + "\n",
        encoding="utf-8",
    )

    # Console summary


    print(
        "\n"
        + "-" * 80
    )

    print(
        "PRIMARY LOCUS OVERLAP"
    )

    print(
        "-" * 80
    )

    display_columns = [
        "comparison_id",
        "n_left_loci",
        "n_right_loci",
        "n_matched_shared_loci",
        "n_left_unmatched_one_to_one",
        "n_right_unmatched_one_to_one",
        "jaccard",
    ]

    print(
        primary_summary_df[
            display_columns
        ].to_string(
            index=False
        )
    )

    if not ai_visual_counterpart_summary_df.empty:
        print(
            "\nAI-vs-Visual counterpart classification "
            "(specific = zero qualifying counterpart):"
        )
        print(
            ai_visual_counterpart_summary_df.to_string(
                index=False
            )
        )

    if not phenotype_specific_transition_summary_df.empty:
        print(
            "\nTrue phenotype-specific raw -> Box-Cox transitions "
            "(transformed counterpart = any qualifying same-phenotype edge):"
        )
        print(
            phenotype_specific_transition_summary_df.to_string(
                index=False
            )
        )

    print(
        "\nCandidate-region grouping:"
    )

    print(
        f"  All cross-scan comparison components: {len(all_components)}"
    )

    print(
        f"  Robust candidate regions:             {len(candidate_regions)}"
    )

    if not pattern_summary.empty:
        print(
            "\nCandidate-region support patterns:"
        )

        print(
            pattern_summary.to_string(
                index=False
            )
        )

    if mac_thresholds and not candidate_regions.empty:
        print(
            "\nCandidate-region MAC robustness:"
        )

        for mac in mac_thresholds:
            count = int(
                candidate_regions[
                    f"any_robust_phenotype_mac_{mac}"
                ].sum()
            )

            print(
                f"  MAC >= {mac}: "
                f"{count}/{len(candidate_regions)} "
                "candidate regions retain raw/Box-Cox robust support"
            )

    print(
        "\nRetained outputs:"
    )

    for path in [
        primary_summary_file,
        primary_matches_file,
        primary_edges_file,
        same_marker_direction_audit_file,
        ai_visual_classification_file,
        ai_visual_counterpart_summary_file,
        phenotype_specific_transitions_file,
        phenotype_specific_transition_summary_file,
        sensitivity_file,
        representation_union_file,
        representation_union_matches_file,
        components_file,
        candidate_file,
        support_matrix_file,
        pattern_file,
        parameters_file,
        log_file,
    ]:
        print(
            f"  {path}"
        )

    if heatmap_png.exists():
        print(
            f"  {heatmap_png}"
        )

        print(
            f"  {heatmap_pdf}"
        )

    print(
        "\nPASS: Step-08 loci were compared without a 2 Mb "
        "proximity merge; AI/Visual phenotype-specific loci require "
        "zero qualifying counterparts; raw/Box-Cox direction was assessed at "
        "the same marker in both scans; robust candidate regions and the "
        "comparison heatmap were created."
    )


if __name__ == "__main__":
    main()
