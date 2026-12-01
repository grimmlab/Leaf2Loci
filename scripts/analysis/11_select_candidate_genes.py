#!/usr/bin/env python3
"""Annotate retained candidate regions using Morex v3 genes.

Inputs: Steps 08–09 lead loci and Morex v3 GFF3 annotation.
Outputs: results/11_candidate_genes/ (positional gene and lead-SNP tables).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import unquote

import numpy as np
import pandas as pd

# This script imports shared repository configuration from scripts/pipeline_utils.py.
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
    write_parameter_snapshot,
)


MODEL_INFO = {
    "primary_grm_cross": {
        "label": "GRM + cross membership",
        "locus_path_key": "paths.locus_results",
        "overlap_path_key": "paths.overlap_results",
        "candidate_path_key": "paths.candidate_gene_results",
        "default_locus_dir": "results/08_loci",
        "default_overlap_dir": "results/09_overlap",
        "default_candidate_dir": "results/11_candidate_genes",
    },
    "sensitivity_grm_only": {
        "label": "GRM only",
        "locus_path_key": "paths.grm_only_locus_results",
        "overlap_path_key": "paths.grm_only_overlap_results",
        "candidate_path_key": "paths.grm_only_candidate_gene_results",
        "default_locus_dir": "results/grm_only/08_loci",
        "default_overlap_dir": "results/grm_only/09_overlap",
        "default_candidate_dir": "results/grm_only/11_candidate_genes",
    },
}

DEFAULT_GFF3 = "data/annotation/Hv_Morex.pgsb.Jul2020.gff3"
MAX_DISTANCE_BP = 50_000
NEAR_DISTANCE_BP = 10_000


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


def require_columns(
    frame: pd.DataFrame,
    required: Iterable[str],
    label: str,
) -> None:
    missing = [
        column
        for column in required
        if column not in frame.columns
    ]

    if missing:
        raise ValueError(
            f"{label} is missing required columns: {missing}"
        )


def normalize_chromosome(value: Any) -> str:
    text = str(value).strip()
    match = re.search(r"([1-7])", text)

    if match:
        return str(int(match.group(1)))

    return text


def chromosome_to_gff(value: Any) -> str:
    text = normalize_chromosome(value)

    if text in {
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
    }:
        return f"chr{text}H"

    raw = str(value).strip()

    if raw.startswith("chr"):
        return raw

    return raw


def canonical_representation(
    representation: Any,
    phenotype: Any,
) -> str:
    """
    Normalize Step-08 representation labels.

    Accepted representation labels include:
        raw, Raw, RAW
        boxcox, Box-Cox, box_cox, Box Cox

    The phenotype name is used as an additional safeguard because the four
    phenotype names distinguish raw from Box-Cox.
    """
    rep = str(representation).strip().lower()
    pheno = str(phenotype).strip().lower()

    combined = f"{rep} {pheno}"
    compact = re.sub(r"[^a-z0-9]+", "", combined)

    if "boxcox" in compact:
        return "boxcox"

    # Non-Box-Cox phenotypes are raw.
    if "raw" in rep or "boxcox" not in re.sub(r"[^a-z0-9]+", "", pheno):
        return "raw"

    raise ValueError(
        "Could not classify Step-08 representation: "
        f"representation={representation!r}, phenotype={phenotype!r}"
    )


def collapse_unique(values: Iterable[Any]) -> str:
    output: list[str] = []

    for value in values:
        if pd.isna(value):
            continue

        text = str(value).strip()

        if (
            not text
            or text.lower() in {
                "nan",
                "none",
                "null",
            }
        ):
            continue

        if text not in output:
            output.append(text)

    return ";".join(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=sorted(MODEL_INFO),
        default="primary_grm_cross",
    )

    parser.add_argument(
        "--gff3",
        default=None,
        help=(
            "Optional repository-relative Morex v3 GFF3 path. "
            f"Default: {DEFAULT_GFF3}"
        ),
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
        "--output-dir",
        default=None,
        help="Optional repository-relative Step-11 output directory.",
    )

    parser.add_argument(
        "--max-distance-bp",
        type=int,
        default=MAX_DISTANCE_BP,
    )

    parser.add_argument(
        "--near-distance-bp",
        type=int,
        default=NEAR_DISTANCE_BP,
    )

    return parser.parse_args()


# GFF3

def parse_gff3_attributes(text: str) -> dict[str, str]:
    attributes: dict[str, str] = {}

    if not text or text == ".":
        return attributes

    for item in str(text).split(";"):
        if "=" not in item:
            continue

        key, value = item.split(
            "=",
            1,
        )

        attributes[
            key.strip()
        ] = unquote(
            value.strip()
        )

    return attributes


def read_gff3(path: Path) -> pd.DataFrame:
    """
    Read Morex v3 gene coordinates and aggregate transcript annotations to one
    row per gene.
    """

    gene_rows: list[dict[str, Any]] = []
    transcript_rows: list[dict[str, Any]] = []

    with path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        for line in handle:
            if (
                not line
                or line.startswith("#")
            ):
                continue

            parts = line.rstrip(
                "\n"
            ).split(
                "\t"
            )

            if len(
                parts
            ) != 9:
                continue

            (
                chromosome,
                _source,
                feature,
                start,
                end,
                _score,
                strand,
                _phase,
                raw_attributes,
            ) = parts

            if feature not in {
                "gene",
                "mRNA",
            }:
                continue

            attributes = parse_gff3_attributes(
                raw_attributes
            )

            if feature == "gene":
                gene_id = attributes.get(
                    "ID"
                )

                if not gene_id:
                    continue

                gene_rows.append(
                    {
                        "gff_chromosome": chromosome,
                        "gene_start_bp": int(
                            start
                        ),
                        "gene_end_bp": int(
                            end
                        ),
                        "gene_strand": strand,
                        "gene_id": gene_id,
                        "gene_name": attributes.get(
                            "Name",
                            gene_id,
                        ),
                        "gene_confidence": attributes.get(
                            "confidence",
                            "",
                        ),
                        "gene_biotype": attributes.get(
                            "biotype",
                            "",
                        ),
                    }
                )

            else:
                parent = attributes.get(
                    "Parent"
                )

                if not parent:
                    continue

                for parent_gene_id in str(
                    parent
                ).split(
                    ","
                ):
                    parent_gene_id = parent_gene_id.strip()

                    if not parent_gene_id:
                        continue

                    transcript_rows.append(
                        {
                            "gene_id": parent_gene_id,
                            "transcript_id": attributes.get(
                                "ID",
                                "",
                            ),
                            "transcript_confidence": attributes.get(
                                "confidence",
                                "",
                            ),
                            "transcript_biotype": attributes.get(
                                "biotype",
                                "",
                            ),
                            "transcript_score": attributes.get(
                                "score",
                                "",
                            ),
                            "description": attributes.get(
                                "description",
                                "",
                            ),
                            "ontology": attributes.get(
                                "ontology",
                                "",
                            ),
                            "pfam": attributes.get(
                                "pfam",
                                "",
                            ),
                            "interpro": attributes.get(
                                "interpro",
                                "",
                            ),
                        }
                    )

    genes = pd.DataFrame(
        gene_rows
    )

    if genes.empty:
        raise ValueError(
            f"No gene records were parsed from {path}."
        )

    if genes[
        "gene_id"
    ].duplicated().any():
        raise ValueError(
            "Morex GFF3 contains duplicate gene IDs."
        )

    transcripts = pd.DataFrame(
        transcript_rows
    )

    if transcripts.empty:
        genes[
            "gene_function"
        ] = ""

        return genes

    transcript_summary = (
        transcripts.groupby(
            "gene_id",
            sort=False,
        )
        .agg(
            transcript_ids=(
                "transcript_id",
                collapse_unique,
            ),
            n_transcripts=(
                "transcript_id",
                "nunique",
            ),
            transcript_confidences=(
                "transcript_confidence",
                collapse_unique,
            ),
            transcript_biotypes=(
                "transcript_biotype",
                collapse_unique,
            ),
            transcript_scores=(
                "transcript_score",
                collapse_unique,
            ),
            descriptions=(
                "description",
                collapse_unique,
            ),
            ontology_terms=(
                "ontology",
                collapse_unique,
            ),
            pfam_domains=(
                "pfam",
                collapse_unique,
            ),
            interpro_ids=(
                "interpro",
                collapse_unique,
            ),
        )
        .reset_index()
    )

    genes = genes.merge(
        transcript_summary,
        on="gene_id",
        how="left",
        validate="one_to_one",
    )

    genes[
        "gene_function"
    ] = genes[
        "descriptions"
    ].fillna(
        ""
    )

    return genes


def is_high_confidence(value: Any) -> bool:
    return str(
        value
    ).strip().lower() == "high"


# Step-08 loci

def load_step08_loci(
    path: Path,
    *,
    model: str,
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
            "representation",
            "locus_id",
            "chromosome",
            "lead_snp",
            "lead_bp",
            "lead_p",
            "locus_start_bp",
            "locus_end_bp",
        ],
        "Step-08 all_loci.csv",
    )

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
            f"Step-08 loci contain a model other than {model}."
        )

    loci = loci.copy()

    for column in [
        "lead_bp",
        "lead_p",
        "locus_start_bp",
        "locus_end_bp",
    ]:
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
        ]
    ].isna().any().any():
        raise ValueError(
            "Step-08 loci contain invalid positions or p-values."
        )

    for column in [
        "lead_bp",
        "locus_start_bp",
        "locus_end_bp",
    ]:
        loci[
            column
        ] = loci[
            column
        ].astype(
            np.int64
        )

    loci[
        "chromosome_norm"
    ] = loci[
        "chromosome"
    ].map(
        normalize_chromosome
    )

    if loci[
        "locus_id"
    ].astype(str).duplicated().any():
        raise ValueError(
            "Step-08 locus IDs are not unique."
        )

    return loci


# Recover Step-09 candidate-region -> Step-08 locus membership

def identify_candidate_id_column(
    frame: pd.DataFrame,
) -> str:
    preferred = [
        "candidate_region_id",
        "candidate_id",
        "robust_candidate_region_id",
        "region_id",
    ]

    for column in preferred:
        if column in frame.columns:
            return column

    candidates = [
        column
        for column in frame.columns
        if (
            "candidate" in column.lower()
            and "id" in column.lower()
        )
    ]

    if len(
        candidates
    ) == 1:
        return candidates[
            0
        ]

    raise ValueError(
        "Could not uniquely identify the candidate-region ID column in "
        f"candidate_regions_all.csv. Columns: {frame.columns.tolist()}"
    )


def locus_ids_in_row(
    row: pd.Series,
    locus_pattern: re.Pattern[str],
) -> set[str]:
    text = " ; ".join(
        str(
            value
        )
        for value in row.tolist()
        if not pd.isna(
            value
        )
    )

    return set(
        locus_pattern.findall(
            text
        )
    )


def make_locus_pattern(
    locus_ids: Iterable[str],
) -> re.Pattern[str]:
    escaped = sorted(
        (
            re.escape(
                str(
                    locus_id
                )
            )
            for locus_id in locus_ids
        ),
        key=len,
        reverse=True,
    )

    if not escaped:
        raise ValueError(
            "No Step-08 locus IDs were supplied."
        )

    # IDs generated by Step 08 are self-delimiting text identifiers. Negative
    # alphanumeric/underscore look-arounds prevent partial-ID matches.
    return re.compile(
        r"(?<![A-Za-z0-9_])(?:"
        + "|".join(
            escaped
        )
        + r")(?![A-Za-z0-9_])"
    )


def candidate_component_link_columns(
    candidates: pd.DataFrame,
    components: pd.DataFrame,
) -> list[str]:
    shared = [
        column
        for column in candidates.columns
        if column in components.columns
    ]

    informative = [
        column
        for column in shared
        if (
            "component" in column.lower()
            and "id" in column.lower()
        )
    ]

    if informative:
        return informative

    return [
        column
        for column in shared
        if (
            "region" in column.lower()
            and "id" in column.lower()
        )
    ]


def recover_candidate_membership(
    *,
    candidates: pd.DataFrame,
    components: pd.DataFrame,
    loci: pd.DataFrame,
) -> tuple[pd.DataFrame, str]:
    """
    Recover exact Step-08 locus IDs without depending on one specific internal
    Step-09 column name.

    Preferred:
      A. locus IDs directly stored in candidate_regions_all.csv
      B. candidate/component shared ID -> member locus IDs in
         comparison_region_components_all.csv

    The script stops if even one robust candidate cannot be resolved.
    """

    candidate_id_column = identify_candidate_id_column(
        candidates
    )

    locus_ids = loci[
        "locus_id"
    ].astype(str).tolist()

    locus_pattern = make_locus_pattern(
        locus_ids
    )

    component_locus_sets = []

    for _, row in components.iterrows():
        component_locus_sets.append(
            locus_ids_in_row(
                row,
                locus_pattern,
            )
        )

    components = components.copy()

    components[
        "_resolved_locus_ids"
    ] = component_locus_sets

    link_columns = candidate_component_link_columns(
        candidates,
        components,
    )

    records = []

    for _, candidate in candidates.iterrows():
        candidate_id = str(
            candidate[
                candidate_id_column
            ]
        ).strip()

        direct = locus_ids_in_row(
            candidate,
            locus_pattern,
        )

        resolved = set(
            direct
        )

        resolution_method = (
            "direct_candidate_table"
            if direct
            else ""
        )

        if not resolved:
            for column in link_columns:
                value = candidate.get(
                    column,
                    pd.NA,
                )

                if pd.isna(
                    value
                ):
                    continue

                matches = components.loc[
                    components[
                        column
                    ].astype(str)
                    == str(
                        value
                    )
                ]

                component_ids = set()

                for locus_set in matches[
                    "_resolved_locus_ids"
                ]:
                    component_ids.update(
                        locus_set
                    )

                if component_ids:
                    resolved.update(
                        component_ids
                    )

                    resolution_method = (
                        f"via_component_link:{column}"
                    )

                    break

        # Last safe fallback: candidate ID itself may be stored in a component
        # row under a differently named ID column.
        if not resolved:
            component_id_columns = [
                column
                for column in components.columns
                if (
                    column != "_resolved_locus_ids"
                    and "id" in column.lower()
                )
            ]

            for component_column in component_id_columns:
                matches = components.loc[
                    components[
                        component_column
                    ].astype(str)
                    == candidate_id
                ]

                component_ids = set()

                for locus_set in matches[
                    "_resolved_locus_ids"
                ]:
                    component_ids.update(
                        locus_set
                    )

                if component_ids:
                    resolved.update(
                        component_ids
                    )

                    resolution_method = (
                        f"via_candidate_id_component_column:{component_column}"
                    )

                    break

        if not resolved:
            records.append(
                {
                    "candidate_id": candidate_id,
                    "locus_id": pd.NA,
                    "resolution_method": "UNRESOLVED",
                }
            )

            continue

        for locus_id in sorted(
            resolved
        ):
            records.append(
                {
                    "candidate_id": candidate_id,
                    "locus_id": locus_id,
                    "resolution_method": resolution_method,
                }
            )

    membership = pd.DataFrame(
        records
    )

    unresolved = membership.loc[
        membership[
            "locus_id"
        ].isna()
    ]

    if not unresolved.empty:
        unresolved_ids = unresolved[
            "candidate_id"
        ].astype(str).tolist()

        raise RuntimeError(
            "Could not recover constituent Step-08 locus IDs for "
            f"{len(unresolved_ids)} robust candidate regions: "
            f"{unresolved_ids[:20]}. "
            "Please inspect the Step-09 tables rather than assigning loci "
            "from physical proximity."
        )

    membership = membership.merge(
        loci[
            [
                "locus_id",
                "phenotype",
                "representation",
                "chromosome_norm",
                "lead_snp",
                "lead_bp",
                "lead_p",
                "locus_start_bp",
                "locus_end_bp",
            ]
        ],
        on="locus_id",
        how="left",
        validate="many_to_one",
    )

    if membership[
        "phenotype"
    ].isna().any():
        raise RuntimeError(
            "Recovered a candidate-region locus ID absent from Step 08."
        )

    # Every Step-09 candidate region should have direct raw/Box-Cox robustness
    # in AI and/or Visual.
    robust_checks = []

    for candidate_id, group in membership.groupby(
        "candidate_id",
        sort=False,
    ):
        phenotypes = group[
            "phenotype"
        ].astype(str)

        representations = pd.Series(
            [
                canonical_representation(
                    representation,
                    phenotype,
                )
                for representation, phenotype in zip(
                    group["representation"],
                    group["phenotype"],
                )
            ],
            index=group.index,
            dtype=str,
        )

        ai_mask = phenotypes.str.contains(
            "ai",
            case=False,
            regex=False,
        )

        visual_mask = phenotypes.str.contains(
            "visual",
            case=False,
            regex=False,
        )

        ai_reps = set(
            representations.loc[
                ai_mask
            ]
        )

        visual_reps = set(
            representations.loc[
                visual_mask
            ]
        )

        ai_robust = {
            "raw",
            "boxcox",
        }.issubset(
            ai_reps
        )

        visual_robust = {
            "raw",
            "boxcox",
        }.issubset(
            visual_reps
        )

        robust_checks.append(
            {
                "candidate_id": candidate_id,
                "ai_raw_boxcox_robust": ai_robust,
                "visual_raw_boxcox_robust": visual_robust,
                "has_required_raw_boxcox_robustness": (
                    ai_robust
                    or visual_robust
                ),
            }
        )

    robustness = pd.DataFrame(
        robust_checks
    )

    membership = membership.merge(
        robustness,
        on="candidate_id",
        how="left",
        validate="many_to_one",
    )

    if not membership[
        "has_required_raw_boxcox_robustness"
    ].all():
        bad = (
            membership.loc[
                ~membership[
                    "has_required_raw_boxcox_robustness"
                ],
                "candidate_id",
            ]
            .astype(str)
            .unique()
            .tolist()
        )

        debug_rows = []

        for candidate_id in bad[:20]:
            group = membership.loc[
                membership["candidate_id"].astype(str)
                == str(candidate_id)
            ]

            observed = [
                (
                    str(row.phenotype),
                    str(row.representation),
                    canonical_representation(
                        row.representation,
                        row.phenotype,
                    ),
                )
                for row in group.itertuples(index=False)
            ]

            debug_rows.append(
                f"{candidate_id}: {observed}"
            )

        raise RuntimeError(
            "Recovered Step-09 candidate membership does not reproduce the "
            "required raw/Box-Cox robustness after representation "
            f"normalization for: {bad[:20]}\n"
            + "\n".join(debug_rows)
        )

    return (
        membership,
        candidate_id_column,
    )


# Candidate metadata

def candidate_support_summary(
    group: pd.DataFrame,
) -> dict[str, Any]:
    """
    Summarize the exact Step-08 support carried by one Step-09 robust candidate.

    "phenotype_combination" reflects RAW+BOX-COX robustness, matching the old
    robust-locus logic:
        - AI_median + Visual_midpoint
        - AI_median only
        - Visual_midpoint only

    A separate exact_support_pattern column preserves all four scan-level
    presences without flattening them.
    """
    flags = {
        "ai_raw": False,
        "ai_boxcox": False,
        "visual_raw": False,
        "visual_boxcox": False,
    }

    for row in group.itertuples(index=False):
        phenotype = str(row.phenotype).lower()
        representation = canonical_representation(
            row.representation,
            row.phenotype,
        )

        if "visual" in phenotype:
            role = "visual"
        elif "ai" in phenotype:
            role = "ai"
        else:
            continue

        flags[f"{role}_{representation}"] = True

    ai_robust = bool(
        flags["ai_raw"]
        and flags["ai_boxcox"]
    )

    visual_robust = bool(
        flags["visual_raw"]
        and flags["visual_boxcox"]
    )

    if ai_robust and visual_robust:
        phenotype_combination = "AI_median + Visual_midpoint"
        robust_phenotypes = "ai_median;visual_midpoint_pct"
    elif ai_robust:
        phenotype_combination = "AI_median only"
        robust_phenotypes = "ai_median"
    elif visual_robust:
        phenotype_combination = "Visual_midpoint only"
        robust_phenotypes = "visual_midpoint_pct"
    else:
        raise RuntimeError(
            "Step-09 candidate does not contain a complete raw/Box-Cox "
            "robust pair for AI or Visual."
        )

    pattern_order = [
        ("ai_raw", "AI_raw"),
        ("ai_boxcox", "AI_boxcox"),
        ("visual_raw", "Visual_raw"),
        ("visual_boxcox", "Visual_boxcox"),
    ]

    exact_support_pattern = "+".join(
        label
        for key, label in pattern_order
        if flags[key]
    )

    return {
        **flags,
        "ai_raw_boxcox_robust": ai_robust,
        "visual_raw_boxcox_robust": visual_robust,
        "phenotype_combination": phenotype_combination,
        "robust_phenotypes": robust_phenotypes,
        "robust_phenotype_times": "2025",
        "exact_support_pattern": exact_support_pattern,
    }


def build_candidate_metadata(
    membership: pd.DataFrame,
    candidates: pd.DataFrame,
    candidate_id_column: str,
) -> pd.DataFrame:
    rows = []

    for candidate_id, group in membership.groupby(
        "candidate_id",
        sort=False,
    ):
        matches = candidates.loc[
            candidates[
                candidate_id_column
            ].astype(str)
            == str(candidate_id)
        ]

        if len(matches) != 1:
            raise RuntimeError(
                f"Could not uniquely resolve candidate metadata for "
                f"{candidate_id}: {len(matches)} rows."
            )

        candidate_row = matches.iloc[0]
        support = candidate_support_summary(
            group
        )

        record = {
            "candidate_id": str(candidate_id),
            **support,
            "supporting_locus_ids": collapse_unique(
                group["locus_id"]
            ),
            "supporting_phenotypes": collapse_unique(
                group["phenotype"]
            ),
            "supporting_representations": collapse_unique(
                canonical_representation(
                    representation,
                    phenotype,
                )
                for representation, phenotype in zip(
                    group["representation"],
                    group["phenotype"],
                )
            ),
            "supporting_lead_snps": collapse_unique(
                group["lead_snp"]
            ),
            "best_robust_p": float(
                group["lead_p"].min()
            ),
            "n_supporting_step08_loci": int(
                group["locus_id"].nunique()
            ),
        }

        # Retain the original Step-09 candidate metadata as audit context.
        for column in candidates.columns:
            if column == candidate_id_column:
                continue

            if column not in record:
                record[column] = candidate_row.get(
                    column,
                    pd.NA,
                )

        rows.append(record)

    return pd.DataFrame(rows)


# Positional gene selection

def distance_to_gene(
    lead_bp: int,
    gene_start: int,
    gene_end: int,
) -> int:
    """
    Distance definition:
      0 if the robust lead SNP lies inside the gene;
      otherwise physical distance from the SNP to the nearest gene boundary.
    """
    if gene_start <= lead_bp <= gene_end:
        return 0

    if lead_bp < gene_start:
        return int(
            gene_start
            - lead_bp
        )

    return int(
        lead_bp
        - gene_end
    )


def positional_class(
    lead_bp: int,
    gene_start: int,
    gene_end: int,
    *,
    near_distance_bp: int,
    max_distance_bp: int,
) -> tuple[str, int]:
    """
    Positional scores (default distance thresholds):

    3 = robust lead SNP lies inside gene
    2 = gene outside lead but <=10 kb away
    1 = gene >10 kb and <=50 kb away
    """
    distance = distance_to_gene(
        lead_bp,
        gene_start,
        gene_end,
    )

    if distance == 0:
        return (
            "lead_snp_inside_gene",
            3,
        )

    if distance <= near_distance_bp:
        return (
            "gene_within_10kb_of_lead",
            2,
        )

    if distance <= max_distance_bp:
        return (
            "gene_within_50kb_of_lead",
            1,
        )

    return (
        "gene_more_than_50kb_from_lead",
        0,
    )


def build_robust_leads(
    membership: pd.DataFrame,
    candidate_metadata: pd.DataFrame,
) -> pd.DataFrame:
    """
    Collect unique robust lead SNPs for each candidate region.

    Every constituent Step-08 locus contributes its lead SNP. Repeated support
    for the same candidate × lead SNP × lead position is collapsed, while all
    supporting phenotype/representation/locus metadata is preserved.
    """
    metadata_lookup = candidate_metadata.set_index(
        "candidate_id",
        drop=False,
    )

    rows = []

    for (
        candidate_id,
        lead_snp,
        lead_bp,
    ), group in membership.groupby(
        [
            "candidate_id",
            "lead_snp",
            "lead_bp",
        ],
        sort=False,
        dropna=False,
    ):
        candidate_id = str(candidate_id)

        if candidate_id not in metadata_lookup.index:
            raise RuntimeError(
                f"Candidate metadata missing for {candidate_id}."
            )

        meta = metadata_lookup.loc[
            candidate_id
        ]

        if isinstance(
            meta,
            pd.DataFrame,
        ):
            if len(meta) != 1:
                raise RuntimeError(
                    f"Duplicate candidate metadata for {candidate_id}."
                )
            meta = meta.iloc[0]

        canonical_reps = [
            canonical_representation(
                representation,
                phenotype,
            )
            for representation, phenotype in zip(
                group["representation"],
                group["phenotype"],
            )
        ]

        rows.append(
            {
                "candidate_id": candidate_id,
                "chromosome": collapse_unique(
                    group["chromosome_norm"]
                ),
                "lead_snp": str(lead_snp).strip(),
                "lead_bp": int(lead_bp),
                "lead_p": float(
                    group["lead_p"].min()
                ),
                "supporting_step08_locus_ids": collapse_unique(
                    group["locus_id"]
                ),
                "n_supporting_step08_loci": int(
                    group["locus_id"].nunique()
                ),
                "supporting_phenotypes": collapse_unique(
                    group["phenotype"]
                ),
                "supporting_representations": collapse_unique(
                    canonical_reps
                ),
                "phenotype_combination": meta[
                    "phenotype_combination"
                ],
                "robust_phenotypes": meta[
                    "robust_phenotypes"
                ],
                "robust_phenotype_times": meta[
                    "robust_phenotype_times"
                ],
                "exact_support_pattern": meta[
                    "exact_support_pattern"
                ],
                "ai_raw_boxcox_robust": bool(
                    meta[
                        "ai_raw_boxcox_robust"
                    ]
                ),
                "visual_raw_boxcox_robust": bool(
                    meta[
                        "visual_raw_boxcox_robust"
                    ]
                ),
            }
        )

    robust_leads = pd.DataFrame(
        rows
    )

    if robust_leads.empty:
        raise ValueError(
            "No robust lead SNPs were recovered from Step-09 candidates."
        )

    return robust_leads.sort_values(
        [
            "candidate_id",
            "lead_p",
            "lead_bp",
            "lead_snp",
        ],
        ascending=[
            True,
            True,
            True,
            True,
        ],
        kind="stable",
    ).reset_index(
        drop=True
    )


def select_gene_lead_matches(
    *,
    robust_leads: pd.DataFrame,
    genes: pd.DataFrame,
    near_distance_bp: int,
    max_distance_bp: int,
) -> pd.DataFrame:
    """
    Selection rule (default maximum distance):
      retain HIGH-CONFIDENCE genes within 50 kb of every robust lead SNP.

    Output is one row per candidate × robust lead SNP × gene.
    """
    high_confidence = genes.loc[
        genes[
            "gene_confidence"
        ].map(
            is_high_confidence
        )
    ].copy()

    genes_by_chromosome = {
        str(chromosome): group.copy()
        for chromosome, group
        in high_confidence.groupby(
            "gff_chromosome",
            sort=False,
        )
    }

    rows = []

    for lead in robust_leads.to_dict(
        "records"
    ):
        gff_chromosome = chromosome_to_gff(
            lead[
                "chromosome"
            ]
        )

        chromosome_genes = genes_by_chromosome.get(
            gff_chromosome
        )

        if chromosome_genes is None:
            continue

        lead_bp = int(
            lead[
                "lead_bp"
            ]
        )

        # Filter genes by the coordinate window.
        nearby = chromosome_genes.loc[
            (
                chromosome_genes[
                    "gene_end_bp"
                ]
                >= lead_bp
                - max_distance_bp
            )
            & (
                chromosome_genes[
                    "gene_start_bp"
                ]
                <= lead_bp
                + max_distance_bp
            )
        ].copy()

        if nearby.empty:
            continue

        nearby[
            "distance_to_lead_snp_bp"
        ] = nearby.apply(
            lambda row: distance_to_gene(
                lead_bp,
                int(
                    row[
                        "gene_start_bp"
                    ]
                ),
                int(
                    row[
                        "gene_end_bp"
                    ]
                ),
            ),
            axis=1,
        )

        nearby = nearby.loc[
            nearby[
                "distance_to_lead_snp_bp"
            ]
            <= max_distance_bp
        ].copy()

        if nearby.empty:
            continue

        classes = nearby.apply(
            lambda row: positional_class(
                lead_bp,
                int(
                    row[
                        "gene_start_bp"
                    ]
                ),
                int(
                    row[
                        "gene_end_bp"
                    ]
                ),
                near_distance_bp=near_distance_bp,
                max_distance_bp=max_distance_bp,
            ),
            axis=1,
        )

        nearby[
            "lead_snp_relation_to_gene"
        ] = [
            value[
                0
            ]
            for value in classes
        ]

        nearby[
            "position_score"
        ] = [
            value[
                1
            ]
            for value in classes
        ]

        nearby[
            "gene_relative_to_lead"
        ] = nearby.apply(
            lambda row: (
                "overlapping"
                if int(
                    row[
                        "distance_to_lead_snp_bp"
                    ]
                )
                == 0
                else "downstream"
                if int(
                    row[
                        "gene_start_bp"
                    ]
                )
                > lead_bp
                else "upstream"
            ),
            axis=1,
        )

        # Preserve robust-lead metadata on every match.
        for column, value in lead.items():
            nearby[
                column
            ] = value

        rows.append(
            nearby
        )

    if not rows:
        return pd.DataFrame()

    result = pd.concat(
        rows,
        ignore_index=True,
    )

    preferred = [
        "candidate_id",
        "phenotype_combination",
        "robust_phenotypes",
        "robust_phenotype_times",
        "exact_support_pattern",
        "ai_raw_boxcox_robust",
        "visual_raw_boxcox_robust",
        "chromosome",
        "lead_snp",
        "lead_bp",
        "lead_p",
        "supporting_step08_locus_ids",
        "n_supporting_step08_loci",
        "supporting_phenotypes",
        "supporting_representations",
        "gene_id",
        "gene_name",
        "gene_function",
        "gff_chromosome",
        "gene_start_bp",
        "gene_end_bp",
        "gene_strand",
        "gene_confidence",
        "gene_biotype",
        "distance_to_lead_snp_bp",
        "gene_relative_to_lead",
        "lead_snp_relation_to_gene",
        "position_score",
        "transcript_ids",
        "n_transcripts",
        "transcript_confidences",
        "transcript_biotypes",
        "transcript_scores",
        "descriptions",
        "ontology_terms",
        "pfam_domains",
        "interpro_ids",
    ]

    existing = [
        column
        for column in preferred
        if column in result.columns
    ]

    remaining = [
        column
        for column in result.columns
        if column not in existing
    ]

    return result[
        existing
        + remaining
    ].sort_values(
        [
            "candidate_id",
            "lead_p",
            "lead_bp",
            "position_score",
            "distance_to_lead_snp_bp",
            "gene_start_bp",
        ],
        ascending=[
            True,
            True,
            True,
            False,
            True,
            True,
        ],
        kind="stable",
    )


def collapse_candidate_gene_matches(
    matches: pd.DataFrame,
) -> pd.DataFrame:
    """
    Collapse gene matches:
      one row per candidate × gene;
      retain best positional score/minimum distance/best lead;
      preserve every supporting robust lead SNP.
    """
    if matches.empty:
        return matches.copy()

    rows = []

    for (
        candidate_id,
        gene_id,
    ), subset in matches.groupby(
        [
            "candidate_id",
            "gene_id",
        ],
        sort=False,
    ):
        subset = subset.sort_values(
            [
                "position_score",
                "distance_to_lead_snp_bp",
                "lead_p",
                "lead_bp",
            ],
            ascending=[
                False,
                True,
                True,
                True,
            ],
            kind="stable",
        )

        best = subset.iloc[
            0
        ]

        row = best.to_dict()

        row.update(
            {
                "candidate_id": str(
                    candidate_id
                ),
                "gene_id": str(
                    gene_id
                ),
                "best_supporting_robust_lead_snp": str(
                    best[
                        "lead_snp"
                    ]
                ),
                "best_supporting_robust_lead_bp": int(
                    best[
                        "lead_bp"
                    ]
                ),
                "best_supporting_robust_lead_p": float(
                    best[
                        "lead_p"
                    ]
                ),
                "minimum_distance_to_lead_snp_bp": int(
                    subset[
                        "distance_to_lead_snp_bp"
                    ].min()
                ),
                "maximum_position_score": int(
                    subset[
                        "position_score"
                    ].max()
                ),
                "best_lead_snp_relation_to_gene": str(
                    best[
                        "lead_snp_relation_to_gene"
                    ]
                ),
                "best_gene_relative_to_lead": str(
                    best[
                        "gene_relative_to_lead"
                    ]
                ),
                "n_supporting_robust_lead_snps": int(
                    subset[
                        "lead_snp"
                    ].nunique()
                ),
                "supporting_robust_lead_snps": collapse_unique(
                    subset[
                        "lead_snp"
                    ]
                ),
                "supporting_robust_lead_positions_bp": collapse_unique(
                    subset[
                        "lead_bp"
                    ]
                ),
                "supporting_robust_lead_pvalues": collapse_unique(
                    subset[
                        "lead_p"
                    ]
                ),
                "supporting_step08_locus_ids": collapse_unique(
                    subset[
                        "supporting_step08_locus_ids"
                    ]
                ),
                "supporting_phenotypes": collapse_unique(
                    subset[
                        "supporting_phenotypes"
                    ]
                ),
                "supporting_representations": collapse_unique(
                    subset[
                        "supporting_representations"
                    ]
                ),
            }
        )

        rows.append(
            row
        )

    primary = pd.DataFrame(
        rows
    )

    # Populate columns required by downstream scripts.
    primary[
        "distance_to_lead_snp_bp"
    ] = primary[
        "minimum_distance_to_lead_snp_bp"
    ]

    primary[
        "position_score"
    ] = primary[
        "maximum_position_score"
    ]

    primary[
        "lead_snp_relation_to_gene"
    ] = primary[
        "best_lead_snp_relation_to_gene"
    ]

    primary[
        "gene_relative_to_lead"
    ] = primary[
        "best_gene_relative_to_lead"
    ]

    return primary.sort_values(
        [
            "candidate_id",
            "maximum_position_score",
            "minimum_distance_to_lead_snp_bp",
            "best_supporting_robust_lead_p",
            "gene_start_bp",
        ],
        ascending=[
            True,
            False,
            True,
            True,
            True,
        ],
        kind="stable",
    )


def make_unique_gene_table(
    primary: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create the unique candidate-gene table:
    one row per Morex v3 gene, preserving all candidate-region and robust-lead
    associations. This is the input to the alias-mapping step.
    """
    if primary.empty:
        return primary.copy()

    gene_columns = [
        "gene_id",
        "gene_name",
        "gene_function",
        "gff_chromosome",
        "gene_start_bp",
        "gene_end_bp",
        "gene_strand",
        "gene_confidence",
        "gene_biotype",
        "transcript_ids",
        "n_transcripts",
        "transcript_confidences",
        "transcript_biotypes",
        "transcript_scores",
        "descriptions",
        "ontology_terms",
        "pfam_domains",
        "interpro_ids",
    ]

    static = (
        primary[
            [
                column
                for column in gene_columns
                if column in primary.columns
            ]
        ]
        .drop_duplicates(
            "gene_id"
        )
    )

    rows = []

    for gene_id, subset in primary.groupby(
        "gene_id",
        sort=False,
    ):
        rows.append(
            {
                "gene_id": str(
                    gene_id
                ),
                "candidate_ids": collapse_unique(
                    subset[
                        "candidate_id"
                    ]
                ),
                "robust_phenotypes": collapse_unique(
                    subset[
                        "robust_phenotypes"
                    ]
                ),
                "robust_phenotype_times": collapse_unique(
                    subset[
                        "robust_phenotype_times"
                    ]
                ),
                "phenotype_combinations": collapse_unique(
                    subset[
                        "phenotype_combination"
                    ]
                ),
                "exact_support_patterns": collapse_unique(
                    subset[
                        "exact_support_pattern"
                    ]
                ),
                "lead_snps": collapse_unique(
                    subset[
                        "supporting_robust_lead_snps"
                    ]
                ),
                "minimum_distance_to_lead_snp_bp": int(
                    subset[
                        "minimum_distance_to_lead_snp_bp"
                    ].min()
                ),
                "maximum_position_score": int(
                    subset[
                        "maximum_position_score"
                    ].max()
                ),
                "best_robust_p": float(
                    subset[
                        "best_supporting_robust_lead_p"
                    ].min()
                ),
                "n_candidate_regions": int(
                    subset[
                        "candidate_id"
                    ].nunique()
                ),
                "supporting_step08_locus_ids": collapse_unique(
                    subset[
                        "supporting_step08_locus_ids"
                    ]
                ),
                "supporting_phenotypes": collapse_unique(
                    subset[
                        "supporting_phenotypes"
                    ]
                ),
                "supporting_representations": collapse_unique(
                    subset[
                        "supporting_representations"
                    ]
                ),
            }
        )

    associations = pd.DataFrame(
        rows
    )

    return static.merge(
        associations,
        on="gene_id",
        how="inner",
        validate="one_to_one",
    ).sort_values(
        [
            "maximum_position_score",
            "minimum_distance_to_lead_snp_bp",
            "best_robust_p",
            "gene_id",
        ],
        ascending=[
            False,
            True,
            True,
            True,
        ],
        kind="stable",
    )


# Main

def main() -> None:
    args = parse_args()
    config = load_config()

    if args.max_distance_bp < 0:
        raise ValueError(
            "--max-distance-bp must be >= 0."
        )

    if (
        args.near_distance_bp < 0
        or args.near_distance_bp > args.max_distance_bp
    ):
        raise ValueError(
            "--near-distance-bp must be between 0 and --max-distance-bp."
        )

    model = args.model
    info = MODEL_INFO[
        model
    ]

    locus_dir = (
        resolve_repo_relative(
            info[
                "default_locus_dir"
            ]
        )
        if args.locus_dir is None
        else resolve_repo_relative(
            args.locus_dir
        )
    )

    overlap_dir = (
        resolve_repo_relative(
            info[
                "default_overlap_dir"
            ]
        )
        if args.overlap_dir is None
        else resolve_repo_relative(
            args.overlap_dir
        )
    )

    output_dir = ensure_dir(
        (
            resolve_repo_relative(
                info[
                    "default_candidate_dir"
                ]
            )
            if args.output_dir is None
            else resolve_repo_relative(
                args.output_dir
            )
        )
    )

    gff3_file = require_file(
        (
            resolve_repo_relative(
                args.gff3
            )
            if args.gff3 is not None
            else resolve_config_path_or_default(
                config,
                "paths.annotation_gff3",
                DEFAULT_GFF3,
            )
        ),
        label="Morex v3 PGSB GFF3",
    )

    loci_file = require_file(
        locus_dir
        / "all_loci.csv",
        label="Step-08 all loci",
    )

    candidate_file = require_file(
        overlap_dir
        / "candidate_regions_all.csv",
        label="Step-09 robust candidate regions",
    )

    component_file = require_file(
        overlap_dir
        / "comparison_region_components_all.csv",
        label="Step-09 comparison components",
    )

    print_step_header(
        f"STEP 11A — POSITIONAL CANDIDATE GENES ({info['label']})"
    )

    print_path(
        "Step-08 loci:",
        loci_file,
    )

    print_path(
        "Step-09 candidates:",
        candidate_file,
    )

    print_path(
        "Step-09 components:",
        component_file,
    )

    print_path(
        "Morex v3 GFF3:",
        gff3_file,
    )

    print_path(
        "Output directory:",
        output_dir,
    )

    print(
        f"Maximum distance:          {args.max_distance_bp:,} bp"
    )

    print(
        f"Near distance:             {args.near_distance_bp:,} bp"
    )

    print(
        "Gene confidence:           high only"
    )

    print(
        "Selection rule:             high-confidence genes <=50 kb from robust lead SNP"
    )

    print(
        "Full Step-08/09 intervals:   NOT used for gene inclusion"
    )

    loci = load_step08_loci(
        loci_file,
        model=model,
    )

    candidates = pd.read_csv(
        candidate_file,
        low_memory=False,
    )

    components = pd.read_csv(
        component_file,
        low_memory=False,
    )

    if candidates.empty:
        raise ValueError(
            "Step-09 candidate_regions_all.csv is empty."
        )

    membership, candidate_id_column = (
        recover_candidate_membership(
            candidates=candidates,
            components=components,
            loci=loci,
        )
    )

    candidate_metadata = build_candidate_metadata(
        membership,
        candidates,
        candidate_id_column,
    )

    genes = read_gff3(
        gff3_file
    )

    n_all_genes = int(
        genes[
            "gene_id"
        ].nunique()
    )

    n_high_confidence = int(
        genes[
            "gene_confidence"
        ].map(
            is_high_confidence
        ).sum()
    )

    robust_leads = build_robust_leads(
        membership,
        candidate_metadata,
    )

    long_matches = select_gene_lead_matches(
        robust_leads=robust_leads,
        genes=genes,
        near_distance_bp=args.near_distance_bp,
        max_distance_bp=args.max_distance_bp,
    )

    if long_matches.empty:
        raise ValueError(
            "No high-confidence genes were found within 50 kb of the "
            "robust Step-08 lead SNPs."
        )

    primary = collapse_candidate_gene_matches(
        long_matches,
    )

    unique = make_unique_gene_table(
        primary
    )

    # Outputs

    membership_file = (
        output_dir
        / "candidate_region_locus_membership.csv"
    )

    robust_leads_file = (
        output_dir
        / "robust_lead_snps_used.csv"
    )

    long_file = (
        output_dir
        / "primary_candidate_gene_lead_matches_long.csv"
    )

    primary_file = (
        output_dir
        / "primary_candidate_genes.csv"
    )

    unique_file = (
        output_dir
        / "primary_candidate_genes_unique.csv"
    )

    no_gene_file = (
        output_dir
        / "candidate_regions_without_primary_genes.csv"
    )

    summary_file = (
        output_dir
        / "candidate_gene_summary_by_region.csv"
    )

    qc_file = (
        output_dir
        / "candidate_gene_qc.csv"
    )

    membership.to_csv(
        membership_file,
        index=False,
    )

    robust_leads.to_csv(
        robust_leads_file,
        index=False,
    )

    long_matches.to_csv(
        long_file,
        index=False,
    )

    primary.to_csv(
        primary_file,
        index=False,
    )

    unique.to_csv(
        unique_file,
        index=False,
    )

    # Select intragenic lead-SNP matches (score 3).
    # Filter first: a score-2 marker from the same gene must never be described
    # as an intragenic marker just because its gene also has one score-3 hit.
    score3_long = long_matches.loc[
        pd.to_numeric(long_matches['position_score'], errors='raise').eq(3)
    ].copy()
    if score3_long.empty:
        raise RuntimeError('No score-3 gene/robust-lead-SNP matches')
    for row in score3_long.itertuples(index=False):
        if not (int(row.gene_start_bp) <= int(row.lead_bp) <= int(row.gene_end_bp)):
            raise AssertionError('Score-3 marker falls outside its gene')
    score3_primary = collapse_candidate_gene_matches(score3_long)
    score3_unique = make_unique_gene_table(score3_primary)
    expected_ids = set(unique.loc[unique['maximum_position_score'].eq(3), 'gene_id'])
    if set(score3_unique['gene_id']) != expected_ids:
        raise AssertionError('Score-3 subset disagrees with maximum positional score')
    score3_long.to_csv(output_dir / 'score3_gene_lead_matches_long.csv', index=False)
    score3_unique.to_csv(output_dir / 'score3_candidate_genes_unique.csv', index=False)
    print(f'Score-3 export: {len(score3_unique)} unique genes, '           f'{len(score3_long)} robust gene-lead pairs')

    region_summary = (
        primary.groupby(
            "candidate_id",
            sort=False,
        )
        .agg(
            n_primary_genes=(
                "gene_id",
                "nunique",
            ),
            n_lead_snp_inside_gene=(
                "maximum_position_score",
                lambda values: int(
                    (
                        values
                        == 3
                    ).sum()
                ),
            ),
            n_genes_within_10kb=(
                "maximum_position_score",
                lambda values: int(
                    (
                        values
                        == 2
                    ).sum()
                ),
            ),
            n_genes_10_to_50kb=(
                "maximum_position_score",
                lambda values: int(
                    (
                        values
                        == 1
                    ).sum()
                ),
            ),
        )
        .reset_index()
    )

    summary = candidate_metadata.merge(
        region_summary,
        on="candidate_id",
        how="left",
        validate="one_to_one",
    )

    for column in [
        "n_primary_genes",
        "n_lead_snp_inside_gene",
        "n_genes_within_10kb",
        "n_genes_10_to_50kb",
    ]:
        summary[
            column
        ] = summary[
            column
        ].fillna(
            0
        ).astype(
            int
        )

    summary.to_csv(
        summary_file,
        index=False,
    )

    no_genes = summary.loc[
        summary[
            "n_primary_genes"
        ]
        == 0
    ].copy()

    no_genes.to_csv(
        no_gene_file,
        index=False,
    )

    qc = pd.DataFrame(
        {
            "metric": [
                "step09_robust_candidate_regions",
                "candidate_region_step08_locus_links",
                "unique_step08_loci_used",
                "candidate_robust_lead_rows",
                "unique_robust_lead_snps",
                "morex_v3_gene_records",
                "morex_v3_high_confidence_genes",
                "candidate_gene_lead_matches_long",
                "candidate_region_gene_associations",
                "unique_primary_candidate_genes",
                "candidate_regions_without_primary_gene",
                "maximum_distance_bp",
                "near_distance_bp",
            ],
            "value": [
                int(
                    candidates[
                        candidate_id_column
                    ].nunique()
                ),
                int(
                    len(
                        membership
                    )
                ),
                int(
                    membership[
                        "locus_id"
                    ].nunique()
                ),
                int(
                    len(
                        robust_leads
                    )
                ),
                int(
                    robust_leads[
                        "lead_snp"
                    ].nunique()
                ),
                n_all_genes,
                n_high_confidence,
                int(
                    len(
                        long_matches
                    )
                ),
                int(
                    len(
                        primary
                    )
                ),
                int(
                    unique[
                        "gene_id"
                    ].nunique()
                ),
                int(
                    len(
                        no_genes
                    )
                ),
                int(
                    args.max_distance_bp
                ),
                int(
                    args.near_distance_bp
                ),
            ],
        }
    )

    qc.to_csv(
        qc_file,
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
            "loci",
            "locus_overlap",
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
        "resolved_step11a"
    ] = {
        "model": model,
        "model_label": info[
            "label"
        ],
        "candidate_id_column_in_step09": candidate_id_column,
        "gene_annotation": str(
            gff3_file.relative_to(
                REPO_ROOT
            )
        ),
        "gene_confidence_required": "high",
        "selection_unit": (
            "all unique robust lead SNPs from constituent Step-08 loci"
        ),
        "historical_positional_logic_retained": True,
        "step09_full_component_span_used_for_gene_selection": False,
        "step08_full_locus_interval_used_for_gene_selection": False,
        "maximum_distance_bp_from_robust_lead_snp": int(
            args.max_distance_bp
        ),
        "near_distance_bp": int(
            args.near_distance_bp
        ),
        "position_score": {
            "3": "robust lead SNP lies inside gene",
            "2": (
                f"gene <= {args.near_distance_bp} bp from robust lead SNP"
            ),
            "1": (
                f"gene > {args.near_distance_bp} and <= "
                f"{args.max_distance_bp} bp from robust lead SNP"
            ),
        },
        "functional_or_literature_filter_applied": False,
        "alias_mapping_input": (
            "primary_candidate_genes_unique.csv"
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

    print(
        "\n"
        + "-" * 80
    )

    print(
        "STEP 11A RESULTS"
    )

    print(
        "-" * 80
    )

    print(
        f"Robust candidate regions:          {candidates[candidate_id_column].nunique()}"
    )

    print(
        f"Constituent Step-08 locus links:   {len(membership)}"
    )

    print(
        f"Unique Step-08 loci represented:   {membership['locus_id'].nunique()}"
    )

    print(
        f"Unique robust lead SNPs:           {robust_leads['lead_snp'].nunique()}"
    )

    print(
        f"Candidate × robust lead rows:      {len(robust_leads)}"
    )

    print(
        f"Morex v3 high-confidence genes:    {n_high_confidence}"
    )

    print(
        f"Candidate × gene associations:     {len(primary)}"
    )

    print(
        f"Unique primary candidate genes:    {unique['gene_id'].nunique()}"
    )

    print(
        f"Regions without retained gene:     {len(no_genes)}"
    )

    print(
        "\nPhenotype combination of candidate regions:"
    )

    print(
        candidate_metadata[
            "phenotype_combination"
        ]
        .value_counts(
            dropna=False
        )
        .to_string()
    )

    print(
        "\nPositional support of candidate × gene associations:"
    )

    print(
        primary[
            "maximum_position_score"
        ]
        .value_counts()
        .sort_index(
            ascending=False
        )
        .rename(
            index={
                3: "lead SNP inside gene",
                2: "gene within 10 kb of lead",
                1: "gene 10–50 kb from lead",
            }
        )
        .to_string()
    )

    log_file = (
        output_dir
        / "11_select_candidate_genes.log"
    )

    log_file.write_text(
        (
            f"STEP 11A — POSITIONAL CANDIDATE GENES ({info['label']})\n\n"
            + qc.to_string(
                index=False
            )
            + "\n\nPhenotype combination of candidate regions\n"
            + candidate_metadata[
                "phenotype_combination"
            ]
            .value_counts(
                dropna=False
            )
            .to_string()
            + "\n\nPositional support\n"
            + primary[
                "maximum_position_score"
            ]
            .value_counts()
            .sort_index(
                ascending=False
            )
            .to_string()
            + "\n"
        ),
        encoding="utf-8",
    )

    print(
        "\nRetained outputs:"
    )

    for path in [
        membership_file,
        robust_leads_file,
        long_file,
        primary_file,
        unique_file,
        no_gene_file,
        summary_file,
        qc_file,
        parameters_file,
        log_file,
    ]:
        print(
            f"  {path}"
        )

    print(
        "\nNEXT INPUT FOR ALIAS MAPPING:"
    )

    print(
        f"  {unique_file}"
    )

    print(
        "\nPASS: high-confidence positional candidate genes selected using "
        f"the {args.max_distance_bp:,} bp distance threshold around robust lead SNPs."
    )


if __name__ == "__main__":
    main()
