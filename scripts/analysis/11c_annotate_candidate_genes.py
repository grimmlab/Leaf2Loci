#!/usr/bin/env python3
"""Apply the curated functional-annotation rulebook to positional genes.

Inputs: Step 11b alias table and curated gene rulebook workbook.
Outputs: results/11_candidate_genes/functional_annotation/.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
import sys
from pathlib import Path
from typing import Any, Iterable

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
    load_config,
    print_path,
    print_step_header,
    require_file,
    write_parameter_snapshot,
)


KEYWORD_SHEET = "Keyword master"
RULE_SHEET = "Matching rules"
EXACT_MAPPING_SHEET = "Exact gene mapping"

DEFAULT_INPUT = (
    "results/11_candidate_genes/aliases/"
    "primary_candidate_genes_with_aliases.csv"
)

DEFAULT_OUTPUT_DIR = (
    "results/11_candidate_genes/functional_annotation"
)

DEFAULT_WORKBOOK_CANDIDATES = [
    "data/annotation/Leaf2Loci_Ramularia_Rulebook.xlsx",
]

ANNOTATION_COLUMNS = [
    "gene_function",
    "descriptions",
    "description",
    "gene_name",
    "ontology_terms",
]

IDENTIFIER_COLUMNS = [
    "gene_id",
    "high_confidence_aliases",
    "matched_literature_identifiers",
    "all_aliases",
    "aliases",
    "legacy_gene_ids",
]


# Path / generic helpers

def resolve_repo_relative(
    value: str,
) -> Path:
    path = Path(
        str(
            value
        )
    )

    if path.is_absolute():
        raise ValueError(
            "Expected repository-relative path, observed absolute path: "
            f"{path}"
        )

    return configured_path(path)


def resolve_default_workbook() -> Path:
    """Use the canonical Leaf2Loci Ramularia rulebook."""
    return resolve_repo_relative(
        "data/annotation/Leaf2Loci_Ramularia_Rulebook.xlsx"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-file",
        default=DEFAULT_INPUT,
        help="Repository-relative alias-enriched candidate-gene CSV.",
    )

    parser.add_argument(
        "--keyword-file",
        default=None,
        help=(
            "Repository-relative curated Ramularia workbook. "
            "If omitted, the script detects the conventional filename."
        ),
    )

    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="Repository-relative output directory.",
    )

    return parser.parse_args()


def read_table(
    path: Path,
    sheet_name: str | int = 0,
) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"File not found: {path}"
        )

    suffix = path.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(
            path,
            dtype=str,
            keep_default_na=False,
        )

    if suffix in {
        ".tsv",
        ".txt",
    }:
        try:
            frame = pd.read_csv(
                path,
                sep="\t",
                dtype=str,
                keep_default_na=False,
            )

            if frame.shape[
                1
            ] > 1:
                return frame

        except pd.errors.ParserError:
            pass

        return pd.read_csv(
            path,
            dtype=str,
            keep_default_na=False,
        )

    if suffix in {
        ".xlsx",
        ".xls",
    }:
        return pd.read_excel(
            path,
            sheet_name=sheet_name,
            dtype=str,
            keep_default_na=False,
        )

    raise ValueError(
        f"Unsupported input type: {suffix}"
    )


def split_values(
    value: object,
) -> list[str]:
    if value is None:
        return []

    return [
        item.strip()
        for item in re.split(
            r"[;,|]",
            str(
                value
            ),
        )
        if item.strip()
    ]


def normalize_identifier(
    value: object,
) -> str:
    return str(
        value
    ).strip().upper()


def normalized_identifier_set(
    row: pd.Series,
    columns: list[str],
) -> set[str]:
    identifiers: set[str] = set()

    for column in columns:
        for value in split_values(
            row.get(
                column,
                "",
            )
        ):
            normalized = normalize_identifier(
                value
            )

            if normalized:
                identifiers.add(
                    normalized
                )

    return identifiers


def normalized_domain_set(
    value: object,
) -> set[str]:
    return {
        normalize_identifier(
            item
        )
        for item in split_values(
            value
        )
        if str(
            item
        ).strip()
    }


def collapse_unique(
    values: Iterable[object],
) -> str:
    return ";".join(
        sorted(
            {
                str(
                    value
                ).strip()
                for value in values
                if str(
                    value
                ).strip()
            }
        )
    )


def join_nonempty(
    row: pd.Series,
    columns: list[str],
) -> str:
    return " | ".join(
        str(
            row.get(
                column,
                "",
            )
        ).strip()
        for column in columns
        if str(
            row.get(
                column,
                "",
            )
        ).strip()
    )


def split_candidate_ids(
    value: object,
) -> list[str]:
    return [
        item.strip()
        for item in str(
            value
        ).split(
            ";"
        )
        if item.strip()
    ]


def available_columns(
    frame: pd.DataFrame,
    preferred: list[str],
) -> list[str]:
    return [
        column
        for column in preferred
        if column in frame.columns
    ]


# Curated workbook loading

def load_keyword_metadata(
    workbook_path: Path,
) -> dict[str, dict[str, str]]:
    frame = read_table(
        workbook_path,
        sheet_name=KEYWORD_SHEET,
    )

    required = {
        "Keyword / gene family",
        "RLS role classification",
        "Evidence basis",
        "Evidence grade",
        "Use as positive keyword?",
        "Source codes",
    }

    missing = required - set(
        frame.columns
    )

    if missing:
        raise ValueError(
            f'"{KEYWORD_SHEET}" is missing: {sorted(missing)}'
        )

    metadata: dict[
        str,
        dict[str, str],
    ] = {}

    for _, row in frame.iterrows():
        keyword = str(
            row[
                "Keyword / gene family"
            ]
        ).strip()

        if not keyword:
            continue

        metadata[
            keyword
        ] = {
            "rcc_role_classification": str(
                row[
                    "RLS role classification"
                ]
            ).strip(),
            "evidence_basis": str(
                row[
                    "Evidence basis"
                ]
            ).strip(),
            "evidence_grade": str(
                row[
                    "Evidence grade"
                ]
            ).strip(),
            "use_as_positive_keyword": str(
                row[
                    "Use as positive keyword?"
                ]
            ).strip(),
            "keyword_source_codes": str(
                row[
                    "Source codes"
                ]
            ).strip(),
            "keyword_critical_notes": str(
                row.get(
                    "Critical notes",
                    "",
                )
            ).strip(),
        }

    if not metadata:
        raise ValueError(
            "No keyword metadata were loaded."
        )

    return metadata


def load_rules(
    workbook_path: Path,
    keyword_metadata: dict[
        str,
        dict[str, str],
    ],
) -> list[dict]:
    frame = read_table(
        workbook_path,
        sheet_name=RULE_SHEET,
    )

    required = {
        "Keyword / gene family",
        "Rule type",
        "Target field",
        "Pattern or identifier",
        "Exclusion regex",
    }

    missing = required - set(
        frame.columns
    )

    if missing:
        raise ValueError(
            f'"{RULE_SHEET}" is missing: {sorted(missing)}'
        )

    rules: list[
        dict
    ] = []

    for row_number, (
        _,
        row,
    ) in enumerate(
        frame.iterrows(),
        start=2,
    ):
        keyword = str(
            row[
                "Keyword / gene family"
            ]
        ).strip()

        rule_type = str(
            row[
                "Rule type"
            ]
        ).strip().lower()

        target_field = str(
            row[
                "Target field"
            ]
        ).strip()

        pattern_text = str(
            row[
                "Pattern or identifier"
            ]
        ).strip()

        exclusion_text = str(
            row[
                "Exclusion regex"
            ]
        ).strip()

        if (
            not keyword
            or not pattern_text
        ):
            continue

        if keyword not in keyword_metadata:
            raise ValueError(
                f'Rule row {row_number} refers to unknown keyword: '
                f'"{keyword}"'
            )

        if rule_type not in {
            "regex",
            "pfam_exact",
            "interpro_exact",
        }:
            raise ValueError(
                f"Unsupported rule type at row {row_number}: "
                f"{rule_type}"
            )

        compiled_pattern = None
        compiled_exclusion = None

        if rule_type == "regex":
            try:
                compiled_pattern = re.compile(
                    pattern_text,
                    flags=re.IGNORECASE,
                )

            except re.error as error:
                raise ValueError(
                    f"Invalid regex at rule row {row_number}: {error}"
                ) from error

            if exclusion_text:
                try:
                    compiled_exclusion = re.compile(
                        exclusion_text,
                        flags=re.IGNORECASE,
                    )

                except re.error as error:
                    raise ValueError(
                        f"Invalid exclusion regex at rule row "
                        f"{row_number}: {error}"
                    ) from error

        rules.append(
            {
                "rule_id": f"RULE_{row_number:04d}",
                "keyword": keyword,
                "rule_type": rule_type,
                "target_field": target_field,
                "pattern_text": pattern_text,
                "pattern": compiled_pattern,
                "exclusion_text": exclusion_text,
                "exclusion": compiled_exclusion,
                "match_confidence": str(
                    row.get(
                        "Match confidence",
                        "",
                    )
                ).strip(),
                "reason": str(
                    row.get(
                        "Reason",
                        "",
                    )
                ).strip(),
            }
        )

    if not rules:
        raise ValueError(
            "No matching rules were loaded."
        )

    return rules


def load_exact_mapping(
    workbook_path: Path,
    keyword_metadata: dict[
        str,
        dict[str, str],
    ],
) -> tuple[
    dict[str, set[str]],
    pd.DataFrame,
]:
    frame = read_table(
        workbook_path,
        sheet_name=EXACT_MAPPING_SHEET,
    )

    required = {
        "Barley gene ID as reported",
        "Keyword / gene family",
        "Source code",
    }

    missing = required - set(
        frame.columns
    )

    if missing:
        raise ValueError(
            f'"{EXACT_MAPPING_SHEET}" is missing: '
            f"{sorted(missing)}"
        )

    mapping: dict[
        str,
        set[str],
    ] = defaultdict(
        set
    )

    for row_number, (
        _,
        row,
    ) in enumerate(
        frame.iterrows(),
        start=2,
    ):
        identifier = normalize_identifier(
            row[
                "Barley gene ID as reported"
            ]
        )

        keyword = str(
            row[
                "Keyword / gene family"
            ]
        ).strip()

        if not identifier:
            continue

        if keyword not in keyword_metadata:
            raise ValueError(
                f'Exact mapping row {row_number} refers to unknown '
                f'keyword: "{keyword}"'
            )

        mapping[
            identifier
        ].add(
            keyword
        )

    return (
        dict(
            mapping
        ),
        frame,
    )


# Matching

def match_rule(
    row: pd.Series,
    rule: dict,
    annotation_text: str,
    pfam_ids: set[str],
    interpro_ids: set[str],
) -> tuple[
    bool,
    str,
]:
    rule_type = rule[
        "rule_type"
    ]

    if rule_type == "regex":
        target_field = rule[
            "target_field"
        ]

        if target_field == "annotation":
            target_text = annotation_text
        else:
            target_text = str(
                row.get(
                    target_field,
                    "",
                )
            )

        if (
            rule[
                "exclusion"
            ] is not None
            and rule[
                "exclusion"
            ].search(
                target_text
            )
        ):
            return (
                False,
                "",
            )

        match = rule[
            "pattern"
        ].search(
            target_text
        )

        if not match:
            return (
                False,
                "",
            )

        return (
            True,
            match.group(
                0
            ),
        )

    identifier = normalize_identifier(
        rule[
            "pattern_text"
        ]
    )

    if rule_type == "pfam_exact":
        return (
            identifier in pfam_ids,
            (
                identifier
                if identifier in pfam_ids
                else ""
            ),
        )

    if rule_type == "interpro_exact":
        return (
            identifier in interpro_ids,
            (
                identifier
                if identifier in interpro_ids
                else ""
            ),
        )

    return (
        False,
        "",
    )


def make_match_record(
    row: pd.Series,
    keyword: str,
    metadata: dict[str, str],
    method: str,
    matched_rule_ids: str,
    matched_rule_types: str,
    matched_values: str,
    match_confidence: str,
    match_reasons: str,
) -> dict:
    return {
        "gene_id": row[
            "gene_id"
        ],
        "gene_function": row[
            "gene_function"
        ],
        "candidate_ids": row[
            "candidate_ids"
        ],
        "phenotype_combination": row[
            "phenotype_combination"
        ],
        "literature_keyword": keyword,
        "rcc_role_classification": metadata.get(
            "rcc_role_classification",
            "",
        ),
        "evidence_grade": metadata.get(
            "evidence_grade",
            "",
        ),
        "use_as_positive_keyword": metadata.get(
            "use_as_positive_keyword",
            "",
        ),
        "keyword_source_codes": metadata.get(
            "keyword_source_codes",
            "",
        ),
        "keyword_evidence_basis": metadata.get(
            "evidence_basis",
            "",
        ),
        "keyword_critical_notes": metadata.get(
            "keyword_critical_notes",
            "",
        ),
        "keyword_match_method": method,
        "matched_rule_ids": matched_rule_ids,
        "matched_rule_types": matched_rule_types,
        "matched_values": matched_values,
        "match_confidence": match_confidence,
        "match_reasons": match_reasons,
        "supported_any": False,
        "supporting_studies": "",
    }


def annotate_genes(
    frame: pd.DataFrame,
    keyword_metadata: dict[
        str,
        dict[str, str],
    ],
    rules: list[dict],
    exact_mapping: dict[
        str,
        set[str],
    ],
    annotation_columns: list[str],
    identifier_columns: list[str],
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
]:
    annotated = frame.copy()

    all_records: list[
        dict
    ] = []

    gene_level_keyword_strings: list[
        str
    ] = []

    gene_level_methods: list[
        str
    ] = []

    gene_level_sources: list[
        str
    ] = []

    gene_level_roles: list[
        str
    ] = []

    gene_level_grades: list[
        str
    ] = []

    gene_level_counts: list[
        int
    ] = []

    for _, row in annotated.iterrows():
        annotation_text = join_nonempty(
            row,
            annotation_columns,
        )

        identifiers = normalized_identifier_set(
            row,
            identifier_columns,
        )

        pfam_ids = normalized_domain_set(
            row.get(
                "pfam_domains",
                "",
            )
        )

        interpro_ids = normalized_domain_set(
            row.get(
                "interpro_ids",
                "",
            )
        )

        evidence_by_keyword: dict[
            str,
            list[dict],
        ] = defaultdict(
            list
        )

        # 1. Exact current/legacy identifier evidence.
        for identifier in identifiers:
            for keyword in exact_mapping.get(
                identifier,
                set(),
            ):
                evidence_by_keyword[
                    keyword
                ].append(
                    {
                        "method": "exact_identifier",
                        "rule_id": f"EXACT:{identifier}",
                        "rule_type": "exact_identifier",
                        "matched_value": identifier,
                        "match_confidence": "high",
                        "reason": (
                            "Candidate current/legacy identifier matches an "
                            "explicitly mapped literature gene."
                        ),
                    }
                )

        # 2-4. Curated annotation regex / Pfam / InterPro rules.
        for rule in rules:
            matched, matched_value = match_rule(
                row=row,
                rule=rule,
                annotation_text=annotation_text,
                pfam_ids=pfam_ids,
                interpro_ids=interpro_ids,
            )

            if not matched:
                continue

            evidence_by_keyword[
                rule[
                    "keyword"
                ]
            ].append(
                {
                    "method": (
                        "annotation_regex"
                        if rule[
                            "rule_type"
                        ] == "regex"
                        else rule[
                            "rule_type"
                        ]
                    ),
                    "rule_id": rule[
                        "rule_id"
                    ],
                    "rule_type": rule[
                        "rule_type"
                    ],
                    "matched_value": matched_value,
                    "match_confidence": rule[
                        "match_confidence"
                    ],
                    "reason": rule[
                        "reason"
                    ],
                }
            )

        if not evidence_by_keyword:
            all_records.append(
                make_match_record(
                    row=row,
                    keyword="Other_or_unclassified",
                    metadata={},
                    method="no_keyword_match",
                    matched_rule_ids="",
                    matched_rule_types="",
                    matched_values="",
                    match_confidence="",
                    match_reasons="",
                )
            )

            gene_level_keyword_strings.append(
                "Other_or_unclassified"
            )

            gene_level_methods.append(
                "no_keyword_match"
            )

            gene_level_sources.append(
                ""
            )

            gene_level_roles.append(
                ""
            )

            gene_level_grades.append(
                ""
            )

            gene_level_counts.append(
                0
            )

            continue

        keywords = sorted(
            evidence_by_keyword
        )

        methods_for_gene: list[
            str
        ] = []

        source_codes_for_gene: list[
            str
        ] = []

        roles_for_gene: list[
            str
        ] = []

        grades_for_gene: list[
            str
        ] = []

        for keyword in keywords:
            evidence_items = evidence_by_keyword[
                keyword
            ]

            metadata = keyword_metadata[
                keyword
            ]

            methods = collapse_unique(
                item[
                    "method"
                ]
                for item in evidence_items
            )

            rule_ids = collapse_unique(
                item[
                    "rule_id"
                ]
                for item in evidence_items
            )

            rule_types = collapse_unique(
                item[
                    "rule_type"
                ]
                for item in evidence_items
            )

            matched_values = collapse_unique(
                item[
                    "matched_value"
                ]
                for item in evidence_items
            )

            confidences = collapse_unique(
                item[
                    "match_confidence"
                ]
                for item in evidence_items
            )

            reasons = collapse_unique(
                item[
                    "reason"
                ]
                for item in evidence_items
            )

            all_records.append(
                make_match_record(
                    row=row,
                    keyword=keyword,
                    metadata=metadata,
                    method=methods,
                    matched_rule_ids=rule_ids,
                    matched_rule_types=rule_types,
                    matched_values=matched_values,
                    match_confidence=confidences,
                    match_reasons=reasons,
                )
            )

            methods_for_gene.append(
                methods
            )

            source_codes_for_gene.extend(
                split_values(
                    metadata[
                        "keyword_source_codes"
                    ]
                )
            )

            roles_for_gene.append(
                metadata[
                    "rcc_role_classification"
                ]
            )

            grades_for_gene.append(
                metadata[
                    "evidence_grade"
                ]
            )

        gene_level_keyword_strings.append(
            ";".join(
                keywords
            )
        )

        gene_level_methods.append(
            collapse_unique(
                methods_for_gene
            )
        )

        gene_level_sources.append(
            collapse_unique(
                source_codes_for_gene
            )
        )

        gene_level_roles.append(
            collapse_unique(
                roles_for_gene
            )
        )

        gene_level_grades.append(
            collapse_unique(
                grades_for_gene
            )
        )

        gene_level_counts.append(
            len(
                keywords
            )
        )

    annotated[
        "ramularia_keywords"
    ] = gene_level_keyword_strings

    annotated[
        "ramularia_keyword_match_methods"
    ] = gene_level_methods

    annotated[
        "ramularia_keyword_source_codes"
    ] = gene_level_sources

    annotated[
        "ramularia_keyword_roles"
    ] = gene_level_roles

    annotated[
        "ramularia_keyword_evidence_grades"
    ] = gene_level_grades

    annotated[
        "n_ramularia_keyword_matches"
    ] = gene_level_counts

    annotated[
        "has_ramularia_keyword_match"
    ] = (
        annotated[
            "n_ramularia_keyword_matches"
        ]
        > 0
    )

    return (
        annotated,
        pd.DataFrame(
            all_records
        ),
    )


# Long / summary tables

def build_locus_long(
    gene_long: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[
        dict
    ] = []

    for _, row in gene_long.iterrows():
        candidate_ids = split_candidate_ids(
            row[
                "candidate_ids"
            ]
        )

        if not candidate_ids:
            candidate_ids = [
                "NO_CANDIDATE_ID",
            ]

        for candidate_id in candidate_ids:
            rows.append(
                {
                    "candidate_id": candidate_id,
                    "phenotype_combination": row[
                        "phenotype_combination"
                    ],
                    "literature_keyword": row[
                        "literature_keyword"
                    ],
                    "rcc_role_classification": row[
                        "rcc_role_classification"
                    ],
                    "evidence_grade": row[
                        "evidence_grade"
                    ],
                    "use_as_positive_keyword": row[
                        "use_as_positive_keyword"
                    ],
                    "keyword_source_codes": row[
                        "keyword_source_codes"
                    ],
                    "gene_id": row[
                        "gene_id"
                    ],
                    "keyword_match_method": row[
                        "keyword_match_method"
                    ],
                    "matched_values": row[
                        "matched_values"
                    ],
                    "supported_any": row[
                        "supported_any"
                    ],
                }
            )

    locus = pd.DataFrame(
        rows
    )

    return (
        locus.groupby(
            [
                "candidate_id",
                "phenotype_combination",
                "literature_keyword",
                "rcc_role_classification",
                "evidence_grade",
                "use_as_positive_keyword",
                "keyword_source_codes",
            ],
            dropna=False,
        )
        .agg(
            n_matching_genes=(
                "gene_id",
                "nunique",
            ),
            matching_gene_ids=(
                "gene_id",
                collapse_unique,
            ),
            keyword_match_methods=(
                "keyword_match_method",
                collapse_unique,
            ),
            matched_values=(
                "matched_values",
                collapse_unique,
            ),
            any_direct_literature_supported=(
                "supported_any",
                "max",
            ),
        )
        .reset_index()
    )


def make_summary(
    long_frame: pd.DataFrame,
    level: str,
) -> pd.DataFrame:
    if level == "gene":
        id_column = "gene_id"
        count_column = "n_genes"
        total_column = "n_total_genes"
        fraction_column = "fraction_of_genes"

    elif level == "locus":
        id_column = "candidate_id"
        count_column = "n_loci"
        total_column = "n_total_loci"
        fraction_column = "fraction_of_loci"

    else:
        raise ValueError(
            "level must be gene or locus"
        )

    group_columns = [
        "phenotype_combination",
        "literature_keyword",
        "rcc_role_classification",
        "evidence_grade",
        "use_as_positive_keyword",
        "keyword_source_codes",
    ]

    counts = (
        long_frame.groupby(
            group_columns,
            dropna=False,
        )[
            id_column
        ]
        .nunique()
        .rename(
            count_column
        )
        .reset_index()
    )

    totals = (
        long_frame.groupby(
            "phenotype_combination"
        )[
            id_column
        ]
        .nunique()
        .rename(
            total_column
        )
        .reset_index()
    )

    summary = counts.merge(
        totals,
        on="phenotype_combination",
        how="left",
    )

    summary[
        fraction_column
    ] = (
        summary[
            count_column
        ]
        / summary[
            total_column
        ]
    )

    return summary.sort_values(
        [
            "phenotype_combination",
            count_column,
            "literature_keyword",
        ],
        ascending=[
            True,
            False,
            True,
        ],
    )


def make_rule_usage(
    gene_long: pd.DataFrame,
) -> pd.DataFrame:
    records: list[
        dict
    ] = []

    real = gene_long.loc[
        gene_long[
            "literature_keyword"
        ]
        != "Other_or_unclassified"
    ]

    for _, row in real.iterrows():
        rule_ids = split_values(
            row[
                "matched_rule_ids"
            ]
        )

        rule_types = split_values(
            row[
                "matched_rule_types"
            ]
        )

        if not rule_ids:
            rule_ids = [
                "UNSPECIFIED",
            ]

        for rule_id in rule_ids:
            records.append(
                {
                    "rule_id": rule_id,
                    "literature_keyword": row[
                        "literature_keyword"
                    ],
                    "gene_id": row[
                        "gene_id"
                    ],
                    "phenotype_combination": row[
                        "phenotype_combination"
                    ],
                    "rule_types": ";".join(
                        rule_types
                    ),
                }
            )

    if not records:
        return pd.DataFrame(
            columns=[
                "rule_id",
                "literature_keyword",
                "n_genes",
                "gene_ids",
                "phenotype_combinations",
                "rule_types",
            ]
        )

    return (
        pd.DataFrame(
            records
        )
        .groupby(
            [
                "rule_id",
                "literature_keyword",
            ]
        )
        .agg(
            n_genes=(
                "gene_id",
                "nunique",
            ),
            gene_ids=(
                "gene_id",
                collapse_unique,
            ),
            phenotype_combinations=(
                "phenotype_combination",
                collapse_unique,
            ),
            rule_types=(
                "rule_types",
                collapse_unique,
            ),
        )
        .reset_index()
        .sort_values(
            [
                "n_genes",
                "literature_keyword",
            ],
            ascending=[
                False,
                True,
            ],
        )
    )


# Main

def main() -> int:
    args = parse_args()
    config = load_config()

    input_file = require_file(
        resolve_repo_relative(
            args.input_file
        ),
        label="Alias-enriched primary candidate genes",
    )

    keyword_file = require_file(
        (
            resolve_repo_relative(
                args.keyword_file
            )
            if args.keyword_file is not None
            else resolve_default_workbook()
        ),
        label="Curated Ramularia keyword workbook",
    )

    output_dir = ensure_dir(
        resolve_repo_relative(
            args.output_dir
        )
    )

    print_step_header(
        "STEP 11C — FUNCTIONAL ANNOTATION OF PRIMARY CANDIDATE GENES"
    )

    print_path(
        "Candidate genes:",
        input_file,
    )

    print_path(
        "Keyword workbook:",
        keyword_file,
    )

    print_path(
        "Output directory:",
        output_dir,
    )

    print(
        "Matching logic:             curated rulebook"
    )

    print(
        "Evidence layers:            exact ID + annotation regex + Pfam + InterPro"
    )

    print(
        "Unmatched genes:            Other_or_unclassified"
    )

    metadata = load_keyword_metadata(
        keyword_file
    )

    rules = load_rules(
        keyword_file,
        metadata,
    )

    exact_mapping, exact_mapping_frame = load_exact_mapping(
        keyword_file,
        metadata,
    )

    frame = read_table(
        input_file
    )

    required = {
        "gene_id",
        "candidate_ids",
    }

    missing = required - set(
        frame.columns
    )

    if missing:
        raise ValueError(
            f"Candidate file is missing: {sorted(missing)}"
        )

    if frame[
        "gene_id"
    ].duplicated().any():
        raise ValueError(
            "Alias-enriched candidate table must contain one row per gene."
        )

    frame = frame.copy()

    # Map the semicolon-separated phenotype combinations to the annotation field.
    if "phenotype_combination" not in frame.columns:
        if "phenotype_combinations" in frame.columns:
            frame[
                "phenotype_combination"
            ] = frame[
                "phenotype_combinations"
            ]
        else:
            frame[
                "phenotype_combination"
            ] = ""

    if "gene_function" not in frame.columns:
        if "descriptions" in frame.columns:
            frame[
                "gene_function"
            ] = frame[
                "descriptions"
            ]

        elif "description" in frame.columns:
            frame[
                "gene_function"
            ] = frame[
                "description"
            ]

        else:
            frame[
                "gene_function"
            ] = ""

    if "supported_any" not in frame.columns:
        frame[
            "supported_any"
        ] = False

    annotation_columns = available_columns(
        frame,
        ANNOTATION_COLUMNS,
    )

    identifier_columns = available_columns(
        frame,
        IDENTIFIER_COLUMNS,
    )

    if not annotation_columns:
        raise ValueError(
            "No annotation columns were found."
        )

    if "gene_id" not in identifier_columns:
        identifier_columns.insert(
            0,
            "gene_id",
        )

    annotated, gene_long = annotate_genes(
        frame=frame,
        keyword_metadata=metadata,
        rules=rules,
        exact_mapping=exact_mapping,
        annotation_columns=annotation_columns,
        identifier_columns=identifier_columns,
    )

    unmatched = annotated.loc[
        ~annotated[
            "has_ramularia_keyword_match"
        ]
    ].copy()

    rule_usage = make_rule_usage(
        gene_long
    )

    keyword_definition_rows = []

    for keyword, values in metadata.items():
        keyword_rules = [
            rule
            for rule in rules
            if rule[
                "keyword"
            ] == keyword
        ]

        keyword_definition_rows.append(
            {
                "literature_keyword": keyword,
                **values,
                "n_matching_rules": len(
                    keyword_rules
                ),
                "matching_rule_ids": ";".join(
                    rule[
                        "rule_id"
                    ]
                    for rule in keyword_rules
                ),
                "exact_mapped_identifiers": collapse_unique(
                    identifier
                    for identifier, keywords
                    in exact_mapping.items()
                    if keyword in keywords
                ),
            }
        )

    keyword_definitions = pd.DataFrame(
        keyword_definition_rows
    )

    annotated_file = (
        output_dir
        / "primary_candidate_genes_annotated.csv"
    )

    gene_long_file = (
        output_dir
        / "candidate_gene_functional_annotation_long.csv"
    )

    unmatched_file = (
        output_dir
        / "unclassified_candidate_genes.csv"
    )

    rule_usage_file = (
        output_dir
        / "functional_annotation_rule_usage.csv"
    )

    keyword_definitions_file = (
        output_dir
        / "keyword_definitions_used.csv"
    )

    exact_mapping_file = (
        output_dir
        / "exact_gene_mapping_used.csv"
    )

    qc_file = (
        output_dir
        / "functional_annotation_qc.csv"
    )

    annotated.to_csv(
        annotated_file,
        index=False,
    )

    gene_long.to_csv(
        gene_long_file,
        index=False,
    )

    unmatched.to_csv(
        unmatched_file,
        index=False,
    )

    rule_usage.to_csv(
        rule_usage_file,
        index=False,
    )

    keyword_definitions.to_csv(
        keyword_definitions_file,
        index=False,
    )

    exact_mapping_frame.to_csv(
        exact_mapping_file,
        index=False,
    )

    qc = pd.DataFrame(
        {
            "metric": [
                "input_primary_candidate_genes",
                "genes_with_at_least_one_ramularia_theme",
                "genes_without_ramularia_theme",
                "keyword_definitions",
                "matching_rules",
                "exact_mapped_identifiers",
            ],
            "value": [
                int(
                    annotated[
                        "gene_id"
                    ].nunique()
                ),
                int(
                    annotated[
                        "has_ramularia_keyword_match"
                    ].sum()
                ),
                int(
                    (
                        ~annotated[
                            "has_ramularia_keyword_match"
                        ]
                    ).sum()
                ),
                int(
                    len(
                        metadata
                    )
                ),
                int(
                    len(
                        rules
                    )
                ),
                int(
                    len(
                        exact_mapping
                    )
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
        "resolved_step11c"
    ] = {
        "input": str(
            input_file.relative_to(
                REPO_ROOT
            )
        ),
        "keyword_workbook": str(
            keyword_file.relative_to(
                REPO_ROOT
            )
        ),
        "required_sheets": [
            KEYWORD_SHEET,
            RULE_SHEET,
            EXACT_MAPPING_SHEET,
        ],
        "historical_functional_annotation_logic_retained": True,
        "evidence_layers": [
            "exact current/legacy gene identifiers",
            "curated annotation regex rules",
            "exact Pfam identifiers",
            "exact InterPro identifiers",
        ],
        "multiple_keyword_matches_per_gene_allowed": True,
        "unmatched_class": "Other_or_unclassified",
        "n_input_genes": int(
            annotated[
                "gene_id"
            ].nunique()
        ),
        "n_keyword_definitions": int(
            len(
                metadata
            )
        ),
        "n_matching_rules": int(
            len(
                rules
            )
        ),
        "n_exact_mapped_identifiers": int(
            len(
                exact_mapping
            )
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

    log_file = (
        output_dir
        / "11c_annotate_candidate_genes.log"
    )

    log_file.write_text(
        (
            "STEP 11C — FUNCTIONAL ANNOTATION OF PRIMARY CANDIDATE GENES\n\n"
            + qc.to_string(
                index=False
            )
            + "\n\nAnnotation evidence layers:\n"
            "exact identifiers + curated regex + Pfam + InterPro\n"
        ),
        encoding="utf-8",
    )

    print(
        "\n"
        + "-" * 80
    )

    print(
        "STEP 11C RESULTS"
    )

    print(
        "-" * 80
    )

    print(
        f"Primary candidate genes:                 "
        f"{annotated['gene_id'].nunique()}"
    )

    print(
        "Genes with >=1 curated Ramularia theme: "
        f"{int(annotated['has_ramularia_keyword_match'].sum())}"
    )

    print(
        f"Other_or_unclassified genes:             {len(unmatched)}"
    )

    print(
        f"Keyword definitions:                     {len(metadata)}"
    )

    print(
        f"Matching rules:                          {len(rules)}"
    )

    print(
        f"Exact mapped identifiers:                {len(exact_mapping)}"
    )

    print(
        "\nRetained outputs:"
    )

    for path in [
        annotated_file,
        gene_long_file,
        unmatched_file,
        rule_usage_file,
        keyword_definitions_file,
        exact_mapping_file,
        qc_file,
        parameters_file,
        log_file,
    ]:
        print(
            f"  {path}"
        )

    print(
        "\nNEXT INPUT FOR DIRECT LITERATURE SUPPORT:"
    )

    print(
        f"  {annotated_file}"
    )

    print(
        "\nPASS: all primary candidate genes were processed using the "
        "curated functional annotation rules."
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
