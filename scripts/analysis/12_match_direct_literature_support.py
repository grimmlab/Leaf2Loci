#!/usr/bin/env python3
"""Identify exact gene matches in curated Ramularia literature resources.

Inputs: Steps 11b–11c and one curated literature identifier workbook.
Outputs: results/12_literature_support/ (literature evidence tables).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd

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

DEFAULT_LITERATURE_FILE = "data/literature/Leaf2Loci_Literature_Identifiers.xlsx"
DEFAULT_ALIAS_FILE = (
    "results/11_candidate_genes/aliases/"
    "primary_candidate_gene_aliases_high_confidence_long.csv"
)
DEFAULT_CANDIDATE_FILE = (
    "results/11_candidate_genes/functional_annotation/"
    "primary_candidate_genes_annotated.csv"
)
DEFAULT_OUTPUT_DIR = "results/12_literature_support"


@dataclass(frozen=True)
class LiteratureSource:
    study: str
    file_name: str
    sheets: Sequence[str] | str
    evidence_type: str
    priority: str


# Literature sources and evidence categories
SOURCES: tuple[LiteratureSource, ...] = (
    LiteratureSource(
        "Lemcke_2021",
        "Lemcke,2021,02.3_Supplement_Table03.xlsx",
        ("HIGH regulated during Rcc",),
        "highly_regulated_during_Rcc",
        "primary",
    ),
    LiteratureSource(
        "Lemcke_2021",
        "Lemcke,2021,MainTable2,candidate_molecular_markers.xlsx",
        "ALL",
        "main_table_2_or_author_candidate_marker",
        "primary",
    ),
    LiteratureSource(
        "Lemcke_2024",
        "Lemcke,2024.xlsx",
        ("ST_2",),
        "significant_transcript_or_protein_change",
        "primary",
    ),
    LiteratureSource(
        "Lemcke_2024",
        "Lemcke,2024,Table1,putative_susceptibility_markers.xlsx",
        "ALL",
        "putative_susceptibility_marker",
        "primary",
    ),
    LiteratureSource(
        "Sjokvist_2019",
        "Sjokvist,2019,ST3.xlsx",
        "ALL",
        "senescence_gene_regulated_during_Rcc",
        "primary",
    ),
    LiteratureSource(
        "Sjokvist_2019",
        "Sjokvist_S6-S13_labelled_barley_genes.xlsx",
        ("S6", "S7", "S8", "S9", "S10", "S11", "S12", "S13"),
        "labelled_gene_from_supplementary_figures_S6_S13",
        "primary",
    ),
)

OPTIONAL_LOW_SOURCES: tuple[LiteratureSource, ...] = (
    LiteratureSource(
        "Lemcke_2021",
        "Lemcke,2021,02.3_Supplement_Table03.xlsx",
        ("NOT or LOW regulated by Rcc",),
        "not_or_low_regulated_during_Rcc",
        "secondary_negative_context",
    ),
)


# Identifier extraction patterns
MOREX_V3_RE = re.compile(r"HORVU\.MOREX\.r3\.[0-9A-Za-z_.-]+", re.I)
HORVU_V1_RE = re.compile(r"HORVU(?:0|[1-7])Hr1G\d+", re.I)
ACCESSION_RE = re.compile(
    r"\b(?:AK|AJ|AB|AY|AF|DQ|EU|HM|KF|KU|U|X|Z|M|CV)\d+(?:\.\d+)?\b",
    re.I,
)
MLOC_RE = re.compile(r"\bMLOC_\d+\b", re.I)
BART_RE = re.compile(r"\b(?:BART1_0-u\d+|BaRT2v18chr\w+)\b", re.I)
OTHER_ALIAS_RE = re.compile(
    r"\b(?:JLOC1_\d+|Hv_Mx_chr\w+|Morex_chr\w+|chr[1-7]H\w+)\b",
    re.I,
)
TC_RE = re.compile(r"\bTC\d+\b", re.I)
PREFIX_RE = re.compile(r"^(?:prot(?:ein)?|trans(?:cript)?|gene)[_:\-]+", re.I)
VERSION_RE = re.compile(r"^(.*?)(?:\.\d+)$")


def repo_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        raise ValueError(f"Expected repository-relative path: {path}")
    return configured_path(path)


def parse_args() -> argparse.Namespace:
    """Single curated-workbook mode; normal runs need no arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--alias-file", default=DEFAULT_ALIAS_FILE)
    parser.add_argument("--candidate-file", default=DEFAULT_CANDIDATE_FILE)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR,
                        help="Default: results/12_literature_support; override only for validation")
    parser.add_argument(
        "--include-low",
        action="store_true",
        help="Include Lemcke 2021 NOT/LOW evidence as secondary negative context.",
    )
    return parser.parse_args()


def normalize_identifier(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).strip().strip('"\'')
    text = PREFIX_RE.sub("", text)
    return text.rstrip(";,.:)]").upper()


def identifier_keys(identifier: str) -> set[str]:
    norm = normalize_identifier(identifier)
    if not norm:
        return set()
    keys = {norm}
    match = VERSION_RE.match(norm)
    if match and re.search(r"\d", match.group(1)):
        keys.add(match.group(1))
    return keys


def extract_identifiers(value: object) -> list[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []

    found: list[str] = []
    text = str(value)
    for regex in (
        MOREX_V3_RE,
        HORVU_V1_RE,
        ACCESSION_RE,
        MLOC_RE,
        BART_RE,
        OTHER_ALIAS_RE,
        TC_RE,
    ):
        found.extend(regex.findall(text))

    output, seen = [], set()
    for item in found:
        norm = normalize_identifier(item)
        if norm and norm not in seen:
            seen.add(norm)
            output.append(item)
    return output


def infer_molecule_type(
    source: LiteratureSource,
    source_cell_text: str,
    row_text: str,
) -> str:
    _ = row_text
    cell_low = source_cell_text.lower()

    if re.search(r"\bprot(?:ein)?[_:\-]", cell_low):
        return "protein"
    if re.search(r"\btrans(?:cript)?[_:\-]", cell_low):
        return "transcript"
    if source.study in {"Lemcke_2021", "Sjokvist_2019"}:
        return "transcript"
    if (
        source.study == "Lemcke_2024"
        and source.evidence_type == "significant_transcript_or_protein_change"
    ):
        return "unspecified_transcript_or_protein"
    return "gene_level_candidate"


def read_alias_table(path: Path) -> pd.DataFrame:
    aliases = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {
        "gene_id",
        "related_identifier",
        "alias_dataset",
        "alias_confidence",
    }
    missing = required - set(aliases.columns)
    if missing:
        raise ValueError(f"Alias table missing columns: {sorted(missing)}")

    aliases = aliases.loc[
        aliases["alias_confidence"].str.lower().eq("high")
    ].copy()
    aliases["gene_id"] = aliases["gene_id"].astype(str).str.strip()
    aliases["related_identifier"] = (
        aliases["related_identifier"].astype(str).str.strip()
    )
    return aliases.loc[
        aliases["gene_id"].ne("") & aliases["related_identifier"].ne("")
    ].drop_duplicates()


def read_candidate_metadata(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "gene_id" not in frame.columns:
        raise ValueError("Candidate table must contain gene_id.")

    frame["gene_id"] = frame["gene_id"].astype(str).str.strip()
    frame = frame.loc[frame["gene_id"].ne("")].copy()

    def first_nonempty(series: pd.Series) -> str:
        for value in series.astype(str):
            if value.strip():
                return value
        return ""

    aggregations = {
        column: first_nonempty
        for column in frame.columns
        if column != "gene_id"
    }
    return (
        frame.groupby("gene_id", as_index=False, sort=True)
        .agg(aggregations)
    )


def build_alias_lookup(
    aliases: pd.DataFrame,
) -> tuple[
    dict[str, set[str]],
    dict[tuple[str, str], list[dict[str, str]]],
]:
    lookup: dict[str, set[str]] = defaultdict(set)
    details: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)

    for row in aliases.to_dict(orient="records"):
        gene_id = row["gene_id"]
        related = row["related_identifier"]

        for key in identifier_keys(related):
            lookup[key].add(gene_id)
            details[(key, gene_id)].append(row)

        # Include direct matches to current gene IDs.
        for key in identifier_keys(gene_id):
            lookup[key].add(gene_id)
            details[(key, gene_id)].append(
                {
                    **row,
                    "related_identifier": gene_id,
                    "alias_dataset": "Morex_v3_direct",
                }
            )

    return lookup, details


def resolve_sheet_names(
    xls: pd.ExcelFile,
    requested: Sequence[str] | str,
) -> list[str]:
    available = list(xls.sheet_names)
    if requested == "ALL":
        return available

    lower_to_real = {name.casefold(): name for name in available}
    selected = []
    for wanted in requested:
        real = lower_to_real.get(wanted.casefold())
        if real is None:
            print(
                f"WARNING: sheet {wanted!r} not found; available={available}",
                file=sys.stderr,
            )
        else:
            selected.append(real)
    return selected


def make_row_context(row: pd.Series, max_chars: int = 4000) -> str:
    context = {
        str(column): value
        for column, value in row.items()
        if not (pd.isna(value) or str(value).strip() == "")
    }
    text = json.dumps(context, ensure_ascii=False, default=str)
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."


def scan_source(
    source: LiteratureSource,
    input_dir: Path,
    lookup: dict[str, set[str]],
    details: dict[tuple[str, str], list[dict[str, str]]],
) -> tuple[list[dict], list[dict], list[dict]]:
    path = input_dir / source.file_name
    if not path.exists():
        raise FileNotFoundError(f"Missing literature source: {path}")

    xls = pd.ExcelFile(path, engine="openpyxl")
    sheets = resolve_sheet_names(xls, source.sheets)

    if source.sheets != "ALL" and len(sheets) != len(source.sheets):
        raise RuntimeError(
            f"Required sheet missing in {source.file_name}. "
            f"Requested={list(source.sheets)}, resolved={sheets}"
        )

    matched_rows, unmatched_rows, inventory_rows = [], [], []

    for sheet_name in sheets:
        frame = pd.read_excel(
            path,
            sheet_name=sheet_name,
            dtype=object,
            engine="openpyxl",
        )
        frame = frame.dropna(axis=0, how="all").dropna(axis=1, how="all")

        inventory_rows.append(
            {
                "study": source.study,
                "source_file": source.file_name,
                "source_sheet": sheet_name,
                "evidence_type": source.evidence_type,
                "priority": source.priority,
                "n_rows": len(frame),
                "n_columns": len(frame.columns),
                "columns": " | ".join(map(str, frame.columns)),
            }
        )

        for row_number, (_, row) in enumerate(frame.iterrows(), start=2):
            context = make_row_context(row)
            row_text = " | ".join(
                str(v) for v in row.tolist() if not pd.isna(v)
            )

            extracted: list[tuple[str, str]] = []
            for column, value in row.items():
                for identifier in extract_identifiers(value):
                    extracted.append((str(column), identifier))

            seen_in_row: set[tuple[str, str]] = set()

            for source_column, original_identifier in extracted:
                norm = normalize_identifier(original_identifier)
                dedupe_key = (source_column, norm)
                if dedupe_key in seen_in_row:
                    continue
                seen_in_row.add(dedupe_key)

                candidate_genes: set[str] = set()
                matched_keys: set[str] = set()
                for key in identifier_keys(original_identifier):
                    genes = lookup.get(key, set())
                    if genes:
                        candidate_genes.update(genes)
                        matched_keys.add(key)

                base = {
                    "study": source.study,
                    "source_file": source.file_name,
                    "source_sheet": sheet_name,
                    "source_excel_row": row_number,
                    "source_column": source_column,
                    "evidence_type": source.evidence_type,
                    "priority": source.priority,
                    "literature_identifier_original": original_identifier,
                    "literature_identifier_normalized": norm,
                    "molecule_type": infer_molecule_type(
                        source,
                        str(row.get(source_column, "")),
                        row_text,
                    ),
                    "biological_source": (
                        sheet_name
                        if source.evidence_type
                        == "labelled_gene_from_supplementary_figures_S6_S13"
                        else f"{source.study}:{source.evidence_type}:{sheet_name}"
                    ),
                    "source_row_context": context,
                }

                if not candidate_genes:
                    unmatched_rows.append(base)
                    continue

                ambiguous = len(candidate_genes) > 1

                for candidate_gene in sorted(candidate_genes):
                    supporting_aliases: list[dict[str, str]] = []
                    for key in matched_keys:
                        supporting_aliases.extend(
                            details.get((key, candidate_gene), [])
                        )

                    alias_datasets = sorted(
                        {
                            item.get("alias_dataset", "")
                            for item in supporting_aliases
                            if item.get("alias_dataset", "")
                        }
                    )
                    alias_ids = sorted(
                        {
                            item.get("related_identifier", "")
                            for item in supporting_aliases
                            if item.get("related_identifier", "")
                        }
                    )

                    matched_rows.append(
                        {
                            **base,
                            "candidate_gene_id": candidate_gene,
                            "alias_match_ambiguous": ambiguous,
                            "n_candidate_genes_for_identifier": len(candidate_genes),
                            "matched_alias_datasets": "; ".join(alias_datasets),
                            "matched_alias_identifiers": "; ".join(alias_ids),
                        }
                    )

    return matched_rows, unmatched_rows, inventory_rows


# Required identifier and publication provenance fields.
CONSOLIDATED_COLUMNS = (
    "literature_identifier_original",
    "study",
    "publication",
    "publication_doi",
    "original_table",
    "evidence_type",
    "priority",
    "molecule_type",
)

# Valid combinations of study, evidence type, source table/figure and DOI.
# Source locations refer to the original publications.
ORIGINAL_SOURCE_LOCATIONS = {
    ("Lemcke_2021", "highly_regulated_during_Rcc", "primary"):
        ("10.3389/fpls.2021.747661", ("Supplementary Table 03",)),
    ("Lemcke_2021", "not_or_low_regulated_during_Rcc", "secondary_negative_context"):
        ("10.3389/fpls.2021.747661", ("Supplementary Table 03",)),
    ("Lemcke_2021", "main_table_2_or_author_candidate_marker", "primary"):
        ("10.3389/fpls.2021.747661", ("Main Table 2 / author candidate markers",)),
    ("Lemcke_2024", "significant_transcript_or_protein_change", "primary"):
        ("10.3389/fpls.2024.1367271", ("Supplementary Table ST_2",)),
    ("Lemcke_2024", "putative_susceptibility_marker", "primary"):
        ("10.3389/fpls.2024.1367271", ("Main Table 1 / putative susceptibility markers",)),
    ("Sjokvist_2019", "senescence_gene_regulated_during_Rcc", "primary"):
        ("10.1094/MPMI-05-18-0113-R", ("Supplementary Table ST3",)),
    ("Sjokvist_2019", "labelled_gene_from_supplementary_figures_S6_S13", "primary"):
        ("10.1094/MPMI-05-18-0113-R", tuple(
            f"Supplementary Figure S{i}" for i in range(6, 14)
        )),
}


def load_consolidated_identifiers(path: Path) -> pd.DataFrame:
    data = pd.read_excel(
        path, sheet_name="Identifiers", dtype=str, keep_default_na=False,
        engine="openpyxl",
    )
    missing = set(CONSOLIDATED_COLUMNS) - set(data.columns)
    if missing:
        raise ValueError(
            f"Consolidated literature workbook missing columns: {sorted(missing)}"
        )
    if data.empty:
        raise ValueError("Consolidated identifier sheet is empty")
    for column in CONSOLIDATED_COLUMNS:
        data[column] = data[column].astype(str).str.strip()
        if data[column].eq("").any():
            rows = (data.index[data[column].eq("")] + 2).tolist()[:10]
            raise ValueError(f"Missing {column} in Identifiers rows {rows}")

    for index, row in data.iterrows():
        source_key = (row["study"], row["evidence_type"], row["priority"])
        if source_key not in ORIGINAL_SOURCE_LOCATIONS:
            raise ValueError(
                f"Unrecognised study/evidence/priority in Identifiers row {index+2}: "
                f"{source_key}"
            )
        doi, locations = ORIGINAL_SOURCE_LOCATIONS[source_key]
        if row["publication_doi"].casefold() != doi.casefold():
            raise ValueError(
                f"Wrong DOI in Identifiers row {index+2}: "
                f"{row['publication_doi']!r}, expected {doi!r}"
            )
        if row["original_table"] not in locations:
            raise ValueError(
                f"Unrecognised original table/figure in Identifiers row {index+2}: "
                f"{row['original_table']!r}; expected {locations}"
            )
        original = row["literature_identifier_original"]
        if normalize_identifier(original) not in {
            normalize_identifier(i) for i in extract_identifiers(original)
        }:
            raise ValueError(
                f"Unrecognised gene identifier in Identifiers row {index+2}: {original!r}"
            )
    return data


def scan_consolidated_source(
    source: LiteratureSource,
    data: pd.DataFrame,
    lookup: dict[str, set[str]],
    details: dict[tuple[str, str], list[dict[str, str]]],
    consolidated_filename: str,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Match curated identifiers to candidate genes and aliases.

    Publication provenance is identified by DOI and table or figure.
    Source file and row fields refer to the consolidated Identifiers sheet.
    """
    sub = data.loc[
        data["study"].eq(source.study)
        & data["evidence_type"].eq(source.evidence_type)
        & data["priority"].eq(source.priority)
    ]
    if sub.empty:
        raise ValueError(
            f"No curated identifier rows for {source.study}: {source.evidence_type}"
        )

    _, valid_tables = ORIGINAL_SOURCE_LOCATIONS[
        (source.study, source.evidence_type, source.priority)
    ]
    # Figures S6 through S13 must remain distinct evidence sources. For other
    # papers, original_table is the traceable source unit.
    inventory_rows = []
    for table, group in sub.groupby("original_table", sort=False):
        inventory_rows.append({
            "study": source.study,
            "source_file": consolidated_filename,
            "source_sheet": table,  # Original publication table/figure label.
            "evidence_type": source.evidence_type,
            "priority": source.priority,
            "n_rows": len(group),
            "n_columns": 1,
            "columns": "literature_identifier_original",
        })

    matched_rows, unmatched_rows = [], []
    for index, row in sub.iterrows():
        identifier = row["literature_identifier_original"]
        candidate_genes: set[str] = set()
        matched_keys: set[str] = set()
        for key in identifier_keys(identifier):
            genes = lookup.get(key, set())
            if genes:
                candidate_genes.update(genes)
                matched_keys.add(key)

        table = row["original_table"]
        if source.evidence_type == "labelled_gene_from_supplementary_figures_S6_S13":
            biological_source = table.removeprefix("Supplementary Figure ")
        else:
            biological_source = f"{source.study}:{source.evidence_type}:{table}"
        # Record the row in the consolidated workbook.
        row_number = int(index) + 2
        context = json.dumps({
            "literature_identifier_original": identifier,
            "publication": row["publication"],
            "publication_doi": row["publication_doi"],
            "original_table": table,
            "consolidated_workbook": consolidated_filename,
            "consolidated_sheet": "Identifiers",
            "consolidated_excel_row": row_number,
        }, ensure_ascii=False)
        base = {
            "study": source.study,
            "source_file": consolidated_filename,
            "source_sheet": table,
            "source_excel_row": row_number,
            "source_column": "literature_identifier_original",
            "evidence_type": source.evidence_type,
            "priority": source.priority,
            "literature_identifier_original": identifier,
            "literature_identifier_normalized": normalize_identifier(identifier),
            "molecule_type": row["molecule_type"],
            "biological_source": biological_source,
            "source_row_context": context,
        }
        if not candidate_genes:
            unmatched_rows.append(base)
            continue
        ambiguous = len(candidate_genes) > 1
        for candidate_gene in sorted(candidate_genes):
            supporting_aliases: list[dict[str, str]] = []
            for key in matched_keys:
                supporting_aliases.extend(details.get((key, candidate_gene), []))
            alias_datasets = sorted({
                item.get("alias_dataset", "")
                for item in supporting_aliases if item.get("alias_dataset", "")
            })
            alias_ids = sorted({
                item.get("related_identifier", "")
                for item in supporting_aliases if item.get("related_identifier", "")
            })
            matched_rows.append({
                **base,
                "candidate_gene_id": candidate_gene,
                "alias_match_ambiguous": ambiguous,
                "n_candidate_genes_for_identifier": len(candidate_genes),
                "matched_alias_datasets": "; ".join(alias_datasets),
                "matched_alias_identifiers": "; ".join(alias_ids),
            })
    return matched_rows, unmatched_rows, inventory_rows


def summarize_candidates(
    aliases: pd.DataFrame,
    candidate_metadata: pd.DataFrame,
    evidence_raw: pd.DataFrame,
    evidence_deduplicated: pd.DataFrame,
) -> pd.DataFrame:
    candidates = candidate_metadata.rename(
        columns={"gene_id": "candidate_gene_id"}
    ).copy()

    literature_columns = {
        "supported_any",
        "n_evidence_rows_raw",
        "n_distinct_evidence_items",
        "n_supporting_studies",
        "supporting_studies",
        "evidence_types",
        "molecule_types",
        "biological_sources",
        "supporting_sheets",
        "matched_literature_identifiers",
        "has_ambiguous_alias_match",
        "lemcke_2021_high",
        "lemcke_2021_main_or_author_marker",
        "lemcke_2024_ST2",
        "lemcke_2024_susceptibility_marker",
        "sjokvist_ST3",
        "sjokvist_S6_S13",
        "protein_evidence",
        "transcript_evidence",
    }
    candidates = candidates.drop(
        columns=[c for c in literature_columns if c in candidates.columns],
        errors="ignore",
    )

    if evidence_deduplicated.empty:
        candidates["supported_any"] = False
        candidates["n_evidence_rows_raw"] = 0
        candidates["n_distinct_evidence_items"] = 0
        candidates["n_supporting_studies"] = 0
        return candidates

    raw_counts = (
        evidence_raw.groupby("candidate_gene_id")
        .size()
        .rename("n_evidence_rows_raw")
        .reset_index()
    )

    rows = []
    for gene_id, group in evidence_deduplicated.groupby(
        "candidate_gene_id", sort=True
    ):
        studies = sorted(group["study"].dropna().astype(str).unique())
        evidence_types = sorted(
            group["evidence_type"].dropna().astype(str).unique()
        )
        biological_sources = sorted(
            group["biological_source"].dropna().astype(str).unique()
        )
        sheets = sorted(
            (
                group["study"].astype(str)
                + ":"
                + group["source_sheet"].astype(str)
            ).unique()
        )
        identifiers = sorted(
            group["literature_identifier_original"].dropna().astype(str).unique()
        )
        molecule_types = sorted(
            group["molecule_type"].dropna().astype(str).unique()
        )

        rows.append(
            {
                "candidate_gene_id": gene_id,
                "supported_any": True,
                "n_distinct_evidence_items": len(group),
                "n_supporting_studies": len(studies),
                "supporting_studies": "; ".join(studies),
                "evidence_types": "; ".join(evidence_types),
                "molecule_types": "; ".join(molecule_types),
                "biological_sources": "; ".join(biological_sources),
                "supporting_sheets": "; ".join(sheets),
                "matched_literature_identifiers": "; ".join(identifiers),
                "has_ambiguous_alias_match": bool(
                    group["alias_match_ambiguous"].any()
                ),
                "lemcke_2021_high": bool(
                    group["evidence_type"].eq(
                        "highly_regulated_during_Rcc"
                    ).any()
                ),
                "lemcke_2021_main_or_author_marker": bool(
                    group["evidence_type"].eq(
                        "main_table_2_or_author_candidate_marker"
                    ).any()
                ),
                "lemcke_2024_ST2": bool(
                    group["evidence_type"].eq(
                        "significant_transcript_or_protein_change"
                    ).any()
                ),
                "lemcke_2024_susceptibility_marker": bool(
                    group["evidence_type"].eq(
                        "putative_susceptibility_marker"
                    ).any()
                ),
                "sjokvist_ST3": bool(
                    group["evidence_type"].eq(
                        "senescence_gene_regulated_during_Rcc"
                    ).any()
                ),
                "sjokvist_S6_S13": bool(
                    group["evidence_type"].eq(
                        "labelled_gene_from_supplementary_figures_S6_S13"
                    ).any()
                ),
                "protein_evidence": bool(
                    group["molecule_type"].eq("protein").any()
                ),
                "transcript_evidence": bool(
                    group["molecule_type"].eq("transcript").any()
                ),
            }
        )

    support = pd.DataFrame(rows)
    summary = candidates.merge(
        support, on="candidate_gene_id", how="left"
    )
    summary = summary.merge(
        raw_counts, on="candidate_gene_id", how="left"
    )

    bool_columns = [
        "supported_any",
        "has_ambiguous_alias_match",
        "lemcke_2021_high",
        "lemcke_2021_main_or_author_marker",
        "lemcke_2024_ST2",
        "lemcke_2024_susceptibility_marker",
        "sjokvist_ST3",
        "sjokvist_S6_S13",
        "protein_evidence",
        "transcript_evidence",
    ]
    for column in bool_columns:
        if column not in summary.columns:
            summary[column] = False
        summary[column] = summary[column].fillna(False).astype(bool)

    for column in (
        "n_evidence_rows_raw",
        "n_distinct_evidence_items",
        "n_supporting_studies",
    ):
        if column not in summary.columns:
            summary[column] = 0
        summary[column] = summary[column].fillna(0).astype(int)

    return summary.sort_values(
        [
            "supported_any",
            "n_supporting_studies",
            "n_distinct_evidence_items",
            "candidate_gene_id",
        ],
        ascending=[False, False, False, True],
    )


def make_phenotype_summary(summary: pd.DataFrame) -> pd.DataFrame:
    if "phenotype_combination" not in summary.columns:
        return pd.DataFrame()

    rows = []
    for combination, group in summary.groupby(
        "phenotype_combination", dropna=False, sort=True
    ):
        n_genes = group["candidate_gene_id"].nunique()
        n_supported = group.loc[
            group["supported_any"], "candidate_gene_id"
        ].nunique()

        rows.append(
            {
                "phenotype_combination": combination,
                "n_primary_candidate_genes": int(n_genes),
                "n_literature_supported_genes": int(n_supported),
                "fraction_literature_supported": (
                    float(n_supported / n_genes) if n_genes else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows)


def autosize_worksheet(worksheet, max_width: int = 55) -> None:
    for column_cells in worksheet.columns:
        values = [
            str(cell.value) if cell.value is not None else ""
            for cell in column_cells
        ]
        width = min(max(max(map(len, values)), 10) + 2, max_width)
        worksheet.column_dimensions[column_cells[0].column_letter].width = width
    worksheet.freeze_panes = "A2"
    worksheet.auto_filter.ref = worksheet.dimensions


def main() -> int:
    args = parse_args()
    config = load_config()

    # Load the curated literature identifier workbook.
    literature_file = require_file(
        repo_path(DEFAULT_LITERATURE_FILE),
        label="Leaf2Loci consolidated literature identifier workbook",
    )

    alias_file = require_file(
        repo_path(args.alias_file), label="High-confidence alias long table"
    )
    candidate_file = require_file(
        repo_path(args.candidate_file), label="Annotated candidate-gene table"
    )
    output_dir = ensure_dir(repo_path(args.output_dir))

    sources: Iterable[LiteratureSource] = SOURCES
    if args.include_low:
        sources = (*SOURCES, *OPTIONAL_LOW_SOURCES)

    print_step_header("STEP 12 — DIRECT LITERATURE SUPPORT")
    print_path("Candidate genes:", candidate_file)
    print_path("Alias table:", alias_file)
    print_path("Literature workbook:", literature_file)
    print_path("Output directory:", output_dir)
    print("Matching logic:             direct identifier and alias matching")
    print(f"Primary sources:            {len(SOURCES)}")
    print(
        "NOT/LOW Lemcke sheet:       "
        + (
            "included as secondary negative context"
            if args.include_low
            else "excluded (default)"
        )
    )

    aliases = read_alias_table(alias_file)
    candidate_metadata = read_candidate_metadata(candidate_file)
    lookup, details = build_alias_lookup(aliases)

    all_matched, all_unmatched, all_inventory = [], [], []
    consolidated_data = load_consolidated_identifiers(literature_file)

    for source in sources:
        print(f"Scanning {source.study}: {source.evidence_type}")
        matched, unmatched, inventory = scan_consolidated_source(
            source, consolidated_data, lookup, details,
            literature_file.name,
        )
        all_matched.extend(matched)
        all_unmatched.extend(unmatched)
        all_inventory.extend(inventory)

    evidence = pd.DataFrame(all_matched)
    unmatched = pd.DataFrame(all_unmatched)
    inventory = pd.DataFrame(all_inventory)

    evidence_columns = [
        "study",
        "source_file",
        "source_sheet",
        "source_excel_row",
        "source_column",
        "evidence_type",
        "priority",
        "literature_identifier_original",
        "literature_identifier_normalized",
        "molecule_type",
        "biological_source",
        "source_row_context",
        "candidate_gene_id",
        "alias_match_ambiguous",
        "n_candidate_genes_for_identifier",
        "matched_alias_datasets",
        "matched_alias_identifiers",
    ]

    if evidence.empty:
        evidence_raw = pd.DataFrame(columns=evidence_columns)
        evidence_deduplicated = pd.DataFrame(columns=evidence_columns)
    else:
        evidence_raw = evidence.drop_duplicates().sort_values(
            [
                "candidate_gene_id",
                "study",
                "source_file",
                "source_sheet",
                "source_excel_row",
            ]
        )

        dedupe_columns = [
            "candidate_gene_id",
            "study",
            "evidence_type",
            "literature_identifier_normalized",
            "biological_source",
            "molecule_type",
            "alias_match_ambiguous",
        ]
        evidence_deduplicated = (
            evidence_raw.sort_values(
                [
                    "candidate_gene_id",
                    "study",
                    "source_sheet",
                    "source_excel_row",
                ]
            )
            .drop_duplicates(subset=dedupe_columns, keep="first")
            .reset_index(drop=True)
        )

        metadata = candidate_metadata.rename(
            columns={"gene_id": "candidate_gene_id"}
        )
        evidence_raw = evidence_raw.merge(
            metadata, on="candidate_gene_id", how="left"
        )
        evidence_deduplicated = evidence_deduplicated.merge(
            metadata, on="candidate_gene_id", how="left"
        )

    if unmatched.empty:
        unmatched = pd.DataFrame(
            columns=[
                "study",
                "source_file",
                "source_sheet",
                "source_excel_row",
                "source_column",
                "evidence_type",
                "priority",
                "literature_identifier_original",
                "literature_identifier_normalized",
                "molecule_type",
                "biological_source",
                "source_row_context",
            ]
        )
    else:
        unmatched = unmatched.drop_duplicates().sort_values(
            [
                "study",
                "source_file",
                "source_sheet",
                "literature_identifier_normalized",
            ]
        )

    summary = summarize_candidates(
        aliases,
        candidate_metadata,
        evidence_raw,
        evidence_deduplicated,
    )

    expected_supported = (
        evidence_deduplicated["candidate_gene_id"].nunique()
        if not evidence_deduplicated.empty
        else 0
    )
    observed_supported = int(summary["supported_any"].sum())

    if observed_supported != expected_supported:
        raise RuntimeError(
            "Literature-support merge inconsistency: "
            f"evidence={expected_supported}, summary={observed_supported}"
        )
    if len(summary) != len(candidate_metadata):
        raise RuntimeError(
            "Summary did not retain exactly one row per input candidate gene."
        )

    # Outputs.
    evidence_raw_file = output_dir / "literature_gene_evidence_raw.csv"
    evidence_dedup_file = (
        output_dir / "literature_gene_evidence_deduplicated.csv"
    )
    evidence_long_file = output_dir / "literature_gene_evidence_long.csv"
    summary_file = output_dir / "primary_candidates_literature_summary.csv"
    final_file = (
        output_dir / "primary_candidate_genes_annotated_with_literature.csv"
    )
    supported_file = (
        output_dir / "literature_supported_primary_candidate_genes.csv"
    )
    phenotype_file = output_dir / "phenotype_combination_summary.csv"
    unmatched_file = output_dir / "unmatched_literature_identifiers.csv"
    ambiguous_file = output_dir / "ambiguous_alias_mappings.csv"
    inventory_file = output_dir / "literature_source_inventory.csv"
    excel_file = output_dir / "primary_candidate_literature_support.xlsx"

    evidence_raw.to_csv(evidence_raw_file, index=False)
    evidence_deduplicated.to_csv(evidence_dedup_file, index=False)
    evidence_deduplicated.to_csv(evidence_long_file, index=False)
    summary.to_csv(summary_file, index=False)
    summary.to_csv(final_file, index=False)

    supported = summary.loc[summary["supported_any"]].copy()
    supported.to_csv(supported_file, index=False)

    phenotype_summary = make_phenotype_summary(summary)
    phenotype_summary.to_csv(phenotype_file, index=False)

    unmatched.to_csv(unmatched_file, index=False)
    inventory.to_csv(inventory_file, index=False)

    ambiguous = (
        evidence_deduplicated.loc[
            evidence_deduplicated["alias_match_ambiguous"]
        ].copy()
        if not evidence_deduplicated.empty
        else pd.DataFrame(columns=evidence_deduplicated.columns)
    )
    ambiguous.to_csv(ambiguous_file, index=False)

    with pd.ExcelWriter(excel_file, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="candidate_summary", index=False)
        supported.to_excel(writer, sheet_name="supported_candidates", index=False)
        evidence_deduplicated.to_excel(
            writer, sheet_name="evidence_deduplicated", index=False
        )
        evidence_raw.to_excel(writer, sheet_name="evidence_raw", index=False)
        unmatched.to_excel(
            writer, sheet_name="unmatched_identifiers", index=False
        )
        ambiguous.to_excel(
            writer, sheet_name="ambiguous_mappings", index=False
        )
        inventory.to_excel(writer, sheet_name="source_inventory", index=False)
        phenotype_summary.to_excel(
            writer, sheet_name="phenotype_summary", index=False
        )

        for worksheet in writer.book.worksheets:
            autosize_worksheet(worksheet)

    write_parameter_snapshot(
        config,
        output_dir / "parameters_used.json",
        sections=["project", "paths", "reproducibility"],
    )

    parameters_file = output_dir / "parameters_used.json"
    try:
        parameters = json.loads(parameters_file.read_text(encoding="utf-8"))
    except Exception:
        parameters = {}

    parameters["resolved_step12"] = {
        "historical_direct_literature_matching_logic_retained": True,
        "literature_input_file": str(literature_file),
        "literature_input_sha256": hashlib.sha256(literature_file.read_bytes()).hexdigest(),
        "n_curated_primary_identifier_occurrences": int(
            consolidated_data["priority"].astype(str).eq("primary").sum()
        ),
        "include_low_negative_context": bool(args.include_low),
        "n_primary_candidate_genes": int(len(summary)),
        "n_literature_supported_genes": observed_supported,
        "n_raw_matched_rows": int(len(evidence_raw)),
        "n_deduplicated_evidence_items": int(len(evidence_deduplicated)),
        "n_unmatched_extracted_identifiers": int(len(unmatched)),
        "primary_sources": [
            {
                "study": source.study,
                "evidence_type": source.evidence_type,
                "publication_doi": ORIGINAL_SOURCE_LOCATIONS[(
                    source.study, source.evidence_type, source.priority
                )][0],
                "original_tables_or_figures": list(ORIGINAL_SOURCE_LOCATIONS[(
                    source.study, source.evidence_type, source.priority
                )][1]),
            }
            for source in SOURCES
        ],
    }
    parameters_file.write_text(
        json.dumps(parameters, indent=2) + "\n", encoding="utf-8"
    )

    log_file = output_dir / "12_match_direct_literature_support.log"
    log_file.write_text(
        "STEP 12 — DIRECT LITERATURE SUPPORT\n\n"
        f"Primary candidate genes: {len(summary)}\n"
        f"Literature-supported genes: {observed_supported}\n"
        f"Unsupported genes: {len(summary) - observed_supported}\n"
        f"Raw matched rows: {len(evidence_raw)}\n"
        f"Deduplicated evidence items: {len(evidence_deduplicated)}\n"
        f"Unmatched extracted identifiers: {len(unmatched)}\n"
        f"Ambiguous alias mappings: {len(ambiguous)}\n"
        f"Include NOT/LOW context: {args.include_low}\n\n"
        + (
            "Phenotype summary\n"
            + phenotype_summary.to_string(index=False)
            + "\n"
            if not phenotype_summary.empty
            else ""
        ),
        encoding="utf-8",
    )

    print("\n" + "-" * 80)
    print("STEP 12 RESULTS")
    print("-" * 80)
    print(f"Primary candidate genes:               {len(summary)}")
    print(f"Candidate genes with direct support:   {observed_supported}")
    print(
        "Candidate genes without direct support: "
        f"{len(summary) - observed_supported}"
    )
    print(f"Raw matched evidence rows:             {len(evidence_raw)}")
    print(
        "Deduplicated biological evidence items: "
        f"{len(evidence_deduplicated)}"
    )
    print(f"Unmatched extracted identifiers:       {len(unmatched)}")
    print(f"Ambiguous alias-mapping rows:          {len(ambiguous)}")

    if not phenotype_summary.empty:
        print("\nLiterature support by phenotype combination:")
        print(phenotype_summary.to_string(index=False))

    print("\nFinal annotated table:")
    print(f"  {final_file}")
    print("\nPASS: direct literature support was matched using "
          "curated identifiers and high-confidence aliases.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
