#!/usr/bin/env python3
"""Map Morex gene identifiers using the Morex Gene Atlas relator.

Inputs: Step 11 gene list; live Morex relator or archived raw CSV.
Outputs: results/11_candidate_genes/aliases/ (alias tables and responses).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from io import StringIO
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup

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


RELATOR_PAGE = "https://ics.hutton.ac.uk/morexgeneatlas/relator.html"
DEFAULT_BATCH_SIZE = 50
REQUEST_DELAY_SECONDS = 1.0
REQUEST_TIMEOUT_SECONDS = 120

DEFAULT_INPUT = "results/11_candidate_genes/primary_candidate_genes_unique.csv"
DEFAULT_OUTPUT_DIR = "results/11_candidate_genes/aliases"
DEFAULT_ARCHIVE_FILE = "data/annotation/primary_candidate_gene_aliases_raw.csv"

USER_AGENT = (
    "Mozilla/5.0 "
    "(compatible; BarleyPrimaryCandidateAliasLookup/1.0)"
)


# Helpers

def resolve_repo_relative(value: str) -> Path:
    path = Path(str(value))

    if path.is_absolute():
        raise ValueError(
            f"Expected repository-relative path, observed absolute path: {path}"
        )

    return configured_path(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT,
        help="Repository-relative primary_candidate_genes_unique.csv",
    )

    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="Repository-relative alias output directory",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
    )

    parser.add_argument(
        "--source",
        choices=["auto", "website", "archive"],
        default="auto",
        help=(
            "auto (default): try the live relator first and use the "
            "archived CSV only if the website fails; website: require live "
            "access; archive: use the CSV without a request"
        ),
    )

    parser.add_argument(
        "--archive-file",
        default=DEFAULT_ARCHIVE_FILE,
        help=(
            "Repository-relative archived unfiltered relator CSV used "
            "for fallback (default: data/annotation/primary_candidate_gene_aliases_raw.csv)"
        ),
    )

    return parser.parse_args()


def clean_text(value: Any) -> str:
    if pd.isna(value):
        return ""

    text = str(value).strip()

    if text.lower() in {
        "nan",
        "none",
        "null",
        "-",
        "--",
    }:
        return ""

    return text


def collapse_unique(values: pd.Series) -> str:
    result: list[str] = []

    for value in values:
        text = clean_text(value)

        if text and text not in result:
            result.append(text)

    return ";".join(result)


# Morex Gene Atlas relator

def discover_form(
    session: requests.Session,
) -> tuple[
    str,
    str,
    dict[str, str],
    str,
]:
    response = session.get(
        RELATOR_PAGE,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )

    response.raise_for_status()

    soup = BeautifulSoup(
        response.text,
        "html.parser",
    )

    for form in soup.find_all(
        "form"
    ):
        query_field = form.find(
            "textarea"
        )

        if (
            query_field is None
            or not query_field.get(
                "name"
            )
        ):
            continue

        endpoint = urljoin(
            RELATOR_PAGE,
            form.get(
                "action",
                "",
            ),
        )

        method = form.get(
            "method",
            "post",
        ).lower()

        hidden_fields: dict[str, str] = {}

        for hidden in form.find_all(
            "input",
            {
                "type": "hidden",
            },
        ):
            if hidden.get(
                "name"
            ):
                hidden_fields[
                    hidden[
                        "name"
                    ]
                ] = hidden.get(
                    "value",
                    "",
                )

        submit = form.find(
            "input",
            {
                "type": "submit",
            },
        )

        if (
            submit is not None
            and submit.get(
                "name"
            )
        ):
            hidden_fields[
                submit[
                    "name"
                ]
            ] = submit.get(
                "value",
                "Submit",
            )

        return (
            endpoint,
            method,
            hidden_fields,
            query_field[
                "name"
            ],
        )

    raise RuntimeError(
        "Could not locate the Morex Gene Atlas relator form."
    )


def submit_batch(
    session: requests.Session,
    endpoint: str,
    method: str,
    hidden_fields: dict[str, str],
    query_field: str,
    gene_ids: list[str],
) -> requests.Response:
    payload = hidden_fields.copy()

    payload[
        query_field
    ] = "\n".join(
        gene_ids
    )

    if method == "get":
        response = session.get(
            endpoint,
            params=payload,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    else:
        response = session.post(
            endpoint,
            data=payload,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )

    response.raise_for_status()

    return response


def flatten_column(
    column: Any,
) -> str:
    if isinstance(
        column,
        tuple,
    ):
        return "_".join(
            clean_text(
                item
            )
            for item in column
            if clean_text(
                item
            )
        )

    return clean_text(
        column
    )


def make_unique_columns(
    columns: list[str],
) -> list[str]:
    counts: dict[str, int] = {}
    result: list[str] = []

    for column in columns:
        name = column or "unnamed"

        counts[
            name
        ] = counts.get(
            name,
            0,
        ) + 1

        result.append(
            name
            if counts[
                name
            ] == 1
            else f"{name}_{counts[name]}"
        )

    return result


def table_score(
    table: pd.DataFrame,
    query_ids: list[str],
) -> int:
    if table.empty:
        return -1

    header = " ".join(
        str(
            column
        ).lower()
        for column in table.columns
    )

    score = sum(
        3
        for term in [
            "query",
            "related",
            "dataset",
            "gffcompare",
            "horvu",
            "morex",
            "transcript",
        ]
        if term in header
    )

    sample = " ".join(
        table.astype(
            str
        )
        .head(
            30
        )
        .fillna(
            ""
        )
        .values
        .ravel()
        .tolist()
    )

    score += 10 * sum(
        query in sample
        for query in query_ids
    )

    return score


def parse_result_table(
    html: str,
    query_ids: list[str],
) -> pd.DataFrame:
    try:
        tables = pd.read_html(
            StringIO(
                html
            ),
            displayed_only=False,
        )

    except ValueError as exc:
        raise RuntimeError(
            "No readable table returned by the Morex Gene Atlas relator."
        ) from exc

    scored = sorted(
        (
            (
                table_score(
                    table,
                    query_ids,
                ),
                table,
            )
            for table in tables
        ),
        key=lambda item: item[
            0
        ],
        reverse=True,
    )

    score, result = scored[
        0
    ]

    if score < 1:
        raise RuntimeError(
            "No plausible identifier relationship table was returned."
        )

    result = result.copy()

    result.columns = make_unique_columns(
        [
            flatten_column(
                column
            )
            for column in result.columns
        ]
    )

    result = (
        result.dropna(
            axis=0,
            how="all",
        )
        .dropna(
            axis=1,
            how="all",
        )
    )

    for column in result.columns:
        result[
            column
        ] = result[
            column
        ].map(
            clean_text
        )

    return result.reset_index(
        drop=True
    )


def find_column(
    columns: list[str],
    preferred_names: list[str],
    contains_terms: list[str],
) -> str | None:
    lower_map = {
        column.lower(): column
        for column in columns
    }

    for preferred in preferred_names:
        if preferred.lower() in lower_map:
            return lower_map[
                preferred.lower()
            ]

    for column in columns:
        lower = column.lower()

        if all(
            term.lower() in lower
            for term in contains_terms
        ):
            return column

    return None


def standardise_relator_table(
    raw: pd.DataFrame,
) -> pd.DataFrame:
    columns = list(
        raw.columns
    )

    query_col = find_column(
        columns,
        [
            "Query ID",
        ],
        [
            "query",
            "id",
        ],
    )

    alias_col = find_column(
        columns,
        [
            "Related Transcript ID",
        ],
        [
            "related",
            "transcript",
        ],
    )

    dataset_col = find_column(
        columns,
        [
            "Dataset",
        ],
        [
            "dataset",
        ],
    )

    class_col = find_column(
        columns,
        [
            "Gffcompare Class Code",
        ],
        [
            "gffcompare",
            "class",
        ],
    )

    missing = [
        label
        for label, column in {
            "Query ID": query_col,
            "Related Transcript ID": alias_col,
            "Dataset": dataset_col,
            "Gffcompare Class Code": class_col,
        }.items()
        if column is None
    ]

    if missing:
        raise ValueError(
            "The returned relator table does not contain the required columns: "
            f"{missing}. Available columns: {columns}"
        )

    standard = raw.rename(
        columns={
            query_col: "gene_id",
            alias_col: "related_identifier",
            dataset_col: "alias_dataset",
            class_col: "gffcompare_class_code",
        }
    ).copy()

    standard = standard[
        [
            "gene_id",
            "related_identifier",
            "alias_dataset",
            "gffcompare_class_code",
        ]
    ]

    for column in standard.columns:
        standard[
            column
        ] = standard[
            column
        ].map(
            clean_text
        )

    return standard


def exact_match_evidence(
    value: str,
) -> str:
    entries = [
        entry.strip()
        for entry in str(
            value
        ).split(
            ","
        )
        if re.search(
            r"\(=\)",
            entry,
        )
    ]

    return ";".join(
        entries
    )


def build_high_confidence_aliases(
    standard: pd.DataFrame,
) -> pd.DataFrame:
    """
    Retain relationships with at least one exact Gffcompare (=) match.
    """
    aliases = standard.loc[
        standard[
            "gene_id"
        ].ne(
            ""
        )
        & standard[
            "related_identifier"
        ].ne(
            ""
        )
        & standard[
            "gffcompare_class_code"
        ].str.contains(
            r"\(=\)",
            regex=True,
            na=False,
        )
    ].copy()

    aliases[
        "exact_match_evidence"
    ] = aliases[
        "gffcompare_class_code"
    ].map(
        exact_match_evidence
    )

    aliases[
        "alias_confidence"
    ] = "high"

    aliases[
        "alias_criterion"
    ] = (
        "At least one exact transcript-structure match: Gffcompare (=)"
    )

    return (
        aliases.drop_duplicates(
            [
                "gene_id",
                "related_identifier",
                "alias_dataset",
            ]
        )
        .sort_values(
            [
                "gene_id",
                "alias_dataset",
                "related_identifier",
            ],
            kind="stable",
        )
        .reset_index(
            drop=True
        )
    )


def merge_aliases_with_genes(
    genes: pd.DataFrame,
    aliases: pd.DataFrame,
) -> pd.DataFrame:
    if aliases.empty:
        output = genes.copy()

        output[
            "high_confidence_aliases"
        ] = ""

        output[
            "high_confidence_alias_datasets"
        ] = ""

        output[
            "n_high_confidence_aliases"
        ] = 0

        output[
            "high_confidence_alias_found"
        ] = False

        return output

    grouped = (
        aliases.groupby(
            "gene_id",
            sort=False,
        )
        .agg(
            high_confidence_aliases=(
                "related_identifier",
                collapse_unique,
            ),
            high_confidence_alias_datasets=(
                "alias_dataset",
                collapse_unique,
            ),
            n_high_confidence_aliases=(
                "related_identifier",
                "nunique",
            ),
        )
        .reset_index()
    )

    output = genes.merge(
        grouped,
        on="gene_id",
        how="left",
        validate="one_to_one",
    )

    output[
        "high_confidence_aliases"
    ] = output[
        "high_confidence_aliases"
    ].fillna(
        ""
    )

    output[
        "high_confidence_alias_datasets"
    ] = output[
        "high_confidence_alias_datasets"
    ].fillna(
        ""
    )

    output[
        "n_high_confidence_aliases"
    ] = (
        output[
            "n_high_confidence_aliases"
        ]
        .fillna(
            0
        )
        .astype(
            int
        )
    )

    output[
        "high_confidence_alias_found"
    ] = (
        output[
            "n_high_confidence_aliases"
        ]
        > 0
    )

    return output


# Archived relator input

def load_archived_raw_relator(
    path: Path,
    query_ids: list[str],
) -> pd.DataFrame:
    """Validate the archived raw relator input.

    The *raw*, not the high-confidence-only, CSV is required because it
    contains query evidence for genes without any exact Gffcompare (=) hit.
    Both sources use the same standardisation, filtering and merging steps.
    """
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = [
        "Query ID",
        "Related Transcript ID",
        "Dataset",
        "Gffcompare Class Code",
        "submitted_batch",
    ]
    missing_columns = [c for c in required if c not in raw.columns]
    if missing_columns:
        raise ValueError(
            "Archive must be the unfiltered raw relator CSV, not the "
            "high-confidence-only or merged gene table. "
            f"Missing columns: {missing_columns}"
        )
    if raw.empty:
        raise ValueError("Archived raw relator CSV is empty.")

    query_column = raw["Query ID"].astype(str).str.strip()
    if query_column.eq("").any():
        raise ValueError("Archived raw relator CSV contains blank Query IDs.")

    present_ids = set(query_column)
    requested_ids = set(query_ids)
    missing_ids = sorted(requested_ids - present_ids)
    extra_ids = sorted(present_ids - requested_ids)
    if missing_ids or extra_ids:
        raise ValueError(
            "Archived relator candidate-gene IDs do not exactly match "
            "the current Step-11A genes. No output was generated. "
            f"Missing from archive ({len(missing_ids)}): {missing_ids[:10]}; "
            f"not in current Step-11A ({len(extra_ids)}): {extra_ids[:10]}."
        )
    batch_number = pd.to_numeric(raw["submitted_batch"], errors="coerce")
    if batch_number.isna().any() or (batch_number < 1).any():
        raise ValueError("Archived raw relator CSV has invalid submitted_batch values.")

    return raw


# Main

def main() -> None:
    args = parse_args()

    if args.batch_size < 1:
        raise ValueError(
            "--batch-size must be at least 1."
        )

    config = load_config()

    input_file = require_file(
        resolve_repo_relative(
            args.input
        ),
        label="Step-11A unique candidate-gene table",
    )

    output_dir = ensure_dir(
        resolve_repo_relative(
            args.output_dir
        )
    )

    print_step_header(
        "STEP 11B — CANDIDATE-GENE ALIAS MAPPING"
    )

    print_path(
        "Input candidate genes:",
        input_file,
    )

    print_path(
        "Output directory:",
        output_dir,
    )

    print(f"Alias source mode:         {args.source}")
    print(
        f"Relator:                   {RELATOR_PAGE}"
    )

    print(
        f"Batch size:                {args.batch_size}"
    )

    print(
        "Alias filter:              exact Gffcompare transcript match (=)"
    )

    genes = pd.read_csv(
        input_file,
        dtype={
            "gene_id": str,
        },
        low_memory=False,
    )

    if "gene_id" not in genes.columns:
        raise ValueError(
            "Input table must contain a gene_id column."
        )

    genes = (
        genes.dropna(
            subset=[
                "gene_id",
            ]
        )
        .copy()
    )

    genes[
        "gene_id"
    ] = (
        genes[
            "gene_id"
        ]
        .astype(str)
        .str.strip()
    )

    if genes[
        "gene_id"
    ].duplicated().any():
        raise ValueError(
            "Step-11A unique candidate-gene table contains duplicate gene IDs."
        )

    query_ids = genes[
        "gene_id"
    ].tolist()

    print(
        f"Candidate genes submitted: {len(query_ids)}"
    )

    raw_file = (
        output_dir
        / "primary_candidate_gene_aliases_raw.csv"
    )
    html_file = (
        output_dir
        / "morex_relator_raw_response.html"
    )
    archive_file = None
    archive_sha256 = None
    website_attempted = False
    website_error = None
    alias_source = None
    raw = None

    if args.source in ("auto", "website"):
        # In auto mode, try the website first. Do not save partial responses.
        website_attempted = True
        session = requests.Session()
        try:
            session.headers.update({"User-Agent": USER_AGENT})
            endpoint, method, hidden_fields, query_field = discover_form(session)
            print(f"Relator endpoint:           {endpoint}")

            raw_tables: list[pd.DataFrame] = []
            html_parts: list[str] = []

            for start in range(0, len(query_ids), args.batch_size):
                batch = query_ids[start:start + args.batch_size]
                batch_number = start // args.batch_size + 1
                n_batches = (len(query_ids) + args.batch_size - 1) // args.batch_size
                print(
                    f"Submitting batch {batch_number}/{n_batches}: "
                    f"{len(batch)} genes"
                )
                response = submit_batch(
                    session, endpoint, method, hidden_fields, query_field, batch,
                )
                html_parts.append(
                    f"\n<!-- BATCH {batch_number} -->\n{response.text}"
                )
                parsed = parse_result_table(response.text, batch)
                parsed["submitted_batch"] = batch_number
                raw_tables.append(parsed)

                if start + args.batch_size < len(query_ids):
                    time.sleep(REQUEST_DELAY_SECONDS)

            if not raw_tables:
                raise RuntimeError("The relator returned no result tables.")

            candidate_raw = pd.concat(
                raw_tables, ignore_index=True, sort=False,
            )
            # Check that the response is readable before committing it.
            standardise_relator_table(candidate_raw)
            raw = candidate_raw
            alias_source = "website"
            html_file.write_text("\n".join(html_parts), encoding="utf-8")
        except Exception as exc:
            if args.source == "website":
                raise
            website_error = f"{type(exc).__name__}: {exc}"
            print(f"WARNING: Morex Gene Atlas unavailable: {website_error}")
            print("Falling back to the archived raw alias CSV.")
        finally:
            session.close()

    if alias_source is None:
        # An explicit archive run or an automatic fallback. Archive validation
        # errors are NOT suppressed: a mismatched gene set is never accepted.
        archive_file = require_file(
            resolve_repo_relative(args.archive_file),
            label="Archived unfiltered Morex relator CSV",
        )
        if archive_file.resolve() == raw_file.resolve():
            raise ValueError(
                "The archived source CSV must be outside the Step-11B "
                "output directory; preserve the source archive."
            )
        raw = load_archived_raw_relator(archive_file, query_ids)
        archive_sha256 = hashlib.sha256(archive_file.read_bytes()).hexdigest()
        alias_source = "archive"
        print_path("Archived raw relator:", archive_file)
        print(f"Archived raw rows:         {len(raw)}")
        print(f"Archived query genes:       {raw['Query ID'].nunique()}")

    print(f"Alias source actually used: {alias_source}")
    assert raw is not None

    raw.to_csv(
        raw_file,
        index=False,
    )

    standard = standardise_relator_table(
        raw
    )

    high_confidence = build_high_confidence_aliases(
        standard
    )

    high_confidence_file = (
        output_dir
        / "primary_candidate_gene_aliases_high_confidence_long.csv"
    )

    high_confidence.to_csv(
        high_confidence_file,
        index=False,
    )

    final = merge_aliases_with_genes(
        genes,
        high_confidence,
    )

    final_file = (
        output_dir
        / "primary_candidate_genes_with_aliases.csv"
    )

    final.to_csv(
        final_file,
        index=False,
    )

    unresolved = final.loc[
        ~final[
            "high_confidence_alias_found"
        ],
        "gene_id",
    ].astype(
        str
    ).tolist()

    unresolved_file = (
        output_dir
        / "primary_candidate_genes_without_high_confidence_alias.txt"
    )

    unresolved_file.write_text(
        "\n".join(
            unresolved
        )
        + (
            "\n"
            if unresolved
            else ""
        ),
        encoding="utf-8",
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
        "resolved_step11b"
    ] = {
        "input": str(
            input_file.relative_to(
                REPO_ROOT
            )
        ),
        "morex_gene_atlas_relator": RELATOR_PAGE,
        "batch_size": int(
            args.batch_size
        ),
        "request_delay_seconds": float(
            REQUEST_DELAY_SECONDS
        ),
        "alias_filter_logic": (
            "retain relationships containing at least one exact "
            "Gffcompare transcript-structure class code (=)"
        ),
        "historical_alias_logic_retained": True,
        "n_candidate_genes": int(
            len(
                genes
            )
        ),
        "n_genes_with_high_confidence_alias": int(
            final[
                "high_confidence_alias_found"
            ].sum()
        ),
        "n_genes_without_high_confidence_alias": int(
            len(
                unresolved
            )
        ),
        "alias_source": alias_source,
        "alias_source_mode": args.source,
        "website_attempted": website_attempted,
        "website_error": website_error,
        "archive_file": (
            str(archive_file.relative_to(REPO_ROOT))
            if archive_file is not None else None
        ),
        "archive_sha256": archive_sha256,
        "online_requests_made": website_attempted,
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
        / "11b_map_candidate_gene_aliases.log"
    )

    log_file.write_text(
        (
            "STEP 11B — CANDIDATE-GENE ALIAS MAPPING\n\n"
            f"Alias source: {alias_source}\n"
            f"Requested source mode: {args.source}\n"
            f"Website attempted: {website_attempted}\n"
            f"Website error: {website_error or 'n/a'}\n"
            f"Archive: {archive_file if archive_file is not None else 'n/a'}\n"
            f"Archive SHA256: {archive_sha256 or 'n/a'}\n"
            f"Input candidate genes: {len(genes)}\n"
            f"High-confidence aliases: {len(high_confidence)} rows\n"
            "Genes with at least one high-confidence alias: "
            f"{int(final['high_confidence_alias_found'].sum())}\n"
            f"Genes without a high-confidence alias: {len(unresolved)}\n"
            "Alias criterion: at least one exact Gffcompare (=) "
            "transcript-structure match\n"
        ),
        encoding="utf-8",
    )

    print(
        "\n"
        + "-" * 80
    )

    print(
        "STEP 11B RESULTS"
    )

    print(
        "-" * 80
    )

    print(
        f"Primary candidate genes:                    {len(genes)}"
    )

    print(
        f"High-confidence alias relationship rows:   {len(high_confidence)}"
    )

    print(
        "Genes with >=1 high-confidence alias:      "
        f"{int(final['high_confidence_alias_found'].sum())}"
    )

    print(
        f"Genes without high-confidence alias:        {len(unresolved)}"
    )

    print(
        "\nRetained outputs:"
    )

    output_paths = [
        raw_file,
        high_confidence_file,
        final_file,
        unresolved_file,
    ]
    if alias_source == "website":
        output_paths.append(html_file)
    output_paths.extend([parameters_file, log_file])
    for path in output_paths:
        print(
            f"  {path}"
        )

    print(
        "\nNEXT INPUT FOR FUNCTIONAL / LITERATURE ANNOTATION:"
    )

    print(
        f"  {final_file}"
    )

    print(
        "\nPASS: high-confidence candidate-gene aliases were selected using "
        "exact Gffcompare (=) transcript matches."
    )


if __name__ == "__main__":
    main()
