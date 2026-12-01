#!/usr/bin/env python3
"""Prioritise intragenic genes using curated workbook rules.

Inputs: Steps 08, 11 and 12; curated gene rulebook workbook.
Outputs: results/12_literature_support/candidate_prioritisation/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

import sys
SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
from pipeline_utils import configured_path


DEFAULT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RULEBOOK_REL = Path(
    "data/annotation/Leaf2Loci_Ramularia_Rulebook.xlsx"
)
SCAN_FLAGS = (
    "is_lead_ai_raw",
    "is_lead_visual_raw",
    "is_lead_ai_boxcox",
    "is_lead_visual_boxcox",
)

RULEBOOK_SHEETS = (
    "Keyword master",
    "Matching rules",
    "Exact gene mapping",
    "Sources screened",
    "Cautions",
    "Mechanistic bridges",
)

# Generic helpers

def require_columns(df: pd.DataFrame, cols, name: str) -> None:
    missing = set(cols) - set(df.columns)
    if missing:
        raise ValueError(f"{name}: missing columns {sorted(missing)}")


def as_boolean(values: pd.Series, name: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(values):
        return values.astype(bool)
    x = values.astype(str).str.strip().str.lower().map(
        {
            "true": True,
            "false": False,
            "yes": True,
            "no": False,
            "1": True,
            "0": False,
        }
    )
    if x.isna().any():
        bad = values[x.isna()].unique().tolist()
        raise ValueError(f"{name}: invalid boolean values {bad}")
    return x.astype(bool)


def clean_text(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def normalize_annotation(value: Any) -> str:
    return " ".join(clean_text(value).casefold().split())


def split_codes(value: Any) -> list[str]:
    text = clean_text(value)
    if not text:
        return []
    return [x.strip() for x in re.split(r"[;,|]", text) if x.strip()]


def unique_in_order(values) -> list[str]:
    return list(dict.fromkeys(x for x in values if clean_text(x)))


def join_unique(values, sep: str = ";") -> str:
    return sep.join(unique_in_order(values))


def positive_use(value: Any) -> bool:
    """Interpret Keyword master's 'Use as positive keyword?' conservatively."""
    text = normalize_annotation(value)
    return bool(text) and not text.startswith("no")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def annotation_options(record: dict[str, Any]) -> list[str]:
    """Return normalized annotation strings without splitting biochemical commas."""
    found: list[str] = []
    for field in ("gene_function", "descriptions", "description", "annotation"):
        if field not in record:
            continue
        for term in re.split(r"[;|]", clean_text(record.get(field, ""))):
            key = normalize_annotation(term)
            if key and key not in found:
                found.append(key)
    return found


def token_options(value: Any) -> set[str]:
    """Split Pfam/InterPro-like cells while preserving identifier punctuation."""
    text = clean_text(value)
    if not text:
        return set()
    return {x.casefold() for x in re.split(r"[;,|\s]+", text) if x.strip()}

# Rulebook loading and validation

def _read_rulebook_sheet(path: Path, sheet: str) -> pd.DataFrame:
    try:
        df = pd.read_excel(path, sheet_name=sheet, dtype=str)
    except ImportError as exc:
        raise ImportError(
            "Reading the XLSX rulebook requires an Excel engine supported by pandas "
            "(normally openpyxl). Install it in the analysis environment."
        ) from exc
    df = df.dropna(how="all").copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def load_rulebook(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Canonical RLS rulebook not found: {path}")

    book = {sheet: _read_rulebook_sheet(path, sheet) for sheet in RULEBOOK_SHEETS}

    keywords = book["Keyword master"]
    require_columns(
        keywords,
        (
            "Keyword / gene family",
            "RLS role classification",
            "Evidence basis",
            "Evidence grade",
            "Use as positive keyword?",
            "Source codes",
            "Functional shortlist policy",
        ),
        "Keyword master",
    )
    # Shortlist rationale is optional and does not affect eligibility.
    if "Shortlist rationale" not in keywords.columns:
        keywords = keywords.copy()
        keywords["Shortlist rationale"] = ""
    keywords = keywords.loc[
        keywords["Keyword / gene family"].map(clean_text).ne("")
    ].copy()
    if not keywords["Keyword / gene family"].is_unique:
        dup = keywords.loc[
            keywords["Keyword / gene family"].duplicated(False), "Keyword / gene family"
        ].tolist()
        raise ValueError(f"Keyword master contains duplicate keyword groups: {dup}")
    keywords["positive_use"] = keywords["Use as positive keyword?"].map(positive_use)
    allowed_policies = {"functional rule", "exact gene only", "do not shortlist"}
    keywords["functional_shortlist_policy_norm"] = keywords["Functional shortlist policy"].map(normalize_annotation)
    bad_policies = sorted(set(keywords["functional_shortlist_policy_norm"]) - allowed_policies)
    if bad_policies:
        raise ValueError(
            "Keyword master contains unsupported Functional shortlist policy values: "
            f"{bad_policies}"
        )
    keyword_by_name = keywords.set_index("Keyword / gene family", drop=False).to_dict("index")

    rules = book["Matching rules"]
    require_columns(
        rules,
        (
            "Keyword / gene family",
            "Rule type",
            "Target field",
            "Pattern or identifier",
            "Exclusion regex",
        ),
        "Matching rules",
    )
    # Qualitative labels and per-rule notes are optional descriptive metadata.
    # Use empty values when optional metadata are absent.
    for optional_column in ("Match confidence", "Reason"):
        if optional_column not in rules.columns:
            rules = rules.copy()
            rules[optional_column] = ""
    rules = rules.loc[rules["Keyword / gene family"].map(clean_text).ne("")].copy()
    unknown_keywords = sorted(
        set(rules["Keyword / gene family"].map(clean_text)) - set(keyword_by_name)
    )
    if unknown_keywords:
        raise ValueError(
            "Matching rules reference keyword groups absent from Keyword master: "
            f"{unknown_keywords}"
        )

    compiled_regex: dict[int, re.Pattern[str]] = {}
    compiled_exclusion_regex: dict[int, re.Pattern[str]] = {}
    allowed_rule_types = {"regex", "pfam_exact", "interpro_exact"}
    for idx, row in rules.iterrows():
        rule_type = normalize_annotation(row["Rule type"])
        if rule_type not in allowed_rule_types:
            raise ValueError(
                f"Matching rules row {idx + 2}: unsupported Rule type {row['Rule type']!r}"
            )
        pattern = clean_text(row["Pattern or identifier"])
        if not pattern:
            raise ValueError(f"Matching rules row {idx + 2}: empty pattern/identifier")
        if rule_type == "regex":
            try:
                compiled_regex[idx] = re.compile(pattern, flags=re.IGNORECASE)
            except re.error as exc:
                raise ValueError(
                    f"Matching rules row {idx + 2}: invalid regex {pattern!r}: {exc}"
                ) from exc
            exclusion = clean_text(row.get("Exclusion regex", ""))
            if exclusion:
                try:
                    compiled_exclusion_regex[idx] = re.compile(exclusion, flags=re.IGNORECASE)
                except re.error as exc:
                    raise ValueError(
                        f"Matching rules row {idx + 2}: invalid exclusion regex {exclusion!r}: {exc}"
                    ) from exc

    sources = book["Sources screened"]
    require_columns(
        sources,
        (
            "Source code",
            "Authors",
            "Year",
            "Title",
            "Journal / type",
            "DOI / URL",
        ),
        "Sources screened",
    )
    sources = sources.loc[sources["Source code"].map(clean_text).ne("")].copy()
    if not sources["Source code"].is_unique:
        raise ValueError("Sources screened contains duplicate Source code values")
    source_by_code = sources.set_index("Source code", drop=False).to_dict("index")

    exact = book["Exact gene mapping"]
    require_columns(
        exact,
        (
            "Barley gene ID as reported",
            "Gene symbol",
            "Description",
            "Keyword / gene family",
            "Source code",
        ),
        "Exact gene mapping",
    )
    exact = exact.loc[
        exact[["Barley gene ID as reported", "Gene symbol", "Description"]]
        .fillna("")
        .astype(str)
        .apply(lambda col: col.str.strip())
        .ne("")
        .any(axis=1)
    ].copy()
    exact_unknown = sorted(
        set(exact["Keyword / gene family"].map(clean_text)) - set(keyword_by_name)
    )
    if exact_unknown:
        raise ValueError(
            "Exact gene mapping references keyword groups absent from Keyword master: "
            f"{exact_unknown}"
        )

    cautions = book["Cautions"]
    require_columns(
        cautions,
        ("Keyword / topic", "Caution type", "What the evidence actually says", "Source codes"),
        "Cautions",
    )
    cautions = cautions.loc[cautions["Keyword / topic"].map(clean_text).ne("")].copy()

    bridges = book["Mechanistic bridges"]
    require_columns(
        bridges,
        (
            "Bridge annotation",
            "Machine-readable regex",
            "Mechanistic rationale",
            "RLS process source codes",
            "Context source codes",
            "Evidence class",
            "Use in literature-supported shortlist?",
            "Caution",
        ),
        "Mechanistic bridges",
    )
    bridges = bridges.loc[bridges["Bridge annotation"].map(clean_text).ne("")].copy()
    bridge_regex: dict[int, re.Pattern[str]] = {}
    for idx, row in bridges.iterrows():
        pattern = clean_text(row["Machine-readable regex"])
        try:
            bridge_regex[idx] = re.compile(pattern, flags=re.IGNORECASE)
        except re.error as exc:
            raise ValueError(
                f"Mechanistic bridges row {idx + 2}: invalid regex {pattern!r}: {exc}"
            ) from exc

    # Validate every workbook source code that is intended to drive evidence output.
    referenced_codes: set[str] = set()
    for value in keywords["Source codes"]:
        referenced_codes.update(split_codes(value))
    for value in exact["Source code"]:
        referenced_codes.update(split_codes(value))
    for value in cautions["Source codes"]:
        referenced_codes.update(split_codes(value))
    for col in ("RLS process source codes", "Context source codes"):
        for value in bridges[col]:
            referenced_codes.update(split_codes(value))
    missing_sources = sorted(referenced_codes - set(source_by_code))
    if missing_sources:
        raise ValueError(
            "Rulebook references source codes absent from Sources screened: "
            f"{missing_sources}"
        )

    # Fast exact-ID index. Rows without a reported ID remain useful as symbol records
    # in the workbook but are not called exact genomic-ID matches by this script.
    exact_by_gene_id: dict[str, list[dict[str, Any]]] = {}
    for row in exact.to_dict("records"):
        gene_id = clean_text(row["Barley gene ID as reported"])
        if gene_id:
            exact_by_gene_id.setdefault(gene_id.casefold(), []).append(row)

    return {
        "path": path,
        "sha256": sha256_file(path),
        "keywords": keywords,
        "keyword_by_name": keyword_by_name,
        "rules": rules,
        "compiled_regex": compiled_regex,
        "compiled_exclusion_regex": compiled_exclusion_regex,
        "sources": sources,
        "source_by_code": source_by_code,
        "exact": exact,
        "exact_by_gene_id": exact_by_gene_id,
        "cautions": cautions,
        "bridges": bridges,
        "bridge_regex": bridge_regex,
    }


def source_urls(codes: list[str], rulebook: dict[str, Any]) -> str:
    urls = []
    for code in unique_in_order(codes):
        row = rulebook["source_by_code"].get(code)
        if row is None:
            continue
        url = clean_text(row.get("DOI / URL", ""))
        if url:
            urls.append(url)
    return join_unique(urls)


def source_citations(codes: list[str], rulebook: dict[str, Any]) -> str:
    citations = []
    for code in unique_in_order(codes):
        row = rulebook["source_by_code"].get(code)
        if row is None:
            continue
        author = clean_text(row.get("Authors", ""))
        year = clean_text(row.get("Year", ""))
        title = clean_text(row.get("Title", ""))
        citations.append(f"{code}: {author} ({year}) — {title}")
    return " | ".join(citations)

# Positional catalogue

def build_s3(
    score3_long: pd.DataFrame,
    score3_unique: pd.DataFrame,
    literature: pd.DataFrame,
    s2: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    require_columns(
        score3_long,
        (
            "gene_id",
            "candidate_id",
            "lead_snp",
            "lead_bp",
            "gene_start_bp",
            "gene_end_bp",
            "position_score",
        ),
        "score3 long",
    )
    require_columns(score3_unique, ("gene_id", "maximum_position_score"), "score3 unique")
    require_columns(literature, ("candidate_gene_id", "gene_function", "supported_any"), "Step12 literature")
    require_columns(
        s2,
        (
            "SNP_ID",
            "chromosome",
            "position_bp",
            *SCAN_FLAGS,
            "shared_exact_lead_raw",
            "shared_exact_lead_boxcox",
        ),
        "Step08 S2",
    )

    if (
        not score3_unique["gene_id"].is_unique
        or not literature["candidate_gene_id"].is_unique
        or not s2["SNP_ID"].is_unique
    ):
        raise ValueError("Expected unique gene IDs in score3/Step12 and marker IDs in S2")
    if not pd.to_numeric(score3_long["position_score"], errors="raise").eq(3).all():
        raise ValueError("Score-3 long table contains rows with other scores")
    if not pd.to_numeric(score3_unique["maximum_position_score"], errors="raise").eq(3).all():
        raise ValueError("Score-3 unique table contains genes with other scores")

    for rec in score3_long.itertuples(index=False):
        if not (int(rec.gene_start_bp) <= int(rec.lead_bp) <= int(rec.gene_end_bp)):
            raise ValueError(f"Gene {rec.gene_id} marker {rec.lead_snp} is not intragenic")
    if set(score3_unique["gene_id"]) != set(score3_long["gene_id"]):
        raise ValueError("Score-3 long and unique files contain different genes")

    missing = set(score3_unique["gene_id"]) - set(literature["candidate_gene_id"])
    if missing:
        raise ValueError(
            f"{len(missing)} score-3 genes absent from Step12 annotations: {sorted(missing)[:8]}"
        )
    missing_leads = set(score3_long["lead_snp"]) - set(s2["SNP_ID"])
    if missing_leads:
        raise ValueError(
            f"Robust lead SNPs absent from Step08 S2: {sorted(missing_leads)[:8]}"
        )

    annotated = score3_unique.merge(
        literature,
        left_on="gene_id",
        right_on="candidate_gene_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_step12"),
    )
    if len(annotated) != len(score3_unique):
        raise AssertionError("Annotation join altered score-3 gene count")

    flags = s2[
        [
            "SNP_ID",
            "chromosome",
            "position_bp",
            *SCAN_FLAGS,
            "shared_exact_lead_raw",
            "shared_exact_lead_boxcox",
        ]
    ].copy()
    for key in (*SCAN_FLAGS, "shared_exact_lead_raw", "shared_exact_lead_boxcox"):
        flags[key] = as_boolean(flags[key], key)

    matches = score3_long.merge(
        flags,
        left_on="lead_snp",
        right_on="SNP_ID",
        how="left",
        validate="many_to_one",
    )
    if matches["SNP_ID"].isna().any():
        raise AssertionError("Missing lead SNP following S2 join")
    if not (
        pd.to_numeric(matches["lead_bp"]) == pd.to_numeric(matches["position_bp"])
    ).all():
        raise ValueError("Score-3 and S2 SNP positions disagree")

    chr_g = matches["gff_chromosome"].astype(str).str.extract(r"([1-7])")[0]
    chr_s = matches[
        "chromosome_y" if "chromosome_y" in matches else "chromosome"
    ].astype(str).str.extract(r"([1-7])")[0]
    if chr_g.isna().any() or chr_s.isna().any() or not chr_g.eq(chr_s).all():
        raise ValueError("Score-3 and S2 SNP chromosome mismatch")

    summary = []
    for gene, group in matches.groupby("gene_id", sort=False):
        raw = bool(group["shared_exact_lead_raw"].any())
        bc = bool(group["shared_exact_lead_boxcox"].any())
        summary.append(
            {
                "gene_id": gene,
                "score3_overlapping_robust_lead_snps": ";".join(
                    dict.fromkeys(group["lead_snp"].astype(str))
                ),
                "score3_candidate_regions": ";".join(
                    dict.fromkeys(group["candidate_id"].astype(str))
                ),
                "n_score3_robust_leads": int(group["lead_snp"].nunique()),
                **{flag: bool(group[flag].any()) for flag in SCAN_FLAGS},
                "overlaps_shared_exact_lead_raw": raw,
                "overlaps_shared_exact_lead_boxcox": bc,
                "overlapping_shared_lead_representation": (
                    "Raw; Box-Cox"
                    if raw and bc
                    else "Raw"
                    if raw
                    else "Box-Cox"
                    if bc
                    else "None"
                ),
            }
        )

    s3 = annotated.merge(
        pd.DataFrame(summary), on="gene_id", how="inner", validate="one_to_one"
    )
    inherited = as_boolean(s3["supported_any"], "supported_any")
    s3["inherited_step12_direct_literature_match"] = inherited
    # Retain both direct literature evidence fields for auditing.
    s3["inherited_direct_literature_match"] = inherited
    s3["positional_eligibility_score3"] = True
    return s3, matches

# Workbook-driven evidence matching

def _match_rule(
    row_index: int,
    rule: dict[str, Any],
    record: dict[str, Any],
    annotations: list[str],
    rulebook: dict[str, Any],
) -> tuple[bool, str]:
    rule_type = normalize_annotation(rule["Rule type"])
    target = clean_text(rule["Target field"])
    pattern = clean_text(rule["Pattern or identifier"])

    if rule_type == "regex":
        if normalize_annotation(target) != "annotation":
            target_values = [normalize_annotation(record.get(target, ""))]
        else:
            target_values = annotations
        rx = rulebook["compiled_regex"][row_index]
        exclusion_rx = rulebook["compiled_exclusion_regex"].get(row_index)
        for value in target_values:
            if value and rx.search(value):
                if exclusion_rx is not None and exclusion_rx.search(value):
                    continue
                return True, value
        return False, ""

    if rule_type in {"pfam_exact", "interpro_exact"}:
        tokens = token_options(record.get(target, ""))
        wanted = pattern.casefold()
        return (wanted in tokens, pattern if wanted in tokens else "")

    raise AssertionError(f"Unexpected validated rule type: {rule_type}")


def _keyword_cautions(keyword_names: list[str], rulebook: dict[str, Any]) -> list[dict[str, Any]]:
    """Attach explicit caution rows conservatively, without biological alias tables."""
    matched = []
    normalized_keywords = [normalize_annotation(x) for x in keyword_names]
    for row in rulebook["cautions"].to_dict("records"):
        topic = normalize_annotation(row["Keyword / topic"])
        if not topic:
            continue
        # Exact/containment handles e.g. 'MLO / mlo' vs 'MLO / mlo alleles'
        # without introducing a second biological synonym dictionary in Python.
        if any(topic == k or topic in k or k in topic for k in normalized_keywords):
            matched.append(row)
    return matched


def match_literature_keywords(record: dict[str, Any], rulebook: dict[str, Any]) -> dict[str, Any]:
    annotations = annotation_options(record)
    raw_matches: list[dict[str, Any]] = []

    for idx, row in rulebook["rules"].iterrows():
        rule = row.to_dict()
        matched, matched_value = _match_rule(idx, rule, record, annotations, rulebook)
        if not matched:
            continue
        keyword_name = clean_text(rule["Keyword / gene family"])
        meta = rulebook["keyword_by_name"][keyword_name]
        raw_matches.append(
            {
                "keyword": keyword_name,
                "rule_type": clean_text(rule["Rule type"]),
                "target_field": clean_text(rule["Target field"]),
                "pattern": clean_text(rule["Pattern or identifier"]),
                "confidence": clean_text(rule["Match confidence"]),
                "matched_value": matched_value,
                "reason": clean_text(rule["Reason"]),
                "positive_use": bool(meta["positive_use"]),
                "functional_shortlist_policy": clean_text(meta["Functional shortlist policy"]),
                "shortlist_rationale": clean_text(meta["Shortlist rationale"]),
                "functional_shortlist_eligible": bool(
                    meta["positive_use"]
                    and normalize_annotation(meta["Functional shortlist policy"]) == "functional rule"
                ),
            }
        )

    keyword_names = unique_in_order(m["keyword"] for m in raw_matches)
    positive_names = unique_in_order(m["keyword"] for m in raw_matches if m["positive_use"])
    functional_shortlist_names = unique_in_order(
        m["keyword"] for m in raw_matches if m["functional_shortlist_eligible"]
    )
    metadata = [rulebook["keyword_by_name"][name] for name in keyword_names]
    positive_metadata = [rulebook["keyword_by_name"][name] for name in positive_names]
    shortlist_metadata = [rulebook["keyword_by_name"][name] for name in functional_shortlist_names]

    source_codes = unique_in_order(
        code for meta in metadata for code in split_codes(meta.get("Source codes", ""))
    )
    cautions = _keyword_cautions(keyword_names, rulebook)

    return {
        "matches": raw_matches,
        "keyword_names": keyword_names,
        "positive_keyword_names": positive_names,
        "functional_shortlist_names": functional_shortlist_names,
        "roles": unique_in_order(clean_text(m.get("RLS role classification", "")) for m in metadata),
        "evidence_grades": unique_in_order(clean_text(m.get("Evidence grade", "")) for m in metadata),
        "evidence_bases": unique_in_order(clean_text(m.get("Evidence basis", "")) for m in metadata),
        "positive_use_labels": unique_in_order(clean_text(m.get("Use as positive keyword?", "")) for m in metadata),
        "shortlist_policies": unique_in_order(clean_text(m.get("Functional shortlist policy", "")) for m in metadata),
        "shortlist_rationales": unique_in_order(clean_text(m.get("Shortlist rationale", "")) for m in metadata),
        "source_codes": source_codes,
        "positive_source_codes": unique_in_order(
            code
            for meta in positive_metadata
            for code in split_codes(meta.get("Source codes", ""))
        ),
        "shortlist_source_codes": unique_in_order(
            code
            for meta in shortlist_metadata
            for code in split_codes(meta.get("Source codes", ""))
        ),
        "cautions": cautions,
        "has_any_match": bool(keyword_names),
        "has_positive_match": bool(positive_names),
        "has_functional_shortlist_match": bool(functional_shortlist_names),
    }


def identifier_options(record: dict[str, Any]) -> list[str]:
    """Collect current and legacy barley IDs without treating a boolean evidence flag as a match."""
    values: list[str] = []
    scalar_fields = (
        "gene_id",
        "candidate_gene_id",
        "current_gene_id",
        "morex_v3_gene_id",
        "morex_v1_gene_id",
        "legacy_gene_id",
    )
    list_fields = (
        "high_confidence_aliases",
        "matched_literature_identifiers",
    )
    for field in scalar_fields:
        if field in record:
            value = clean_text(record.get(field, ""))
            if value:
                values.append(value)
    for field in list_fields:
        if field not in record:
            continue
        text = clean_text(record.get(field, ""))
        if not text:
            continue
        values.extend(x.strip() for x in re.split(r"[;,|]", text) if x.strip())
    return unique_in_order(values)


def match_exact_genes(record: dict[str, Any], rulebook: dict[str, Any]) -> dict[str, Any]:
    candidate_ids = identifier_options(record)

    rows: list[dict[str, Any]] = []
    matched_input_ids: list[str] = []
    for gene_id in candidate_ids:
        hits = rulebook["exact_by_gene_id"].get(gene_id.casefold(), [])
        if hits:
            matched_input_ids.append(gene_id)
            rows.extend(hits)

    # De-duplicate on the workbook's identifying fields.
    dedup = {}
    for row in rows:
        key = (
            clean_text(row.get("Barley gene ID as reported", "")),
            clean_text(row.get("Gene symbol", "")),
            clean_text(row.get("Source code", "")),
        )
        dedup[key] = row
    rows = list(dedup.values())

    return {
        "rows": rows,
        "matched_input_ids": unique_in_order(matched_input_ids),
        "gene_ids": unique_in_order(clean_text(r.get("Barley gene ID as reported", "")) for r in rows),
        "symbols": unique_in_order(clean_text(r.get("Gene symbol", "")) for r in rows),
        "keyword_names": unique_in_order(clean_text(r.get("Keyword / gene family", "")) for r in rows),
        "source_codes": unique_in_order(
            code for r in rows for code in split_codes(r.get("Source code", ""))
        ),
        "has_match": bool(rows),
    }


def match_mechanistic_bridges(record: dict[str, Any], rulebook: dict[str, Any]) -> dict[str, Any]:
    annotations = annotation_options(record)
    matches = []
    for idx, row in rulebook["bridges"].iterrows():
        rx = rulebook["bridge_regex"][idx]
        matched_value = next((a for a in annotations if rx.search(a)), "")
        if not matched_value:
            continue
        rec = row.to_dict()
        rec["matched_value"] = matched_value
        matches.append(rec)

    return {
        "rows": matches,
        "names": unique_in_order(clean_text(r.get("Bridge annotation", "")) for r in matches),
        "rationales": unique_in_order(clean_text(r.get("Mechanistic rationale", "")) for r in matches),
        "source_codes": unique_in_order(
            code
            for r in matches
            for col in ("RLS process source codes", "Context source codes")
            for code in split_codes(r.get(col, ""))
        ),
        "cautions": unique_in_order(clean_text(r.get("Caution", "")) for r in matches),
        "has_match": bool(matches),
    }


def prioritise(s3: pd.DataFrame, rulebook: dict[str, Any]) -> pd.DataFrame:
    reviewed = []

    for rec in s3.to_dict("records"):
        keyword = match_literature_keywords(rec, rulebook)
        exact = match_exact_genes(rec, rulebook)
        bridge = match_mechanistic_bridges(rec, rulebook)
        inherited_exact = bool(rec["inherited_step12_direct_literature_match"])

        # Step12 supported_any is audit-only. Exact support must be reproducible by an
        # identifier in the workbook (current ID, high-confidence alias, or matched
        # literature identifier).
        exact_route = bool(exact["has_match"])
        functional_route = bool(keyword["has_functional_shortlist_match"])
        literature_rulebook_supported = bool(functional_route or exact_route)
        exploratory_bridge = bool(bridge["has_match"])
        contextual_keyword = bool(keyword["has_positive_match"] and not functional_route)
        first_pass = bool(keyword["has_positive_match"] or exact_route or exploratory_bridge)

        if literature_rulebook_supported and exploratory_bridge:
            route = "Literature-supported shortlist + mechanistic bridge"
        elif functional_route and exact_route:
            route = "Functional literature rule + exact gene match"
        elif functional_route:
            route = "Functional literature rule"
        elif exact_route:
            route = "Exact literature gene match"
        elif exploratory_bridge:
            route = "Mechanistic bridge only"
        elif contextual_keyword:
            route = "Contextual literature match only"
        else:
            route = "No rulebook evidence route"

        # Step 12 evidence that cannot be reproduced against Exact gene mapping
        # stays visible for audit but never enters Data5 on its own.
        legacy_crosswalk_unconfirmed = bool(inherited_exact and not exact["has_match"])
        needs_review = bool(legacy_crosswalk_unconfirmed and not functional_route)

        all_source_codes = unique_in_order(
            keyword["source_codes"] + exact["source_codes"] + bridge["source_codes"]
        )
        positive_source_codes = unique_in_order(
            keyword["shortlist_source_codes"] + exact["source_codes"]
        )

        caution_text = unique_in_order(
            clean_text(c.get("What the evidence actually says", ""))
            for c in keyword["cautions"]
        )
        caution_types = unique_in_order(
            clean_text(c.get("Caution type", "")) for c in keyword["cautions"]
        )

        reviewed.append(
            {
                **rec,
                # Rulebook evidence fields
                "literature_rulebook_supported": literature_rulebook_supported,
                "workbook_keyword_match": keyword["has_any_match"],
                "workbook_positive_keyword_match": keyword["has_positive_match"],
                "workbook_functional_shortlist_match": keyword["has_functional_shortlist_match"],
                "workbook_matched_keywords": join_unique(keyword["keyword_names"]),
                "workbook_positive_keywords": join_unique(keyword["positive_keyword_names"]),
                "workbook_functional_shortlist_keywords": join_unique(keyword["functional_shortlist_names"]),
                "workbook_keyword_roles": join_unique(keyword["roles"], " | "),
                "workbook_keyword_evidence_grades": join_unique(keyword["evidence_grades"]),
                "workbook_keyword_evidence_basis": join_unique(keyword["evidence_bases"], " | "),
                "workbook_positive_use_labels": join_unique(keyword["positive_use_labels"]),
                "workbook_shortlist_policies": join_unique(keyword["shortlist_policies"], " | "),
                "workbook_shortlist_rationales": join_unique(keyword["shortlist_rationales"], " | "),
                "workbook_keyword_match_details_json": json.dumps(
                    keyword["matches"], ensure_ascii=False, separators=(",", ":")
                ),
                "workbook_exact_gene_match": exact["has_match"],
                "workbook_exact_gene_matched_input_ids": join_unique(exact["matched_input_ids"]),
                "workbook_exact_gene_ids": join_unique(exact["gene_ids"]),
                "workbook_exact_gene_symbols": join_unique(exact["symbols"]),
                "workbook_exact_gene_keywords": join_unique(exact["keyword_names"]),
                "exact_gene_literature_route": exact_route,
                "step12_legacy_crosswalk_unconfirmed": legacy_crosswalk_unconfirmed,
                "mechanistic_bridge_match": exploratory_bridge,
                "mechanistic_bridge_annotations": join_unique(bridge["names"]),
                "mechanistic_bridge_rationale": join_unique(bridge["rationales"], " | "),
                "mechanistic_bridge_cautions": join_unique(bridge["cautions"], " | "),
                "rulebook_source_ids": join_unique(all_source_codes),
                "rulebook_source_dois_or_urls": source_urls(all_source_codes, rulebook),
                "rulebook_source_citations": source_citations(all_source_codes, rulebook),
                "positive_evidence_source_ids": join_unique(positive_source_codes),
                "positive_evidence_source_dois_or_urls": source_urls(positive_source_codes, rulebook),
                "rulebook_caution_types": join_unique(caution_types, " | "),
                "rulebook_cautions": join_unique(caution_text, " | "),
                # Selection and audit fields
                "first_pass_selected": first_pass,
                "first_pass_selection_route": route,
                "first_pass_matched_annotations": join_unique(
                    [m["matched_value"] for m in keyword["matches"]]
                    + [r.get("matched_value", "") for r in bridge["rows"]]
                ),
                "first_pass_mechanism_categories": join_unique(
                    keyword["keyword_names"] + bridge["names"]
                ),
                "second_pass_matched_annotation": "",
                "criterion_2_annotation_specificity": (
                    "Workbook Functional shortlist policy: Functional rule or exact-gene-only route"
                ),
                "criterion_2_passes": literature_rulebook_supported,
                "criterion_3_RLS_mechanism": route,
                "criterion_3_passes": literature_rulebook_supported,
                "criterion_3_source_ids": join_unique(positive_source_codes),
                "criterion_3_source_dois": source_urls(positive_source_codes, rulebook),
                "second_pass_justification": (
                    "Selected by a Functional rule and/or exact workbook gene match."
                    if literature_rulebook_supported
                    else "Exploratory mechanistic bridge only; excluded from literature-supported shortlist."
                    if exploratory_bridge
                    else "Positive literature context is too broad for final prioritisation; exact gene match required."
                    if contextual_keyword
                    else "No qualifying functional workbook rule or exact-gene match."
                ),
                "requires_manual_rule_review": needs_review,
                "final_selected": literature_rulebook_supported,
                "verified_exact_gene_literature_match": (
                    "Workbook exact gene-ID/alias match"
                    if exact["has_match"]
                    else "Step12 literature hit retained for audit only; not reproduced in Exact gene mapping"
                    if inherited_exact
                    else "Not established"
                ),
            }
        )

    audit = pd.DataFrame(reviewed)
    if len(audit) != len(s3) or not audit["gene_id"].is_unique:
        raise AssertionError("Rulebook audit changed gene identities")
    if not audit["positional_eligibility_score3"].all():
        raise AssertionError("Non-score-3 input in biological prioritisation")

    # Hard safeguards: neither bridge-only nor broad contextual keyword matches can
    # become final-selected without a Functional rule or exact gene match.
    bridge_only = audit["mechanistic_bridge_match"] & ~audit["literature_rulebook_supported"]
    if audit.loc[bridge_only, "final_selected"].any():
        raise AssertionError("Mechanistic bridge leaked into final literature-supported shortlist")
    context_only = (
        audit["workbook_positive_keyword_match"]
        & ~audit["workbook_functional_shortlist_match"]
        & ~audit["workbook_exact_gene_match"]
    )
    if audit.loc[context_only, "final_selected"].any():
        raise AssertionError("Context-only workbook match leaked into final shortlist")

    return audit

# Pipeline entry point

def run(root: Path, rulebook_path: Path | None = None) -> dict[str, Any]:
    branch = configured_path("results", root=root)
    step08 = configured_path("results/08_loci/supplementary_S2_unique_lead_SNPs.csv", root=root)
    score_long = configured_path("results/11_candidate_genes/score3_gene_lead_matches_long.csv", root=root)
    score_unique = configured_path("results/11_candidate_genes/score3_candidate_genes_unique.csv", root=root)
    literature = configured_path("results/12_literature_support/primary_candidate_genes_annotated_with_literature.csv", root=root)

    if rulebook_path is None:
        rulebook_path = configured_path(DEFAULT_RULEBOOK_REL, root=root)
    elif not rulebook_path.is_absolute():
        rulebook_path = root / rulebook_path
    rulebook_path = rulebook_path.resolve()

    for path in (step08, score_long, score_unique, literature, rulebook_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required input not found: {path}")

    rulebook = load_rulebook(rulebook_path)

    s2 = pd.read_csv(step08, dtype={"SNP_ID": str, "chromosome": str}, low_memory=False)
    long = pd.read_csv(score_long, dtype={"gene_id": str, "lead_snp": str}, low_memory=False)
    unique = pd.read_csv(score_unique, dtype={"gene_id": str}, low_memory=False)
    lit = pd.read_csv(literature, dtype={"candidate_gene_id": str}, low_memory=False)

    s3, matches = build_s3(long, unique, lit, s2)
    audit = prioritise(s3, rulebook)

    output = configured_path("results/12_literature_support/candidate_prioritisation", root=root)
    output.mkdir(parents=True, exist_ok=True)

    s3.to_csv(output / "supplementary_S3_positional_genes.csv", index=False)
    matches.to_csv(output / "supplementary_S3_gene_lead_matches.csv", index=False)
    audit.to_csv(output / "candidate_gene_prioritisation_audit.csv", index=False)
    audit.loc[audit["first_pass_selected"]].to_csv(
        output / "candidate_gene_first_pass_shortlist.csv", index=False
    )
    # Export the workbook evidence audit for first-pass candidates.
    audit.loc[audit["first_pass_selected"]].to_csv(
        output / "candidate_gene_second_pass_audit.csv", index=False
    )

    shortlist = audit.loc[audit["final_selected"]].copy()
    shortlist.to_csv(output / "supplementary_Data5_candidate_gene_shortlist.csv", index=False)

    bridges = audit.loc[audit["mechanistic_bridge_match"]].copy()
    bridges.to_csv(output / "mechanistic_bridge_candidates.csv", index=False)

    pending = audit.loc[audit["requires_manual_rule_review"]].copy()
    pending.to_csv(output / "annotations_requiring_manual_review.csv", index=False)

    manifest = {
        "method": "Workbook-driven post-hoc biological curation (not preregistered)",
        "rulebook": {
            "path": str(rulebook_path),
            "sha256": rulebook["sha256"],
            "sheets": list(RULEBOOK_SHEETS),
            "keyword_groups": int(len(rulebook["keywords"])),
            "matching_rules": int(len(rulebook["rules"])),
            "exact_gene_records": int(len(rulebook["exact"])),
            "mechanistic_bridge_rules": int(len(rulebook["bridges"])),
        },
        "positional_eligibility": (
            "Step11 direct overlap with a robust Step08 lead SNP belonging to an accepted "
            "Step09 candidate region, score 3 only"
        ),
        "literature_keyword_route": (
            "Matching rules -> Keyword master. All positive matches are audited, but only "
            "keyword groups labelled 'Functional rule' in Functional shortlist policy can "
            "qualify generically for Data5."
        ),
        "exact_gene_route": (
            "Exact gene mapping cross-checked against current gene ID, high-confidence aliases "
            "and matched literature identifiers. Step12 supported_any is audit-only."
        ),
        "mechanistic_bridge_route": (
            "Mechanistic bridges sheet; exploratory audit only and never sufficient for final_selected"
        ),
        "final_selection": (
            "score-3 positional eligibility AND (Functional rule match OR exact workbook gene match)"
        ),
        "sharing": (
            "Exact identical PLINK lead per representation: AI raw AND visual raw; "
            "AI Box-Cox AND visual Box-Cox, independently"
        ),
        "not_filters": [
            "GWAS p-value rank",
            "AI vs Visual label",
            "shared lead status",
            "region count",
            "fixed number of final genes",
            "mechanistic bridge alone",
        ],
        "counts": {
            "score3_genes": int(len(s3)),
            "first_pass_any_evidence_route": int(audit["first_pass_selected"].sum()),
            "positive_keyword_context_matches": int(audit["workbook_positive_keyword_match"].sum()),
            "functional_shortlist_rule_matches": int(audit["workbook_functional_shortlist_match"].sum()),
            "literature_rulebook_supported": int(audit["literature_rulebook_supported"].sum()),
            "final_selected": int(len(shortlist)),
            "mechanistic_bridge_matches": int(audit["mechanistic_bridge_match"].sum()),
            "bridge_only": int(
                (audit["mechanistic_bridge_match"] & ~audit["literature_rulebook_supported"]).sum()
            ),
            "workbook_exact_gene_matches": int(audit["workbook_exact_gene_match"].sum()),
            "inherited_step12_direct_literature_matches": int(
                audit["inherited_step12_direct_literature_match"].sum()
            ),
            "manual_crosswalk_review": int(len(pending)),
        },
        "data5_status": (
            "WORKBOOK-DRIVEN LITERATURE SHORTLIST; broad contextual family matches and "
            "mechanistic bridges are exported/audited but cannot enter Data5 by themselves. "
            "Rows flagged for manual review are otherwise-unsupported legacy Step12 literature "
            "hits not reproduced against the workbook Exact gene mapping. A legacy crosswalk "
            "mismatch is also recorded separately when a gene is independently selected by a "
            "Functional rule."
        ),
        "source_tables": [
            str(step08),
            str(score_long),
            str(score_unique),
            str(literature),
            str(rulebook_path),
        ],
    }
    (output / "prioritisation_methods.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )

    print("Canonical rulebook:", rulebook_path)
    print("Rulebook SHA256:", rulebook["sha256"])
    print(
        "Score-3 genes:",
        len(s3),
        " Literature-supported final routes:",
        int(audit["literature_rulebook_supported"].sum()),
        " Final shortlist:",
        len(shortlist),
        " Mechanistic bridges:",
        int(audit["mechanistic_bridge_match"].sum()),
        " Manual crosswalk review:",
        len(pending),
    )
    print("Outputs:", output)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--rulebook",
        type=Path,
        default=None,
        help=(
            "Canonical literature rulebook. Relative paths are resolved under --repo-root. "
            "Default: data/annotation/Leaf2Loci_Ramularia_Rulebook.xlsx"
        ),
    )
    args = parser.parse_args()
    run(args.repo_root.resolve(), args.rulebook)


if __name__ == "__main__":
    main()
