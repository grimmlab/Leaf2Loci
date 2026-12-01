#!/usr/bin/env python3
"""Export five supplementary data CSVs from pipeline outputs.

Inputs: Steps 07–08, 11 and 12b.
Outputs: results/16_supplementary/ (five CSV exports).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

import sys
SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
from pipeline_utils import configured_path


DEFAULT_ROOT = Path(__file__).resolve().parents[2]

SOURCE_FILES = {
    "S1": "07_gwas_qc/supplementary_S1_significant_SNPs.csv",
    "S2": "08_loci/supplementary_S2_unique_lead_SNPs.csv",
    "S3": (
        "12_literature_support/candidate_prioritisation/"
        "supplementary_S3_positional_genes.csv"
    ),
    "S3b": "11_candidate_genes/score3_gene_lead_matches_long.csv",
    "Data5": (
        "12_literature_support/candidate_prioritisation/"
        "supplementary_Data5_candidate_gene_shortlist.csv"
    ),
}

OUTPUT_FILES = {
    "S1": "Supplementary_Data_S1_significant_SNPs.csv",
    "S2": "Supplementary_Data_S2_unique_lead_SNPs.csv",
    "S3": "Supplementary_Data_S3_robust_score3_genes.csv",
    "S3b": "Supplementary_Data_S3b_gene_lead_SNP_overlaps.csv",
    "Data5": "Supplementary_Data_5_candidate_gene_shortlist.csv",
}

S1 = (
    "snp_id", "CHR", "POS", "minor_allele_count", "true_maf",
    "p_ai_raw", "effect_ai_raw", "se_ai_raw",
    "p_visual_raw", "effect_visual_raw", "se_visual_raw",
    "p_ai_boxcox", "effect_ai_boxcox", "se_ai_boxcox",
    "p_visual_boxcox", "effect_visual_boxcox", "se_visual_boxcox",
    "shared_significant_raw", "shared_significant_boxcox",
)

S2 = (
    "SNP_ID", "chromosome", "position_bp", "best_lead_p", "locus_ids",
    "is_lead_ai_raw", "is_lead_visual_raw", "shared_exact_lead_raw",
    "is_lead_ai_boxcox", "is_lead_visual_boxcox",
    "shared_exact_lead_boxcox",
)

S3 = (
    "gene_id", "gene_function", "gff_chromosome",
    "gene_start_bp", "gene_end_bp",
    "score3_candidate_regions", "phenotype_combinations",
    "score3_overlapping_robust_lead_snps", "best_robust_p",
    "is_lead_ai_raw", "is_lead_visual_raw",
    "is_lead_ai_boxcox", "is_lead_visual_boxcox",
    "overlapping_shared_lead_representation",
    "ramularia_keywords",
    "inherited_direct_literature_match",
    "supporting_studies",
    "matched_literature_identifiers",
    "evidence_types",
)

# S3b source columns from the Step 11 gene–lead-SNP table.
S3B_SOURCE = (
    "candidate_id",
    "gene_id",
    "chromosome",
    "lead_snp",
    "lead_bp",
    "lead_p",
    "gene_start_bp",
    "gene_end_bp",
    "position_score",
)

S3B_COLUMNS = (
    "gene_id",
    "candidate_region_ids",
    "chromosome",
    "overlapping_lead_snp",
    "lead_position_bp",
    "lead_p",
    "gene_start_bp",
    "gene_end_bp",
)

DATA5 = (
    "gene_id", "gene_function", "gff_chromosome",
    "gene_start_bp", "gene_end_bp",
    "score3_candidate_regions",
    "score3_overlapping_robust_lead_snps",
    "best_robust_p", "phenotype_combinations",
    "overlapping_shared_lead_representation",
    "inherited_direct_literature_match",
    "supporting_studies",
    "matched_literature_identifiers",
    "first_pass_selection_route",
    "criterion_2_annotation_specificity",
    "criterion_3_RLS_mechanism",
    "criterion_3_source_dois",
    "second_pass_justification",
)

RENAME = {
    "score3_candidate_regions": "robust_candidate_region_ids",
    "phenotype_combinations": "robust_region_phenotype_support",
    "score3_overlapping_robust_lead_snps": "overlapping_robust_lead_snps",
    "overlapping_shared_lead_representation": "shared_exact_lead_representation",
    "criterion_2_annotation_specificity": "annotation_specificity",
    "criterion_3_RLS_mechanism": "RLS_mechanism_evidence",
    "criterion_3_source_dois": "mechanism_source_dois",
    "second_pass_justification": "biological_justification",
}

LEAD_FLAGS = (
    ("is_lead_ai_raw", "AI raw"),
    ("is_lead_visual_raw", "Visual raw"),
    ("is_lead_ai_boxcox", "AI Box-Cox"),
    ("is_lead_visual_boxcox", "Visual Box-Cox"),
)


def require_columns(df, fields, label):
    missing = sorted(set(fields) - set(df.columns))
    if missing:
        raise ValueError(f"{label}: missing columns {missing}")


def flags(series, description):
    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
    }
    parsed = series.astype(str).str.strip().str.lower().map(mapping)

    if parsed.isna().any():
        raise ValueError(f"{description}: incomplete Boolean column")

    return parsed.astype(bool)


def unique_key(df, key, label):
    if df[key].isna().any() or df[key].astype(str).str.strip().eq("").any():
        raise ValueError(f"{label}: empty {key}")

    if df[key].duplicated().any():
        raise ValueError(f"{label}: duplicate {key}")


def select(df, columns, label):
    require_columns(df, columns, label)
    return df.loc[:, list(columns)].copy().rename(columns=RENAME)


def export_s3b(long_matches, s3, s2):
    """
    Produce one row per unique score-3 gene–lead-SNP pair.

    Repeated pairs across accepted candidate regions are combined,
    retaining all corresponding candidate-region identifiers.

    No additional biological or statistical selection is performed.
    """

    require_columns(long_matches, S3B_SOURCE, "S3b source")

    match = long_matches.loc[:, list(S3B_SOURCE)].copy()

    if match.empty:
        raise ValueError("S3b: empty Step-11 score-3 long table")

    # Require positional score 3 for every association.
    scores = pd.to_numeric(match["position_score"], errors="raise")

    if not scores.eq(3).all():
        raise ValueError("S3b contains non-score-3 associations")

    numeric = (
        "lead_bp",
        "lead_p",
        "gene_start_bp",
        "gene_end_bp",
    )

    for col in numeric:
        match[col] = pd.to_numeric(match[col], errors="raise")

    # Verify intragenic overlap.
    inside_gene = match["lead_bp"].between(
        match["gene_start_bp"],
        match["gene_end_bp"],
    )

    if not inside_gene.all():
        raise ValueError("S3b: lead SNP outside its annotated gene interval")

    pair_keys = ["gene_id", "lead_snp"]

    # A repeated pair may belong to several robust regions, but its
    # genomic coordinates must remain consistent.
    for field in (
        "chromosome",
        "lead_bp",
        "gene_start_bp",
        "gene_end_bp",
    ):
        inconsistent = (
            match.groupby(pair_keys)[field]
            .nunique(dropna=False)
            .gt(1)
            .any()
        )

        if inconsistent:
            raise ValueError(
                f"S3b: inconsistent {field} within a gene–SNP pair"
            )

    if match[["gene_id", "lead_snp", "candidate_id"]].isna().any().any():
        raise ValueError("S3b: missing association identifiers")

    # Combine repeated occurrences of the same gene–SNP pair.
    out = (
        match.groupby(pair_keys, sort=False, as_index=False)
        .agg(
            candidate_region_ids=(
                "candidate_id",
                lambda x: ";".join(dict.fromkeys(map(str, x))),
            ),
            chromosome=("chromosome", "first"),
            lead_position_bp=("lead_bp", "first"),
            lead_p=("lead_p", "min"),
            gene_start_bp=("gene_start_bp", "first"),
            gene_end_bp=("gene_end_bp", "first"),
        )
        .rename(columns={"lead_snp": "overlapping_lead_snp"})
    )

    out = out.loc[:, list(S3B_COLUMNS)].copy()

    # Validate against the unique-gene S3 catalogue.
    expected_pairs = {
        (str(row.gene_id), snp.strip())
        for row in s3.itertuples(index=False)
        for snp in str(
            row.score3_overlapping_robust_lead_snps
        ).split(";")
        if snp.strip()
    }

    observed_pairs = set(
        zip(
            out["gene_id"].astype(str),
            out["overlapping_lead_snp"].astype(str),
        )
    )

    if observed_pairs != expected_pairs:
        missing = expected_pairs - observed_pairs
        extra = observed_pairs - expected_pairs

        raise ValueError(
            "S3b/S3 gene–SNP crosswalk mismatch: "
            f"{len(missing)} missing and {len(extra)} additional pairs. "
            f"Examples: {list(missing)[:3]}, {list(extra)[:3]}"
        )

    # Every marker must also exist in the complete S2 lead catalogue.
    valid_leads = set(s2["SNP_ID"].astype(str))

    if not set(out["overlapping_lead_snp"]).issubset(valid_leads):
        raise ValueError("S3b contains a lead SNP absent from S2")

    return (
        out.sort_values(
            ["chromosome", "lead_position_bp", "gene_id"],
            kind="stable",
        )
        .reset_index(drop=True)
    )


def run(root):
    branch = configured_path("results", root=root)

    source_paths = {
        name: configured_path("results/" + relative, root=root)
        for name, relative in SOURCE_FILES.items()
    }

    for label, path in source_paths.items():
        if not path.is_file():
            raise FileNotFoundError(
                f"{label}: upstream source missing: {path}"
            )

    sources = {
        name: pd.read_csv(
            path,
            low_memory=False,
            keep_default_na=False,
        )
        for name, path in source_paths.items()
    }

    s1 = sources["S1"]
    s2 = sources["S2"]
    s3 = sources["S3"]
    s3b_long = sources["S3b"]
    d5 = sources["Data5"]

    for name, df, fields, key in (
        ("S1", s1, S1, "snp_id"),
        ("S2", s2, S2, "SNP_ID"),
        ("S3", s3, S3, "gene_id"),
        ("Data5", d5, DATA5, "gene_id"),
    ):
        require_columns(df, fields, name)
        unique_key(df, key, name)

    require_columns(
        s1,
        ("bonferroni_threshold", "significant_in_any_scan"),
        "S1 validation",
    )

    require_columns(
        s3,
        ("positional_eligibility_score3",),
        "S3 validation",
    )

    require_columns(
        d5,
        ("final_selected", "positional_eligibility_score3"),
        "Data5 validation",
    )

    # Validate source fields without recalculating them.
    if not flags(
        s1["significant_in_any_scan"],
        "S1 inclusion",
    ).all():
        raise ValueError("S1 contains non-significant entries")

    threshold = pd.to_numeric(
        s1["bonferroni_threshold"],
        errors="raise",
    )

    if threshold.nunique() != 1:
        raise ValueError("Inconsistent Bonferroni thresholds")

    for representation in ("raw", "boxcox"):
        ai = flags(
            s2[f"is_lead_ai_{representation}"],
            f"S2 AI {representation}",
        )

        visual = flags(
            s2[f"is_lead_visual_{representation}"],
            f"S2 Visual {representation}",
        )

        shared = flags(
            s2[f"shared_exact_lead_{representation}"],
            f"S2 shared {representation}",
        )

        if not shared.equals(ai & visual):
            raise ValueError(
                f"Inconsistent shared exact leads: {representation}"
            )

    if not flags(
        s3["positional_eligibility_score3"],
        "S3 eligibility",
    ).all():
        raise ValueError("S3 contains non-score-3 genes")

    if not flags(
        d5["final_selected"],
        "Data5 final selection",
    ).all():
        raise ValueError("Data5 contains non-selected genes")

    if not flags(
        d5["positional_eligibility_score3"],
        "Data5 positional eligibility",
    ).all():
        raise ValueError("Data5 contains non-score-3 genes")

    if not set(d5.gene_id).issubset(set(s3.gene_id)):
        raise ValueError("Data5 contains genes absent from S3")

    lead_ids = set(s2.SNP_ID.astype(str))

    for name, frame in (("S3", s3), ("Data5", d5)):
        for value in frame["score3_overlapping_robust_lead_snps"]:
            members = [
                x.strip()
                for x in str(value).split(";")
                if x.strip()
            ]

            if not members or not set(members).issubset(lead_ids):
                raise ValueError(
                    f"{name}: missing or unknown lead SNP: {value}"
                )

    # Create concise publication tables.
    clean = {
        "S1": select(s1, S1, "S1"),
        "S2": select(s2, S2, "S2"),
        "S3": select(s3, S3, "S3"),
        "S3b": export_s3b(s3b_long, s3, s2),
        "Data5": select(d5, DATA5, "Data5"),
    }

    # Compact, human-readable scan support for Data 5.
    clean["Data5"].insert(
        9,
        "intragenic_lead_selected_in",
        d5.apply(
            lambda row: "; ".join(
                label
                for col, label in LEAD_FLAGS
                if str(row[col]).strip().lower() in ("true", "1")
            ),
            axis=1,
        ),
    )

    if clean["Data5"]["intragenic_lead_selected_in"].eq("").any():
        raise ValueError("Data5 gene without intragenic lead support")

    if len(clean["Data5"].columns) != 19:
        raise AssertionError("Unexpected Data5 publication schema")

    # Write publication files only after all checks have passed.
    output = configured_path("results/16_supplementary", root=root)
    output.mkdir(parents=True, exist_ok=True)

    for name, frame in clean.items():
        frame.to_csv(
            output / OUTPUT_FILES[name],
            index=False,
        )

    manifest = {
        "purpose": (
            "Publication-only projection of validated scientific outputs. "
            "No analytical recalculation."
        ),
        "primary_model": "GRM + cross membership",
        "bonferroni_threshold": float(threshold.iloc[0]),
        "reference_genome": "Morex v3",
        "source_files": {
            name: str(path.relative_to(root))
            for name, path in source_paths.items()
        },
        "exported_files": {
            name: {
                "filename": OUTPUT_FILES[name],
                "rows": len(clean[name]),
                "columns": list(clean[name].columns),
            }
            for name in clean
        },
        "notes": {
            "S1": (
                "Union of significant SNPs. Effects are reported in "
                "their phenotype-specific scales."
            ),
            "S2": (
                "Exact PLINK lead SNP sharing is evaluated separately "
                "within raw and Box-Cox representations."
            ),
            "S3": (
                "Unique score-3 genes in accepted robust regions. "
                "Region-level phenotype support and individual "
                "intragenic lead selection are distinct."
            ),
            "S3b": (
                "One row per unique score-3 gene–robust-lead-SNP pair. "
                "Repeated pairs across candidate regions are combined, "
                "retaining all candidate IDs. Cross-checked with S3 and S2."
            ),
            "Data5": (
                "Final mechanism-oriented hypotheses selected by Step 12b. "
                "Pathway references do not necessarily establish direct "
                "experimental validation of the exact HORVU gene."
            ),
            "literature": (
                "Direct literature matches are inherited from Step 12 "
                "and have not been independently reverified."
            ),
            "precision": (
                "Numerical values retain source CSV precision."
            ),
        },
    }

    (
        output / "supplementary_export_manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    readme = f"""Publication-facing supplementary GWAS tables
Primary model: GRM + cross membership
Reference genome: Morex v3

S1 — {len(clean['S1'])} unique Bonferroni-significant SNPs
Union of the four primary 2025 GWAS scans.
Threshold: {threshold.iloc[0]:.12g}.
Effects and standard errors retain their phenotype-specific scales.

S2 — {len(clean['S2'])} unique PLINK lead SNPs
Includes exact-marker lead sharing within raw and Box-Cox separately.
These are not region-level locus-overlap counts.

S3 — {len(clean['S3'])} unique positional candidate genes
All genes overlap at least one robust Step-08 lead SNP within an
accepted Step-09 candidate region (positional score 3).

S3b — {len(clean['S3b'])} unique gene–lead-SNP pairs
One row per distinct intragenic gene–marker relationship.
Repeated occurrences across candidate regions are collapsed,
while all corresponding candidate-region IDs are preserved.
Coordinates refer to Morex v3.
Cross-checked against the marker lists in S3 and the lead catalogue S2.

Data 5 — {len(clean['Data5'])} final candidate genes
Mechanism-oriented hypotheses selected by Step 12b.
Literature support for biological processes is not equivalent to
independent experimental validation of the exact candidate gene.

All five tables are publication-only exports. The full scientific
source tables, original Step-11 matches and Step-12b prioritisation
audits remain unchanged in their original directories.
"""

    (
        output / "README_supplementary.txt"
    ).write_text(
        readme,
        encoding="utf-8",
    )

    print(f"Publication exports: {output}")

    for name, frame in clean.items():
        print(
            f"  {name}: {len(frame)} rows x "
            f"{len(frame.columns)} columns -> {OUTPUT_FILES[name]}"
        )

    print(
        "PASS: source consistency checks; "
        "scientific input files not modified"
    )

    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--repo-root",
        type=Path,
        default=DEFAULT_ROOT,
    )

    args = parser.parse_args()
    run(args.repo_root.resolve())


if __name__ == "__main__":
    main()
