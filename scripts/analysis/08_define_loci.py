#!/usr/bin/env python3
"""Define LD-based PLINK GWAS clumps for selected model.

Inputs: Step 06 GWAS outputs, Step 07 QC, final PLINK genotypes.
Outputs: results/08_loci/ or results/grm_only/08_loci/.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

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
        "default_output": "results/08_loci",
    },
    "sensitivity_grm_only": {
        "role": "sensitivity",
        "label": "GRM only",
        "default_output": "results/grm_only/08_loci",
    },
}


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
        "--output-dir",
        default=None,
        help=(
            "Repository-relative output directory. "
            "Defaults to results/08_loci for the primary "
            "model and results/grm_only/08_loci for GRM-only."
        ),
    )
    return parser.parse_args()


def resolve_repo_relative_path(
    value: str,
) -> Path:
    path = Path(value)
    if path.is_absolute():
        raise ValueError(
            f"Expected repository-relative path, observed absolute path: {path}"
        )
    return configured_path(path)


def reset_dir(path: Path) -> Path:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def require_columns(
    df: pd.DataFrame,
    required: list[str],
    label: str,
) -> None:
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(
            f"{label} is missing required columns:\n"
            + "\n".join(f"  - {column}" for column in missing)
        )


def normalize_chromosome(value: Any) -> str:
    text = str(value).strip()
    text = re.sub(r"^chr", "", text, flags=re.IGNORECASE)
    text = re.sub(r"H$", "", text, flags=re.IGNORECASE)
    return text


def chromosome_order(value: Any) -> int:
    match = re.search(r"(\d+)", str(value))
    return int(match.group(1)) if match else 10**9


def effect_direction(value: Any) -> str:
    if pd.isna(value):
        return "missing"
    value = float(value)
    if value > 0:
        return "positive"
    if value < 0:
        return "negative"
    return "zero"


def parse_secondary_snps(value: Any) -> list[str]:
    if pd.isna(value):
        return []

    text = str(value).strip()
    if text.upper() in {"", "NONE", "NA", "NAN"}:
        return []

    result: list[str] = []
    for item in text.split(","):
        item = item.strip()

        # PLINK commonly writes e.g. SNP_ID(1).
        if item.endswith(")") and "(" in item:
            item = item.rsplit("(", 1)[0]

        if item and item not in result:
            result.append(item)

    return result


def phenotype_metadata(
    config: dict[str, Any],
) -> dict[str, dict[str, str]]:
    out = {
        str(
            get_config_value(
                config,
                "phenotypes.ai.output_name_raw",
            )
        ): {
            "label": "AI median",
            "representation": "raw",
            "short": "AI_RAW",
        },
        str(
            get_config_value(
                config,
                "phenotypes.visual.output_name_raw",
            )
        ): {
            "label": "Visual midpoint",
            "representation": "raw",
            "short": "VIS_RAW",
        },
        str(
            get_config_value(
                config,
                "phenotypes.ai.output_name_boxcox",
            )
        ): {
            "label": "AI median",
            "representation": "Box-Cox",
            "short": "AI_BC",
        },
        str(
            get_config_value(
                config,
                "phenotypes.visual.output_name_boxcox",
            )
        ): {
            "label": "Visual midpoint",
            "representation": "Box-Cox",
            "short": "VIS_BC",
        },
    }

    if len(out) != 4:
        raise ValueError(
            "The four definitive phenotype names are not unique."
        )

    return out


def resolve_clumping_parameters(
    config: dict[str, Any],
) -> dict[str, Any]:
    p1_source = str(
        get_config_value(
            config,
            "loci.clumping.p1_source",
        )
    ).strip().lower()

    p2 = float(
        get_config_value(
            config,
            "loci.clumping.p2",
        )
    )

    r2 = float(
        get_config_value(
            config,
            "loci.clumping.r2",
        )
    )

    window_kb = optional_config_value(
        config,
        "loci.clumping.window_kb",
        None,
    )

    if window_kb is None:
        raise ValueError(
            "Step 08 requires a clumping window.\n"
            "Please set in config.yaml:\n"
            "loci:\n"
            "  clumping:\n"
            "    p1_source: bonferroni\n"
            "    p2: 1.0\n"
            "    r2: 0.5\n"
            "    window_kb: 5000"
        )

    window_kb = int(window_kb)

    if p1_source != "bonferroni":
        raise ValueError(
            f"Expected p1_source=bonferroni; observed {p1_source}."
        )

    # Validate clumping parameters.
    if not np.isclose(p2, 1.0, rtol=0.0, atol=1e-12):
        raise ValueError(
            f"Final locus definition expects p2=1.0; observed {p2}."
        )

    if not np.isclose(r2, 0.5, rtol=0.0, atol=1e-12):
        raise ValueError(
            f"Final locus definition expects r2=0.5; observed {r2}."
        )

    if window_kb != 5000:
        raise ValueError(
            f"Final locus definition expects window_kb=5000; observed {window_kb}."
        )

    return {
        "p2": p2,
        "r2": r2,
        "window_kb": window_kb,
    }


def load_marker_manifest(path: Path) -> pd.DataFrame:
    manifest = pd.read_csv(path, low_memory=False)

    require_columns(
        manifest,
        [
            "marker_index",
            "snp_id",
            "CHR",
            "POS",
            "minor_allele_count",
            "true_maf",
            "minor_allele_carrier_count",
            "minor_homozygote_count",
        ],
        "Step-07 marker MAC manifest",
    )

    manifest = manifest.copy()
    manifest["snp_id"] = manifest["snp_id"].astype(str).str.strip()
    manifest["CHR"] = manifest["CHR"].astype(str).str.strip()
    manifest["POS"] = pd.to_numeric(
        manifest["POS"],
        errors="coerce",
    )

    if manifest["POS"].isna().any():
        raise ValueError(
            "Step-07 marker manifest contains invalid positions."
        )

    manifest["POS"] = manifest["POS"].astype(np.int64)

    if manifest["snp_id"].duplicated().any():
        raise ValueError(
            "Step-07 marker manifest contains duplicate SNP IDs."
        )

    return manifest


def resolve_mac_thresholds(
    manifest: pd.DataFrame,
) -> list[int]:
    thresholds = sorted(
        int(column.replace("passes_mac_", ""))
        for column in manifest.columns
        if column.startswith("passes_mac_")
    )

    if not thresholds:
        raise ValueError(
            "No passes_mac_* columns were found in marker_mac_manifest.csv."
        )

    return thresholds


def load_bonferroni_threshold(
    path: Path,
    *,
    model: str,
    phenotypes: list[str],
    expected_markers: int,
) -> float:
    summary = pd.read_csv(path, low_memory=False)

    require_columns(
        summary,
        [
            "model",
            "phenotype",
            "n_tested_snps",
            "bonferroni_threshold",
        ],
        "Step-07 GWAS QC summary",
    )

    subset = summary.loc[
        summary["model"].astype(str) == model
    ].copy()

    if len(subset) != 4 or set(
        subset["phenotype"].astype(str)
    ) != set(phenotypes):
        raise RuntimeError(
            f"Step-07 QC summary does not contain exactly four scans for {model}."
        )

    tested = pd.to_numeric(
        subset["n_tested_snps"],
        errors="coerce",
    )

    if tested.isna().any() or not (tested == expected_markers).all():
        raise RuntimeError(
            "Step-07 tested-marker count disagrees with marker manifest."
        )

    thresholds = pd.to_numeric(
        subset["bonferroni_threshold"],
        errors="coerce",
    )

    if thresholds.isna().any():
        raise ValueError(
            "Invalid Bonferroni threshold in Step-07 summary."
        )

    if thresholds.max() - thresholds.min() > 1e-18:
        raise RuntimeError(
            "Bonferroni threshold differs across the four scans."
        )

    return float(thresholds.iloc[0])


def load_gwas_with_ids(
    path: Path,
    manifest: pd.DataFrame,
) -> pd.DataFrame:
    table = pd.read_csv(path, low_memory=False)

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

    if len(table) != len(manifest):
        raise RuntimeError(
            f"{path.name}: expected {len(manifest)} rows, observed {len(table)}."
        )

    table = table.copy()
    table["CHR"] = table["CHR"].astype(str).str.strip()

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
            f"{path.name}: invalid positions."
        )

    if table["p_value"].isna().any():
        raise ValueError(
            f"{path.name}: invalid p-values."
        )

    table["POS"] = table["POS"].astype(np.int64)

    # Row-by-row comparison is deliberate because some physical positions
    # occur more than once.
    same_order = (
        np.array_equal(
            table["CHR"].to_numpy(),
            manifest["CHR"].to_numpy(),
        )
        and np.array_equal(
            table["POS"].to_numpy(),
            manifest["POS"].to_numpy(),
        )
    )

    if not same_order:
        raise RuntimeError(
            f"{path.name}: marker order differs from Step-07 manifest."
        )

    table.insert(
        0,
        "snp_id",
        manifest["snp_id"].to_numpy(),
    )

    carry = [
        "minor_allele_count",
        "true_maf",
        "minor_allele_carrier_count",
        "minor_homozygote_count",
    ] + [
        column
        for column in manifest.columns
        if column.startswith("passes_mac_")
    ]

    for column in carry:
        table[column] = manifest[column].to_numpy()

    return table


def validate_plink_prefix(prefix: Path) -> tuple[Path, Path, Path]:
    bed = require_file(
        Path(f"{prefix}.bed"),
        label="Final PLINK BED",
    )
    bim = require_file(
        Path(f"{prefix}.bim"),
        label="Final PLINK BIM",
    )
    fam = require_file(
        Path(f"{prefix}.fam"),
        label="Final PLINK FAM",
    )
    return bed, bim, fam


def load_bim(path: Path) -> pd.DataFrame:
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
            "position": int,
        },
    )

    bim["snp_id"] = bim["snp_id"].astype(str).str.strip()

    if bim["snp_id"].duplicated().any():
        raise ValueError(
            "Final BIM contains duplicate SNP IDs."
        )

    return bim


def run_plink_clump(
    *,
    plink: str,
    prefix: Path,
    pfile: Path,
    out_prefix: Path,
    p1: float,
    p2: float,
    r2: float,
    window_kb: int,
) -> tuple[Path, str]:
    command = [
        plink,
        "--bfile",
        str(prefix),
        "--clump",
        str(pfile),
        "--clump-field",
        "p_value",
        "--clump-snp-field",
        "SNP_ID",
        "--clump-p1",
        f"{p1:.16g}",
        "--clump-p2",
        f"{p2:.16g}",
        "--clump-r2",
        f"{r2:.16g}",
        "--clump-kb",
        str(window_kb),
        "--allow-extra-chr",
        "--out",
        str(out_prefix),
    ]

    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
    )

    log_text = (
        "COMMAND\n"
        + " ".join(command)
        + "\n\nSTDOUT\n"
        + completed.stdout
        + "\n\nSTDERR\n"
        + completed.stderr
        + "\n"
    )

    if completed.returncode != 0:
        raise RuntimeError(
            f"PLINK clumping failed.\n{completed.stderr or completed.stdout}"
        )

    clumped = Path(f"{out_prefix}.clumped")

    if not clumped.exists():
        raise FileNotFoundError(
            f"PLINK completed but did not create {clumped}."
        )

    return clumped, log_text


def read_clumped(path: Path) -> pd.DataFrame:
    if path.stat().st_size == 0:
        return pd.DataFrame()

    table = pd.read_csv(
        path,
        sep=r"\s+",
        dtype={
            "CHR": str,
            "SNP": str,
        },
    )

    if table.empty:
        return table

    require_columns(
        table,
        [
            "CHR",
            "SNP",
            "BP",
            "P",
            "TOTAL",
            "SP2",
        ],
        f"PLINK clumped output {path.name}",
    )

    table["BP"] = pd.to_numeric(
        table["BP"],
        errors="coerce",
    )
    table["P"] = pd.to_numeric(
        table["P"],
        errors="coerce",
    )

    if table["BP"].isna().any() or table["P"].isna().any():
        raise ValueError(
            f"{path.name}: invalid BP/P values."
        )

    table["_chr_order"] = table["CHR"].map(chromosome_order)

    return (
        table.sort_values(
            [
                "_chr_order",
                "BP",
                "P",
            ],
            kind="stable",
        )
        .drop(columns="_chr_order")
        .reset_index(drop=True)
    )


def empty_loci_table(
    mac_thresholds: list[int],
) -> pd.DataFrame:
    columns = [
        "model",
        "model_role",
        "model_label",
        "phenotype",
        "phenotype_label",
        "representation",
        "locus_id",
        "chromosome",
        "lead_snp",
        "lead_bp",
        "lead_p",
        "lead_effect_size",
        "lead_effect_direction",
        "lead_se",
        "lead_test_stat",
        "lead_minor_allele_count",
        "lead_true_maf",
        "lead_minor_allele_carrier_count",
        "locus_start_bp",
        "locus_end_bp",
        "locus_width_bp",
        "n_clump_members",
        "n_secondary_snps",
        "n_bonferroni_significant_snps_in_clump",
    ]

    for threshold in mac_thresholds:
        columns.extend(
            [
                f"lead_passes_mac_{threshold}",
                f"n_significant_snps_passing_mac_{threshold}",
                f"locus_supported_mac_{threshold}",
                f"best_significant_snp_passing_mac_{threshold}",
                f"best_p_passing_mac_{threshold}",
            ]
        )

    return pd.DataFrame(columns=columns)


def build_loci(
    *,
    clumped: pd.DataFrame,
    gwas: pd.DataFrame,
    bim: pd.DataFrame,
    model: str,
    meta: dict[str, str],
    phenotype: str,
    threshold: float,
    mac_thresholds: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if clumped.empty:
        return empty_loci_table(mac_thresholds), pd.DataFrame()

    model_info = MODEL_INFO[model]
    gwas_by_snp = gwas.set_index("snp_id", drop=False)
    bim_by_snp = bim.set_index("snp_id", drop=False)

    locus_rows: list[dict[str, Any]] = []
    member_rows: list[dict[str, Any]] = []

    for number, clump in enumerate(
        clumped.itertuples(index=False),
        start=1,
    ):
        lead_snp = str(clump.SNP)

        if lead_snp not in gwas_by_snp.index:
            raise RuntimeError(
                f"PLINK lead SNP {lead_snp} is absent from GWAS table."
            )

        secondary = parse_secondary_snps(clump.SP2)
        members = list(dict.fromkeys([lead_snp, *secondary]))

        missing_bim = [
            snp for snp in members if snp not in bim_by_snp.index
        ]
        missing_gwas = [
            snp for snp in members if snp not in gwas_by_snp.index
        ]

        if missing_bim or missing_gwas:
            raise RuntimeError(
                f"Clump led by {lead_snp} contains unmatched SNPs. "
                f"Missing BIM={missing_bim[:10]}, GWAS={missing_gwas[:10]}"
            )

        member_bim = bim_by_snp.loc[members]
        lead_chr = normalize_chromosome(
            bim_by_snp.loc[lead_snp, "chromosome"]
        )

        if not (
            member_bim["chromosome"]
            .map(normalize_chromosome)
            .eq(lead_chr)
            .all()
        ):
            raise RuntimeError(
                f"Clump led by {lead_snp} contains cross-chromosome members."
            )

        positions = member_bim["position"].astype(np.int64)
        start = int(positions.min())
        end = int(positions.max())

        lead = gwas_by_snp.loc[lead_snp]
        locus_id = f"{meta['short']}_L{number:04d}"

        member_gwas = gwas_by_snp.loc[members].copy()
        member_gwas["is_bonferroni_significant"] = (
            member_gwas["p_value"] <= threshold
        )

        locus: dict[str, Any] = {
            "model": model,
            "model_role": model_info["role"],
            "model_label": model_info["label"],
            "phenotype": phenotype,
            "phenotype_label": meta["label"],
            "representation": meta["representation"],
            "locus_id": locus_id,
            "chromosome": str(lead["CHR"]),
            "lead_snp": lead_snp,
            "lead_bp": int(
                bim_by_snp.loc[lead_snp, "position"]
            ),
            "lead_p": float(lead["p_value"]),
            "lead_effect_size": (
                float(lead["effect_size"])
                if pd.notna(lead["effect_size"])
                else np.nan
            ),
            "lead_effect_direction": effect_direction(
                lead["effect_size"]
            ),
            "lead_se": (
                float(lead["SE"])
                if pd.notna(lead["SE"])
                else np.nan
            ),
            "lead_test_stat": (
                float(lead["test_stat"])
                if pd.notna(lead["test_stat"])
                else np.nan
            ),
            "lead_minor_allele_count": int(
                lead["minor_allele_count"]
            ),
            "lead_true_maf": float(lead["true_maf"]),
            "lead_minor_allele_carrier_count": int(
                lead["minor_allele_carrier_count"]
            ),
            "locus_start_bp": start,
            "locus_end_bp": end,
            "locus_width_bp": end - start + 1,
            "n_clump_members": len(members),
            "n_secondary_snps": len(members) - 1,
            "n_bonferroni_significant_snps_in_clump": int(
                member_gwas["is_bonferroni_significant"].sum()
            ),
        }

        for mac in mac_thresholds:
            pass_col = f"passes_mac_{mac}"
            sig_pass = (
                member_gwas["is_bonferroni_significant"]
                & member_gwas[pass_col].astype(bool)
            )

            locus[f"lead_passes_mac_{mac}"] = bool(
                lead[pass_col]
            )
            locus[
                f"n_significant_snps_passing_mac_{mac}"
            ] = int(sig_pass.sum())
            locus[f"locus_supported_mac_{mac}"] = bool(
                sig_pass.any()
            )

            if sig_pass.any():
                best = (
                    member_gwas.loc[sig_pass]
                    .sort_values("p_value")
                    .iloc[0]
                )
                locus[
                    f"best_significant_snp_passing_mac_{mac}"
                ] = str(best["snp_id"])
                locus[
                    f"best_p_passing_mac_{mac}"
                ] = float(best["p_value"])
            else:
                locus[
                    f"best_significant_snp_passing_mac_{mac}"
                ] = ""
                locus[
                    f"best_p_passing_mac_{mac}"
                ] = np.nan

        locus_rows.append(locus)

        for member_snp in members:
            row = gwas_by_snp.loc[member_snp]

            member_record = {
                "model": model,
                "phenotype": phenotype,
                "phenotype_label": meta["label"],
                "representation": meta["representation"],
                "locus_id": locus_id,
                "lead_snp": lead_snp,
                "member_snp": member_snp,
                "chromosome": str(row["CHR"]),
                "member_bp": int(
                    bim_by_snp.loc[member_snp, "position"]
                ),
                "is_lead": member_snp == lead_snp,
                "p_value": float(row["p_value"]),
                "effect_size": (
                    float(row["effect_size"])
                    if pd.notna(row["effect_size"])
                    else np.nan
                ),
                "is_bonferroni_significant": bool(
                    row["p_value"] <= threshold
                ),
                "minor_allele_count": int(
                    row["minor_allele_count"]
                ),
                "true_maf": float(row["true_maf"]),
                "minor_allele_carrier_count": int(
                    row["minor_allele_carrier_count"]
                ),
            }

            for mac in mac_thresholds:
                member_record[f"passes_mac_{mac}"] = bool(
                    row[f"passes_mac_{mac}"]
                )

            member_rows.append(member_record)

    return (
        pd.DataFrame(locus_rows),
        pd.DataFrame(member_rows),
    )


# Supplementary Data S2: unique lead SNPs across the four scans.
def export_unique_lead_snp_catalogue(
    loci: pd.DataFrame,
    phenotype_meta: dict[str, dict[str, str]],
    output_file: Path,
) -> pd.DataFrame:
    required = {'phenotype', 'lead_snp', 'chromosome', 'lead_bp', 'lead_p', 'locus_id'}
    if required - set(loci):
        raise ValueError(f'Missing locus columns: {sorted(required-set(loci))}')
    scan_map = {}
    for phenotype, meta in phenotype_meta.items():
        label = meta['short'].lower()
        key = {'ai_raw':'ai_raw','vis_raw':'visual_raw',
               'ai_bc':'ai_boxcox','vis_bc':'visual_boxcox'}.get(label)
        if key is None:
            raise ValueError(f'Unknown scan short name {label}')
        scan_map[str(phenotype)] = key
    expected = ('ai_raw', 'visual_raw', 'ai_boxcox', 'visual_boxcox')
    records = []
    for snp, group in loci.groupby('lead_snp', sort=True):
        if not str(snp).strip():
            raise ValueError('Blank lead SNP')
        if group['chromosome'].map(normalize_chromosome).nunique() != 1 or group['lead_bp'].nunique() != 1:
            raise ValueError(f'Inconsistent coordinates for lead SNP {snp}')
        scans = [scan_map[str(v)] for v in group['phenotype']]
        if len(scans) != len(set(scans)):
            raise ValueError(f'SNP {snp} appears as lead more than once within a scan')
        flags = {f'is_lead_{s}': s in scans for s in expected}
        raw = flags['is_lead_ai_raw'] and flags['is_lead_visual_raw']
        boxcox = flags['is_lead_ai_boxcox'] and flags['is_lead_visual_boxcox']
        records.append({
            'SNP_ID': str(snp), 'chromosome': str(group['chromosome'].iloc[0]),
            'position_bp': int(group['lead_bp'].iloc[0]),
            'best_lead_p': float(group['lead_p'].min()),
            'n_locus_records': int(len(group)),
            'locus_ids': ';'.join(group['locus_id'].astype(str)),
            **flags, 'shared_exact_lead_raw': raw,
            'shared_exact_lead_boxcox': boxcox,
            'shared_exact_lead_representation': ('Raw; Box-Cox' if raw and boxcox else
                                                 'Raw' if raw else 'Box-Cox' if boxcox else 'None'),
        })
    result = pd.DataFrame(records)
    if len(result) != loci['lead_snp'].nunique():
        raise AssertionError('Lead catalogue deduplication mismatch')
    result.to_csv(output_file, index=False)
    return result

def main() -> None:
    args = parse_args()
    config = load_config()

    model = args.model
    model_info = MODEL_INFO[model]
    phenotype_meta = phenotype_metadata(config)
    phenotypes = list(phenotype_meta)

    clump = resolve_clumping_parameters(config)

    additive_root = (
        configured_path('results')
    )

    gwas_dir = (
        additive_root
        / "06_gwas"
    )
    qc_dir = (
        additive_root
        / "07_gwas_qc"
    )

    output_value = (
        args.output_dir
        if args.output_dir is not None
        else model_info["default_output"]
    )
    output_dir = reset_dir(
        resolve_repo_relative_path(output_value)
    )

    by_scan_dir = ensure_dir(output_dir / "by_scan")
    clump_dir = ensure_dir(output_dir / "plink_clumps")
    temp_dir = ensure_dir(output_dir / "_temporary")

    manifest_file = require_file(
        qc_dir / "marker_mac_manifest.csv",
        label="Step-07 marker MAC manifest",
    )
    qc_summary_file = require_file(
        qc_dir / "gwas_qc_summary.csv",
        label="Step-07 GWAS QC summary",
    )

    manifest = load_marker_manifest(manifest_file)
    mac_thresholds = resolve_mac_thresholds(manifest)

    threshold = load_bonferroni_threshold(
        qc_summary_file,
        model=model,
        phenotypes=phenotypes,
        expected_markers=len(manifest),
    )

    plink_prefix = (
        additive_root
        / "04_final_genotypes"
        / "barley_population_morexV3"
    )
    _, bim_file, _ = validate_plink_prefix(plink_prefix)
    bim = load_bim(bim_file)

    if set(manifest["snp_id"]) != set(bim["snp_id"]):
        raise RuntimeError(
            "Final BIM SNP IDs differ from Step-07 marker manifest."
        )

    plink = str(
        get_config_value(
            config,
            "tools.plink_executable",
        )
    )

    write_parameter_snapshot(
        config,
        output_dir / "parameters_used.json",
        sections=[
            "project",
            "paths",
            "phenotypes",
            "gwas",
            "gwas_qc",
            "loci",
            "reproducibility",
            "tools",
        ],
    )

    parameters_file = output_dir / "parameters_used.json"

    try:
        snapshot = json.loads(
            parameters_file.read_text(encoding="utf-8")
        )
    except Exception:
        snapshot = {}

    snapshot["resolved_step08"] = {
        "model": model,
        "model_role": model_info["role"],
        "model_label": model_info["label"],
        "tested_marker_count": len(manifest),
        "bonferroni_threshold": threshold,
        "clump_p1": threshold,
        "clump_p2": clump["p2"],
        "clump_r2": clump["r2"],
        "clump_kb": clump["window_kb"],
        "locus_definition": (
            "one PLINK clump = one locus; boundaries are min/max position "
            "of lead + PLINK secondary SNPs"
        ),
        "post_clump_2mb_merge": False,
        "mac_robustness_thresholds": mac_thresholds,
        "mac_policy": (
            "original full-marker Bonferroni threshold retained"
        ),
    }

    parameters_file.write_text(
        json.dumps(snapshot, indent=2) + "\n",
        encoding="utf-8",
    )

    print_step_header(
        f"STEP 08 — DEFINE LD LOCI ({model_info['label']})"
    )

    print_path(
        "GWAS source:",
        gwas_dir / model,
    )
    print_path(
        "Step-07 marker manifest:",
        manifest_file,
    )
    print_path(
        "Final PLINK prefix:",
        plink_prefix,
    )
    print_path(
        "Output directory:",
        output_dir,
    )

    print(f"Model:                     {model_info['label']}")
    print(f"Tested SNPs:               {len(manifest)}")
    print(
        f"Bonferroni / clump p1:     {threshold:.10e}"
    )
    print(f"Clump p2:                  {clump['p2']}")
    print(f"Clump r2:                  {clump['r2']}")
    print(
        f"Clump window:              {clump['window_kb']} kb"
    )
    print("Post-clump 2 Mb merge:     NO")
    print(f"MAC robustness thresholds: {mac_thresholds}")

    all_loci: list[pd.DataFrame] = []
    all_members: list[pd.DataFrame] = []
    summaries: list[dict[str, Any]] = []

    log_sections = [
        f"STEP 08 — DEFINE LD LOCI ({model_info['label']})",
        f"model={model}",
        f"bonferroni/clump_p1={threshold:.12e}",
        f"clump_p2={clump['p2']}",
        f"clump_r2={clump['r2']}",
        f"clump_kb={clump['window_kb']}",
        "post_clump_2mb_merge=False",
        "",
    ]

    for phenotype, meta in phenotype_meta.items():
        result_file = require_file(
            gwas_dir / model / f"p_values_{phenotype}.csv",
            label=f"GWAS result {model} | {phenotype}",
        )

        gwas = load_gwas_with_ids(
            result_file,
            manifest,
        )

        n_significant = int(
            (gwas["p_value"] <= threshold).sum()
        )

        pfile = temp_dir / f"{phenotype}_clump_input.tsv"

        pd.DataFrame(
            {
                "SNP_ID": gwas["snp_id"],
                "p_value": gwas["p_value"],
            }
        ).to_csv(
            pfile,
            sep="\t",
            index=False,
            float_format="%.16g",
        )

        out_prefix = clump_dir / phenotype

        clumped_file, plink_log = run_plink_clump(
            plink=plink,
            prefix=plink_prefix,
            pfile=pfile,
            out_prefix=out_prefix,
            p1=threshold,
            p2=clump["p2"],
            r2=clump["r2"],
            window_kb=clump["window_kb"],
        )

        clumped = read_clumped(clumped_file)

        loci, members = build_loci(
            clumped=clumped,
            gwas=gwas,
            bim=bim,
            model=model,
            meta=meta,
            phenotype=phenotype,
            threshold=threshold,
            mac_thresholds=mac_thresholds,
        )

        locus_file = (
            by_scan_dir
            / f"{phenotype}_loci.csv"
        )
        loci.to_csv(locus_file, index=False)

        if not loci.empty:
            all_loci.append(loci)

        if not members.empty:
            all_members.append(members)

        summary: dict[str, Any] = {
            "model": model,
            "model_role": model_info["role"],
            "phenotype": phenotype,
            "phenotype_label": meta["label"],
            "representation": meta["representation"],
            "n_tested_snps": len(manifest),
            "bonferroni_threshold": threshold,
            "n_bonferroni_significant_snps": n_significant,
            "n_plink_loci": len(loci),
            "median_locus_width_bp": (
                float(loci["locus_width_bp"].median())
                if not loci.empty
                else np.nan
            ),
            "maximum_locus_width_bp": (
                int(loci["locus_width_bp"].max())
                if not loci.empty
                else np.nan
            ),
            "clump_p1": threshold,
            "clump_p2": clump["p2"],
            "clump_r2": clump["r2"],
            "clump_kb": clump["window_kb"],
        }

        for mac in mac_thresholds:
            summary[f"n_loci_supported_mac_{mac}"] = (
                int(loci[f"locus_supported_mac_{mac}"].sum())
                if not loci.empty
                else 0
            )
            summary[f"n_leads_passing_mac_{mac}"] = (
                int(loci[f"lead_passes_mac_{mac}"].sum())
                if not loci.empty
                else 0
            )

        summaries.append(summary)

        print("\n" + "-" * 80)
        print(
            f"{meta['label']} ({meta['representation']})"
        )
        print(
            f"Bonferroni-significant SNPs: {n_significant}"
        )
        print(f"PLINK loci:                  {len(loci)}")

        if not loci.empty:
            print(
                "Median locus width:           "
                f"{loci['locus_width_bp'].median()/1e6:.3f} Mb"
            )
            print(
                "Maximum locus width:          "
                f"{loci['locus_width_bp'].max()/1e6:.3f} Mb"
            )

            for mac in mac_thresholds:
                print(
                    f"Loci supported at MAC >= {mac}: "
                    f"{int(loci[f'locus_supported_mac_{mac}'].sum())}/"
                    f"{len(loci)}"
                )

        log_sections.append(
            "=" * 100
            + "\n"
            + phenotype
            + "\n"
            + plink_log
        )

        pfile.unlink(missing_ok=True)

    loci_all = (
        pd.concat(all_loci, ignore_index=True)
        if all_loci
        else empty_loci_table(mac_thresholds)
    )

    members_all = (
        pd.concat(all_members, ignore_index=True)
        if all_members
        else pd.DataFrame()
    )

    summary_df = pd.DataFrame(summaries)

    loci_all.to_csv(
        output_dir / "all_loci.csv",
        index=False,
    )
    members_all.to_csv(
        output_dir / "locus_members.csv",
        index=False,
    )
    summary_df.to_csv(
        output_dir / "clumping_summary.csv",
        index=False,
    )

    # Export Supplementary Data S2.
    supplementary_s2 = export_unique_lead_snp_catalogue(
        loci_all, phenotype_meta, output_dir / 'supplementary_S2_unique_lead_SNPs.csv',
    )
    print(f'S2: {len(supplementary_s2)} unique PLINK lead SNPs')

    log_file = output_dir / "08_define_loci.log"
    log_file.write_text(
        "\n".join(log_sections) + "\n",
        encoding="utf-8",
    )

    shutil.rmtree(
        temp_dir,
        ignore_errors=True,
    )

    print("\n" + "=" * 80)
    print("STEP 08 SUMMARY")
    print("=" * 80)

    display = [
        "phenotype",
        "n_bonferroni_significant_snps",
        "n_plink_loci",
        "median_locus_width_bp",
        "maximum_locus_width_bp",
    ] + [
        f"n_loci_supported_mac_{mac}"
        for mac in mac_thresholds
    ]

    print(
        summary_df[display].to_string(index=False)
    )
    print(f"\nTotal loci across four scans: {len(loci_all)}")

    print("\nRetained outputs:")
    print(f"  {output_dir / 'all_loci.csv'}")
    print(f"  {output_dir / 'locus_members.csv'}")
    print(f"  {output_dir / 'clumping_summary.csv'}")
    print(f"  {parameters_file}")
    print(f"  {log_file}")
    print(f"  {by_scan_dir}/")
    print(f"  {clump_dir}/")

    print(
        "\nPASS: loci were defined directly from PLINK clumps; "
        "no 2 Mb post-clump merge rule was applied."
    )


if __name__ == "__main__":
    main()
