#!/usr/bin/env python3
"""Apply PLINK genotype and sample quality control.

Inputs: Step 02 PLINK dataset and sample/marker metadata.
Outputs: results/03_genotype_qc/ (PLINK after sample QC and audits).
"""

from __future__ import annotations

import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

# Add the shared scripts directory to the import path.
SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = SCRIPT_DIR.parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from pipeline_utils import (
    configured_path,
    config_path,
    ensure_bfile,
    ensure_dir,
    get_config_value,
    load_config,
    print_path,
    print_step_header,
    read_bim,
    read_fam,
    run_plink,
    write_parameter_snapshot,
)

# Small helpers

def read_plink_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Expected PLINK output not found:\n  {path}"
        )

    return pd.read_csv(
        path,
        sep=r"\s+",
        dtype={"FID": str, "IID": str},
    )


def write_remove_file(
    sample_ids: set[str],
    path: Path,
) -> None:
    """Write a headerless FID/IID PLINK removal file."""
    with path.open("w", encoding="utf-8") as handle:
        for sample_id in sorted(sample_ids):
            handle.write(f"{sample_id}\t{sample_id}\n")


def count_nonempty_lines(path: Path) -> int:
    if not path.exists():
        return 0

    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def calculate_observed_heterozygosity(
    het_path: Path,
) -> pd.DataFrame:
    """
    Calculate directly observed heterozygous-call rate:

        HET_RATE = (N(NM) - O(HOM)) / N(NM)
    """
    het = read_plink_table(het_path)

    required = {"FID", "IID", "O(HOM)", "N(NM)"}
    missing = required - set(het.columns)

    if missing:
        raise ValueError(
            f"PLINK heterozygosity output is missing columns: "
            f"{sorted(missing)}"
        )

    het["O(HOM)"] = pd.to_numeric(
        het["O(HOM)"],
        errors="coerce",
    )
    het["N(NM)"] = pd.to_numeric(
        het["N(NM)"],
        errors="coerce",
    )

    het["HET_RATE"] = np.where(
        het["N(NM)"] > 0,
        (
            het["N(NM)"]
            - het["O(HOM)"]
        )
        / het["N(NM)"],
        np.nan,
    )

    return het[
        ["FID", "IID", "N(NM)", "HET_RATE"]
    ].copy()


def find_high_concordance_pairs(
    raw_path: Path,
    minimum_concordance: float,
    minimum_compared_snps: int,
) -> pd.DataFrame:
    """
    Calculate pairwise genotype concordance from a PLINK --recode A export.

    Only pairs at or above `minimum_concordance` are retained.
    """
    raw = pd.read_csv(
        raw_path,
        sep=r"\s+",
        dtype={"FID": str, "IID": str},
    )

    metadata_columns = {
        "FID",
        "IID",
        "PAT",
        "MAT",
        "SEX",
        "PHENOTYPE",
    }

    genotype_columns = [
        col
        for col in raw.columns
        if col not in metadata_columns
    ]

    if not genotype_columns:
        raise ValueError(
            "No genotype columns found in PLINK additive export."
        )

    matrix = (
        raw[genotype_columns]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=np.float32)
    )

    rows = []

    for i in range(matrix.shape[0] - 1):
        reference = matrix[i]
        others = matrix[i + 1:]

        valid = (
            ~np.isnan(others)
            & ~np.isnan(reference)
        )

        n_compared = valid.sum(axis=1)
        n_matches = (
            (others == reference)
            & valid
        ).sum(axis=1)

        concordance = np.divide(
            n_matches,
            n_compared,
            out=np.full(
                n_compared.shape,
                np.nan,
                dtype=float,
            ),
            where=n_compared > 0,
        )

        selected = np.where(
            (n_compared >= minimum_compared_snps)
            & (concordance >= minimum_concordance)
        )[0]

        for offset in selected:
            j = i + 1 + int(offset)

            rows.append(
                {
                    "sample_1": str(raw.iloc[i]["IID"]),
                    "sample_2": str(raw.iloc[j]["IID"]),
                    "n_compared_snps": int(
                        n_compared[offset]
                    ),
                    "concordance": float(
                        concordance[offset]
                    ),
                }
            )

    return pd.DataFrame(
        rows,
        columns=[
            "sample_1",
            "sample_2",
            "n_compared_snps",
            "concordance",
        ],
    )


def choose_duplicate_removals(
    pairs: pd.DataFrame,
    threshold: float,
    missingness_map: dict[str, float],
    heterozygosity_map: dict[str, float],
) -> tuple[set[str], dict[str, tuple[int, str]]]:
    """
    Treat samples connected by concordance > threshold as one cluster.

    Retain one deterministic representative per cluster:
      1. lowest missingness,
      2. lowest residual heterozygosity,
      3. lexicographically lowest sample ID.

    Returns
    -------
    removed_samples
    cluster_membership
        sample_id -> (cluster_id, retained_sample_id)
    """
    automatic = pairs.loc[
        pairs["concordance"] > threshold
    ].copy()

    if automatic.empty:
        return set(), {}

    graph: dict[str, set[str]] = defaultdict(set)

    for row in automatic.itertuples(index=False):
        graph[row.sample_1].add(row.sample_2)
        graph[row.sample_2].add(row.sample_1)

    visited = set()
    removed = set()
    membership: dict[str, tuple[int, str]] = {}
    cluster_id = 0

    for start in sorted(graph):
        if start in visited:
            continue

        cluster_id += 1
        stack = [start]
        component = set()

        while stack:
            current = stack.pop()

            if current in visited:
                continue

            visited.add(current)
            component.add(current)
            stack.extend(
                graph[current] - visited
            )

        def rank(sample_id: str):
            return (
                missingness_map.get(
                    sample_id,
                    float("inf"),
                ),
                heterozygosity_map.get(
                    sample_id,
                    float("inf"),
                ),
                sample_id,
            )

        representative = min(
            component,
            key=rank,
        )

        for sample_id in component:
            membership[sample_id] = (
                cluster_id,
                representative,
            )

            if sample_id != representative:
                removed.add(sample_id)

    return removed, membership


def combine_plink_logs(
    log_files: list[Path],
    output_file: Path,
) -> None:
    """Combine temporary command logs into one retained pipeline log."""
    sections = []

    for path in log_files:
        if not path.exists():
            continue

        sections.append(
            f"\n{'=' * 80}\n"
            f"{path.name}\n"
            f"{'=' * 80}\n"
            f"{path.read_text(encoding='utf-8')}"
        )

    output_file.write_text(
        "\n".join(sections),
        encoding="utf-8",
    )

# Main

def main() -> None:
    config = load_config()

    step02_dir = (
        configured_path('results/02_genotype_preparation')
    )
    input_prefix = step02_dir / "barley_pre_qc"
    ensure_bfile(input_prefix)

    sample_metadata_path = (
        step02_dir / "sample_metadata.csv"
    )

    if not sample_metadata_path.exists():
        raise FileNotFoundError(
            "Step-02 sample metadata not found:\n"
            f"  {sample_metadata_path}"
        )

    outdir = ensure_dir(
        configured_path('results/03_genotype_qc')
    )

    output_prefix = outdir / "barley_after_sample_qc"

    plink = str(
        get_config_value(
            config,
            "tools.plink_executable",
        )
    )

    relaxed_geno = float(
        get_config_value(
            config,
            "genotype_qc.relaxed_snp_missingness",
        )
    )
    interim_geno = float(
        get_config_value(
            config,
            "genotype_qc.interim_snp_missingness",
        )
    )

    missing_warning = float(
        get_config_value(
            config,
            "genotype_qc.sample_missingness.warning",
        )
    )
    missing_removal = float(
        get_config_value(
            config,
            "genotype_qc.sample_missingness.removal",
        )
    )

    het_warning = float(
        get_config_value(
            config,
            "genotype_qc.residual_heterozygosity.warning",
        )
    )
    het_removal = float(
        get_config_value(
            config,
            "genotype_qc.residual_heterozygosity.removal",
        )
    )

    ld_window = int(
        get_config_value(
            config,
            "genotype_qc.ld_pruning.window_snps",
        )
    )
    ld_step = int(
        get_config_value(
            config,
            "genotype_qc.ld_pruning.step_snps",
        )
    )
    ld_r2 = float(
        get_config_value(
            config,
            "genotype_qc.ld_pruning.r2",
        )
    )
    minimum_pruned = int(
        get_config_value(
            config,
            "genotype_qc.ld_pruning.minimum_pruned_snps",
        )
    )

    duplicate_warning = float(
        get_config_value(
            config,
            "genotype_qc.near_duplicate.warning_concordance",
        )
    )
    duplicate_removal = float(
        get_config_value(
            config,
            "genotype_qc.near_duplicate.automatic_removal_concordance",
        )
    )
    minimum_compared = int(
        get_config_value(
            config,
            "genotype_qc.near_duplicate.minimum_compared_snps",
        )
    )

    known_failed = {
        str(k): str(v)
        for k, v in get_config_value(
            config,
            "population.known_failed_samples",
        ).items()
    }

    parent_samples = {
        str(k): str(v)
        for k, v in get_config_value(
            config,
            "population.parent_samples",
        ).items()
    }

    # Setup

    print_step_header(
        "STEP 03 — SAMPLE QC FOR CONNECTED F6 RIL POPULATION"
    )

    print_path("Input PLINK:", input_prefix)
    print_path("Output PLINK:", output_prefix)
    print_path("Output directory:", outdir)

    print("\nAutomatic exclusion thresholds:")
    print(
        f"  sample missingness > {missing_removal}"
    )
    print(
        f"  residual heterozygosity > {het_removal}"
    )
    print(
        f"  duplicate concordance > {duplicate_removal}"
    )

    write_parameter_snapshot(
        config,
        outdir / "parameters_used.json",
        sections=[
            "project",
            "paths",
            "population",
            "genotype_qc",
            "tools",
            "reproducibility",
        ],
    )

    temporary = outdir / "_temporary"
    temporary.mkdir(
        parents=True,
        exist_ok=True,
    )

    logs_dir = temporary / "logs"
    logs_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    temp_logs = []

    fam = read_fam(input_prefix)
    bim = read_bim(input_prefix)

    if fam["IID"].duplicated().any():
        raise ValueError(
            "Input PLINK dataset contains duplicate sample IDs."
        )

    metadata = pd.read_csv(
        sample_metadata_path,
        dtype={"sample_id": str},
    )

    if metadata["sample_id"].duplicated().any():
        raise ValueError(
            "Step-02 sample metadata contains duplicate sample IDs."
        )

    fam_ids = fam["IID"].astype(str).tolist()

    if set(fam_ids) != set(
        metadata["sample_id"].astype(str)
    ):
        raise ValueError(
            "Sample IDs differ between pre-QC PLINK and "
            "Step-02 sample metadata."
        )

    # Master audit table: one row for every original sample.
    qc = (
        metadata
        .set_index("sample_id")
        .loc[fam_ids]
        .reset_index()
    )

    qc["initial_missingness"] = np.nan
    qc["residual_heterozygosity"] = np.nan
    qc["missingness_warning"] = False
    qc["heterozygosity_warning"] = False
    qc["duplicate_warning"] = False
    qc["duplicate_cluster"] = pd.NA
    qc["duplicate_representative"] = pd.NA

    reasons: dict[str, list[str]] = {
        sample_id: []
        for sample_id in fam_ids
    }

    # 1. Sample missingness

    relaxed_prefix = temporary / "01_relaxed_snp_filter"
    missing_prefix = temporary / "02_sample_missingness"

    log = logs_dir / "01_relaxed_snp_filter.log"
    temp_logs.append(log)

    run_plink(
        plink,
        [
            "--bfile",
            input_prefix,
            "--geno",
            relaxed_geno,
            "--make-bed",
        ],
        relaxed_prefix,
        log,
    )

    log = logs_dir / "02_sample_missingness.log"
    temp_logs.append(log)

    run_plink(
        plink,
        [
            "--bfile",
            relaxed_prefix,
            "--missing",
        ],
        missing_prefix,
        log,
    )

    missingness = read_plink_table(
        Path(str(missing_prefix) + ".imiss")
    )

    missingness["F_MISS"] = pd.to_numeric(
        missingness["F_MISS"],
        errors="coerce",
    )

    missing_map = dict(
        zip(
            missingness["IID"].astype(str),
            missingness["F_MISS"],
        )
    )

    qc["initial_missingness"] = (
        qc["sample_id"].map(missing_map)
    )

    qc["missingness_warning"] = (
        qc["initial_missingness"] > missing_warning
    )

    # Biological/technical exclusions that are known a priori.
    for sample_id in fam_ids:
        if sample_id in parent_samples:
            reasons[sample_id].append(
                "parent_reference"
            )

        if sample_id in known_failed:
            reasons[sample_id].append(
                known_failed[sample_id]
            )

    # Objective sample-missingness exclusion.
    for row in missingness.itertuples(index=False):
        sample_id = str(row.IID)

        if (
            not pd.isna(row.F_MISS)
            and float(row.F_MISS) > missing_removal
        ):
            reasons[sample_id].append(
                f"sample_missingness_gt_{missing_removal}"
            )

    initial_removed = {
        sample_id
        for sample_id, sample_reasons
        in reasons.items()
        if sample_reasons
    }

    # 2. Interim SNP filtering before heterozygosity estimation

    initial_remove_file = (
        temporary / "initial_samples_to_remove.txt"
    )

    base_prefix = temporary / "03_base_qc"

    base_args = [
        "--bfile",
        relaxed_prefix,
    ]

    if initial_removed:
        write_remove_file(
            initial_removed,
            initial_remove_file,
        )
        base_args += [
            "--remove",
            initial_remove_file,
        ]

    base_args += [
        "--geno",
        interim_geno,
        "--make-bed",
    ]

    log = logs_dir / "03_base_qc.log"
    temp_logs.append(log)

    run_plink(
        plink,
        base_args,
        base_prefix,
        log,
    )

    ensure_bfile(base_prefix)

    # 3. Residual heterozygosity on LD-pruned markers

    prune_prefix = temporary / "04_ld_pruning"

    log = logs_dir / "04_ld_pruning.log"
    temp_logs.append(log)

    run_plink(
        plink,
        [
            "--bfile",
            base_prefix,
            "--indep-pairwise",
            ld_window,
            ld_step,
            ld_r2,
        ],
        prune_prefix,
        log,
    )

    prune_in = Path(
        str(prune_prefix) + ".prune.in"
    )
    n_pruned = count_nonempty_lines(
        prune_in
    )

    het_prefix = temporary / "05_heterozygosity"

    het_args = [
        "--bfile",
        base_prefix,
    ]

    if n_pruned >= minimum_pruned:
        het_args += [
            "--extract",
            prune_in,
        ]
        heterozygosity_marker_source = "LD-pruned"
    else:
        heterozygosity_marker_source = (
            "all interim-QC markers"
        )

    het_args += ["--het"]

    log = logs_dir / "05_heterozygosity.log"
    temp_logs.append(log)

    run_plink(
        plink,
        het_args,
        het_prefix,
        log,
    )

    heterozygosity = (
        calculate_observed_heterozygosity(
            Path(str(het_prefix) + ".het")
        )
    )

    het_map = dict(
        zip(
            heterozygosity["IID"].astype(str),
            heterozygosity["HET_RATE"],
        )
    )

    qc["residual_heterozygosity"] = (
        qc["sample_id"].map(het_map)
    )

    qc["heterozygosity_warning"] = (
        qc["residual_heterozygosity"] > het_warning
    )

    for row in heterozygosity.itertuples(index=False):
        sample_id = str(row.IID)

        if (
            not pd.isna(row.HET_RATE)
            and float(row.HET_RATE) > het_removal
        ):
            reasons[sample_id].append(
                f"residual_heterozygosity_gt_{het_removal}"
            )

    high_het_removed = {
        sample_id
        for sample_id, sample_reasons
        in reasons.items()
        if sample_reasons
    }

    # 4. Create provisional retained set before duplicate detection

    provisional_prefix = (
        temporary / "06_preduplicate_qc"
    )

    remove_file = (
        temporary / "samples_to_remove_preduplicate.txt"
    )

    provisional_args = [
        "--bfile",
        base_prefix,
    ]

    # base_prefix already excluded initial_removed.
    additional_high_het = (
        high_het_removed - initial_removed
    )

    if additional_high_het:
        write_remove_file(
            additional_high_het,
            remove_file,
        )

        provisional_args += [
            "--remove",
            remove_file,
        ]

    provisional_args += ["--make-bed"]

    log = logs_dir / "06_preduplicate_qc.log"
    temp_logs.append(log)

    run_plink(
        plink,
        provisional_args,
        provisional_prefix,
        log,
    )

    ensure_bfile(provisional_prefix)

    # Missingness among the exact provisional duplicate-detection set is used
    # for deterministic representative selection.
    provisional_missing_prefix = (
        temporary / "07_preduplicate_missingness"
    )

    log = logs_dir / "07_preduplicate_missingness.log"
    temp_logs.append(log)

    run_plink(
        plink,
        [
            "--bfile",
            provisional_prefix,
            "--missing",
        ],
        provisional_missing_prefix,
        log,
    )

    provisional_missing = read_plink_table(
        Path(
            str(provisional_missing_prefix)
            + ".imiss"
        )
    )

    provisional_missing["F_MISS"] = pd.to_numeric(
        provisional_missing["F_MISS"],
        errors="coerce",
    )

    duplicate_missing_map = dict(
        zip(
            provisional_missing["IID"].astype(str),
            provisional_missing["F_MISS"],
        )
    )

    # 5. Near-identical sample detection

    additive_prefix = (
        temporary / "08_duplicate_additive"
    )

    log = logs_dir / "08_duplicate_additive.log"
    temp_logs.append(log)

    run_plink(
        plink,
        [
            "--bfile",
            provisional_prefix,
            "--recode",
            "A",
        ],
        additive_prefix,
        log,
    )

    duplicate_pairs = find_high_concordance_pairs(
        Path(str(additive_prefix) + ".raw"),
        minimum_concordance=duplicate_warning,
        minimum_compared_snps=minimum_compared,
    )

    duplicate_removed, membership = (
        choose_duplicate_removals(
            duplicate_pairs,
            threshold=duplicate_removal,
            missingness_map=duplicate_missing_map,
            heterozygosity_map=het_map,
        )
    )

    warning_samples = set()

    if not duplicate_pairs.empty:
        warning_pairs = duplicate_pairs.loc[
            duplicate_pairs["concordance"]
            >= duplicate_warning
        ]

        warning_samples.update(
            warning_pairs["sample_1"].astype(str)
        )
        warning_samples.update(
            warning_pairs["sample_2"].astype(str)
        )

    qc["duplicate_warning"] = (
        qc["sample_id"].isin(
            warning_samples
        )
    )

    for sample_id, (
        cluster_id,
        representative,
    ) in membership.items():
        idx = qc["sample_id"] == sample_id

        qc.loc[
            idx,
            "duplicate_cluster",
        ] = cluster_id

        qc.loc[
            idx,
            "duplicate_representative",
        ] = representative

    for sample_id in duplicate_removed:
        representative = membership[
            sample_id
        ][1]

        reasons[sample_id].append(
            f"duplicate_concordance_gt_{duplicate_removal};"
            f"representative_{representative}"
        )

    # 6. Create definitive sample-QC PLINK dataset

    all_removed = {
        sample_id
        for sample_id, sample_reasons
        in reasons.items()
        if sample_reasons
    }

    final_remove_file = (
        temporary / "all_samples_to_remove.txt"
    )

    # Remove duplicates without reapplying the interim SNP missingness filter.
    # The provisional dataset already excludes parents, known failures, and
    # samples exceeding missingness or heterozygosity thresholds.
    final_args = [
        "--bfile",
        provisional_prefix,
    ]

    if duplicate_removed:
        write_remove_file(
            duplicate_removed,
            final_remove_file,
        )

        final_args += [
            "--remove",
            final_remove_file,
        ]

    final_args += [
        "--make-bed",
        "--keep-allele-order",
    ]

    log = logs_dir / "09_create_final_sample_qc_dataset.log"
    temp_logs.append(log)

    run_plink(
        plink,
        final_args,
        output_prefix,
        log,
    )

    ensure_bfile(output_prefix)

    final_fam = read_fam(
        output_prefix
    )
    final_bim = read_bim(
        output_prefix
    )

    provisional_bim = read_bim(
        provisional_prefix
    )

    if (
        final_bim["SNP"].astype(str).tolist()
        != provisional_bim["SNP"].astype(str).tolist()
    ):
        raise RuntimeError(
            "Step 03 sample removal unexpectedly changed the marker set "
            "or marker order. Final marker filtering belongs to Step 04."
        )

    # 7. Final audit table

    qc["exclusion_reason"] = qc[
        "sample_id"
    ].map(
        lambda sample_id: ";".join(
            reasons[sample_id]
        )
        if reasons[sample_id]
        else ""
    )

    qc["status"] = np.where(
        qc["sample_id"].isin(
            all_removed
        ),
        "excluded",
        "retained",
    )

    # Compact, readable ordering.
    preferred_columns = [
        "sample_id",
        "sample_type",
        "sample_name",
        "cross_membership",
        "initial_missingness",
        "residual_heterozygosity",
        "missingness_warning",
        "heterozygosity_warning",
        "duplicate_warning",
        "duplicate_cluster",
        "duplicate_representative",
        "status",
        "exclusion_reason",
    ]

    qc = qc[
        [
            col
            for col in preferred_columns
            if col in qc.columns
        ]
    ]

    qc.to_csv(
        outdir / "sample_qc.csv",
        index=False,
    )

    # 8. One-row summary

    retained_ids = set(
        final_fam["IID"].astype(str)
    )

    expected_retained = (
        set(fam_ids) - all_removed
    )

    if retained_ids != expected_retained:
        missing_expected = sorted(
            expected_retained - retained_ids
        )
        unexpected = sorted(
            retained_ids - expected_retained
        )

        raise RuntimeError(
            "Final PLINK sample set does not match QC decisions.\n"
            f"Missing expected retained: {missing_expected[:20]}\n"
            f"Unexpected retained: {unexpected[:20]}"
        )

    summary = pd.DataFrame(
        [
            {
                "input_samples": len(fam),
                "input_markers": len(bim),
                "parent_references_excluded": sum(
                    sample_id in parent_samples
                    for sample_id in all_removed
                ),
                "known_failed_samples_excluded": sum(
                    sample_id in known_failed
                    for sample_id in all_removed
                ),
                "samples_excluded_for_missingness": sum(
                    any(
                        reason.startswith(
                            "sample_missingness_gt_"
                        )
                        for reason in reasons[sample_id]
                    )
                    for sample_id in fam_ids
                ),
                "samples_excluded_for_heterozygosity": sum(
                    any(
                        reason.startswith(
                            "residual_heterozygosity_gt_"
                        )
                        for reason in reasons[sample_id]
                    )
                    for sample_id in fam_ids
                ),
                "samples_excluded_as_duplicates": len(
                    duplicate_removed
                ),
                "total_samples_excluded": len(
                    all_removed
                ),
                "samples_retained": len(
                    final_fam
                ),
                "markers_after_interim_qc": len(
                    final_bim
                ),
                "heterozygosity_marker_source": (
                    heterozygosity_marker_source
                ),
                "n_markers_used_for_ld_pruned_heterozygosity": (
                    n_pruned
                    if n_pruned >= minimum_pruned
                    else len(read_bim(base_prefix))
                ),
            }
        ]
    )

    summary.to_csv(
        outdir / "qc_summary.csv",
        index=False,
    )

    # 9. Keep one log, remove all temporary files

    combine_plink_logs(
        temp_logs,
        outdir / "03_qc_genotypes.log",
    )

    # PLINK creates its own .log/.nosex beside the final BFILE. The combined
    # pipeline log above already preserves the exact commands and output.
    for suffix in (".log", ".nosex"):
        Path(
            str(output_prefix) + suffix
        ).unlink(missing_ok=True)

    shutil.rmtree(
        temporary,
        ignore_errors=True,
    )

    # Terminal summary

    n_parent_excluded = sum(
        sample_id in parent_samples
        for sample_id in all_removed
    )
    n_failed_excluded = sum(
        sample_id in known_failed
        for sample_id in all_removed
    )
    n_missingness_excluded = sum(
        any(
            reason.startswith("sample_missingness_gt_")
            for reason in reasons[sample_id]
        )
        for sample_id in fam_ids
    )
    n_heterozygosity_excluded = sum(
        any(
            reason.startswith("residual_heterozygosity_gt_")
            for reason in reasons[sample_id]
        )
        for sample_id in fam_ids
    )

    print("\n" + "-" * 80)
    print("STEP 03 SUMMARY")
    print("-" * 80)

    print(
        f"Input samples:                     {len(fam)}"
    )
    print(
        f"Total samples excluded:            {len(all_removed)}"
    )
    print(
        f"  parent references:               {n_parent_excluded}"
    )
    print(
        f"  known technical failures:        {n_failed_excluded}"
    )
    print(
        f"  missingness threshold:           {n_missingness_excluded}"
    )
    print(
        f"  heterozygosity threshold:        {n_heterozygosity_excluded}"
    )
    print(
        f"  redundant near-duplicates:       {len(duplicate_removed)}"
    )

    print(
        f"Samples retained after QC:         {len(final_fam)}"
    )
    print(
        f"Markers retained at this stage:    {len(final_bim)}"
    )
    print(
        f"Heterozygosity marker source:      "
        f"{heterozygosity_marker_source}"
    )

    print("\nRetained outputs:")
    for filename in [
        "barley_after_sample_qc.bed",
        "barley_after_sample_qc.bim",
        "barley_after_sample_qc.fam",
        "sample_qc.csv",
        "qc_summary.csv",
        "parameters_used.json",
        "03_qc_genotypes.log",
    ]:
        print(f"  {outdir / filename}")

    print(
        "\nPASS: sample QC completed. "
        "Final zero-missingness and invariant-marker filtering "
        "will be performed in Step 04."
    )


if __name__ == "__main__":
    main()
