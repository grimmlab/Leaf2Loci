#!/usr/bin/env python3
"""Finalise additive genotype and SNP arrays for GWAS.

Inputs: Steps 02–03 genotype data and quality-control outputs.
Outputs: results/04_final_genotypes/ (PLINK, H5, final sample/marker IDs).
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import h5py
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


VALID_BASES = {"A", "C", "G", "T"}

# Helpers

def read_plink_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Expected PLINK output not found:\n  {path}"
        )

    return pd.read_csv(
        path,
        sep=r"\s+",
        dtype={"FID": str, "IID": str, "SNP": str},
    )


def fixed_bytes(values: list[str]) -> np.ndarray:
    """Create fixed-width UTF-8 byte arrays suitable for HDF5."""
    if not values:
        return np.asarray([], dtype="S1")

    width = max(
        1,
        max(
            len(str(value).encode("utf-8"))
            for value in values
        ),
    )

    return np.asarray(
        [str(value) for value in values],
        dtype=f"S{width}",
    )


def combine_logs(
    log_files: list[Path],
    output_file: Path,
) -> None:
    """Combine all temporary PLINK command logs into one retained log."""
    sections = []

    for path in log_files:
        if not path.exists():
            continue

        sections.append(
            f"{'=' * 80}\n"
            f"{path.name}\n"
            f"{'=' * 80}\n"
            f"{path.read_text(encoding='utf-8')}"
        )

    output_file.write_text(
        "\n\n".join(sections) + "\n",
        encoding="utf-8",
    )


def remove_bfile(prefix: Path) -> None:
    for suffix in (
        ".bed",
        ".bim",
        ".fam",
        ".log",
        ".nosex",
    ):
        Path(str(prefix) + suffix).unlink(
            missing_ok=True
        )


def validate_and_order_marker_metadata(
    metadata_path: Path,
    final_bim: pd.DataFrame,
) -> pd.DataFrame:
    """
    Match stable allele/position metadata to the authoritative final BIM order.
    """
    metadata = pd.read_csv(
        metadata_path,
        dtype={
            "snp_id": str,
            "allele_0": str,
            "allele_2": str,
        },
    )

    required = {
        "snp_id",
        "chromosome",
        "chromosome_label",
        "position",
        "allele_0",
        "allele_2",
    }
    missing = required - set(metadata.columns)

    if missing:
        raise ValueError(
            "Step-02 marker metadata is missing columns:\n"
            + "\n".join(f"  - {x}" for x in sorted(missing))
        )

    if metadata["snp_id"].duplicated().any():
        duplicates = metadata.loc[
            metadata["snp_id"].duplicated(keep=False),
            "snp_id",
        ].tolist()

        raise ValueError(
            "Duplicate SNP IDs in Step-02 marker metadata:\n"
            + "\n".join(map(str, duplicates[:20]))
        )

    final_ids = final_bim["SNP"].astype(str).tolist()
    lookup = metadata.set_index("snp_id")

    missing_metadata = [
        snp_id
        for snp_id in final_ids
        if snp_id not in lookup.index
    ]

    if missing_metadata:
        raise ValueError(
            "Final PLINK SNPs are missing from Step-02 marker metadata:\n"
            + "\n".join(
                f"  - {x}"
                for x in missing_metadata[:20]
            )
        )

    ordered = (
        lookup.loc[final_ids]
        .reset_index()
        .copy()
    )

    ordered["chromosome"] = pd.to_numeric(
        ordered["chromosome"],
        errors="raise",
    ).astype(int)

    ordered["position"] = pd.to_numeric(
        ordered["position"],
        errors="raise",
    ).astype(np.int64)

    ordered["allele_0"] = (
        ordered["allele_0"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    ordered["allele_2"] = (
        ordered["allele_2"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    for column in ("allele_0", "allele_2"):
        invalid = ~ordered[column].isin(
            VALID_BASES
        )

        if invalid.any():
            bad = ordered.loc[
                invalid,
                ["snp_id", column],
            ].head(20)

            raise ValueError(
                f"Invalid bases in {column}:\n"
                + bad.to_string(index=False)
            )

    bim_chr = pd.to_numeric(
        final_bim["CHR"],
        errors="raise",
    ).astype(int).to_numpy()

    bim_pos = pd.to_numeric(
        final_bim["BP"],
        errors="raise",
    ).astype(np.int64).to_numpy()

    if not np.array_equal(
        ordered["chromosome"].to_numpy(),
        bim_chr,
    ):
        raise RuntimeError(
            "Chromosome values differ between final BIM "
            "and marker metadata."
        )

    if not np.array_equal(
        ordered["position"].to_numpy(),
        bim_pos,
    ):
        raise RuntimeError(
            "Physical positions differ between final BIM "
            "and marker metadata."
        )

    return ordered


def load_plink_additive_matrix(
    raw_path: Path,
    sample_ids: list[str],
    bim: pd.DataFrame,
) -> np.ndarray:
    """
    Load PLINK --recode A output in exact FAM/BIM order.

    PLINK names additive columns as <SNP_ID>_<A1 allele>.
    """
    raw = pd.read_csv(
        raw_path,
        sep=r"\s+",
        dtype={"FID": str, "IID": str},
    )

    if raw["IID"].duplicated().any():
        raise ValueError(
            "PLINK additive export contains duplicate sample IDs."
        )

    observed_samples = (
        raw["IID"].astype(str).tolist()
    )

    if observed_samples != sample_ids:
        raise RuntimeError(
            "PLINK additive-export sample order differs "
            "from the final FAM."
        )

    snp_ids = bim["SNP"].astype(str).tolist()

    a1 = (
        bim["A1"]
        .astype(str)
        .str.upper()
        .tolist()
    )

    expected_columns = [
        f"{snp_id}_{allele}"
        for snp_id, allele
        in zip(snp_ids, a1)
    ]

    missing_columns = [
        column
        for column in expected_columns
        if column not in raw.columns
    ]

    if missing_columns:
        raise ValueError(
            "Expected SNP columns are missing from PLINK "
            "--recode A output. Examples:\n"
            + "\n".join(
                f"  - {x}"
                for x in missing_columns[:20]
            )
        )

    matrix = (
        raw[expected_columns]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=np.float32)
    )

    return matrix


def reorient_to_stable_dosage(
    plink_counts: np.ndarray,
    bim: pd.DataFrame,
    markers: pd.DataFrame,
) -> np.ndarray:
    """
    Convert PLINK A1 counts to the additive major/minor encoding:

        0 = major-allele homozygote (allele_0 / allele_0)
        1 = heterozygote (allele_0 / allele_2)
        2 = minor-allele homozygote (allele_2 / allele_2)

    PLINK --recode A counts A1 alleles.
    """
    if np.isnan(plink_counts).any():
        first = np.argwhere(
            np.isnan(plink_counts)
        )[0]

        raise RuntimeError(
            "Final PLINK additive export unexpectedly contains "
            f"a missing genotype at row {first[0]}, column {first[1]}."
        )

    bim_a1 = (
        bim["A1"]
        .astype(str)
        .str.upper()
        .to_numpy()
    )
    bim_a2 = (
        bim["A2"]
        .astype(str)
        .str.upper()
        .to_numpy()
    )

    allele_0 = (
        markers["allele_0"].to_numpy()
    )
    allele_2 = (
        markers["allele_2"].to_numpy()
    )

    compatible = (
        (
            (bim_a1 == allele_0)
            & (bim_a2 == allele_2)
        )
        |
        (
            (bim_a1 == allele_2)
            & (bim_a2 == allele_0)
        )
    )

    if not compatible.all():
        indices = np.where(
            ~compatible
        )[0][:20]

        details = []

        for index in indices:
            details.append(
                {
                    "snp_id": str(
                        bim.iloc[index]["SNP"]
                    ),
                    "bim_A1": bim_a1[index],
                    "bim_A2": bim_a2[index],
                    "allele_0": allele_0[index],
                    "allele_2": allele_2[index],
                }
            )

        raise ValueError(
            "Final PLINK alleles do not match stable Step-02 "
            f"allele metadata:\n{details}"
        )

    stable = np.empty_like(
        plink_counts,
        dtype=np.float32,
    )

    a1_is_allele2 = (
        bim_a1 == allele_2
    )
    a1_is_allele0 = (
        bim_a1 == allele_0
    )

    # PLINK count already equals desired 0/1/2 dosage when A1 is allele_2.
    stable[:, a1_is_allele2] = (
        plink_counts[:, a1_is_allele2]
    )

    # If PLINK counts allele_0, invert.
    stable[:, a1_is_allele0] = (
        2.0
        - plink_counts[:, a1_is_allele0]
    )

    if not np.all(
        np.isin(
            stable,
            [0.0, 1.0, 2.0],
        )
    ):
        unexpected = np.unique(
            stable[
                ~np.isin(
                    stable,
                    [0.0, 1.0, 2.0],
                )
            ]
        )

        raise RuntimeError(
            "Unexpected genotype values after stable allele "
            f"reorientation: {unexpected}"
        )

    return stable.astype(np.int8)

# Main

def main() -> None:
    config = load_config()

    step03_dir = (
        configured_path('results/03_genotype_qc')
    )
    input_prefix = step03_dir / "barley_after_sample_qc"
    ensure_bfile(input_prefix)

    step02_dir = (
        configured_path('results/02_genotype_preparation')
    )
    marker_metadata_path = (
        step02_dir
        / "marker_metadata_pre_qc.csv"
    )

    if not marker_metadata_path.exists():
        raise FileNotFoundError(
            "Step-02 marker metadata not found:\n"
            f"  {marker_metadata_path}"
        )

    outdir = ensure_dir(
        configured_path('results/04_final_genotypes')
    )

    final_prefix = outdir / "barley_population_morexV3"
    final_h5 = outdir / "barley_population_morexV3.h5"
    final_samples_path = outdir / "final_samples.csv"
    final_markers_path = outdir / "final_markers.csv"

    plink = str(
        get_config_value(
            config,
            "tools.plink_executable",
        )
    )

    maf_for_gwas = float(
        get_config_value(
            config,
            "gwas.maf_threshold",
        )
    )

    print_step_header(
        "STEP 04 — FINALIZE GENOTYPE DATASET"
    )

    print_path("Input PLINK:", input_prefix)
    print_path("Final PLINK:", final_prefix)
    print_path("Final H5:", final_h5)
    print("Final marker rules:       zero missing calls + variable")
    print("Genotype imputation:      none")
    print(
        f"GWAS MAF threshold:       {maf_for_gwas} "
        "(applied later)"
    )

    write_parameter_snapshot(
        config,
        outdir / "parameters_used.json",
        sections=[
            "project",
            "paths",
            "genotype_qc",
            "gwas",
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

    temp_logs: list[Path] = []

    before_fam = read_fam(
        input_prefix
    )
    before_bim = read_bim(
        input_prefix
    )

    if before_fam["IID"].duplicated().any():
        raise ValueError(
            "Duplicate sample IDs in Step-03 PLINK dataset."
        )

    if before_bim["SNP"].duplicated().any():
        raise ValueError(
            "Duplicate SNP IDs in Step-03 PLINK dataset."
        )

    # 1. Require complete genotype calls in the definitive sample set

    zero_missing_prefix = (
        temporary / "01_zero_missing"
    )

    log = logs_dir / "01_zero_missing.log"
    temp_logs.append(log)

    run_plink(
        plink,
        [
            "--bfile",
            input_prefix,
            "--geno",
            0,
            "--make-bed",
            "--keep-allele-order",
        ],
        zero_missing_prefix,
        log,
    )

    ensure_bfile(
        zero_missing_prefix
    )

    zero_fam = read_fam(
        zero_missing_prefix
    )
    zero_bim = read_bim(
        zero_missing_prefix
    )

    if (
        zero_fam[["FID", "IID"]]
        .astype(str)
        .values.tolist()
        !=
        before_fam[["FID", "IID"]]
        .astype(str)
        .values.tolist()
    ):
        raise RuntimeError(
            "The zero-missingness SNP filter changed "
            "the sample set or sample order."
        )

    # 2. Remove invariant markers only

    freq_prefix = (
        temporary / "02_frequencies"
    )

    log = logs_dir / "02_frequencies.log"
    temp_logs.append(log)

    run_plink(
        plink,
        [
            "--bfile",
            zero_missing_prefix,
            "--freq",
        ],
        freq_prefix,
        log,
    )

    frequencies = read_plink_table(
        Path(str(freq_prefix) + ".frq")
    )

    required_freq = {"SNP", "MAF"}
    missing_freq = (
        required_freq - set(frequencies.columns)
    )

    if missing_freq:
        raise ValueError(
            "PLINK frequency output is missing columns:\n"
            + "\n".join(
                f"  - {x}"
                for x in sorted(missing_freq)
            )
        )

    frequencies["MAF"] = pd.to_numeric(
        frequencies["MAF"],
        errors="coerce",
    )

    expected_zero_ids = set(
        zero_bim["SNP"].astype(str)
    )
    observed_freq_ids = set(
        frequencies["SNP"].astype(str)
    )

    if expected_zero_ids != observed_freq_ids:
        raise RuntimeError(
            "PLINK frequency output does not contain exactly "
            "the zero-missingness marker set."
        )

    invariant = frequencies.loc[
        frequencies["MAF"].isna()
        | (frequencies["MAF"] <= 0),
        "SNP",
    ].astype(str).tolist()

    invariant_file = (
        temporary / "invariant_snps.txt"
    )

    final_args = [
        "--bfile",
        zero_missing_prefix,
    ]

    if invariant:
        pd.Series(
            invariant,
            dtype=str,
        ).to_csv(
            invariant_file,
            index=False,
            header=False,
        )

        final_args += [
            "--exclude",
            invariant_file,
        ]

    final_args += [
        "--make-bed",
        "--keep-allele-order",
    ]

    log = logs_dir / "03_create_final_plink.log"
    temp_logs.append(log)

    run_plink(
        plink,
        final_args,
        final_prefix,
        log,
    )

    ensure_bfile(
        final_prefix
    )

    final_fam = read_fam(
        final_prefix
    )
    final_bim = read_bim(
        final_prefix
    )

    if (
        final_fam[["FID", "IID"]]
        .astype(str)
        .values.tolist()
        !=
        before_fam[["FID", "IID"]]
        .astype(str)
        .values.tolist()
    ):
        raise RuntimeError(
            "Final marker filtering changed "
            "the sample set or sample order."
        )

    expected_final_markers = (
        len(zero_bim) - len(invariant)
    )

    if len(final_bim) != expected_final_markers:
        raise RuntimeError(
            "Unexpected final SNP count: "
            f"expected {expected_final_markers}, "
            f"observed {len(final_bim)}."
        )

    # 3. Validate zero missingness in the final PLINK dataset

    missing_prefix = (
        temporary / "04_final_missingness"
    )

    log = logs_dir / "04_final_missingness.log"
    temp_logs.append(log)

    run_plink(
        plink,
        [
            "--bfile",
            final_prefix,
            "--missing",
        ],
        missing_prefix,
        log,
    )

    imiss = read_plink_table(
        Path(str(missing_prefix) + ".imiss")
    )
    lmiss = read_plink_table(
        Path(str(missing_prefix) + ".lmiss")
    )

    imiss["F_MISS"] = pd.to_numeric(
        imiss["F_MISS"],
        errors="coerce",
    )
    lmiss["F_MISS"] = pd.to_numeric(
        lmiss["F_MISS"],
        errors="coerce",
    )

    if (
        imiss["F_MISS"].isna().any()
        or (imiss["F_MISS"] != 0).any()
    ):
        raise RuntimeError(
            "Final PLINK dataset still contains sample-level "
            "missing genotype calls."
        )

    if (
        lmiss["F_MISS"].isna().any()
        or (lmiss["F_MISS"] != 0).any()
    ):
        raise RuntimeError(
            "Final PLINK dataset still contains marker-level "
            "missing genotype calls."
        )

    # 4. Create final sample and marker manifests

    final_markers = (
        validate_and_order_marker_metadata(
            marker_metadata_path,
            final_bim,
        )
    )

    # Keep only fields useful downstream.
    marker_columns = [
        "snp_id",
        "chromosome",
        "chromosome_label",
        "position",
        "allele_0",
        "allele_2",
    ]

    if "allele_0_source" in final_markers.columns:
        marker_columns.append(
            "allele_0_source"
        )

    final_markers[
        marker_columns
    ].to_csv(
        final_markers_path,
        index=False,
    )

    sample_ids = (
        final_fam["IID"]
        .astype(str)
        .tolist()
    )

    pd.DataFrame(
        {"sample_id": sample_ids}
    ).to_csv(
        final_samples_path,
        index=False,
    )

    # 5. Export exact final PLINK genotypes and create major/minor additive H5

    additive_prefix = (
        temporary / "05_final_additive"
    )

    log = logs_dir / "05_final_additive.log"
    temp_logs.append(log)

    run_plink(
        plink,
        [
            "--bfile",
            final_prefix,
            "--recode",
            "A",
            "--keep-allele-order",
        ],
        additive_prefix,
        log,
    )

    plink_counts = (
        load_plink_additive_matrix(
            Path(str(additive_prefix) + ".raw"),
            sample_ids,
            final_bim,
        )
    )

    additive_matrix = (
        reorient_to_stable_dosage(
            plink_counts,
            final_bim,
            final_markers,
        )
    )

    snp_ids = (
        final_bim["SNP"]
        .astype(str)
        .tolist()
    )

    chromosome_labels = (
        final_markers["chromosome_label"]
        .astype(str)
        .tolist()
    )

    positions = (
        final_markers["position"]
        .astype(np.int64)
        .to_numpy()
    )

    final_h5.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with h5py.File(
        final_h5,
        "w",
    ) as handle:
        handle.create_dataset(
            "sample_ids",
            data=fixed_bytes(sample_ids),
            compression="gzip",
        )

        handle.create_dataset(
            "chr_index",
            data=fixed_bytes(
                chromosome_labels
            ),
            compression="gzip",
        )

        handle.create_dataset(
            "position_index",
            data=positions,
            compression="gzip",
        )

        handle.create_dataset(
            "true_snp_ids",
            data=fixed_bytes(snp_ids),
            compression="gzip",
        )

        handle.create_dataset(
            "snps",
            data=additive_matrix,
            chunks=True,
            compression="gzip",
            compression_opts=7,
        )

        handle.attrs["assembly"] = str(
            get_config_value(
                config,
                "project.reference_genome",
            )
        )

        handle.attrs["description"] = (
            "Final complete and variable barley connected-RIL "
            "genotype dataset used by the paper pipeline."
        )

        handle.attrs["missing_calls"] = 0
        handle.attrs["imputation_performed"] = False
        handle.attrs["maf_filter_applied_in_h5"] = False
        handle.attrs["planned_gwas_maf_threshold"] = (
            maf_for_gwas
        )

        handle.attrs["genotype_encoding"] = (
            "0=major-allele homozygote (allele_0/allele_0); "
            "1=heterozygote (allele_0/allele_2); "
            "2=minor-allele homozygote (allele_2/allele_2)"
        )

    # 6. Cross-format validation

    with h5py.File(
        final_h5,
        "r",
    ) as handle:
        h5_samples = [
            value.decode("utf-8")
            for value in handle[
                "sample_ids"
            ][:]
        ]

        h5_snps = [
            value.decode("utf-8")
            for value in handle[
                "true_snp_ids"
            ][:]
        ]

        h5_positions = handle[
            "position_index"
        ][:]

        h5_matrix = handle[
            "snps"
        ][:]

    if h5_samples != sample_ids:
        raise RuntimeError(
            "H5 sample IDs/order do not match final FAM."
        )

    if h5_snps != snp_ids:
        raise RuntimeError(
            "H5 SNP IDs/order do not match final BIM."
        )

    if not np.array_equal(
        h5_positions,
        final_bim["BP"].astype(
            np.int64
        ).to_numpy(),
    ):
        raise RuntimeError(
            "H5 physical positions do not match final BIM."
        )

    if not np.array_equal(
        h5_matrix,
        additive_matrix,
    ):
        raise RuntimeError(
            "H5 genotype matrix differs from the "
            "PLINK-derived additive dosage matrix."
        )

    if h5_matrix.shape != (
        len(sample_ids),
        len(snp_ids),
    ):
        raise RuntimeError(
            "H5 dimensions do not match FAM/BIM dimensions."
        )

    if not np.all(
        np.isin(
            h5_matrix,
            [0, 1, 2],
        )
    ):
        raise RuntimeError(
            "H5 contains genotype values outside 0/1/2."
        )

    # 7. Minimal summary

    n_removed_missing = (
        len(before_bim)
        - len(zero_bim)
    )

    summary = pd.DataFrame(
        [
            {
                "samples": len(final_fam),
                "markers_before_final_filter": len(before_bim),
                "markers_removed_for_missing_calls": n_removed_missing,
                "markers_after_zero_missing_filter": len(zero_bim),
                "markers_removed_as_invariant": len(invariant),
                "final_markers": len(final_bim),
                "final_missing_calls": 0,
                "imputation_performed": False,
                "gwas_maf_threshold_applied_here": False,
                "planned_gwas_maf_threshold": maf_for_gwas,
                "plink_h5_samples_identical": True,
                "plink_h5_markers_identical": True,
                "plink_h5_positions_identical": True,
                "plink_h5_genotypes_identical": True,
            }
        ]
    )

    summary.to_csv(
        outdir / "genotype_summary.csv",
        index=False,
    )

    # 8. Retain one complete command log and remove temporary files

    combine_logs(
        temp_logs,
        outdir / "04_finalize_genotypes.log",
    )

    # Final PLINK's own .log/.nosex are redundant with the retained combined log.
    for suffix in (
        ".log",
        ".nosex",
    ):
        Path(
            str(final_prefix) + suffix
        ).unlink(
            missing_ok=True
        )

    shutil.rmtree(
        temporary,
        ignore_errors=True,
    )

    # Terminal summary

    print("\n" + "-" * 80)
    print("STEP 04 SUMMARY")
    print("-" * 80)

    print(
        f"Samples:                              {len(final_fam)}"
    )
    print(
        f"Markers entering final filtering:     {len(before_bim)}"
    )
    print(
        f"Removed for >=1 missing call:         {n_removed_missing}"
    )
    print(
        f"Removed as invariant:                 {len(invariant)}"
    )
    print(
        f"Final markers:                        {len(final_bim)}"
    )
    print(
        "Final genotype missingness:           0"
    )
    print(
        "Genotype imputation:                  none"
    )
    print(
        "PLINK/H5 synchronization:             PASS"
    )

    print("\nRetained outputs:")
    for filename in [
        "barley_population_morexV3.bed",
        "barley_population_morexV3.bim",
        "barley_population_morexV3.fam",
        "barley_population_morexV3.h5",
        "final_samples.csv",
        "final_markers.csv",
        "genotype_summary.csv",
        "parameters_used.json",
        "04_finalize_genotypes.log",
    ]:
        print(f"  {outdir / filename}")

    print(
        "\nPASS: definitive genotype dataset created. "
        "Analytical MAF filtering remains deferred to the GWAS stage."
    )


if __name__ == "__main__":
    main()
