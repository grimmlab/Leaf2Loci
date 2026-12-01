#!/usr/bin/env python3
"""Prepare additive barley genotypes from chip calls and Morex coordinates.

Inputs: 50K SNP chip workbook; Morex v3 marker-position workbook.
Outputs: results/02_genotype_preparation/ (PLINK pre-QC and metadata).
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

# Add the shared scripts directory to the import path.
SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = SCRIPT_DIR.parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np
import pandas as pd

from pipeline_utils import (
    configured_path,
    config_path,
    ensure_bfile,
    ensure_dir,
    get_config_value,
    load_config,
    parse_sample_suffix,
    print_path,
    print_step_header,
    read_bim,
    read_fam,
    require_file,
    run_plink,
    write_parameter_snapshot,
)


HOMOZYGOUS = {"A", "C", "G", "T"}
HETEROZYGOUS = {"M", "R", "W", "S", "Y", "K"}
VALID_IUPAC = HOMOZYGOUS | HETEROZYGOUS

BIALLELIC_TO_IUPAC = {
    "AA": "A", "CC": "C", "GG": "G", "TT": "T",
    "AC": "M", "CA": "M",
    "AG": "R", "GA": "R",
    "AT": "W", "TA": "W",
    "CG": "S", "GC": "S",
    "CT": "Y", "TC": "Y",
    "GT": "K", "TG": "K",
}

IUPAC_TO_ALLELES = {
    "A": frozenset({"A"}),
    "C": frozenset({"C"}),
    "G": frozenset({"G"}),
    "T": frozenset({"T"}),
    "M": frozenset({"A", "C"}),
    "R": frozenset({"A", "G"}),
    "W": frozenset({"A", "T"}),
    "S": frozenset({"C", "G"}),
    "Y": frozenset({"C", "T"}),
    "K": frozenset({"G", "T"}),
}


def normalize_call(value: object) -> str | None:
    """Normalize one raw chip call while retaining failed calls as missing."""
    if value is None or pd.isna(value):
        return None

    text = str(value).strip().upper()

    if text in {"", "FAILED", "NAN", "NONE"}:
        return None
    if text in BIALLELIC_TO_IUPAC:
        return BIALLELIC_TO_IUPAC[text]
    if text in VALID_IUPAC or text in {"0", "1", "2"}:
        return text

    raise ValueError(f"Unsupported genotype call: {value!r}")


def encode_marker(
    calls: list[str | None],
    frequency_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, str, str, str]:
    """
    Encode one marker using conventional additive minor-allele dosage.

    Returns
    -------
    dosages
        0/1/2/NaN values, where 2 is the minor-allele homozygote.
    allele_0
        Major allele in the frequency-reference samples.
    allele_2
        Minor allele in the frequency-reference samples.
    orientation_source
        Description of how the additive orientation was chosen.

    Notes
    -----
    Minor/major status is determined from allele counts, including
    heterozygotes. If ``frequency_mask`` is supplied, only those samples are
    used to determine allele frequencies; dosages are still produced for all
    samples. Ties are resolved lexicographically for reproducibility.
    """
    nonmissing = [x for x in calls if x is not None]
    if not nonmissing:
        raise ValueError("all_calls_missing")

    unique = set(nonmissing)

    # Already-additive source data have no nucleotide allele labels from which
    # to recalculate MAF orientation, so preserve their existing 0/1/2 coding.
    if unique.issubset({"0", "1", "2"}):
        values = np.array(
            [np.nan if x is None else float(x) for x in calls],
            dtype=np.float32,
        )
        return values, "0", "2", "preexisting_additive_encoding"

    observed_alleles: set[str] = set()
    for call in unique:
        alleles = IUPAC_TO_ALLELES.get(call)
        if alleles is None:
            raise ValueError(f"unsupported_call:{call}")
        observed_alleles.update(alleles)

    if len(observed_alleles) > 2:
        raise ValueError(
            "more_than_two_observed_alleles:" + ",".join(sorted(observed_alleles))
        )

    sorted_alleles = sorted(observed_alleles)
    if len(sorted_alleles) == 1:
        allele_0 = allele_2 = sorted_alleles[0]
        source = "monomorphic"
    else:
        if frequency_mask is None:
            frequency_mask = np.ones(len(calls), dtype=bool)
        frequency_mask = np.asarray(frequency_mask, dtype=bool)
        if frequency_mask.shape != (len(calls),):
            raise ValueError("frequency_mask_length_mismatch")

        counts = {allele: 0 for allele in sorted_alleles}
        for use_sample, call in zip(frequency_mask, calls):
            if not use_sample or call is None:
                continue
            alleles = IUPAC_TO_ALLELES.get(call)
            if alleles is None:
                continue
            if len(alleles) == 1:
                allele = next(iter(alleles))
                if allele in counts:
                    counts[allele] += 2
            else:
                for allele in alleles:
                    if allele in counts:
                        counts[allele] += 1

        if sum(counts.values()) == 0:
            raise ValueError("no_alleles_in_frequency_reference_samples")

        # Stable tie-breaking: lexicographically smaller allele is allele_0.
        # Thus allele_2 is always the less frequent allele, except exact 50/50
        # ties where the orientation is arbitrary but deterministic.
        allele_0 = sorted(sorted_alleles, key=lambda a: (-counts[a], a))[0]
        allele_2 = next(a for a in sorted_alleles if a != allele_0)
        source = "offspring_minor_allele_frequency"

    values = np.full(len(calls), np.nan, dtype=np.float32)
    for i, call in enumerate(calls):
        if call is None:
            continue
        if call == allele_0:
            values[i] = 0.0
        elif call == allele_2:
            values[i] = 2.0
        elif call in HETEROZYGOUS and allele_0 != allele_2:
            if IUPAC_TO_ALLELES[call] == frozenset({allele_0, allele_2}):
                values[i] = 1.0
        # incompatible calls remain missing for later QC

    return values, allele_0, allele_2, source

def normalize_chromosome(value: object) -> int | None:
    """Convert labels such as chr1H / 1H / 1 to chromosomes 1--7."""
    if value is None or pd.isna(value):
        return None

    text = str(value).strip().lower()

    if text.startswith("chr"):
        text = text[3:]
    if text.endswith("h"):
        text = text[:-1]

    try:
        chromosome = int(text)
    except ValueError:
        return None

    return chromosome if 1 <= chromosome <= 7 else None


def build_position_map(
    positions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Resolve one Morex v3 coordinate per SNP.

    Duplicate rows with the same coordinate are accepted.
    SNPs with conflicting coordinates are marked ambiguous and excluded.
    """
    required = {
        "SNP name",
        "refseq name",
        "snp position on refseq",
    }
    missing = required - set(positions.columns)

    if missing:
        raise ValueError(
            "Morex v3 position workbook is missing columns:\n"
            + "\n".join(f"  - {x}" for x in sorted(missing))
        )

    p = positions[
        ["SNP name", "refseq name", "snp position on refseq"]
    ].copy()

    p.columns = ["snp_id", "chromosome_label_raw", "position"]
    p["snp_id"] = p["snp_id"].astype(str).str.strip()
    p["chromosome"] = p["chromosome_label_raw"].map(
        normalize_chromosome
    )
    p["position"] = pd.to_numeric(
        p["position"],
        errors="coerce",
    )

    valid = p[
        p["chromosome"].notna()
        & p["position"].notna()
        & (p["position"] > 0)
    ].copy()

    resolved_rows = []
    ambiguous_rows = []

    for snp_id, group in p.groupby("snp_id", sort=False):
        valid_group = valid.loc[valid["snp_id"] == snp_id].copy()

        if valid_group.empty:
            continue

        coords = valid_group[
            ["chromosome", "position"]
        ].drop_duplicates()

        if len(coords) > 1:
            for row in valid_group.itertuples(index=False):
                ambiguous_rows.append(
                    {
                        "snp_id": snp_id,
                        "chromosome": row.chromosome,
                        "position": row.position,
                        "reason": "conflicting_morexv3_coordinates",
                    }
                )
            continue

        row = valid_group.iloc[0]

        resolved_rows.append(
            {
                "snp_id": snp_id,
                "chromosome": int(row["chromosome"]),
                "chromosome_label": f"chr{int(row['chromosome'])}H",
                "position": int(row["position"]),
            }
        )

    resolved = pd.DataFrame(
        resolved_rows,
        columns=[
            "snp_id",
            "chromosome",
            "chromosome_label",
            "position",
        ],
    )

    ambiguous = pd.DataFrame(
        ambiguous_rows,
        columns=[
            "snp_id",
            "chromosome",
            "position",
            "reason",
        ],
    )

    return resolved, ambiguous


def build_sample_metadata(
    sample_ids: list[str],
    config: dict,
) -> pd.DataFrame:
    """Assign parent status and connected-RIL cross membership."""
    parents = get_config_value(
        config,
        "population.parent_samples",
    )
    boundary = int(
        get_config_value(
            config,
            "population.split_sample_number",
        )
    )
    focus_label = str(
        get_config_value(
            config,
            "population.cross_labels.focus",
        )
    )
    sunshine_label = str(
        get_config_value(
            config,
            "population.cross_labels.sunshine",
        )
    )

    rows = []

    for sample_id in sample_ids:
        if sample_id in parents:
            rows.append(
                {
                    "sample_id": sample_id,
                    "sample_type": "parent",
                    "sample_name": str(parents[sample_id]),
                    "cross_membership": "parent_reference",
                    "exclude_from_gwas": True,
                }
            )
            continue

        suffix = parse_sample_suffix(sample_id)

        cross = (
            focus_label
            if suffix < boundary
            else sunshine_label
        )

        rows.append(
            {
                "sample_id": sample_id,
                "sample_type": "offspring",
                "sample_name": pd.NA,
                "cross_membership": cross,
                "exclude_from_gwas": False,
            }
        )

    return pd.DataFrame(rows)


def write_ped_map(
    genotypes: np.ndarray,
    sample_ids: list[str],
    marker_table: pd.DataFrame,
    prefix: Path,
) -> tuple[Path, Path]:
    """Write temporary PED/MAP files for PLINK conversion."""
    ped_path = Path(str(prefix) + ".ped")
    map_path = Path(str(prefix) + ".map")

    with map_path.open("w", encoding="utf-8") as handle:
        for row in marker_table.itertuples(index=False):
            handle.write(
                f"{int(row.chromosome)}\t{row.snp_id}\t0\t"
                f"{int(row.position)}\n"
            )

    allele_0 = marker_table["allele_0"].to_numpy(dtype=object)
    allele_2 = marker_table["allele_2"].to_numpy(dtype=object)

    with ped_path.open("w", encoding="utf-8") as handle:
        for sample_index, sample_id in enumerate(sample_ids):
            values = genotypes[sample_index]

            first = np.full(values.shape, "0", dtype=object)
            second = np.full(values.shape, "0", dtype=object)

            g0 = values == 0
            g1 = values == 1
            g2 = values == 2

            first[g0] = allele_0[g0]
            second[g0] = allele_0[g0]

            first[g1] = allele_0[g1]
            second[g1] = allele_2[g1]

            first[g2] = allele_2[g2]
            second[g2] = allele_2[g2]

            genotype_fields = np.empty(
                values.size * 2,
                dtype=object,
            )
            genotype_fields[0::2] = first
            genotype_fields[1::2] = second

            pedigree = [
                sample_id,
                sample_id,
                "0",
                "0",
                "0",
                "-9",
            ]

            handle.write(
                "\t".join(
                    pedigree + genotype_fields.tolist()
                )
                + "\n"
            )

    return ped_path, map_path


def main() -> None:
    config = load_config()

    chip_file = require_file(
        config_path(config, "paths.chip_data"),
        label="Raw 50K chip workbook",
    )
    positions_file = require_file(
        config_path(config, "paths.morex_v3_snp_positions"),
        label="Morex v3 SNP-position workbook",
    )

    additive_results_root = configured_path('results')
    outdir = ensure_dir(additive_results_root / "02_genotype_preparation")
    pre_qc_prefix = outdir / "barley_pre_qc"

    plink = str(
        get_config_value(
            config,
            "tools.plink_executable",
        )
    )

    parent_samples = get_config_value(
        config,
        "population.parent_samples",
    )

    print_step_header(
        "STEP 02 — PREPARE GENOTYPES FOR QC (ADDITIVE ENCODING)"
    )
    print_path("Chip input:", chip_file)
    print_path("Position input:", positions_file)
    print_path("Output directory:", outdir)
    print_path("Pre-QC PLINK:", pre_qc_prefix)
    print("Additive encoding:        0=major, 1=heterozygote, 2=minor")
    print("MAF reference samples:    offspring only (parents excluded)")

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

    # 1. Read raw chip data

    raw = pd.read_excel(
        chip_file,
        dtype=str,
    )

    if raw.empty:
        raise ValueError("Raw chip workbook is empty.")

    snp_col = raw.columns[0]

    if raw[snp_col].isna().any():
        raise ValueError(
            "The source SNP-ID column contains missing values."
        )

    raw[snp_col] = raw[snp_col].astype(str).str.strip()

    if raw[snp_col].duplicated().any():
        duplicates = raw.loc[
            raw[snp_col].duplicated(keep=False),
            snp_col,
        ].tolist()

        raise ValueError(
            "Duplicate SNP IDs in chip workbook:\n"
            + "\n".join(map(str, duplicates[:20]))
        )

    marker_ids = raw[snp_col].tolist()
    sample_ids = [str(x).strip() for x in raw.columns[1:]]

    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Duplicate sample IDs in chip workbook.")

    missing_parents = sorted(
        set(parent_samples) - set(sample_ids)
    )

    if missing_parents:
        raise ValueError(
            "Configured parent samples are absent from chip data:\n"
            + "\n".join(f"  - {x}" for x in missing_parents)
        )

    source_matrix = (
        raw.set_index(snp_col)
        .T
        .to_numpy(dtype=object)
    )

    # Define allele frequencies from the GWAS offspring only. Parents are
    # retained in the output dataset but do not determine major/minor orientation.
    offspring_frequency_mask = np.array(
        [sample_id not in parent_samples for sample_id in sample_ids],
        dtype=bool,
    )

    # 2. Stable genotype encoding

    encoded_columns = []
    marker_rows = []
    exclusion_rows = []

    for marker_index, snp_id in enumerate(marker_ids):
        raw_calls = source_matrix[:, marker_index]

        try:
            calls = [
                normalize_call(value)
                for value in raw_calls
            ]
        except ValueError as exc:
            exclusion_rows.append(
                {
                    "snp_id": snp_id,
                    "stage": "encoding",
                    "reason": str(exc),
                }
            )
            continue

        try:
            values, allele_0, allele_2, source = encode_marker(
                calls,
                frequency_mask=offspring_frequency_mask,
            )
        except ValueError as exc:
            exclusion_rows.append(
                {
                    "snp_id": snp_id,
                    "stage": "encoding",
                    "reason": str(exc),
                }
            )
            continue

        encoded_columns.append(values)

        marker_rows.append(
            {
                "snp_id": snp_id,
                "allele_0": allele_0,
                "allele_2": allele_2,
                "allele_0_source": source,
                "missing_calls_pre_qc": int(
                    np.isnan(values).sum()
                ),
            }
        )

    if not encoded_columns:
        raise RuntimeError(
            "No markers survived genotype encoding."
        )

    encoded = np.column_stack(encoded_columns).astype(
        np.float32,
        copy=False,
    )
    marker_metadata = pd.DataFrame(marker_rows)

    # 3. Attach Morex v3 positions

    positions_raw = pd.read_excel(positions_file)

    resolved_positions, ambiguous_positions = (
        build_position_map(positions_raw)
    )

    ambiguous_ids = set(
        ambiguous_positions["snp_id"].astype(str)
    )

    positioned = marker_metadata.merge(
        resolved_positions,
        on="snp_id",
        how="left",
        validate="one_to_one",
    )

    valid_position = (
        positioned["chromosome"].notna()
        & positioned["position"].notna()
        & ~positioned["snp_id"].isin(ambiguous_ids)
    )

    for row in positioned.loc[
        ~valid_position
    ].itertuples(index=False):
        reason = (
            "ambiguous_morexv3_position"
            if row.snp_id in ambiguous_ids
            else "no_valid_morexv3_position"
        )

        exclusion_rows.append(
            {
                "snp_id": row.snp_id,
                "stage": "position_mapping",
                "reason": reason,
            }
        )

    keep_indices = np.where(
        valid_position.to_numpy()
    )[0]

    positioned = (
        positioned.loc[valid_position]
        .copy()
        .reset_index(drop=True)
    )

    positioned["chromosome"] = (
        positioned["chromosome"].astype(int)
    )
    positioned["position"] = (
        positioned["position"].astype(int)
    )

    encoded_positioned = encoded[:, keep_indices]

    if positioned.empty:
        raise RuntimeError(
            "No markers remain after Morex v3 position mapping."
        )

    # 4. Save metadata and audit tables

    sample_metadata = build_sample_metadata(
        sample_ids,
        config,
    )

    sample_metadata.to_csv(
        outdir / "sample_metadata.csv",
        index=False,
    )

    positioned.to_csv(
        outdir / "marker_metadata_pre_qc.csv",
        index=False,
    )

    pd.DataFrame(
        exclusion_rows,
        columns=["snp_id", "stage", "reason"],
    ).to_csv(
        outdir / "excluded_markers.csv",
        index=False,
    )

    ambiguous_positions.to_csv(
        outdir / "ambiguous_morexv3_positions.csv",
        index=False,
    )

    # 5. Create pre-QC PLINK dataset

    temporary_prefix = outdir / "_temporary_pre_qc_text"

    ped_path, map_path = write_ped_map(
        genotypes=encoded_positioned,
        sample_ids=sample_ids,
        marker_table=positioned,
        prefix=temporary_prefix,
    )

    run_plink(
        plink,
        [
            "--file",
            temporary_prefix,
            "--make-bed",
            "--keep-allele-order",
        ],
        pre_qc_prefix,
        outdir / "02_prepare_genotypes_plink.log",
    )

    ensure_bfile(pre_qc_prefix)

    # PLINK conversion must preserve the sample set and marker set.
    # PLINK may reorder markers into genomic chromosome/position order when
    # converting PED/MAP -> BED/BIM/FAM. That is acceptable. From this point
    # onward, the BIM order becomes the canonical marker order.
    fam = read_fam(pre_qc_prefix)
    bim = read_bim(pre_qc_prefix)

    if fam["IID"].astype(str).tolist() != sample_ids:
        raise RuntimeError(
            "PLINK conversion changed sample IDs or sample order."
        )

    expected_marker_ids = positioned["snp_id"].astype(str).tolist()
    observed_marker_ids = bim["SNP"].astype(str).tolist()

    if len(observed_marker_ids) != len(expected_marker_ids):
        raise RuntimeError(
            "PLINK conversion changed the number of markers: "
            f"expected {len(expected_marker_ids)}, "
            f"observed {len(observed_marker_ids)}."
        )

    if set(observed_marker_ids) != set(expected_marker_ids):
        missing_after_plink = sorted(
            set(expected_marker_ids) - set(observed_marker_ids)
        )
        unexpected_after_plink = sorted(
            set(observed_marker_ids) - set(expected_marker_ids)
        )

        raise RuntimeError(
            "PLINK conversion changed the marker set.\n"
            f"Missing after PLINK: {missing_after_plink[:20]}\n"
            f"Unexpected after PLINK: {unexpected_after_plink[:20]}"
        )

    # Reorder marker metadata to the authoritative BIM order and verify that
    # physical coordinates are unchanged.
    positioned_lookup = positioned.set_index("snp_id")
    positioned = (
        positioned_lookup
        .loc[observed_marker_ids]
        .reset_index()
        .copy()
    )

    expected_chr = positioned["chromosome"].astype(int).to_numpy()
    expected_pos = positioned["position"].astype(int).to_numpy()

    observed_chr = pd.to_numeric(
        bim["CHR"],
        errors="raise",
    ).astype(int).to_numpy()

    observed_pos = pd.to_numeric(
        bim["BP"],
        errors="raise",
    ).astype(int).to_numpy()

    if not np.array_equal(expected_chr, observed_chr):
        raise RuntimeError(
            "PLINK conversion changed chromosome assignments."
        )

    if not np.array_equal(expected_pos, observed_pos):
        raise RuntimeError(
            "PLINK conversion changed physical marker positions."
        )

    # Save marker metadata in canonical BIM order for downstream analyses.
    positioned.to_csv(
        outdir / "marker_metadata_pre_qc.csv",
        index=False,
    )

    # Temporary PED/MAP are not part of the final repository outputs.
    ped_path.unlink(missing_ok=True)
    map_path.unlink(missing_ok=True)

    # 6. Summary

    excluded = pd.DataFrame(
        exclusion_rows,
        columns=["snp_id", "stage", "reason"],
    )

    summary = pd.DataFrame(
        [
            {
                "input_samples": len(sample_ids),
                "input_markers": len(marker_ids),
                "markers_after_encoding": len(marker_metadata),
                "markers_with_morexv3_position": len(positioned),
                "markers_excluded_total": len(excluded),
                "missing_calls_preserved_pre_qc": int(
                    np.isnan(encoded_positioned).sum()
                ),
                "pre_qc_plink_samples": len(fam),
                "pre_qc_plink_markers": len(bim),
                "plink_reordered_markers": bool(observed_marker_ids != expected_marker_ids),
            }
        ]
    )

    summary.to_csv(
        outdir / "preparation_summary.csv",
        index=False,
    )

    print("\n" + "-" * 80)
    print("STEP 02 SUMMARY")
    print("-" * 80)
    print(f"Input samples:                  {len(sample_ids)}")
    print(f"Input chip markers:             {len(marker_ids)}")
    print(f"Markers after encoding:         {len(marker_metadata)}")
    print(f"Markers mapped to Morex v3:     {len(positioned)}")
    print(
        "PLINK marker reordering:         "
        f"{observed_marker_ids != expected_marker_ids}"
    )
    print(f"Markers excluded:               {len(excluded)}")
    print(
        "Missing calls preserved:         "
        f"{int(np.isnan(encoded_positioned).sum())}"
    )
    print(
        f"Pre-QC PLINK dimensions:        "
        f"{len(fam)} samples x {len(bim)} markers"
    )

    print("\nOutputs:")
    for filename in [
        "barley_pre_qc.bed",
        "barley_pre_qc.bim",
        "barley_pre_qc.fam",
        "sample_metadata.csv",
        "marker_metadata_pre_qc.csv",
        "excluded_markers.csv",
        "ambiguous_morexv3_positions.csv",
        "preparation_summary.csv",
        "parameters_used.json",
        "02_prepare_genotypes_plink.log",
    ]:
        print(f"  {outdir / filename}")

    print(
        "\nPASS: genotype preparation completed. "
        "No sample QC or analytical MAF filtering has been applied."
    )


if __name__ == "__main__":
    main()
