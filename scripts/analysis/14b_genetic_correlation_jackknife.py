#!/usr/bin/env python3
"""Assess genetic-correlation influence with leave-one-out GEMMA fits.

Inputs: Step 13 genotype, kinship and covariate inputs.
Outputs: results/14_genetic_correlation/jackknife/.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = SCRIPT_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from pipeline_utils import configured_tool, configured_path, REPO_ROOT, ensure_dir, require_file, load_config


BASE_DIR = configured_path('results/14_genetic_correlation')
GEMMA_INPUT_DIR = configured_path('results/13_snp_heritability/gemma_inputs')
INPUT_PREFIX = GEMMA_INPUT_DIR / "barley_gemma"
FAM_FILE = Path(str(INPUT_PREFIX) + ".fam")
BED_FILE = Path(str(INPUT_PREFIX) + ".bed")
BIM_FILE = Path(str(INPUT_PREFIX) + ".bim")
COVARIATE_FILE = GEMMA_INPUT_DIR / "family_covariates.txt"

DEFAULT_KINSHIP = GEMMA_INPUT_DIR / "output/barley_centered.cXX.txt"

WORK_DIR = BASE_DIR / "jackknife"
FULL_DIR = WORK_DIR / "full"
INPUT_DIR = WORK_DIR / "inputs"
RESULT_DIR = WORK_DIR / "results"
RAW_DIR = RESULT_DIR / "raw"
BOXCOX_DIR = RESULT_DIR / "boxcox"
OUTPUT_DIR = WORK_DIR / "output"
ERROR_DIR = WORK_DIR / "errors"

MODELS = {
    "raw": (1, 2),
    "boxcox": (3, 4),
}

PHENOTYPES_TO_MASK = (1, 2, 3, 4)

CONFIG = load_config()
EXPECTED_TOTAL = CONFIG["release"]["expected_mapping_samples"]
EXPECTED_COMPLETE = EXPECTED_TOTAL
EXPECTED_LOO_ANALYZED = EXPECTED_COMPLETE - 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--gemma", default=configured_tool("gemma"))
    parser.add_argument("--kinship", default=None)
    parser.add_argument("--prepare-only", action="store_true")
    return parser.parse_args()


def repo_relative_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return configured_path(path)


def phenotype_col(gemma_n: int) -> int:
    # First five FAM fields are metadata; -n 1 is zero-based field 5.
    return 5 + (gemma_n - 1)


def is_missing(value: str) -> bool:
    value = str(value).strip()
    if value.lower() in {"", "na", "nan", "."}:
        return True
    try:
        number = float(value)
        return (not math.isfinite(number)) or number == -9.0
    except ValueError:
        return True


def read_fam() -> list[list[str]]:
    rows = [
        line.split()
        for line in FAM_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    if not rows:
        raise RuntimeError(f"No rows found in {FAM_FILE}")

    required_col = phenotype_col(max(PHENOTYPES_TO_MASK))
    for line_number, row in enumerate(rows, start=1):
        if len(row) <= required_col:
            raise RuntimeError(
                f"FAM row {line_number} has {len(row)} columns; "
                f"phenotype {max(PHENOTYPES_TO_MASK)} requires "
                f"{required_col + 1}."
            )

    return rows


def complete_indices(rows: list[list[str]]) -> list[int]:
    columns = [phenotype_col(n) for n in PHENOTYPES_TO_MASK]
    return [
        i
        for i, row in enumerate(rows)
        if all(not is_missing(row[column]) for column in columns)
    ]


def validate_inputs(rows: list[list[str]], kinship: Path) -> None:
    for path in [
        FAM_FILE,
        BED_FILE,
        BIM_FILE,
        COVARIATE_FILE,
        kinship,
    ]:
        require_file(path)

    if len(rows) != EXPECTED_TOTAL:
        raise RuntimeError(
            f"Expected {EXPECTED_TOTAL} FAM rows; observed {len(rows)}."
        )

    covariate_rows = [
        line
        for line in COVARIATE_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    if len(covariate_rows) != len(rows):
        raise RuntimeError(
            f"Covariate file has {len(covariate_rows)} rows; "
            f"FAM has {len(rows)}."
        )

    K = np.loadtxt(kinship, dtype=float)
    if K.shape != (len(rows), len(rows)):
        raise RuntimeError(
            f"Kinship shape {K.shape}; expected {(len(rows), len(rows))}."
        )


def safe_symlink(target: Path, link: Path) -> None:
    if link.exists() or link.is_symlink():
        return
    link.parent.mkdir(parents=True, exist_ok=True)
    relative_target = os.path.relpath(target, start=link.parent)
    link.symlink_to(relative_target)


def prepare_loo_inputs(
    rows: list[list[str]],
    indices: list[int],
) -> list[dict]:
    ensure_dir(INPUT_DIR)
    mask_cols = [phenotype_col(n) for n in PHENOTYPES_TO_MASK]
    metadata: list[dict] = []

    for replicate, row_index in enumerate(indices, start=1):
        prefix_name = f"loo_{replicate:03d}"
        prefix = INPUT_DIR / prefix_name
        fam_out = Path(str(prefix) + ".fam")
        bed_out = Path(str(prefix) + ".bed")
        bim_out = Path(str(prefix) + ".bim")

        fid, iid = rows[row_index][0], rows[row_index][1]

        if not fam_out.exists():
            modified = [row.copy() for row in rows]
            for column in mask_cols:
                modified[row_index][column] = "-9"

            fam_out.write_text(
                "".join("\t".join(row) + "\n" for row in modified),
                encoding="utf-8",
            )

        safe_symlink(BED_FILE, bed_out)
        safe_symlink(BIM_FILE, bim_out)

        metadata.append(
            {
                "replicate": replicate,
                "row_index": row_index,
                "fid": fid,
                "iid": iid,
                "prefix": str(prefix),
            }
        )

    return metadata


def find_line_index(
    lines: list[str],
    required_substrings: list[str],
    start: int = 0,
) -> int | None:
    required = [x.lower() for x in required_substrings]
    for i in range(start, len(lines)):
        low = lines[i].strip().lower()
        if all(x in low for x in required):
            return i
    return None


def parse_triangular_block(
    lines: list[str],
    start_index: int,
    n: int = 2,
) -> np.ndarray:
    rows = []
    index = start_index

    for expected_n in range(1, n + 1):
        while index < len(lines) and not lines[index].strip():
            index += 1

        while index < len(lines):
            values = lines[index].strip().split()
            try:
                numeric = [float(value) for value in values]
                break
            except ValueError:
                index += 1

        if index >= len(lines):
            raise ValueError("Could not find numeric GEMMA matrix block.")

        if len(numeric) != expected_n:
            raise ValueError(
                f"Expected {expected_n} matrix values; found "
                f"{len(numeric)}: {lines[index]!r}"
            )

        rows.append(numeric)
        index += 1

    matrix = np.zeros((n, n), dtype=float)
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            matrix[i, j] = value
            matrix[j, i] = value

    return matrix


def parse_vg_and_n(log_file: Path) -> tuple[float, float, float, float, int]:
    lines = log_file.read_text(
        encoding="utf-8",
        errors="replace",
    ).splitlines()
    text = "\n".join(lines)

    vg_index = find_line_index(lines, ["estimate for vg", "null model"])
    if vg_index is None:
        raise RuntimeError(f"Could not locate Vg matrix in {log_file}")

    Vg = parse_triangular_block(lines, vg_index + 1, n=2)

    n_match = re.search(
        r"number of analyzed individuals\s*=\s*(\d+)",
        text,
        flags=re.IGNORECASE,
    )
    if n_match is None:
        raise RuntimeError(
            f"Could not parse analyzed-individual count from {log_file}"
        )

    vg_ai = float(Vg[0, 0])
    cov_g = float(Vg[0, 1])
    vg_visual = float(Vg[1, 1])

    if vg_ai <= 0 or vg_visual <= 0:
        rg = np.nan
    else:
        rg = cov_g / math.sqrt(vg_ai * vg_visual)

    return vg_ai, cov_g, vg_visual, rg, int(n_match.group(1))


def clean_large_outputs(prefix: str) -> None:
    # Keep GEMMA logs for audit; remove per-SNP association output.
    if not OUTPUT_DIR.exists():
        return

    for path in OUTPUT_DIR.glob(prefix + "*"):
        if path.name.endswith(".log.txt"):
            continue
        if path.is_file():
            try:
                path.unlink()
            except OSError:
                pass


def run_fit(
    *,
    gemma: str,
    kinship: Path,
    mode: str,
    metadata: dict,
    threads: int,
) -> dict:
    replicate = metadata["replicate"]
    result_dir = RAW_DIR if mode == "raw" else BOXCOX_DIR
    ensure_dir(result_dir)
    result_file = result_dir / f"replicate_{replicate:03d}.json"

    if result_file.exists():
        try:
            existing = json.loads(result_file.read_text(encoding="utf-8"))
            if existing.get("status") == "success":
                return existing
        except Exception:
            pass

    p1, p2 = MODELS[mode]
    output_prefix = f"step14b_{mode}_{replicate:03d}"

    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = str(threads)
    env["OMP_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)

    command = [
        gemma,
        "-bfile",
        metadata["prefix"],
        "-k",
        str(kinship),
        "-c",
        str(COVARIATE_FILE),
        "-n",
        str(p1),
        str(p2),
        "-lmm",
        "1",
        "-o",
        output_prefix,
    ]

    proc = subprocess.run(
        command,
        cwd=WORK_DIR,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    if proc.returncode != 0:
        ensure_dir(ERROR_DIR)
        error_file = ERROR_DIR / f"{output_prefix}.txt"
        error_file.write_text(proc.stdout or "", encoding="utf-8")
        raise RuntimeError(
            f"GEMMA failed for {mode} replicate {replicate}; "
            f"see {error_file}"
        )

    log_file = OUTPUT_DIR / f"{output_prefix}.log.txt"
    if not log_file.exists():
        raise RuntimeError(
            f"Expected GEMMA log not found: {log_file}"
        )

    vg_ai, cov_g, vg_visual, rg, n_analyzed = parse_vg_and_n(log_file)

    if n_analyzed != EXPECTED_LOO_ANALYZED:
        raise RuntimeError(
            f"{mode} replicate {replicate}: expected "
            f"{EXPECTED_LOO_ANALYZED} analyzed individuals; "
            f"GEMMA reported {n_analyzed}."
        )

    result = {
        "status": "success",
        "mode": mode,
        "replicate": replicate,
        "fid": metadata["fid"],
        "iid": metadata["iid"],
        "n_analyzed": n_analyzed,
        "vg_ai_median": vg_ai,
        "cov_g": cov_g,
        "vg_visual": vg_visual,
        "rg": rg,
        "log_file": str(log_file),
        "command": " ".join(command),
    }

    result_file.write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )

    clean_large_outputs(output_prefix)
    return result


def run_full_model(
    *,
    gemma: str,
    kinship: Path,
    mode: str,
    threads: int,
) -> dict:
    """Fit or reuse the full-data reference with the same settings as the LOO fits."""
    ensure_dir(FULL_DIR)
    result_file = FULL_DIR / f"full_{mode}.json"

    if result_file.exists():
        try:
            existing = json.loads(result_file.read_text(encoding="utf-8"))
            if existing.get("status") == "success":
                return existing
        except Exception:
            pass

    p1, p2 = MODELS[mode]
    output_prefix = f"step14b_full_{mode}"

    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = str(threads)
    env["OMP_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)

    command = [
        gemma,
        "-bfile", str(INPUT_PREFIX),
        "-k", str(kinship),
        "-c", str(COVARIATE_FILE),
        "-n", str(p1), str(p2),
        "-lmm", "1",
        "-o", output_prefix,
    ]

    proc = subprocess.run(
        command,
        cwd=WORK_DIR,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    if proc.returncode != 0:
        ensure_dir(ERROR_DIR)
        error_file = ERROR_DIR / f"{output_prefix}.txt"
        error_file.write_text(proc.stdout or "", encoding="utf-8")
        raise RuntimeError(f"Full-data GEMMA fit failed for {mode}; see {error_file}")

    log_file = OUTPUT_DIR / f"{output_prefix}.log.txt"
    if not log_file.exists():
        raise RuntimeError(f"Expected GEMMA log not found: {log_file}")

    vg_ai, cov_g, vg_visual, rg, n_analyzed = parse_vg_and_n(log_file)
    if n_analyzed != EXPECTED_COMPLETE:
        raise RuntimeError(
            f"Full {mode} model: expected {EXPECTED_COMPLETE} analyzed individuals; "
            f"GEMMA reported {n_analyzed}."
        )

    result = {
        "status": "success",
        "mode": mode,
        "n_analyzed": n_analyzed,
        "vg_ai_median": vg_ai,
        "cov_g": cov_g,
        "vg_visual": vg_visual,
        "rg": rg,
        "log_file": str(log_file),
        "command": " ".join(command),
    }
    result_file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    clean_large_outputs(output_prefix)
    return result


def jackknife_summary(values: list[float], full_rg: float) -> dict:
    finite = [float(x) for x in values if math.isfinite(float(x))]
    n = len(finite)

    if n < 2:
        raise RuntimeError(
            "Not enough finite leave-one-out rG values for jackknife summary."
        )

    mean_loo = statistics.mean(finite)
    median_loo = statistics.median(finite)

    se_rg = math.sqrt(
        ((n - 1) / n)
        * sum((x - mean_loo) ** 2 for x in finite)
    )

    z = [
        math.atanh(max(-0.999999, min(0.999999, x)))
        for x in finite
    ]
    mean_z = statistics.mean(z)

    se_z = math.sqrt(
        ((n - 1) / n)
        * sum((x - mean_z) ** 2 for x in z)
    )

    full_z = math.atanh(
        max(-0.999999, min(0.999999, full_rg))
    )

    ci_low = math.tanh(full_z - 1.96 * se_z)
    ci_high = math.tanh(full_z + 1.96 * se_z)

    return {
        "n_leave_one_out": n,
        "full_rg": full_rg,
        "mean_loo_rg": mean_loo,
        "median_loo_rg": median_loo,
        "min_loo_rg": min(finite),
        "max_loo_rg": max(finite),
        "max_abs_shift_from_full": max(
            abs(x - full_rg)
            for x in finite
        ),
        "jackknife_se_rg": se_rg,
        "jackknife_se_fisher_z": se_z,
        "jackknife_95ci_low_fisher_z": ci_low,
        "jackknife_95ci_high_fisher_z": ci_high,
    }


def load_result_jsons(directory: Path) -> list[dict]:
    rows = []
    for path in sorted(directory.glob("replicate_*.json")):
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
            if obj.get("status") == "success":
                rows.append(obj)
        except Exception:
            pass
    return rows


def write_summaries(full_rg: dict[str, float]) -> None:
    all_rows = []
    summary_rows = []

    for mode, directory in [
        ("raw", RAW_DIR),
        ("boxcox", BOXCOX_DIR),
    ]:
        rows = load_result_jsons(directory)

        for row in rows:
            current = row.copy()
            current["full_rg"] = full_rg[mode]
            current["delta_from_full"] = (
                current["rg"] - full_rg[mode]
                if math.isfinite(float(current["rg"]))
                else np.nan
            )
            current["abs_delta_from_full"] = (
                abs(current["delta_from_full"])
                if math.isfinite(float(current["delta_from_full"]))
                else np.nan
            )
            all_rows.append(current)

        if len(rows) == EXPECTED_COMPLETE:
            summary = jackknife_summary(
                [row["rg"] for row in rows],
                full_rg[mode],
            )
            summary["mode"] = mode
            summary_rows.append(summary)
        else:
            print(
                f"WARNING: {mode} has {len(rows)}/{EXPECTED_COMPLETE} "
                "successful LOO fits; summary not finalized.",
                file=sys.stderr,
            )

    all_rows.sort(key=lambda row: (row["mode"], row["replicate"]))

    long_file = WORK_DIR / "jackknife_all_results.csv"
    long_fields = [
        "mode",
        "replicate",
        "fid",
        "iid",
        "n_analyzed",
        "vg_ai_median",
        "cov_g",
        "vg_visual",
        "rg",
        "full_rg",
        "delta_from_full",
        "abs_delta_from_full",
    ]

    with long_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=long_fields)
        writer.writeheader()
        for row in all_rows:
            writer.writerow({key: row.get(key) for key in long_fields})

    if summary_rows:
        summary_file = WORK_DIR / "jackknife_summary.csv"
        fields = [
            "mode",
            "n_leave_one_out",
            "full_rg",
            "mean_loo_rg",
            "median_loo_rg",
            "min_loo_rg",
            "max_loo_rg",
            "max_abs_shift_from_full",
            "jackknife_se_rg",
            "jackknife_se_fisher_z",
            "jackknife_95ci_low_fisher_z",
            "jackknife_95ci_high_fisher_z",
        ]
        with summary_file.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(summary_rows)

    for mode in MODELS:
        subset = [
            row
            for row in all_rows
            if row["mode"] == mode
            and math.isfinite(float(row["abs_delta_from_full"]))
        ]
        subset.sort(
            key=lambda row: row["abs_delta_from_full"],
            reverse=True,
        )

        influence_file = WORK_DIR / f"influence_{mode}.csv"
        fields = [
            "rank",
            "replicate",
            "fid",
            "iid",
            "full_rg",
            "loo_rg",
            "delta_from_full",
            "abs_delta_from_full",
        ]

        with influence_file.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()

            for rank, row in enumerate(subset, start=1):
                writer.writerow(
                    {
                        "rank": rank,
                        "replicate": row["replicate"],
                        "fid": row["fid"],
                        "iid": row["iid"],
                        "full_rg": row["full_rg"],
                        "loo_rg": row["rg"],
                        "delta_from_full": row["delta_from_full"],
                        "abs_delta_from_full": row["abs_delta_from_full"],
                    }
                )


def main() -> None:
    args = parse_args()

    if args.workers < 1 or args.threads < 1:
        raise ValueError("--workers and --threads must be >= 1.")

    kinship = (
        repo_relative_path(args.kinship)
        if args.kinship
        else DEFAULT_KINSHIP
    )

    ensure_dir(WORK_DIR)
    ensure_dir(FULL_DIR)
    ensure_dir(INPUT_DIR)
    ensure_dir(OUTPUT_DIR)
    ensure_dir(RAW_DIR)
    ensure_dir(BOXCOX_DIR)

    rows = read_fam()
    validate_inputs(rows, kinship)

    complete = complete_indices(rows)

    print("=" * 80)
    print("STEP 14B — LEAVE-ONE-OUT GENETIC-CORRELATION JACKKNIFE")
    print("=" * 80)
    print(f"Total FAM individuals:                         {len(rows)}")
    print(f"Complete for all four retained 2025 traits:   {len(complete)}")
    print(f"Workers:                                       {args.workers}")
    print(f"Threads per GEMMA fit:                         {args.threads}")

    if len(complete) != EXPECTED_COMPLETE:
        raise RuntimeError(
            f"Expected {EXPECTED_COMPLETE} phenotype-complete individuals; "
            f"observed {len(complete)}."
        )

    metadata = prepare_loo_inputs(rows, complete)
    print(f"Prepared/checking leave-one-out inputs:         {len(metadata)}")

    if args.prepare_only:
        print("PASS: preparation-only validation completed.")
        return

    full_results = {
        mode: run_full_model(
            gemma=args.gemma,
            kinship=kinship,
            mode=mode,
            threads=args.threads,
        )
        for mode in MODELS
    }
    full_rg = {mode: result["rg"] for mode, result in full_results.items()}

    print("\nFull-data family-adjusted reference estimates:")
    for mode in ["raw", "boxcox"]:
        print(
            f"  {mode:7s}: rG={full_rg[mode]:.6f}  "
            f"Vg_AI={full_results[mode]['vg_ai_median']:.6g}  "
            f"CovG={full_results[mode]['cov_g']:.6g}  "
            f"Vg_visual={full_results[mode]['vg_visual']:.6g}"
        )

    tasks = [
        (meta, mode)
        for meta in metadata
        for mode in MODELS
    ]

    failures = []
    completed = 0

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                run_fit,
                gemma=args.gemma,
                kinship=kinship,
                mode=mode,
                metadata=meta,
                threads=args.threads,
            ): (meta, mode)
            for meta, mode in tasks
        }

        for future in as_completed(futures):
            meta, mode = futures[future]

            try:
                future.result()
            except Exception as exc:
                failures.append(
                    (
                        meta["replicate"],
                        meta["iid"],
                        mode,
                        str(exc),
                    )
                )
                print(
                    f"ERROR replicate {meta['replicate']:03d}, "
                    f"IID={meta['iid']}, mode={mode}: {exc}",
                    file=sys.stderr,
                )

            completed += 1
            if completed % 20 == 0 or completed == len(tasks):
                print(f"Completed/checked {completed}/{len(tasks)}")

    write_summaries(full_rg)

    if failures:
        failure_file = WORK_DIR / "jackknife_failures.csv"
        with failure_file.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["replicate", "iid", "mode", "error"])
            writer.writerows(failures)

        print(
            f"\nWARNING: {len(failures)} fits failed. "
            "Re-run the same command to retry; successful JSONs are reused."
        )
    else:
        print("\nAll leave-one-out fits completed successfully.")

    print(f"Results: {WORK_DIR}")
    print(
        "NOTE: Fisher-z jackknife intervals are sensitivity/uncertainty "
        "summaries; they are not GEMMA-provided confidence intervals."
    )


if __name__ == "__main__":
    main()
"""python3 14b_genetic_correlation_jackknife.py --workers 16 --threads 4"""