#!/usr/bin/env python3
"""Estimate genetic-correlation uncertainty using a parametric bootstrap.

Inputs: Step 13 GEMMA inputs and bootstrap settings.
Outputs: results/14_genetic_correlation/parametric_bootstrap/.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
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
KINSHIP_FILE = GEMMA_INPUT_DIR / "output/barley_centered.cXX.txt"

MODELS = {
    "raw": (1, 2),
    "boxcox": (3, 4),
}

ALL_PHENOTYPES = (1, 2, 3, 4)

WORK_DIR = BASE_DIR / "parametric_bootstrap"
FULL_DIR = WORK_DIR / "full"
INPUT_DIR = WORK_DIR / "inputs"
RESULT_DIR = WORK_DIR / "results"
OUTPUT_DIR = WORK_DIR / "output"
ERROR_DIR = WORK_DIR / "errors"

CONFIG = load_config()
EXPECTED_TOTAL = CONFIG["release"]["expected_mapping_samples"]
EXPECTED_COMPLETE = EXPECTED_TOTAL


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=500)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260908)
    parser.add_argument("--gemma", default=configured_tool("gemma"))
    return parser.parse_args()


def pheno_col(n: int) -> int:
    return 5 + (n - 1)


def is_missing(value: str) -> bool:
    value = str(value).strip().lower()
    if value in {"", "na", "nan", "."}:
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

    required = pheno_col(max(ALL_PHENOTYPES))

    if not rows:
        raise RuntimeError("Step-14 GEMMA FAM is empty.")

    if any(len(row) <= required for row in rows):
        raise RuntimeError(
            "Step-14 GEMMA FAM does not contain all four retained phenotypes."
        )

    return rows


def complete_indices(rows: list[list[str]]) -> list[int]:
    columns = [pheno_col(n) for n in ALL_PHENOTYPES]
    return [
        i
        for i, row in enumerate(rows)
        if all(not is_missing(row[column]) for column in columns)
    ]


def find_line_index(
    lines: list[str],
    required: list[str],
    start: int = 0,
) -> int | None:
    required = [x.lower() for x in required]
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
                numeric = [float(x) for x in values]
                break
            except ValueError:
                index += 1

        if index >= len(lines):
            raise RuntimeError("Could not parse GEMMA triangular matrix.")

        if len(numeric) != expected_n:
            raise RuntimeError(
                f"Expected {expected_n} values; observed {len(numeric)}."
            )

        rows.append(numeric)
        index += 1

    matrix = np.zeros((n, n), dtype=float)
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            matrix[i, j] = value
            matrix[j, i] = value

    return matrix


def parse_B(lines: list[str]) -> np.ndarray:
    marker_index = find_line_index(
        lines,
        ["estimate for b", "null model"],
    )

    if marker_index is None:
        raise RuntimeError("Could not locate fixed-effect B matrix.")

    rows = []
    index = marker_index + 1

    while index < len(lines):
        stripped = lines[index].strip().lstrip("#").strip()

        if "se(b)" in stripped.lower():
            break

        if stripped:
            tokens = stripped.split()
            try:
                numeric = [float(x) for x in tokens]
                if numeric:
                    rows.append(numeric)
            except ValueError:
                pass

        if len(rows) == 2:
            break

        index += 1

    if len(rows) != 2:
        raise RuntimeError(
            f"Could not parse two-row fixed-effect B matrix; got {rows}."
        )

    if len(rows[0]) != len(rows[1]):
        raise RuntimeError("B rows have different lengths.")

    return np.asarray(rows, dtype=float)


def parse_full_model(log_file: Path) -> dict:
    lines = log_file.read_text(
        encoding="utf-8",
        errors="replace",
    ).splitlines()

    vg_index = find_line_index(lines, ["estimate for vg", "null model"])
    ve_index = find_line_index(lines, ["estimate for ve", "null model"])

    if vg_index is None or ve_index is None:
        raise RuntimeError(
            f"Could not parse Vg/Ve from {log_file}"
        )

    Vg = parse_triangular_block(lines, vg_index + 1, n=2)
    Ve = parse_triangular_block(lines, ve_index + 1, n=2)
    B = parse_B(lines)

    rg = float(
        Vg[0, 1]
        / math.sqrt(Vg[0, 0] * Vg[1, 1])
    )

    return {
        "Vg": Vg,
        "Ve": Ve,
        "B": B,
        "rg": rg,
    }


def parse_fit_log(log_file: Path) -> tuple[np.ndarray, float]:
    lines = log_file.read_text(
        encoding="utf-8",
        errors="replace",
    ).splitlines()

    vg_index = find_line_index(lines, ["estimate for vg", "null model"])
    if vg_index is None:
        raise RuntimeError(f"Could not find Vg in {log_file}")

    Vg = parse_triangular_block(lines, vg_index + 1, n=2)

    denominator = float(Vg[0, 0] * Vg[1, 1])
    rg = (
        float(Vg[0, 1] / math.sqrt(denominator))
        if denominator > 0
        else np.nan
    )

    return Vg, rg


def fit_full_model(gemma: str, mode: str, threads: int) -> dict:
    """Fit or reuse the full family-adjusted model."""
    ensure_dir(FULL_DIR)
    ensure_dir(OUTPUT_DIR)
    result_file = FULL_DIR / f"full_{mode}.json"

    if result_file.exists():
        try:
            cached = json.loads(result_file.read_text(encoding="utf-8"))
            if cached.get("status") == "success":
                # Reconstruct arrays from JSON.
                return {
                    "Vg": np.asarray(cached["Vg"], dtype=float),
                    "Ve": np.asarray(cached["Ve"], dtype=float),
                    "B": np.asarray(cached["B"], dtype=float),
                    "rg": float(cached["rg"]),
                }
        except Exception:
            pass

    p1, p2 = MODELS[mode]
    output_prefix = f"step14c_full_{mode}"
    command = [
        gemma,
        "-bfile", str(INPUT_PREFIX),
        "-k", str(KINSHIP_FILE),
        "-c", str(COVARIATE_FILE),
        "-n", str(p1), str(p2),
        "-lmm", "1",
        "-o", output_prefix,
    ]
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = str(threads)
    env["OMP_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)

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
        err = ERROR_DIR / f"{output_prefix}.txt"
        err.write_text(proc.stdout or "", encoding="utf-8")
        raise RuntimeError(f"Full-data GEMMA fit failed for {mode}; see {err}")

    log_file = OUTPUT_DIR / f"{output_prefix}.log.txt"
    if not log_file.exists():
        raise RuntimeError(f"Expected full-data GEMMA log not found: {log_file}")
    fitted = parse_full_model(log_file)

    payload = {
        "status": "success",
        "mode": mode,
        "Vg": fitted["Vg"].tolist(),
        "Ve": fitted["Ve"].tolist(),
        "B": fitted["B"].tolist(),
        "rg": fitted["rg"],
        "log_file": str(log_file),
        "command": " ".join(command),
    }
    result_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Keep the GEMMA log and remove large association outputs.
    for path in OUTPUT_DIR.glob(output_prefix + "*"):
        if path.name.endswith(".log.txt"):
            continue
        try:
            path.unlink()
        except OSError:
            pass

    return fitted


def read_design_matrix(
    n_total: int,
    analyzed_indices: list[int],
    n_fixed: int,
) -> np.ndarray:
    covariates = np.loadtxt(
        COVARIATE_FILE,
        ndmin=2,
    )

    if covariates.shape[0] != n_total:
        if covariates.shape[1] == n_total:
            covariates = covariates.T
        else:
            raise RuntimeError(
                f"Covariate shape {covariates.shape} does not match "
                f"{n_total} FAM rows."
            )

    covariates = covariates[
        analyzed_indices,
        :
    ]

    if covariates.shape[1] == n_fixed:
        return covariates

    if covariates.shape[1] + 1 == n_fixed:
        return np.column_stack(
            [
                np.ones(
                    len(analyzed_indices)
                ),
                covariates,
            ]
        )

    raise RuntimeError(
        f"Cannot reconcile {covariates.shape[1]} covariate columns "
        f"with GEMMA B containing {n_fixed} fixed-effect columns."
    )


def psd_factor(matrix: np.ndarray, name: str) -> np.ndarray:
    matrix = (
        matrix
        + matrix.T
    ) / 2.0

    values, vectors = np.linalg.eigh(
        matrix
    )

    tolerance = 1e-10 * max(
        1.0,
        float(
            np.max(
                np.abs(
                    values
                )
            )
        ),
    )

    if np.min(values) < -100 * tolerance:
        print(
            f"WARNING: {name} has negative eigenvalue "
            f"{np.min(values):.3e}; clipping to zero."
        )

    values = np.clip(
        values,
        0.0,
        None,
    )

    return (
        vectors
        @ np.diag(
            np.sqrt(
                values
            )
        )
    )


def safe_symlink(target: Path, link: Path) -> None:
    if link.exists() or link.is_symlink():
        return
    relative_target = os.path.relpath(target, start=link.parent)
    link.symlink_to(relative_target)


def simulate_pair(
    rng: np.random.Generator,
    X: np.ndarray,
    B: np.ndarray,
    Lk: np.ndarray,
    Lg: np.ndarray,
    Le: np.ndarray,
) -> np.ndarray:
    n = X.shape[0]
    fixed = X @ B.T
    U = Lk @ rng.standard_normal((n, 2)) @ Lg.T
    E = rng.standard_normal((n, 2)) @ Le.T
    return fixed + U + E


def make_sim_fam(
    rows: list[list[str]],
    analyzed_indices: list[int],
    mode: str,
    Y: np.ndarray,
    replicate: int,
) -> Path:
    prefix = INPUT_DIR / f"pb_{mode}_{replicate:04d}"
    fam_path = Path(str(prefix) + ".fam")
    bed_path = Path(str(prefix) + ".bed")
    bim_path = Path(str(prefix) + ".bim")

    p1, p2 = MODELS[mode]
    c1, c2 = pheno_col(p1), pheno_col(p2)

    new = [row.copy() for row in rows]
    analyzed_set = set(analyzed_indices)

    for i in range(len(new)):
        if i not in analyzed_set:
            new[i][c1] = "-9"
            new[i][c2] = "-9"

    for local_index, global_index in enumerate(analyzed_indices):
        new[global_index][c1] = f"{Y[local_index, 0]:.12g}"
        new[global_index][c2] = f"{Y[local_index, 1]:.12g}"

    fam_path.write_text(
        "".join("\t".join(row) + "\n" for row in new),
        encoding="utf-8",
    )

    safe_symlink(BED_FILE, bed_path)
    safe_symlink(BIM_FILE, bim_path)

    return prefix


def cleanup(prefix: Path, output_prefix: str) -> None:
    for suffix in [".fam", ".bed", ".bim"]:
        path = Path(str(prefix) + suffix)
        try:
            path.unlink()
        except OSError:
            pass

    if OUTPUT_DIR.exists():
        for path in OUTPUT_DIR.glob(output_prefix + "*"):
            if path.name.endswith(".log.txt"):
                continue
            try:
                path.unlink()
            except OSError:
                pass


def one_bootstrap(
    task: tuple,
    gemma: str,
) -> dict:
    (
        mode,
        replicate,
        seed,
        rows,
        analyzed_indices,
        X,
        B,
        Lk,
        Lg,
        Le,
        threads,
    ) = task

    result_dir = ensure_dir(
        RESULT_DIR
        / mode
    )

    result_file = (
        result_dir
        / f"replicate_{replicate:04d}.json"
    )

    if result_file.exists():
        try:
            existing = json.loads(
                result_file.read_text(
                    encoding="utf-8"
                )
            )

            if existing.get("status") == "success":
                return existing

        except Exception:
            pass

    rng = np.random.default_rng(
        seed
    )

    Y = simulate_pair(
        rng,
        X,
        B,
        Lk,
        Lg,
        Le,
    )

    prefix = make_sim_fam(
        rows,
        analyzed_indices,
        mode,
        Y,
        replicate,
    )

    output_prefix = (
        f"step14c_{mode}_{replicate:04d}"
    )

    p1, p2 = MODELS[
        mode
    ]

    command = [
        gemma,
        "-bfile",
        str(
            prefix
        ),
        "-k",
        str(
            KINSHIP_FILE
        ),
        "-c",
        str(
            COVARIATE_FILE
        ),
        "-n",
        str(
            p1
        ),
        str(
            p2
        ),
        "-lmm",
        "1",
        "-o",
        output_prefix,
    ]

    env = os.environ.copy()
    env[
        "OPENBLAS_NUM_THREADS"
    ] = str(
        threads
    )
    env[
        "OMP_NUM_THREADS"
    ] = str(
        threads
    )
    env[
        "MKL_NUM_THREADS"
    ] = str(
        threads
    )

    try:
        proc = subprocess.run(
            command,
            cwd=WORK_DIR,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )

        if proc.returncode != 0:
            ensure_dir(
                ERROR_DIR
            )

            error_file = (
                ERROR_DIR
                / f"{output_prefix}.txt"
            )

            error_file.write_text(
                proc.stdout or "",
                encoding="utf-8",
            )

            raise RuntimeError(
                f"GEMMA failed; see {error_file}"
            )

        log_file = (
            OUTPUT_DIR
            / f"{output_prefix}.log.txt"
        )

        if not log_file.exists():
            raise RuntimeError(
                f"Expected GEMMA log not found: {log_file}"
            )

        Vg, rg = parse_fit_log(
            log_file
        )

        result = {
            "status": "success",
            "mode": mode,
            "replicate": replicate,
            "rg": rg,
            "vg_ai": float(
                Vg[
                    0,
                    0
                ]
            ),
            "cov_g": float(
                Vg[
                    0,
                    1
                ]
            ),
            "vg_visual": float(
                Vg[
                    1,
                    1
                ]
            ),
            "log_file": str(
                log_file
            ),
        }

        result_file.write_text(
            json.dumps(
                result,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        return result

    finally:
        cleanup(
            prefix,
            output_prefix,
        )


def write_summary(
    results: list[dict],
    full: dict[str, dict],
) -> None:
    all_file = (
        WORK_DIR
        / "bootstrap_all_results.csv"
    )

    fields = [
        "mode",
        "replicate",
        "rg",
        "vg_ai",
        "cov_g",
        "vg_visual",
    ]

    with all_file.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
        )

        writer.writeheader()

        for result in sorted(
            results,
            key=lambda row: (
                row[
                    "mode"
                ],
                row[
                    "replicate"
                ],
            ),
        ):
            writer.writerow(
                {
                    key: result.get(
                        key
                    )
                    for key in fields
                }
            )

    summary_rows = []

    for mode in MODELS:
        values = np.asarray(
            [
                result[
                    "rg"
                ]
                for result in results
                if (
                    result[
                        "mode"
                    ]
                    == mode
                    and np.isfinite(
                        result[
                            "rg"
                        ]
                    )
                )
            ],
            dtype=float,
        )

        if len(
            values
        ) == 0:
            continue

        q025, q975 = np.quantile(
            values,
            [
                0.025,
                0.975,
            ],
        )

        summary_rows.append(
            {
                "mode": mode,
                "n_bootstrap_requested": len(
                    [
                        result
                        for result in results
                        if result[
                            "mode"
                        ]
                        == mode
                    ]
                ),
                "n_finite_rg": len(
                    values
                ),
                "full_rg": full[
                    mode
                ][
                    "rg"
                ],
                "mean_bootstrap_rg": float(
                    np.mean(
                        values
                    )
                ),
                "median_bootstrap_rg": float(
                    np.median(
                        values
                    )
                ),
                "sd_bootstrap_rg": float(
                    np.std(
                        values,
                        ddof=1,
                    )
                ),
                "percentile_95ci_low": float(
                    q025
                ),
                "percentile_95ci_high": float(
                    q975
                ),
                "fraction_rg_le_0": float(
                    np.mean(
                        values
                        <= 0
                    )
                ),
                "min_rg": float(
                    np.min(
                        values
                    )
                ),
                "max_rg": float(
                    np.max(
                        values
                    )
                ),
            }
        )

    summary_file = (
        WORK_DIR
        / "bootstrap_summary.csv"
    )

    if summary_rows:
        with summary_file.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=list(
                    summary_rows[
                        0
                    ].keys()
                ),
            )

            writer.writeheader()
            writer.writerows(
                summary_rows
            )


def main() -> None:
    args = parse_args()

    if (
        args.reps
        < 1
        or args.workers
        < 1
        or args.threads
        < 1
    ):
        raise ValueError(
            "--reps, --workers and --threads must all be >= 1."
        )

    for path in [
        FAM_FILE,
        BED_FILE,
        BIM_FILE,
        COVARIATE_FILE,
        KINSHIP_FILE,
    ]:
        require_file(
            path
        )

    ensure_dir(
        WORK_DIR
    )
    ensure_dir(
        FULL_DIR
    )
    ensure_dir(
        ERROR_DIR
    )
    ensure_dir(
        INPUT_DIR
    )
    ensure_dir(
        RESULT_DIR
    )
    ensure_dir(
        OUTPUT_DIR
    )

    rows = read_fam()

    if len(
        rows
    ) != EXPECTED_TOTAL:
        raise RuntimeError(
            f"Expected {EXPECTED_TOTAL} total individuals; observed {len(rows)}."
        )

    analyzed_indices = complete_indices(
        rows
    )

    if len(
        analyzed_indices
    ) != EXPECTED_COMPLETE:
        raise RuntimeError(
            f"Expected {EXPECTED_COMPLETE} complete individuals; "
            f"observed {len(analyzed_indices)}."
        )

    print(
        "="
        * 80
    )
    print(
        "STEP 14C — PARAMETRIC BOOTSTRAP OF GENETIC CORRELATION"
    )
    print(
        "="
        * 80
    )
    print(
        f"Complete RILs:            {len(analyzed_indices)}"
    )
    print(
        f"Replicates per mode:      {args.reps}"
    )
    print(
        f"Workers:                  {args.workers}"
    )
    print(
        f"Threads per GEMMA fit:    {args.threads}"
    )

    full = {
        mode: fit_full_model(
            gemma=args.gemma,
            mode=mode,
            threads=args.threads,
        )
        for mode in MODELS
    }

    print("\nFull-data family-adjusted fits:")
    for mode in MODELS:
        print(
            f"  {mode:7s} full rG = {full[mode]['rg']:.6f}"
        )

    K = np.loadtxt(
        KINSHIP_FILE,
        dtype=float,
    )

    if K.shape != (
        len(
            rows
        ),
        len(
            rows
        ),
    ):
        raise RuntimeError(
            f"Kinship shape {K.shape}; expected {(len(rows), len(rows))}."
        )

    K = K[
        np.ix_(
            analyzed_indices,
            analyzed_indices,
        )
    ]

    # Recenter the relatedness matrix for the analyzed subset.
    H = (
        np.eye(
            len(
                analyzed_indices
            )
        )
        - np.ones(
            (
                len(
                    analyzed_indices
                ),
                len(
                    analyzed_indices
                ),
            )
        )
        / len(
            analyzed_indices
        )
    )

    K = H @ K @ H
    K = (
        K
        + K.T
    ) / 2.0

    Lk = psd_factor(
        K,
        "K",
    )

    model_objects = {}

    for mode in MODELS:
        n_fixed = full[
            mode
        ][
            "B"
        ].shape[
            1
        ]

        X = read_design_matrix(
            len(
                rows
            ),
            analyzed_indices,
            n_fixed,
        )

        Lg = psd_factor(
            full[
                mode
            ][
                "Vg"
            ],
            f"Vg-{mode}",
        )

        Le = psd_factor(
            full[
                mode
            ][
                "Ve"
            ],
            f"Ve-{mode}",
        )

        model_objects[
            mode
        ] = (
            X,
            full[
                mode
            ][
                "B"
            ],
            Lg,
            Le,
        )

    seed_sequence = np.random.SeedSequence(
        args.seed
    )

    child_seeds = seed_sequence.spawn(
        args.reps
        * len(
            MODELS
        )
    )

    tasks = []
    seed_index = 0

    for mode in MODELS:
        X, B, Lg, Le = model_objects[
            mode
        ]

        for replicate in range(
            1,
            args.reps
            + 1,
        ):
            seed = int(
                child_seeds[
                    seed_index
                ].generate_state(
                    1
                )[
                    0
                ]
            )

            seed_index += 1

            tasks.append(
                (
                    mode,
                    replicate,
                    seed,
                    rows,
                    analyzed_indices,
                    X,
                    B,
                    Lk,
                    Lg,
                    Le,
                    args.threads,
                )
            )

    print(
        f"Total GEMMA bootstrap fits: {len(tasks)}"
    )

    current_errors = 0

    with ThreadPoolExecutor(
        max_workers=args.workers
    ) as executor:
        futures = {
            executor.submit(
                one_bootstrap,
                task,
                args.gemma,
            ): (
                task[
                    0
                ],
                task[
                    1
                ],
            )
            for task in tasks
        }

        completed = 0

        for future in as_completed(
            futures
        ):
            mode, replicate = futures[
                future
            ]

            try:
                future.result()

            except Exception as exc:
                current_errors += 1
                print(
                    f"ERROR {mode} replicate {replicate}: {exc}"
                )

            completed += 1

            if (
                completed
                % 25
                == 0
                or completed
                == len(
                    tasks
                )
            ):
                print(
                    f"Completed/checked {completed}/{len(tasks)}"
                )

    # Reload all cached successes so resumed runs produce complete summaries.
    results = []

    for mode in MODELS:
        result_dir = (
            RESULT_DIR
            / mode
        )

        for path in sorted(
            result_dir.glob(
                "replicate_*.json"
            )
        ):
            try:
                result = json.loads(
                    path.read_text(
                        encoding="utf-8"
                    )
                )

                if result.get(
                    "status"
                ) == "success":
                    results.append(
                        result
                    )

            except Exception:
                pass

    write_summary(
        results,
        full,
    )

    print(
        "\n"
        + "="
        * 80
    )
    print(
        "STEP 14C RESULTS"
    )
    print(
        "="
        * 80
    )
    print(
        f"Successful cached results: "
        f"{len(results)}/{args.reps * len(MODELS)}"
    )

    if current_errors:
        print(
            f"Failed in this run: {current_errors}. "
            "Re-run the same command to retry failed replicates."
        )

    print(
        f"Summary: {WORK_DIR / 'bootstrap_summary.csv'}"
    )


if __name__ == "__main__":
    main()
"""python3 14c_genetic_correlation_parametric_bootstrap.py \
  --reps 500 \
  --workers 16 \
  --threads 4"""