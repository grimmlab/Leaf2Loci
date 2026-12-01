#!/usr/bin/env python3
"""Test zero genetic covariance using a parametric null bootstrap.

Inputs: Step 13 GEMMA inputs and Step 14 bivariate model estimates.
Outputs: results/14_genetic_correlation/null_bootstrap/.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = SCRIPT_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from pipeline_utils import configured_tool, configured_path, REPO_ROOT, ensure_dir, require_file, load_config

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None


BASE_DIR = configured_path('results/14_genetic_correlation')
GEMMA_INPUT_DIR = configured_path('results/13_snp_heritability/gemma_inputs')
INPUT_PREFIX = GEMMA_INPUT_DIR / "barley_gemma"
FAM_FILE = Path(str(INPUT_PREFIX) + ".fam")
BED_FILE = Path(str(INPUT_PREFIX) + ".bed")
BIM_FILE = Path(str(INPUT_PREFIX) + ".bim")
COVARIATE_FILE = GEMMA_INPUT_DIR / "family_covariates.txt"
KINSHIP_FILE = GEMMA_INPUT_DIR / "output/barley_centered.cXX.txt"

# Use the full family-adjusted bivariate model estimates from Step 14.
FULL_LOGS = {
    "raw": BASE_DIR / "output/rg_2025_raw_ai_median_visual_family.log.txt",
    "boxcox": BASE_DIR / "output/rg_2025_boxcox_ai_median_visual_family.log.txt",
}

MODEL_SPECS = {
    "raw": {
        "gemma_n": (1, 2),
        "seed_offset": 100_000,
    },
    "boxcox": {
        "gemma_n": (3, 4),
        "seed_offset": 200_000,
    },
}

REQUIRED_PHENOTYPES = (1, 2, 3, 4)

WORK_DIR = BASE_DIR / "null_bootstrap"
REPLICATE_DIR = WORK_DIR / "replicates"
OUTPUT_DIR = WORK_DIR / "output"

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


def phenotype_field_index(gemma_n: int) -> int:
    return gemma_n + 4


def phenotype_is_present(value: str) -> bool:
    try:
        number = float(value)
    except Exception:
        return False

    return (
        np.isfinite(
            number
        )
        and number
        != -9.0
    )


def read_extended_fam() -> list[list[str]]:
    rows = []

    with FAM_FILE.open(
        "r",
        encoding="utf-8",
    ) as handle:
        for line_number, line in enumerate(
            handle,
            start=1,
        ):
            line = line.strip()

            if not line:
                continue

            fields = line.split()

            if len(
                fields
            ) < phenotype_field_index(
                max(
                    REQUIRED_PHENOTYPES
                )
            ) + 1:
                raise ValueError(
                    f"{FAM_FILE}: line {line_number} has only "
                    f"{len(fields)} fields."
                )

            rows.append(
                fields
            )

    if not rows:
        raise ValueError(
            f"No rows found in {FAM_FILE}"
        )

    return rows


def find_line_index(
    lines: list[str],
    required: list[str],
    start: int = 0,
) -> int | None:
    required = [
        x.lower()
        for x in required
    ]

    for i in range(
        start,
        len(
            lines
        ),
    ):
        low = lines[
            i
        ].strip().lower()

        if all(
            x in low
            for x in required
        ):
            return i

    return None


def parse_triangular_block(
    lines: list[str],
    start_index: int,
    n: int = 2,
) -> np.ndarray:
    rows = []
    index = start_index

    for expected_n in range(
        1,
        n
        + 1,
    ):
        while (
            index
            < len(
                lines
            )
            and not lines[
                index
            ].strip()
        ):
            index += 1

        while index < len(
            lines
        ):
            values = lines[
                index
            ].strip().split()

            try:
                numeric = [
                    float(
                        x
                    )
                    for x in values
                ]
                break

            except ValueError:
                index += 1

        if index >= len(
            lines
        ):
            raise ValueError(
                "Could not parse numeric GEMMA matrix."
            )

        if len(
            numeric
        ) != expected_n:
            raise ValueError(
                f"Expected {expected_n} values, found {len(numeric)}."
            )

        rows.append(
            numeric
        )
        index += 1

    matrix = np.zeros(
        (
            n,
            n,
        ),
        dtype=float,
    )

    for i, row in enumerate(
        rows
    ):
        for j, value in enumerate(
            row
        ):
            matrix[
                i,
                j
            ] = value
            matrix[
                j,
                i
            ] = value

    return matrix


def parse_gemma_log(
    path: Path,
) -> dict:
    lines = path.read_text(
        encoding="utf-8",
        errors="replace",
    ).splitlines()

    text = "\n".join(
        lines
    )

    vg_index = find_line_index(
        lines,
        [
            "estimate for vg",
            "null model",
        ],
    )

    ve_index = find_line_index(
        lines,
        [
            "estimate for ve",
            "null model",
        ],
    )

    if (
        vg_index is None
        or ve_index is None
    ):
        raise ValueError(
            f"Could not parse Vg/Ve from {path}"
        )

    Vg = parse_triangular_block(
        lines,
        vg_index
        + 1,
        n=2,
    )

    Ve = parse_triangular_block(
        lines,
        ve_index
        + 1,
        n=2,
    )

    metadata = {}

    for key, pattern in {
        "n_total_individuals": (
            r"number of total individuals\s*=\s*(\d+)"
        ),
        "n_analyzed_individuals": (
            r"number of analyzed individuals\s*=\s*(\d+)"
        ),
        "n_covariates": (
            r"number of covariates\s*=\s*(\d+)"
        ),
        "n_analyzed_snps": (
            r"number of analyzed SNPs(?:/var)?\s*=\s*(\d+)"
        ),
    }.items():
        match = re.search(
            pattern,
            text,
            flags=re.IGNORECASE,
        )

        metadata[
            key
        ] = (
            int(
                match.group(
                    1
                )
            )
            if match
            else np.nan
        )

    return {
        "Vg": Vg,
        "Ve": Ve,
        **metadata,
    }


def rg_from_vg(
    Vg: np.ndarray,
) -> float:
    denominator = float(
        Vg[
            0,
            0
        ]
        * Vg[
            1,
            1
        ]
    )

    if (
        not np.isfinite(
            denominator
        )
        or denominator
        <= 0
    ):
        return np.nan

    return float(
        Vg[
            0,
            1
        ]
        / math.sqrt(
            denominator
        )
    )


def load_family_covariate(
    n_rows: int,
) -> np.ndarray:
    array = np.loadtxt(
        COVARIATE_FILE,
        dtype=float,
    )

    if array.ndim == 1:
        array = array.reshape(
            -1,
            1,
        )

    if array.shape[
        0
    ] != n_rows:
        raise ValueError(
            f"Covariate file has {array.shape[0]} rows; expected {n_rows}."
        )

    varying_columns = []

    for column in range(
        array.shape[
            1
        ]
    ):
        values = array[
            :,
            column
        ]

        finite = values[
            np.isfinite(
                values
            )
        ]

        if len(
            np.unique(
                finite
            )
        ) > 1:
            varying_columns.append(
                column
            )

    if len(
        varying_columns
    ) != 1:
        raise ValueError(
            "Expected exactly one varying cross-membership column in "
            f"{COVARIATE_FILE}; observed {varying_columns}."
        )

    family_values = array[
        :,
        varying_columns[
            0
        ]
    ]

    unique = np.unique(
        family_values[
            np.isfinite(
                family_values
            )
        ]
    )

    if len(
        unique
    ) != 2:
        raise ValueError(
            f"Expected two cross-membership values; observed {unique.tolist()}."
        )

    return family_values


def covariance_sqrt(
    matrix: np.ndarray,
    label: str,
) -> np.ndarray:
    matrix = np.asarray(
        matrix,
        dtype=float,
    )

    matrix = (
        matrix
        + matrix.T
    ) / 2.0

    values, vectors = np.linalg.eigh(
        matrix
    )

    tolerance = max(
        1e-12,
        1e-10
        * max(
            1.0,
            float(
                np.max(
                    np.abs(
                        values
                    )
                )
            ),
        ),
    )

    if np.min(
        values
    ) < -tolerance:
        raise ValueError(
            f"{label} is not positive semidefinite. "
            f"Eigenvalues={values}"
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
        @ vectors.T
    )


def safe_symlink(
    target: Path,
    link: Path,
) -> None:
    if link.exists() or link.is_symlink():
        return

    relative_target = os.path.relpath(
        target,
        start=link.parent,
    )

    link.symlink_to(
        relative_target
    )


def observed_cross_means(
    fam_rows: list[list[str]],
    complete_indices: np.ndarray,
    family_values: np.ndarray,
    gemma_pair: tuple[int, int],
) -> np.ndarray:
    fields = [
        phenotype_field_index(
            n
        )
        for n in gemma_pair
    ]

    Y = np.asarray(
        [
            [
                float(
                    fam_rows[
                        index
                    ][
                        fields[
                            0
                        ]
                    ]
                ),
                float(
                    fam_rows[
                        index
                    ][
                        fields[
                            1
                        ]
                    ]
                ),
            ]
            for index in complete_indices
        ],
        dtype=float,
    )

    family = family_values[
        complete_indices
    ]

    means = np.zeros_like(
        Y
    )

    for family_value in np.unique(
        family
    ):
        mask = (
            family
            == family_value
        )

        means[
            mask,
            :,
        ] = np.mean(
            Y[
                mask,
                :,
            ],
            axis=0,
            keepdims=True,
        )

    return means


def simulate_replicate(
    *,
    mode: str,
    replicate: int,
    base_seed: int,
    fam_rows: list[list[str]],
    complete_indices: np.ndarray,
    family_values: np.ndarray,
    K_sqrt: np.ndarray,
    Vg_null_sqrt: np.ndarray,
    Ve_sqrt: np.ndarray,
) -> Path:
    spec = MODEL_SPECS[
        mode
    ]

    rng = np.random.default_rng(
        int(
            base_seed
        )
        + int(
            spec[
                "seed_offset"
            ]
        )
        + int(
            replicate
        )
    )

    n = len(
        complete_indices
    )

    mean_structure = observed_cross_means(
        fam_rows,
        complete_indices,
        family_values,
        spec[
            "gemma_n"
        ],
    )

    Zg = rng.normal(
        size=(
            n,
            2,
        )
    )

    Ze = rng.normal(
        size=(
            n,
            2,
        )
    )

    U = (
        K_sqrt
        @ Zg
        @ Vg_null_sqrt.T
    )

    E = (
        Ze
        @ Ve_sqrt.T
    )

    Y = (
        mean_structure
        + U
        + E
    )

    prefix = (
        REPLICATE_DIR
        / f"null_{mode}_{replicate:04d}"
    )

    fam_path = Path(
        str(
            prefix
        )
        + ".fam"
    )

    bed_path = Path(
        str(
            prefix
        )
        + ".bed"
    )

    bim_path = Path(
        str(
            prefix
        )
        + ".bim"
    )

    rows = [
        row.copy()
        for row in fam_rows
    ]

    field_1 = phenotype_field_index(
        spec[
            "gemma_n"
        ][
            0
        ]
    )

    field_2 = phenotype_field_index(
        spec[
            "gemma_n"
        ][
            1
        ]
    )

    for row in rows:
        row[
            field_1
        ] = "-9"
        row[
            field_2
        ] = "-9"

    for local_index, global_index in enumerate(
        complete_indices
    ):
        rows[
            global_index
        ][
            field_1
        ] = f"{Y[local_index, 0]:.12g}"

        rows[
            global_index
        ][
            field_2
        ] = f"{Y[local_index, 1]:.12g}"

    fam_path.write_text(
        "".join(
            " ".join(
                row
            )
            + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )

    safe_symlink(
        BED_FILE,
        bed_path,
    )

    safe_symlink(
        BIM_FILE,
        bim_path,
    )

    return prefix


def fit_one(
    *,
    gemma: str,
    mode: str,
    replicate: int,
    threads: int,
) -> dict:
    prefix = (
        REPLICATE_DIR
        / f"null_{mode}_{replicate:04d}"
    )

    output_prefix = (
        f"step14d_null_{mode}_{replicate:04d}"
    )

    log_file = (
        OUTPUT_DIR
        / f"{output_prefix}.log.txt"
    )

    if log_file.exists():
        try:
            parsed = parse_gemma_log(
                log_file
            )

            return {
                "mode": mode,
                "replicate": replicate,
                "status": "reused",
                "rg": rg_from_vg(
                    parsed[
                        "Vg"
                    ]
                ),
                "vg_ai": float(
                    parsed[
                        "Vg"
                    ][
                        0,
                        0
                    ]
                ),
                "cov_g": float(
                    parsed[
                        "Vg"
                    ][
                        0,
                        1
                    ]
                ),
                "vg_visual": float(
                    parsed[
                        "Vg"
                    ][
                        1,
                        1
                    ]
                ),
                "n_analyzed": parsed[
                    "n_analyzed_individuals"
                ],
            }

        except Exception:
            pass

    p1, p2 = MODEL_SPECS[
        mode
    ][
        "gemma_n"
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

    for variable in [
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
    ]:
        env[
            variable
        ] = str(
            threads
        )

    result = subprocess.run(
        command,
        cwd=WORK_DIR,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    if result.returncode != 0:
        return {
            "mode": mode,
            "replicate": replicate,
            "status": "failed",
            "error": (
                result.stdout[
                    -4000:
                ]
                if result.stdout
                else "unknown GEMMA error"
            ),
        }

    if not log_file.exists():
        return {
            "mode": mode,
            "replicate": replicate,
            "status": "failed",
            "error": "GEMMA succeeded but expected log is missing.",
        }

    try:
        parsed = parse_gemma_log(
            log_file
        )

    except Exception as exc:
        return {
            "mode": mode,
            "replicate": replicate,
            "status": "failed",
            "error": f"Could not parse GEMMA log: {exc}",
        }

    # Keep log for audit but remove per-SNP output.
    for path in OUTPUT_DIR.glob(
        output_prefix
        + "*"
    ):
        if path.name.endswith(
            ".log.txt"
        ):
            continue

        try:
            path.unlink()
        except OSError:
            pass

    return {
        "mode": mode,
        "replicate": replicate,
        "status": "completed",
        "rg": rg_from_vg(
            parsed[
                "Vg"
            ]
        ),
        "vg_ai": float(
            parsed[
                "Vg"
            ][
                0,
                0
            ]
        ),
        "cov_g": float(
            parsed[
                "Vg"
            ][
                0,
                1
            ]
        ),
        "vg_visual": float(
            parsed[
                "Vg"
            ][
                1,
                1
            ]
        ),
        "n_analyzed": parsed[
            "n_analyzed_individuals"
        ],
    }


def empirical_p_ge(
    values: np.ndarray,
    observed: float,
) -> float:
    return float(
        (
            1
            + np.sum(
                values
                >= observed
            )
        )
        / (
            len(
                values
            )
            + 1
        )
    )


def empirical_p_abs(
    values: np.ndarray,
    observed: float,
) -> float:
    return float(
        (
            1
            + np.sum(
                np.abs(
                    values
                )
                >= abs(
                    observed
                )
            )
        )
        / (
            len(
                values
            )
            + 1
        )
    )


def summarize_mode(
    mode: str,
    frame: pd.DataFrame,
    observed_Vg: np.ndarray,
) -> dict:
    successful = frame.loc[
        frame[
            "status"
        ].isin(
            [
                "completed",
                "reused",
            ]
        )
    ].copy()

    covariance = pd.to_numeric(
        successful[
            "cov_g"
        ],
        errors="coerce",
    ).to_numpy(
        float
    )

    covariance = covariance[
        np.isfinite(
            covariance
        )
    ]

    rg = pd.to_numeric(
        successful[
            "rg"
        ],
        errors="coerce",
    ).to_numpy(
        float
    )

    rg = rg[
        np.isfinite(
            rg
        )
    ]

    observed_cov = float(
        observed_Vg[
            0,
            1
        ]
    )

    observed_rg = rg_from_vg(
        observed_Vg
    )

    if len(
        covariance
    ) == 0:
        raise RuntimeError(
            f"No finite null CovG estimates for {mode}."
        )

    if len(
        rg
    ) == 0:
        rg_summary = {
            "null_rg_mean_finite": np.nan,
            "null_rg_median_finite": np.nan,
            "null_rg_sd_finite": np.nan,
            "null_rg_q025_finite": np.nan,
            "null_rg_q975_finite": np.nan,
            "empirical_p_rg_greater_finite_only": np.nan,
            "empirical_p_rg_two_sided_finite_only": np.nan,
        }

    else:
        rg_summary = {
            "null_rg_mean_finite": float(
                np.mean(
                    rg
                )
            ),
            "null_rg_median_finite": float(
                np.median(
                    rg
                )
            ),
            "null_rg_sd_finite": float(
                np.std(
                    rg,
                    ddof=1,
                )
            ),
            "null_rg_q025_finite": float(
                np.quantile(
                    rg,
                    0.025,
                )
            ),
            "null_rg_q975_finite": float(
                np.quantile(
                    rg,
                    0.975,
                )
            ),
            "empirical_p_rg_greater_finite_only": empirical_p_ge(
                rg,
                observed_rg,
            ),
            "empirical_p_rg_two_sided_finite_only": empirical_p_abs(
                rg,
                observed_rg,
            ),
        }

    return {
        "mode": mode,
        "n_requested": len(
            frame
        ),
        "n_successful_fits": len(
            successful
        ),
        "n_finite_cov_g": len(
            covariance
        ),
        "n_finite_rg": len(
            rg
        ),
        "n_nonestimable_rg": len(
            successful
        )
        - len(
            rg
        ),
        "fraction_nonestimable_rg": (
            (
                len(
                    successful
                )
                - len(
                    rg
                )
            )
            / len(
                successful
            )
            if len(
                successful
            )
            else np.nan
        ),
        "observed_vg_ai": float(
            observed_Vg[
                0,
                0
            ]
        ),
        "observed_cov_g": observed_cov,
        "observed_vg_visual": float(
            observed_Vg[
                1,
                1
            ]
        ),
        "observed_rg": observed_rg,
        "null_cov_g_mean": float(
            np.mean(
                covariance
            )
        ),
        "null_cov_g_median": float(
            np.median(
                covariance
            )
        ),
        "null_cov_g_sd": float(
            np.std(
                covariance,
                ddof=1,
            )
        ),
        "null_cov_g_q025": float(
            np.quantile(
                covariance,
                0.025,
            )
        ),
        "null_cov_g_q975": float(
            np.quantile(
                covariance,
                0.975,
            )
        ),
        "empirical_p_cov_greater": empirical_p_ge(
            covariance,
            observed_cov,
        ),
        "empirical_p_cov_two_sided": empirical_p_abs(
            covariance,
            observed_cov,
        ),
        **rg_summary,
    }


def make_covariance_plot(
    frame: pd.DataFrame,
    observed_cov: float,
    mode: str,
    path: Path,
) -> None:
    if plt is None:
        return

    covariance = pd.to_numeric(
        frame.loc[
            frame[
                "status"
            ].isin(
                [
                    "completed",
                    "reused",
                ]
            ),
            "cov_g",
        ],
        errors="coerce",
    ).to_numpy(
        float
    )

    covariance = covariance[
        np.isfinite(
            covariance
        )
    ]

    if len(
        covariance
    ) == 0:
        return

    fig, ax = plt.subplots(
        figsize=(
            6.5,
            4.8,
        )
    )

    ax.hist(
        covariance,
        bins=35,
    )

    ax.axvline(
        0.0,
        linestyle="--",
        linewidth=1.0,
        label="Null: CovG = 0",
    )

    ax.axvline(
        observed_cov,
        linewidth=1.5,
        label=f"Observed CovG = {observed_cov:.4g}",
    )

    ax.set_xlabel(
        "Estimated genetic covariance under H0"
    )

    ax.set_ylabel(
        "Bootstrap replicates"
    )

    ax.set_title(
        f"{mode.capitalize()} 2025 null genetic covariance"
    )

    ax.legend(
        frameon=False
    )

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(
        fig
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
            "--reps, --workers and --threads must all be >=1."
        )

    for path in [
        FAM_FILE,
        BED_FILE,
        BIM_FILE,
        COVARIATE_FILE,
        KINSHIP_FILE,
        *FULL_LOGS.values(),
    ]:
        require_file(
            path
        )

    ensure_dir(
        WORK_DIR
    )
    ensure_dir(
        REPLICATE_DIR
    )
    ensure_dir(
        OUTPUT_DIR
    )

    fam_rows = read_extended_fam()

    if len(
        fam_rows
    ) != EXPECTED_TOTAL:
        raise RuntimeError(
            f"Expected {EXPECTED_TOTAL} FAM individuals; "
            f"observed {len(fam_rows)}."
        )

    required_fields = [
        phenotype_field_index(
            n
        )
        for n in REQUIRED_PHENOTYPES
    ]

    complete_indices = np.asarray(
        [
            i
            for i, row in enumerate(
                fam_rows
            )
            if all(
                phenotype_is_present(
                    row[
                        field
                    ]
                )
                for field in required_fields
            )
        ],
        dtype=int,
    )

    if len(
        complete_indices
    ) != EXPECTED_COMPLETE:
        raise RuntimeError(
            f"Expected {EXPECTED_COMPLETE} complete RILs; "
            f"observed {len(complete_indices)}."
        )

    family_values = load_family_covariate(
        len(
            fam_rows
        )
    )

    K = np.loadtxt(
        KINSHIP_FILE,
        dtype=float,
    )

    if K.shape != (
        len(
            fam_rows
        ),
        len(
            fam_rows
        ),
    ):
        raise RuntimeError(
            f"Kinship shape {K.shape}; expected "
            f"{(len(fam_rows), len(fam_rows))}."
        )

    K_sub = K[
        np.ix_(
            complete_indices,
            complete_indices,
        )
    ]

    # Factor the subset of the centered GRM directly, without recentering.
    K_sqrt = covariance_sqrt(
        K_sub,
        "K_sub",
    )

    model_info = {}

    print(
        "="
        * 80
    )
    print(
        "STEP 14D — PARAMETRIC NULL BOOTSTRAP: H0 CovG = 0"
    )
    print(
        "="
        * 80
    )
    print(
        f"Complete RILs:            {len(complete_indices)}"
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

    for mode, log_file in FULL_LOGS.items():
        parsed = parse_gemma_log(
            log_file
        )

        observed_Vg = parsed[
            "Vg"
        ]

        Ve = parsed[
            "Ve"
        ]

        Vg_null = observed_Vg.copy()
        Vg_null[
            0,
            1
        ] = 0.0
        Vg_null[
            1,
            0
        ] = 0.0

        model_info[
            mode
        ] = {
            "observed_Vg": observed_Vg,
            "Ve": Ve,
            "Vg_null": Vg_null,
            "Vg_null_sqrt": covariance_sqrt(
                Vg_null,
                f"{mode} Vg_null",
            ),
            "Ve_sqrt": covariance_sqrt(
                Ve,
                f"{mode} Ve",
            ),
        }

        print(
            f"\n{mode.upper()}: "
            f"observed rG={rg_from_vg(observed_Vg):.6f}, "
            f"observed CovG={observed_Vg[0,1]:.6g}"
        )

    print(
        "\nPreparing deterministic null-simulation phenotype files..."
    )

    for mode in MODEL_SPECS:
        info = model_info[
            mode
        ]

        for replicate in range(
            1,
            args.reps
            + 1,
        ):
            prefix = (
                REPLICATE_DIR
                / f"null_{mode}_{replicate:04d}"
            )

            fam_rep = Path(
                str(
                    prefix
                )
                + ".fam"
            )

            if not fam_rep.exists():
                simulate_replicate(
                    mode=mode,
                    replicate=replicate,
                    base_seed=args.seed,
                    fam_rows=fam_rows,
                    complete_indices=complete_indices,
                    family_values=family_values,
                    K_sqrt=K_sqrt,
                    Vg_null_sqrt=info[
                        "Vg_null_sqrt"
                    ],
                    Ve_sqrt=info[
                        "Ve_sqrt"
                    ],
                )

            else:
                safe_symlink(
                    BED_FILE,
                    Path(
                        str(
                            prefix
                        )
                        + ".bed"
                    ),
                )

                safe_symlink(
                    BIM_FILE,
                    Path(
                        str(
                            prefix
                        )
                        + ".bim"
                    ),
                )

    jobs = [
        (
            mode,
            replicate,
        )
        for mode in MODEL_SPECS
        for replicate in range(
            1,
            args.reps
            + 1,
        )
    ]

    results = []
    completed = 0

    with ThreadPoolExecutor(
        max_workers=args.workers
    ) as executor:
        futures = {
            executor.submit(
                fit_one,
                gemma=args.gemma,
                mode=mode,
                replicate=replicate,
                threads=args.threads,
            ): (
                mode,
                replicate,
            )
            for mode, replicate in jobs
        }

        for future in as_completed(
            futures
        ):
            mode, replicate = futures[
                future
            ]

            try:
                result = future.result()

            except Exception as exc:
                result = {
                    "mode": mode,
                    "replicate": replicate,
                    "status": "failed",
                    "error": str(
                        exc
                    ),
                }

            results.append(
                result
            )

            completed += 1

            if (
                completed
                % 25
                == 0
                or completed
                == len(
                    jobs
                )
            ):
                print(
                    f"Completed/checked {completed}/{len(jobs)}"
                )

    all_results = pd.DataFrame(
        results
    ).sort_values(
        [
            "mode",
            "replicate",
        ]
    ).reset_index(
        drop=True
    )

    all_file = (
        WORK_DIR
        / "null_bootstrap_all_results.csv"
    )

    all_results.to_csv(
        all_file,
        index=False,
    )

    failures = all_results.loc[
        all_results[
            "status"
        ]
        == "failed"
    ].copy()

    failures_file = (
        WORK_DIR
        / "null_bootstrap_failures.csv"
    )

    failures.to_csv(
        failures_file,
        index=False,
    )

    summaries = []

    for mode in MODEL_SPECS:
        subset = all_results.loc[
            all_results[
                "mode"
            ]
            == mode
        ].copy()

        summary = summarize_mode(
            mode,
            subset,
            model_info[
                mode
            ][
                "observed_Vg"
            ],
        )

        summaries.append(
            summary
        )

        make_covariance_plot(
            subset,
            float(
                model_info[
                    mode
                ][
                    "observed_Vg"
                ][
                    0,
                    1
                ]
            ),
            mode,
            WORK_DIR
            / f"null_{mode}_covariance_distribution.png",
        )

    summary = pd.DataFrame(
        summaries
    )

    summary_file = (
        WORK_DIR
        / "null_bootstrap_summary.csv"
    )

    summary.to_csv(
        summary_file,
        index=False,
    )

    print(
        "\n"
        + "="
        * 80
    )
    print(
        "STEP 14D RESULTS"
    )
    print(
        "="
        * 80
    )

    for _, row in summary.iterrows():
        print(
            f"\n{str(row['mode']).upper()}:"
            f"\n  observed rG                      = {row['observed_rg']:.6f}"
            f"\n  observed CovG                    = {row['observed_cov_g']:.6g}"
            f"\n  successful fits                  = {int(row['n_successful_fits'])}/{int(row['n_requested'])}"
            f"\n  non-estimable rG                 = {int(row['n_nonestimable_rg'])}"
            f"\n  null CovG median                 = {row['null_cov_g_median']:.6g}"
            f"\n  null CovG 95% range              = [{row['null_cov_g_q025']:.6g}, {row['null_cov_g_q975']:.6g}]"
            f"\n  PRIMARY one-sided p              = {row['empirical_p_cov_greater']:.6g}"
            f"\n  PRIMARY two-sided p              = {row['empirical_p_cov_two_sided']:.6g}"
        )

    if not failures.empty:
        print(
            f"\nWARNING: {len(failures)} fits failed; "
            f"see {failures_file}"
        )

    print(
        f"\nSummary: {summary_file}"
    )
    print(
        "Primary inference uses CovG; finite-rG empirical p-values are "
        "reported only as sensitivity statistics."
    )


if __name__ == "__main__":
    main()
"""
python3 14d_genetic_covariance_null_bootstrap.py \
  --reps 500 \
  --workers 16 \
  --threads 4"""
