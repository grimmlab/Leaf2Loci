#!/usr/bin/env python3
"""Shared utilities for the Leaf2Loci Ramularia GWAS pipeline.

Resolve repository paths, load configuration and run external tools.
Configured research paths must be repository-relative.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Iterable, Sequence

import pandas as pd
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = REPO_ROOT / "config.yaml"
BFILE_EXTENSIONS = (".bed", ".bim", ".fam")


def active_config_file(root: Path | None = None) -> Path:
    """Use the runner's configuration snapshot, or the repository default."""
    base = Path(root or REPO_ROOT).resolve()
    override = os.environ.get("LEAF2LOCI_CONFIG")
    if override:
        path = Path(override)
        return (base / path).resolve() if not path.is_absolute() else path.resolve()
    return base / "config.yaml"


def load_config(config_file: Path | None = None) -> dict[str, Any]:
    """Explicit config takes precedence over the environment-selected default."""
    path = Path(config_file) if config_file is not None else active_config_file()

    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found:\n  {path}")

    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    if not isinstance(config, dict):
        raise ValueError("config.yaml must contain a YAML mapping.")

    return config


def get_config_value(config: dict[str, Any], dotted_key: str) -> Any:
    current: Any = config

    for part in dotted_key.split("."):
        if not isinstance(current, dict) or part not in current:
            raise KeyError(f"Configuration key not found: {dotted_key}")
        current = current[part]

    return current


def _raw_repo_path(relative_path: str | Path, root: Path | None = None) -> Path:
    """Resolve a repository-relative path without alias lookups (no recursion)."""
    path = Path(relative_path)
    if path.is_absolute():
        raise ValueError(f"Absolute paths are not allowed in Leaf2Loci config: {path}")
    return ((root or REPO_ROOT) / path).resolve()


# Directory aliases are matched from the most specific prefix to the least specific.
_PATH_CONTRACT = {
    "results/01_phenotypes": "phenotype_results",
    "results/02_genotype_preparation": "genotype_prepare_results",
    "results/03_genotype_qc": "genotype_qc_results",
    "results/04_final_genotypes": "final_genotype_results",
    "results/05_analysis_inputs": "analysis_input_results",
    "results/06_gwas": "gwas_results",
    "results/07_gwas_qc": "gwas_qc_results",
    "results/08_loci": "locus_results",
    "results/09_overlap": "overlap_results",
    "results/10_same_snp_effects": "effect_results",
    "results/10b_genomewide_concordance": "genomewide_concordance_results",
    "results/10c_union_lead_effects": "union_lead_results",
    "results/11_candidate_genes/aliases": "alias_results",
    "results/11_candidate_genes/functional_annotation": "functional_annotation_results",
    "results/11_candidate_genes": "gene_results",
    "results/12_literature_support/candidate_prioritisation": "prioritisation_results",
    "results/12_literature_support": "literature_results",
    "results/13_snp_heritability/gemma_inputs": "gemma_input_results",
    "results/13_snp_heritability": "heritability_results",
    "results/14_genetic_correlation": "genetic_correlation_results",
    "results/15_figures": "figure_results",
    "results/16_supplementary": "supplementary_results",
    "results/grm_only/08_loci": "grm_only_locus_results",
    "results/grm_only/09_overlap": "grm_only_overlap_results",
    "results/grm_only/10_same_snp_effects": "grm_only_effect_results",
    "results/grm_only/11_candidate_genes": "grm_only_gene_results",
    "results/grm_only/12_literature_support": "grm_only_literature_results",
    "results/grm_only": "grm_only_results_root",
    "results": "results_root",
    "data/phenotypes": "phenotype_data_dir",
    "data/genotypes": "genotype_data_dir",
    "data/annotation": "annotation_data_dir",
    "data/literature": "literature_data_dir",
    "external/permGWAS": "permgwas_root",
}

_FILE_CONTRACT = {
    "data/phenotypes/ramularia_leaf_level_primary_data_2025.csv": "leaf_phenotypes_2025",
    "data/phenotypes/visual_scores_2025.csv": "visual_scores_2025",
    "data/genotypes/Genotype_data.xlsx": "chip_data",
    "data/genotypes/SNPPositions_50k_on_MorexV3.xlsx": "morex_v3_snp_positions",
    "data/annotation/Hv_Morex.pgsb.Jul2020.gff3": "morex_v3_gff3",
    "data/annotation/Leaf2Loci_Ramularia_Rulebook.xlsx": "gene_rulebook",
    "external/permGWAS/permGWAS.py": "permgwas_entrypoint",
}


def configured_path(relative_path: str | Path, *, root: Path | None = None,
                    config: dict[str, Any] | None = None) -> Path:
    """Resolve repository-relative paths using config.yaml.

    References under results/additive_encoding resolve to results/.
    Exact file aliases take precedence over directory aliases.
    Unmapped paths resolve relative to the repository root.
    """
    path = Path(relative_path)
    if path.is_absolute():
        raise ValueError(f"Expected repository-relative path: {path}")
    name = path.as_posix().lstrip("./")
    if name == "results/additive_encoding":
        name = "results"
    elif name.startswith("results/additive_encoding/"):
        name = "results/" + name[len("results/additive_encoding/"):]
    base = root or REPO_ROOT
    conf = config if config is not None else load_config(active_config_file(base))
    paths = conf["paths"]
    # Exact file aliases take precedence over directory aliases.
    if name in _FILE_CONTRACT:
        return _raw_repo_path(paths[_FILE_CONTRACT[name]], root=base)
    for prefix, key in sorted(_PATH_CONTRACT.items(), key=lambda x: -len(x[0])):
        if name == prefix or name.startswith(prefix + "/"):
            suffix = name[len(prefix):].lstrip("/")
            directory = _raw_repo_path(paths[key], root=base)
            return directory / suffix if suffix else directory
    return _raw_repo_path(name, root=base)


def repo_path(relative_path: str | Path) -> Path:
    """Resolve a declared research path using the central configuration."""
    return configured_path(relative_path)


def configured_tool(tool: str) -> str:
    """Return the executable location from config.yaml."""
    return str(get_config_value(load_config(), f"tools.{tool}_executable"))


def config_path(config: dict[str, Any], dotted_key: str) -> Path:
    """Resolve explicit configured paths literally, without alias recursion."""
    value = get_config_value(config, dotted_key)
    if not isinstance(value, (str, Path)):
        raise TypeError(f"Expected path string at {dotted_key!r}, found {type(value).__name__}.")
    return _raw_repo_path(value)


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def require_file(path: str | Path, label: str | None = None) -> Path:
    p = Path(path)

    if not p.exists():
        raise FileNotFoundError(
            f"{label or 'Required input'} not found:\n  {p}"
        )
    if not p.is_file():
        raise ValueError(
            f"{label or 'Required input'} is not a file:\n  {p}"
        )

    return p


def ensure_bfile(prefix: str | Path) -> Path:
    p = Path(prefix)
    missing = [
        Path(str(p) + ext)
        for ext in BFILE_EXTENSIONS
        if not Path(str(p) + ext).exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Incomplete PLINK binary dataset. Missing:\n"
            + "\n".join(f"  {x}" for x in missing)
        )

    return p


def read_fam(prefix: str | Path) -> pd.DataFrame:
    p = ensure_bfile(prefix)
    return pd.read_csv(
        str(p) + ".fam",
        sep=r"\s+",
        header=None,
        names=["FID", "IID", "PAT", "MAT", "SEX", "PHENO"],
        dtype=str,
    )


def read_bim(prefix: str | Path) -> pd.DataFrame:
    p = ensure_bfile(prefix)
    return pd.read_csv(
        str(p) + ".bim",
        sep=r"\s+",
        header=None,
        names=["CHR", "SNP", "CM", "BP", "A1", "A2"],
        dtype={
            "CHR": str,
            "SNP": str,
            "CM": float,
            "BP": int,
            "A1": str,
            "A2": str,
        },
    )


def run_command(
    command: Sequence[object],
    log_file: str | Path,
    cwd: str | Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """
    Run a command and save the exact invocation, stdout, and stderr.
    """
    command_text = [str(x) for x in command]

    print("\n" + " ".join(command_text), flush=True)

    completed = subprocess.run(
        command_text,
        cwd=None if cwd is None else str(cwd),
        capture_output=True,
        text=True,
    )

    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        "COMMAND\n"
        + " ".join(command_text)
        + "\n\nSTDOUT\n"
        + completed.stdout
        + "\n\nSTDERR\n"
        + completed.stderr,
        encoding="utf-8",
    )

    if completed.returncode != 0:
        raise RuntimeError(
            f"Command failed. See:\n  {log_path}\n\n"
            f"{completed.stderr}"
        )

    return completed


def run_plink(
    plink_executable: str,
    arguments: Sequence[object],
    out_prefix: str | Path,
    log_file: str | Path,
) -> None:
    """
    Run PLINK with a deterministic --out prefix and complete command log.
    """
    prefix = Path(out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)

    command = [
        plink_executable,
        *map(str, arguments),
        "--out",
        str(prefix),
    ]

    run_command(command, log_file=log_file)


def parse_sample_suffix(sample_id: str) -> int:
    match = re.search(r"(\d+)$", str(sample_id))

    if not match:
        raise ValueError(
            f"Could not parse terminal numeric suffix from sample ID: "
            f"{sample_id}"
        )

    return int(match.group(1))


def write_plink_id_file(
    sample_ids: Iterable[str],
    path: str | Path,
) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)

    unique_ids = sorted({str(x) for x in sample_ids})

    with output.open("w", encoding="utf-8") as handle:
        for sample_id in unique_ids:
            handle.write(f"{sample_id}\t{sample_id}\n")

    return output


def write_parameter_snapshot(
    config: dict[str, Any],
    output_file: str | Path,
    sections: list[str] | None = None,
) -> Path:
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if sections is None:
        payload = config
    else:
        payload = {}

        for section in sections:
            if section not in config:
                raise KeyError(
                    f"Cannot snapshot missing config section: {section}"
                )
            payload[section] = config[section]

    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)

    return output_path


def print_step_header(title: str) -> None:
    line = "=" * 80
    print(line)
    print(title)
    print(line)


def print_path(label: str, path: str | Path) -> None:
    print(f"{label:<24} {Path(path)}")
