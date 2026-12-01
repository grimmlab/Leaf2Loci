#!/usr/bin/env python3
"""Extract 2025 leaf-level disease phenotypes from stitched RGB images and masks.
Restore original image dimensions for training leaves before quantification.
Accepts regenerated predictions or the published stitched collection.
"""
from __future__ import annotations

import argparse
import os
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

try:
    import cv2
    import numpy as np
    import pandas as pd
except ImportError as exc:
    raise SystemExit(
        f"Missing package: {exc}. Install opencv-python-headless, numpy, and pandas."
    ) from exc

COLUMNS = (
    "genotype_id", "leaf_id", "total_leaf_pixels", "ramularia_pixels",
    "rust_pixels", "ramularia_pct_raw", "rust_pct_raw",
)
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PREDICTIONS_DIR = Path(os.environ.get("LEAF2LOCI_RESULTS_DIR", str(PROJECT_ROOT / "results"))) / "phenotyping" / "inference_unlabelled" / "stitched_predictions" / "predictions"
DEFAULT_RESULTS_DIR = Path(os.environ.get("LEAF2LOCI_RESULTS_DIR", str(PROJECT_ROOT / "results")))
DEFAULT_OUTPUT_SUBFOLDER = "regenerated"
DEFAULT_IMAGES_ROOT = Path(os.environ.get("LEAF2LOCI_IMAGES_DIR", str(PROJECT_ROOT / "data" / "images")))
DEFAULT_GEOMETRY = DEFAULT_IMAGES_ROOT / "training_leaf_padding_geometry_2025.csv"

# Training cohort with reflection-padding geometry.
TRAINING_GENOTYPE_IDS = frozenset(str(i) for i in range(694001, 694031))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_genotype(leaf_id: str) -> str:
    """First underscore-separated part of the image stem."""
    genotype = leaf_id.split("_", maxsplit=1)[0]
    if not genotype:
        raise ValueError(f"Cannot determine genotype for leaf {leaf_id!r}")
    return genotype


def load_genotypes(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        if "genotype_id" not in frame.columns:
            raise ValueError(f"{path}: CSV genotype list must contain 'genotype_id'")
        values = frame["genotype_id"].tolist()
    else:
        values = path.read_text(encoding="utf-8").splitlines()
    cleaned = {str(value).strip() for value in values if str(value).strip()}
    if not cleaned:
        raise ValueError(f"No genotype IDs found in {path}")
    return cleaned


def load_mask(path: Path) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise ValueError(f"Could not read mask: {path}")
    if mask.ndim != 2 or not np.issubdtype(mask.dtype, np.integer):
        raise ValueError(
            f"Mask must be a single-channel integer class-index image: {path}, "
            f"shape={mask.shape}, dtype={mask.dtype}"
        )
    labels = np.unique(mask)
    if not np.isin(labels, [0, 1, 2]).all():
        raise ValueError(f"Mask {path} contains invalid class IDs: {labels.tolist()}")
    return mask


def load_rgb(path: Path) -> np.ndarray:
    # Load 8-bit BGR and convert to RGB.
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Could not read RGB leaf image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def foreground_mask(rgb: np.ndarray) -> np.ndarray:
    # Estimate leaf foreground from the RGB image.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    return binary > 0


def image_index(folder: Path) -> dict[str, Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing RGB directory: {folder}")
    index: dict[str, Path] = {}
    for file in sorted(folder.iterdir()):
        if not file.is_file() or file.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if file.stem in index:
            raise ValueError(
                f"Multiple RGB files for the same leaf stem {file.stem!r}: "
                f"{index[file.stem]} and {file}"
            )
        index[file.stem] = file
    return index


def find_image(leaf_id: str, index: dict[str, Path], legacy_substring: bool) -> Path | None:
    if leaf_id in index:
        return index[leaf_id]
    if not legacy_substring:
        return None
    candidates = [file for stem, file in index.items() if leaf_id in stem]
    if len(candidates) > 1:
        raise ValueError(f"Ambiguous historical substring match for {leaf_id}: {candidates}")
    return candidates[0] if candidates else None


def measure(leaf_id: str, mask_path: Path, image_path: Path, crop=None) -> tuple[dict, dict]:
    mask = load_mask(mask_path)
    rgb = load_rgb(image_path)
    if mask.shape != rgb.shape[:2]:
        raise ValueError(
            f"Image/mask dimensions differ for {leaf_id}: "
            f"mask={mask.shape}, RGB={rgb.shape[:2]}"
        )
    if crop is not None:
        rgb, mask = rgb[crop], mask[crop]
    foreground = foreground_mask(rgb)
    area = int(np.count_nonzero(foreground))
    if area == 0:
        raise ValueError(f"RGB-derived foreground area is zero for {leaf_id}")
    rust = int(np.count_nonzero(mask == 1))
    ram = int(np.count_nonzero(mask == 2))
    outside = int(np.count_nonzero(((mask == 1) | (mask == 2)) & ~foreground))
    row = {
        "genotype_id": extract_genotype(leaf_id),
        "leaf_id": leaf_id,
        "total_leaf_pixels": area,
        "ramularia_pixels": ram,
        "rust_pixels": rust,
        "ramularia_pct_raw": round(100.0 * ram / area, 4),
        "rust_pct_raw": round(100.0 * rust / area, 4),
    }
    if ram > area or rust > area or row["ramularia_pct_raw"] > 100 or row["rust_pct_raw"] > 100:
        raise ValueError(f"Implausible disease area for {leaf_id}: {row}")
    audit_row = {
        "leaf_id": leaf_id,
        "genotype_id": row["genotype_id"],
        "image_path": str(image_path),
        "prediction_path": str(mask_path),
        "disease_pixels_outside_foreground": outside,
        "status": "warning_outside_foreground" if outside else "ok",
    }
    return row, audit_row


GEOMETRY_COLUMNS = ("genotype_id", "leaf_id", "original_height", "original_width",
                    "pad_top", "pad_bottom", "pad_left", "pad_right",
                    "padded_height", "padded_width")


def load_geometry(path):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(frame.columns) != list(GEOMETRY_COLUMNS):
        raise ValueError(f"Unexpected geometry schema: {path}")
    if len(frame) != 156 or frame.leaf_id.duplicated().any():
        raise ValueError("Expected 156 unique training leaf IDs")
    if set(frame.genotype_id) != TRAINING_GENOTYPE_IDS:
        raise ValueError("Geometry does not cover exactly the 30 training genotypes")
    result = {}
    for row in frame.to_dict("records"):
        leaf = row["leaf_id"]
        if extract_genotype(leaf) != row["genotype_id"]:
            raise ValueError(f"Geometry genotype mismatch: {leaf}")
        g = {key: int(row[key]) for key in GEOMETRY_COLUMNS[2:]}
        h, w = g["original_height"], g["original_width"]
        dh, dw = (-h) % 512, (-w) % 512
        expected = (dh//2, dh-dh//2, dw//2, dw-dw//2, h+dh, w+dw)
        if min(h,w) <= 0 or tuple(g[k] for k in GEOMETRY_COLUMNS[4:]) != expected:
            raise ValueError(f"Invalid padding geometry: {leaf}")
        result[leaf] = g
    return result


def training_crop(leaf_id, image_path, geometry):
    if leaf_id not in geometry:
        raise ValueError(f"Missing padding geometry for training leaf {leaf_id}")
    g = geometry[leaf_id]
    h, w = g["original_height"], g["original_width"]
    top, left = g["pad_top"], g["pad_left"]
    if load_rgb(image_path).shape[:2] != (g["padded_height"], g["padded_width"]):
        raise ValueError(f"Unexpected padded RGB dimensions: {leaf_id}")
    return (slice(top, top+h), slice(left, left+w)), g


def verify_reference(generated: pd.DataFrame, path: Path) -> None:
    reference = pd.read_csv(path, dtype={"genotype_id": str, "leaf_id": str})
    for label, data in (("reference", reference), ("generated", generated)):
        missing = set(COLUMNS) - set(data.columns)
        if missing:
            raise ValueError(f"{label} missing columns: {sorted(missing)}")
        if data["leaf_id"].duplicated().any():
            raise ValueError(f"Duplicate leaf_id in {label}")
    a = reference[list(COLUMNS)].sort_values("leaf_id").reset_index(drop=True)
    b = generated[list(COLUMNS)].sort_values("leaf_id").reset_index(drop=True)
    ids_a, ids_b = set(a.leaf_id), set(b.leaf_id)
    if ids_a != ids_b:
        raise ValueError(
            f"Reference IDs differ: missing={len(ids_a - ids_b)} "
            f"extra={len(ids_b - ids_a)}; "
            f"first_missing={sorted(ids_a - ids_b)[:5]}, "
            f"first_extra={sorted(ids_b - ids_a)[:5]}"
        )
    for column in COLUMNS:
        if column in ("genotype_id", "leaf_id"):
            mismatches = a[column].astype(str) != b[column].astype(str)
        else:
            mismatches = ~np.isclose(
                a[column].to_numpy(dtype=float), b[column].to_numpy(dtype=float),
                atol=1e-8, rtol=0,
            )
        if bool(np.any(mismatches)):
            first = int(np.flatnonzero(mismatches)[0])
            raise ValueError(
                f"Reference mismatch in {column}: {int(np.sum(mismatches))} leaves; "
                f"first leaf {a.loc[first, 'leaf_id']!r}: "
                f"reference={a.loc[first, column]} generated={b.loc[first, column]}"
            )
    print(f"PASS: exact leaf IDs and all 7 reference columns match ({len(a)} rows)")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--predictions-dir", type=Path, default=None,
                   help=f"Directory with class-index PNG masks; default {DEFAULT_PREDICTIONS_DIR}")
    p.add_argument("--images-dir", type=Path, default=None,
                   help="Directory with matching RGB leaves; default PREDICTIONS_DIR/../data")
    p.add_argument("--genotypes-file", type=Path, default=None,
                   help="Optional 2025 genotype IDs, as CSV with genotype_id or a one-ID-per-line .txt")
    p.add_argument("--year", type=int, choices=(2025,), default=2025)
    p.add_argument("--output", type=Path, default=None,
                   help="Destination CSV; default results/phenotyping/regenerated/ramularia_leaf_level_primary_data_YEAR.csv")
    p.add_argument("--mask-suffix", default="",
                   help="Remove this suffix from mask stems to get leaf IDs, e.g. _prediction")
    p.add_argument("--legacy-substring-fallback", action="store_true",
                   help="Allow unique substring RGB match only when exact-stem match is absent")
    p.add_argument("--reference-csv", type=Path, default=None,
                   help="Verify measurements against a reference phenotype CSV")
    p.add_argument("--strict-foreground", action="store_true",
                   help="Reject predicted disease pixels outside RGB foreground (QC only; never alters counts)")
    p.add_argument("--overwrite", action="store_true", help="Explicitly allow replacing the chosen output files")
    p.add_argument("--padding-geometry", type=Path, default=DEFAULT_GEOMETRY,
                   help=f"Training-leaf padding geometry CSV; default {DEFAULT_GEOMETRY}")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    pred_dir = (args.predictions_dir or DEFAULT_PREDICTIONS_DIR).resolve()
    images_dir = (args.images_dir or pred_dir.parent / "data").resolve()
    output = (args.output or DEFAULT_RESULTS_DIR / "phenotyping" / DEFAULT_OUTPUT_SUBFOLDER /
              f"ramularia_leaf_level_primary_data_{args.year}.csv").resolve()
    audit_path = output.with_name(output.stem + "_audit.csv")
    manifest_path = output.with_name(output.stem + "_provenance.json")
    geometry = load_geometry(args.padding_geometry)
    used_geometry = set()
    train_ids = TRAINING_GENOTYPE_IDS
    print(f"Padding removal restricted to {len(train_ids)} explicit training genotypes (694001–694030).")
    if not pred_dir.is_dir():
        raise FileNotFoundError(f"Missing predictions directory: {pred_dir}")
    if not args.overwrite:
        existing = [p for p in (output, audit_path, manifest_path) if p.exists()]
        if existing:
            raise FileExistsError(f"Refusing to overwrite {existing}; specify --overwrite explicitly")
    masks = sorted(x for x in pred_dir.iterdir() if x.is_file() and x.suffix.lower() == ".png")
    if not masks:
        raise ValueError(f"No PNG masks in {pred_dir}")
    images = image_index(images_dir)
    genotypes = load_genotypes(args.genotypes_file)
    rows: list[dict] = []
    audit: list[dict] = []
    seen: set[str] = set()
    counts = Counter()
    for mask_path in masks:
        if args.mask_suffix:
            if not mask_path.stem.endswith(args.mask_suffix):
                raise ValueError(f"Mask {mask_path.name!r} lacks suffix {args.mask_suffix!r}")
            leaf_id = mask_path.stem[:-len(args.mask_suffix)]
        else:
            leaf_id = mask_path.stem
        if not leaf_id or leaf_id in seen:
            raise ValueError(f"Empty or duplicate leaf ID: {leaf_id!r}")
        seen.add(leaf_id)
        genotype = extract_genotype(leaf_id)
        if genotypes is not None and genotype not in genotypes:
            counts["filtered_genotype"] += 1
            continue
        image = find_image(leaf_id, images, args.legacy_substring_fallback)
        if image is None:
            raise FileNotFoundError(f"Missing RGB image for mask {mask_path.name} (leaf ID {leaf_id})")
        crop = None
        if genotype in train_ids:
            crop, leaf_geometry = training_crop(leaf_id, image, geometry)
            used_geometry.add(leaf_id)
            counts["training_leaves"] += 1
        row, audit_row = measure(leaf_id, mask_path, image, crop)
        audit_row["padding_removed"] = crop is not None
        if crop is not None:
            audit_row.update(leaf_geometry)
        if args.strict_foreground and audit_row["disease_pixels_outside_foreground"] > 0:
            raise ValueError(f"Outside-foreground disease pixels for {leaf_id}")
        rows.append(row)
        audit.append(audit_row)
        counts["processed"] += 1
        if counts["processed"] % 500 == 0:
            print(f"Processed {counts['processed']} leaf masks...")
    if not rows:
        raise ValueError("No leaves were processed. Check masks and genotype filter.")
    frame = pd.DataFrame(rows, columns=COLUMNS).sort_values(["genotype_id", "leaf_id"]).reset_index(drop=True)
    expected_geometry = {leaf for leaf in geometry if genotypes is None or extract_genotype(leaf) in genotypes}
    if used_geometry != expected_geometry:
        raise ValueError(f"Missing expected training leaves: {sorted(expected_geometry-used_geometry)}")
    if genotypes is None and (len(frame) != 1110 or frame.genotype_id.nunique() != 204):
        raise ValueError("Expected the full validated 2025 collection: 1110 leaves, 204 genotypes")
    if args.reference_csv is not None:
        verify_reference(frame, args.reference_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    pd.DataFrame(audit).sort_values(["genotype_id", "leaf_id"]).to_csv(audit_path, index=False)
    summary = {
        "method": "rgb_threshold_240_open_close_3x3; mask_classes_0_1_2",
        "numerator_method": "unclipped counts from prediction; rust=1; ramularia=2",
        "year": args.year,
        "padding_geometry": str(args.padding_geometry.resolve()),
        "padding_geometry_sha256": sha256(args.padding_geometry),
        "training_genotype_ids": sorted(train_ids),
        "training_membership_method": "explicit Ramularia training cohort, not directory membership",
        "training_leaves_processed": counts["training_leaves"],
        "padding_method": "crop reflection padding for training genotypes using leaf IDs and validated image dimensions",
        "n_leaves": int(len(frame)),
        "n_genotypes": int(frame["genotype_id"].nunique()),
        "n_masks_found": len(masks),
        "n_masks_filtered_by_genotype": int(counts["filtered_genotype"]),
        "n_outside_foreground_warnings": sum(r["status"] != "ok" for r in audit),
        "predictions_dir": str(pred_dir),
        "images_dir": str(images_dir),
        "genotypes_file": str(args.genotypes_file.resolve()) if args.genotypes_file else None,
        "reference_csv": str(args.reference_csv.resolve()) if args.reference_csv else None,
        "reference_csv_sha256": sha256(args.reference_csv) if args.reference_csv else None,
        "output_csv": str(output),
        "output_csv_sha256": sha256(output),
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }
    manifest_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"PASS: {len(frame)} leaf records, {frame['genotype_id'].nunique()} genotypes")
    print(f"Saved: {output}")
    print(f"QC audit: {audit_path}")
    if summary["n_outside_foreground_warnings"]:
        print(f"WARNING: {summary['n_outside_foreground_warnings']} leaves have predicted "
              f"disease pixels outside estimated RGB foreground; disease counts use all class-index pixels within the image bounds")
    print(f"Provenance: {manifest_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
