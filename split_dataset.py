#!/usr/bin/env python3
"""
Split package-quality images into train/validation folders by class.

Expected source structure:
- data/damaged
- data/intact

Creates:
- data/train/damaged
- data/train/intact
- data/validation/damaged
- data/validation/intact
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path
from typing import Iterable

# Supported image formats (lowercase)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split images from data/damaged and data/intact into train/validation."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Base data directory (default: data)",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Train split ratio in range (0, 1). Validation is 1 - train_ratio (default: 0.8)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible split (default: 42)",
    )
    parser.add_argument(
        "--clean-output",
        action="store_true",
        help="Remove existing data/train and data/validation before splitting",
    )
    return parser.parse_args()


def validate_ratio(train_ratio: float) -> None:
    if not (0.0 < train_ratio < 1.0):
        raise ValueError(f"train_ratio must be between 0 and 1 (exclusive), got {train_ratio}")


def collect_images(folder: Path) -> list[Path]:
    if not folder.exists():
        raise FileNotFoundError(f"Missing required folder: {folder}")
    if not folder.is_dir():
        raise NotADirectoryError(f"Expected a directory, got: {folder}")

    return [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]


def split_class_files(
    files: list[Path], train_ratio: float, rng: random.Random
) -> tuple[list[Path], list[Path]]:
    """Split one class independently to preserve class balance."""
    shuffled = files[:]
    rng.shuffle(shuffled)

    n = len(shuffled)
    if n == 0:
        return [], []
    if n == 1:
        return shuffled, []

    n_train = int(n * train_ratio)
    n_train = max(1, min(n_train, n - 1))  # keep both splits non-empty when possible
    return shuffled[:n_train], shuffled[n_train:]


def ensure_dirs(paths: Iterable[Path]) -> None:
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)


def unique_destination(dest_dir: Path, filename: str) -> Path:
    """Avoid filename collisions across nested source folders."""
    candidate = dest_dir / filename
    if not candidate.exists():
        return candidate

    stem = Path(filename).stem
    suffix = Path(filename).suffix
    counter = 1
    while True:
        candidate = dest_dir / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def copy_files(files: list[Path], dest_dir: Path) -> int:
    copied = 0
    for src in files:
        shutil.copy2(src, unique_destination(dest_dir, src.name))
        copied += 1
    return copied


def print_summary(summary: dict[str, dict[str, int]]) -> None:
    print("\nSplit summary:")
    total_train = 0
    total_val = 0

    for cls in ("damaged", "intact"):
        train_n = summary["train"][cls]
        val_n = summary["validation"][cls]
        total_n = train_n + val_n
        total_train += train_n
        total_val += val_n
        print(f"  {cls:<8} -> train: {train_n:>4} | validation: {val_n:>4} | total: {total_n:>4}")

    print(
        f"  {'TOTAL':<8} -> train: {total_train:>4} | validation: {total_val:>4} | total: {total_train + total_val:>4}"
    )


def main() -> int:
    args = parse_args()
    try:
        validate_ratio(args.train_ratio)

        data_dir = args.data_dir
        src_dirs = {"damaged": data_dir / "damaged", "intact": data_dir / "intact"}

        class_images = {cls: collect_images(folder) for cls, folder in src_dirs.items()}
        if all(len(images) == 0 for images in class_images.values()):
            raise ValueError("Dataset is empty: no images found in data/damaged and data/intact")

        for cls, images in class_images.items():
            if not images:
                print(f"Warning: no images found for class '{cls}' in {src_dirs[cls]}")

        train_dirs = {
            "damaged": data_dir / "train" / "damaged",
            "intact": data_dir / "train" / "intact",
        }
        val_dirs = {
            "damaged": data_dir / "validation" / "damaged",
            "intact": data_dir / "validation" / "intact",
        }

        if args.clean_output:
            for split_root in (data_dir / "train", data_dir / "validation"):
                if split_root.exists():
                    shutil.rmtree(split_root)

        ensure_dirs([*train_dirs.values(), *val_dirs.values()])
        rng = random.Random(args.seed)

        summary = {
            "train": {"damaged": 0, "intact": 0},
            "validation": {"damaged": 0, "intact": 0},
        }

        for cls in ("damaged", "intact"):
            train_files, val_files = split_class_files(class_images[cls], args.train_ratio, rng)
            summary["train"][cls] = copy_files(train_files, train_dirs[cls])
            summary["validation"][cls] = copy_files(val_files, val_dirs[cls])

        print_summary(summary)
        return 0

    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Unexpected error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
