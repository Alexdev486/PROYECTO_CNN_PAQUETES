"""Data loading utilities for package damage binary classification."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_v2_preprocess

logger = logging.getLogger(__name__)

EXPECTED_CLASSES = ("damaged", "intact")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_IMAGE_SIZE: Tuple[int, int] = (224, 224)
DEFAULT_BATCH_SIZE = 32
DEFAULT_SEED = 42
DEFAULT_PREPROCESS_MODE = "mobilenet_v2"

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _resolve_data_dir(data_dir: str | Path | None) -> Path:
    if data_dir is None:
        path = PROJECT_ROOT / "data"
    else:
        path = Path(data_dir)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
    return path


def _count_images(directory: Path) -> int:
    return sum(
        1
        for file_path in directory.rglob("*")
        if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS
    )


def _validate_split_structure(data_dir: Path, split_name: str) -> Path:
    split_dir = data_dir / split_name
    if not split_dir.exists() or not split_dir.is_dir():
        raise FileNotFoundError(f"Expected split directory not found: {split_dir}")

    for class_name in EXPECTED_CLASSES:
        class_dir = split_dir / class_name
        if not class_dir.exists() or not class_dir.is_dir():
            raise FileNotFoundError(f"Expected class directory not found: {class_dir}")

    total_images = _count_images(split_dir)
    if total_images == 0:
        raise ValueError(f"No images found in split directory: {split_dir}")
    return split_dir


def _build_datagen(split: str, preprocess_mode: str, aggressive: bool = False) -> ImageDataGenerator:
    mode = preprocess_mode.strip().lower()
    if mode == "mobilenet_v2":
        preprocessing_kwargs = {"preprocessing_function": mobilenet_v2_preprocess}
    elif mode == "rescale":
        preprocessing_kwargs = {"rescale": 1.0 / 255.0}
    else:
        raise ValueError(
            f"Unsupported preprocess_mode '{preprocess_mode}'. Supported modes: 'mobilenet_v2', 'rescale'."
        )

    if split == "train":
        # Standard augmentation
        if not aggressive:
            return ImageDataGenerator(
                rotation_range=20,
                zoom_range=0.2,
                width_shift_range=0.12,
                height_shift_range=0.12,
                shear_range=0.1,
                brightness_range=(0.85, 1.15),
                horizontal_flip=True,
                fill_mode="nearest",
                **preprocessing_kwargs,
            )
        # Aggressive augmentation for better generalization
        logger.debug("Using aggressive augmentation strategy")
        return ImageDataGenerator(
            rotation_range=30,  # Increased from 20
            zoom_range=0.3,  # Increased from 0.2
            width_shift_range=0.15,  # Increased from 0.12
            height_shift_range=0.15,  # Increased from 0.12
            shear_range=0.15,  # Increased from 0.1
            brightness_range=(0.8, 1.2),  # Widened from 0.85-1.15
            horizontal_flip=True,
            vertical_flip=False,
            fill_mode="nearest",
            **preprocessing_kwargs,
        )
    return ImageDataGenerator(**preprocessing_kwargs)


def get_train_generator(
    data_dir: str | Path | None = None,
    target_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = DEFAULT_SEED,
    preprocess_mode: str = DEFAULT_PREPROCESS_MODE,
    aggressive_aug: bool = False,
):
    """
    Return an augmented training generator from ``data/train``.

    Args:
        data_dir: Dataset root directory. Defaults to PROJECT_ROOT/data.
        target_size: Image size (height, width) tuple.
        batch_size: Batch size for training.
        seed: Random seed for reproducibility.
        preprocess_mode: Image preprocessing strategy ('mobilenet_v2' or 'rescale').
        aggressive_aug: Enable aggressive augmentation (rotation 30°, zoom 30%, shift 15%).

    Returns:
        ImageDataGenerator flow with augmentation for training.

    Expected structure:
        - data/train/damaged
        - data/train/intact
    """
    resolved_data_dir = _resolve_data_dir(data_dir)
    train_dir = _validate_split_structure(resolved_data_dir, "train")

    train_datagen = _build_datagen(split="train", preprocess_mode=preprocess_mode, aggressive=aggressive_aug)
    aug_label = " (aggressive)" if aggressive_aug else ""
    logger.info(f"Creating train generator{aug_label} from {train_dir} with batch_size={batch_size}, target_size={target_size}")
    return train_datagen.flow_from_directory(
        directory=str(train_dir),
        target_size=target_size,
        batch_size=batch_size,
        class_mode="binary",
        classes=list(EXPECTED_CLASSES),
        shuffle=True,
        seed=seed,
    )


def get_validation_generator(
    data_dir: str | Path | None = None,
    target_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = DEFAULT_SEED,
    shuffle: bool = False,
    preprocess_mode: str = DEFAULT_PREPROCESS_MODE,
):
    """
    Return a validation generator from ``data/validation``.

    Args:
        data_dir: Dataset root directory. Defaults to PROJECT_ROOT/data.
        target_size: Image size (height, width) tuple.
        batch_size: Batch size for validation.
        seed: Random seed for reproducibility.
        shuffle: Whether to shuffle samples. Defaults to False for stable evaluation.
        preprocess_mode: Image preprocessing strategy ('mobilenet_v2' or 'rescale').

    Returns:
        ImageDataGenerator flow without augmentation for validation.

    Expected structure:
        - data/validation/damaged
        - data/validation/intact
    """
    resolved_data_dir = _resolve_data_dir(data_dir)
    validation_dir = _validate_split_structure(resolved_data_dir, "validation")

    validation_datagen = _build_datagen(split="validation", preprocess_mode=preprocess_mode)
    logger.info(f"Creating validation generator from {validation_dir} with batch_size={batch_size}, target_size={target_size}")
    return validation_datagen.flow_from_directory(
        directory=str(validation_dir),
        target_size=target_size,
        batch_size=batch_size,
        class_mode="binary",
        classes=list(EXPECTED_CLASSES),
        shuffle=shuffle,
        seed=seed,
    )
