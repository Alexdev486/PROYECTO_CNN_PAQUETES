#!/usr/bin/env python3
"""Evaluate trained model on validation data."""

from __future__ import annotations

import logging
import os

if os.environ.get("USE_TF_GPU", "0") != "1":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tensorflow.keras.models import load_model

if __package__ in (None, ""):
    import sys

    sys.path.append(str(Path(__file__).resolve().parent))
    from data_loader import get_validation_generator
else:
    from .data_loader import get_validation_generator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate package-damage classifier.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Dataset root directory.")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/model.keras"),
        help="Trained model file (.keras recommended).",
    )
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"), help="Directory for evaluation outputs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for evaluation.")
    parser.add_argument(
        "--image-size",
        type=int,
        default=None,
        help="Input image size (square). If omitted, inferred from trained model input shape.",
    )
    parser.add_argument(
        "--preprocess-mode",
        choices=("mobilenet_v2", "rescale"),
        default="mobilenet_v2",
        help="Must match the preprocessing used during training.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Classification threshold for sigmoid outputs. If omitted, threshold is chosen by best macro-F1.",
    )
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def _select_threshold(true_labels: np.ndarray, probabilities: np.ndarray) -> tuple[float, float]:
    """
    Select optimal classification threshold by maximizing macro-F1 score.

    Args:
        true_labels: Ground truth binary labels (0 or 1).
        probabilities: Predicted probabilities from sigmoid output [0, 1].

    Returns:
        Tuple of (optimal_threshold, best_macro_f1_score).
    """
    thresholds = np.linspace(0.05, 0.95, 181)
    best_threshold = 0.5
    best_macro_f1 = -1.0
    best_accuracy = -1.0
    for threshold in thresholds:
        preds = (probabilities >= threshold).astype(np.int32)
        current_macro_f1 = f1_score(true_labels, preds, average="macro", zero_division=0)
        current_accuracy = float(np.mean(preds == true_labels))
        if current_macro_f1 > best_macro_f1 or (
            np.isclose(current_macro_f1, best_macro_f1) and current_accuracy > best_accuracy
        ):
            best_macro_f1 = current_macro_f1
            best_accuracy = current_accuracy
            best_threshold = float(threshold)
    logger.info(f"Selected threshold {best_threshold:.4f} with macro-F1 {best_macro_f1:.4f}, accuracy {best_accuracy:.4f}")
    return best_threshold, float(best_macro_f1)


def _resolve_model_path(model_path: Path) -> Path:
    """
    Resolve model path with fallback to legacy .h5 format.

    Args:
        model_path: Primary model path (typically .keras format).

    Returns:
        Resolved model path.

    Raises:
        FileNotFoundError: If neither primary nor legacy model path exists.
    """
    if model_path.exists():
        logger.info(f"Found model at {model_path}")
        return model_path
    if model_path.suffix == ".keras":
        legacy_h5 = model_path.with_suffix(".h5")
        if legacy_h5.exists():
            logger.info(f"Primary model not found, using legacy .h5 model: {legacy_h5}")
            return legacy_h5
    logger.error(f"Model file not found: {model_path}")
    raise FileNotFoundError(f"Model file not found: {model_path}")


def _infer_image_size(model) -> int:
    """
    Automatically infer image size from model input shape.

    Args:
        model: Loaded TensorFlow/Keras model.

    Returns:
        Image size (height/width for square images).

    Raises:
        ValueError: If model input shape is invalid or cannot infer size.
    """
    input_shape = model.input_shape
    if not isinstance(input_shape, tuple) or len(input_shape) < 3:
        logger.error(f"Unexpected model input shape: {input_shape}")
        raise ValueError(f"Unexpected model input shape: {input_shape}")
    inferred_size = input_shape[1]
    if inferred_size is None:
        logger.error("Could not infer image size from model input shape (batch dimension)")
        raise ValueError("Could not infer image size from model input shape.")
    logger.info(f"Inferred image size from model: {inferred_size}")
    return int(inferred_size)


def main() -> int:
    """
    Main evaluation orchestration.

    Workflow:
        1. Load trained model
        2. Create validation data generator
        3. Get predictions on validation set
        4. Optionally select threshold by macro-F1, or use provided threshold
        5. Compute confusion matrix and classification report
        6. Save evaluation artifacts (plots, metrics JSON)

    Returns:
        Exit code (0 = success).
    """
    try:
        args = parse_args()
        logger.info("=" * 70)
        logger.info("EVALUATING PACKAGE DAMAGE CLASSIFIER")
        logger.info("=" * 70)

        data_dir = resolve_path(args.data_dir)
        model_path = _resolve_model_path(resolve_path(args.model_path))
        outputs_dir = resolve_path(args.outputs_dir)
        outputs_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Data directory: {data_dir}")
        logger.info(f"Model path: {model_path}")
        logger.info(f"Outputs directory: {outputs_dir}")

        model = load_model(model_path)
        logger.info(f"Loaded model from {model_path}")
        
        inferred_image_size = args.image_size if args.image_size is not None else _infer_image_size(model)
        logger.info(f"Using image size: {inferred_image_size}")

        validation_generator = get_validation_generator(
            data_dir=data_dir,
            target_size=(inferred_image_size, inferred_image_size),
            batch_size=args.batch_size,
            shuffle=False,
            preprocess_mode=args.preprocess_mode,
        )
        logger.info(f"Created validation generator with {len(validation_generator)} batches")

        validation_generator.reset()
        logger.info("Generating predictions on validation set...")
        probabilities = model.predict(validation_generator, verbose=1).ravel()
        true_labels = validation_generator.classes.astype(np.int32)
        logger.info(f"Generated predictions for {len(probabilities)} samples")

        if args.threshold is None:
            logger.info("Selecting threshold by macro-F1 optimization...")
            threshold, best_macro_f1 = _select_threshold(true_labels, probabilities)
        else:
            if not (0.0 <= args.threshold <= 1.0):
                logger.error(f"Threshold must be between 0 and 1, got {args.threshold}")
                raise ValueError(f"Threshold must be between 0 and 1, got {args.threshold}")
            threshold = float(args.threshold)
            best_macro_f1 = float(
                f1_score(
                    true_labels,
                    (probabilities >= threshold).astype(np.int32),
                    average="macro",
                    zero_division=0,
                )
            )
            logger.info(f"Using provided threshold {threshold:.4f} with macro-F1 {best_macro_f1:.4f}")

        predictions = (probabilities >= threshold).astype(np.int32)

        class_indices = validation_generator.class_indices
        index_to_class = {index: name for name, index in class_indices.items()}
        ordered_indices = sorted(index_to_class)
        ordered_class_names = [index_to_class[index] for index in ordered_indices]

        cm = confusion_matrix(true_labels, predictions, labels=ordered_indices)
        report = classification_report(
            true_labels,
            predictions,
            labels=ordered_indices,
            target_names=ordered_class_names,
            digits=4,
            zero_division=0,
        )

        precision = float(precision_score(true_labels, predictions, zero_division=0))
        recall = float(recall_score(true_labels, predictions, zero_division=0))

        report_path = outputs_dir / "classification_report.txt"
        report_path.write_text(report, encoding="utf-8")
        logger.info(f"Saved classification report to {report_path}")

        metrics = {
            "model_path": str(model_path),
            "threshold": threshold,
            "macro_f1": best_macro_f1,
            "precision": precision,
            "recall": recall,
        }
        (outputs_dir / "evaluation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        logger.info(f"Saved evaluation metrics to {outputs_dir / 'evaluation_metrics.json'}")

        fig, ax = plt.subplots(figsize=(6, 6))
        ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=ordered_class_names).plot(
            ax=ax,
            cmap="Blues",
            values_format="d",
            colorbar=False,
        )
        plt.title(f"Validation Confusion Matrix (threshold={threshold:.2f})")
        plt.tight_layout()
        matrix_plot_path = outputs_dir / "confusion_matrix.png"
        plt.savefig(matrix_plot_path, dpi=150)
        plt.close(fig)
        logger.info(f"Saved confusion matrix plot to {matrix_plot_path}")

        logger.info("=" * 70)
        logger.info("EVALUATION SUMMARY")
        logger.info("=" * 70)
        logger.info(f"Threshold used: {threshold:.3f} (validation macro F1: {best_macro_f1:.4f})")
        logger.info("Classification Report:")
        logger.info("\n" + report)
        logger.info(f"Class mapping: {class_indices}")
        logger.info("=" * 70)
        
        return 0
    except Exception as exc:
        logger.exception("Evaluation failed with error")
        return 1


if __name__ == "__main__":
    exit_code = main()
    exit(exit_code)
