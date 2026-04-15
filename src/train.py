#!/usr/bin/env python3
"""Train a package-damage binary classifier."""

from __future__ import annotations

import logging
import os

# Force CPU execution by default to avoid noisy CUDA runtime errors on machines without GPU setup.
# Set USE_TF_GPU=1 to skip this default and allow GPU discovery.
if os.environ.get("USE_TF_GPU", "0") != "1":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import argparse
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

if __package__ in (None, ""):
    import sys

    sys.path.append(str(Path(__file__).resolve().parent))
    from data_loader import get_train_generator, get_validation_generator
    from model import build_model, set_fine_tune_layers
else:
    from .data_loader import get_train_generator, get_validation_generator
    from .model import build_model, set_fine_tune_layers

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EPOCHS = 15


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train package-damage classifier.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Dataset root directory.")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/model.keras"),
        help="Output model path (.keras recommended).",
    )
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"), help="Directory for plots and logs.")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Total number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size.")
    parser.add_argument("--image-size", type=int, default=224, help="Input image size (square).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--model-type",
        choices=("transfer", "cnn"),
        default="transfer",
        help="Model architecture. 'transfer' usually performs better on small datasets.",
    )
    parser.add_argument(
        "--architecture",
        choices=("mobilenetv2", "efficientnetb0", "efficientnetb1", "resnet50"),
        default="mobilenetv2",
        help="Backbone for transfer learning. Options: mobilenetv2 (lightweight), efficientnetb0 (balanced), "
             "efficientnetb1 (better accuracy), resnet50 (largest capacity). Default: mobilenetv2.",
    )
    parser.add_argument(
        "--preprocess-mode",
        choices=("auto", "mobilenet_v2", "rescale"),
        default="auto",
        help="Image preprocessing strategy. Use auto for model-specific defaults.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Initial learning rate.",
    )
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.04,
        help="Label smoothing for the initial training stage.",
    )
    parser.add_argument(
        "--monitor",
        choices=("val_accuracy", "val_auc", "val_loss"),
        default="val_accuracy",
        help="Metric used by EarlyStopping and ModelCheckpoint.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=5,
        help="Patience for EarlyStopping.",
    )
    parser.add_argument(
        "--fine-tune-epochs",
        type=int,
        default=5,
        help="Epochs for the fine-tuning stage (transfer model only).",
    )
    parser.add_argument(
        "--fine-tune-layers",
        type=int,
        default=50,
        help="Number of last feature extractor layers to unfreeze during fine-tuning. Increased default (50) for better adaptation.",
    )
    parser.add_argument(
        "--fine-tune-learning-rate",
        type=float,
        default=5e-6,
        help="Learning rate for the fine-tuning stage.",
    )
    parser.add_argument(
        "--fine-tune-label-smoothing",
        type=float,
        default=0.01,
        help="Label smoothing for the fine-tuning stage.",
    )
    parser.add_argument(
        "--aggressive-aug",
        action="store_true",
        help="Enable aggressive data augmentation (rotation 30°, zoom 30%, shift 15%).",
    )
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def _resolve_preprocess_mode(model_type: str, preprocess_mode: str) -> str:
    if preprocess_mode != "auto":
        return preprocess_mode
    return "mobilenet_v2" if model_type == "transfer" else "rescale"


def _resolve_learning_rate(model_type: str, learning_rate: float | None) -> float:
    if learning_rate is not None:
        return learning_rate
    return 8e-4 if model_type == "transfer" else 3e-4


def _compute_class_weight(generator) -> dict[int, float]:
    """Compute class weights to handle potential class imbalance in training data."""
    class_counts = np.bincount(generator.classes.astype(np.int32))
    if len(class_counts) == 0:
        logger.error("No class labels found in training generator")
        raise ValueError("No class labels found in training generator.")
    if np.any(class_counts == 0):
        logger.error(f"At least one class has zero samples: {class_counts.tolist()}")
        raise ValueError(f"At least one class has zero samples: {class_counts.tolist()}")

    total = int(class_counts.sum())
    n_classes = len(class_counts)
    weights = {class_id: total / (n_classes * count) for class_id, count in enumerate(class_counts)}
    logger.info(f"Computed class weights: {weights}")
    return weights


def _monitor_mode(monitor: str) -> str:
    return "min" if monitor == "val_loss" else "max"


def _build_callbacks(checkpoint_path: Path, monitor: str, patience: int) -> list:
    """Build training callbacks: ModelCheckpoint, EarlyStopping, ReduceLROnPlateau."""
    mode = _monitor_mode(monitor)
    logger.info(f"Building callbacks with monitor={monitor}, mode={mode}, patience={patience}")
    return [
        ModelCheckpoint(
            filepath=checkpoint_path,
            monitor=monitor,
            mode=mode,
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor=monitor,
            mode=mode,
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]


def _best_metric_value(history: dict[str, list[float]], monitor: str) -> float:
    values = history.get(monitor, [])
    if not values:
        return float("inf") if monitor == "val_loss" else float("-inf")
    return min(values) if monitor == "val_loss" else max(values)


def _is_better(candidate: float, reference: float, monitor: str) -> bool:
    return candidate < reference if monitor == "val_loss" else candidate > reference


def _merge_histories(history_chunks: list[dict[str, list[float]]]) -> dict[str, list[float]]:
    merged: dict[str, list[float]] = {}
    for chunk in history_chunks:
        for key, values in chunk.items():
            merged.setdefault(key, []).extend(values)
    return merged


def _plot_metric(
    history: dict[str, list[float]],
    metric_name: str,
    val_metric_name: str,
    title: str,
    output_path: Path,
) -> None:
    values = history.get(metric_name, [])
    val_values = history.get(val_metric_name, [])
    if not values:
        return

    epochs = range(1, len(values) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, values, label=metric_name, linewidth=2)
    if val_values:
        plt.plot(epochs, val_values, label=val_metric_name, linewidth=2)
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(metric_name.replace("_", " ").capitalize())
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_training_artifacts(history: dict[str, list[float]], outputs_dir: Path) -> None:
    """Save training history and generated performance plots."""
    outputs_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Saving training artifacts to {outputs_dir}")

    with (outputs_dir / "history.json").open("w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)
    logger.debug(f"Saved training history to {outputs_dir / 'history.json'}")

    metric_specs = [
        ("accuracy", "val_accuracy", "Training vs Validation Accuracy", "accuracy_curve.png"),
        ("loss", "val_loss", "Training vs Validation Loss", "loss_curve.png"),
        ("auc", "val_auc", "Training vs Validation AUC", "auc_curve.png"),
        ("precision", "val_precision", "Training vs Validation Precision", "precision_curve.png"),
        ("recall", "val_recall", "Training vs Validation Recall", "recall_curve.png"),
    ]
    for metric_name, val_metric_name, title, file_name in metric_specs:
        _plot_metric(
            history=history,
            metric_name=metric_name,
            val_metric_name=val_metric_name,
            title=title,
            output_path=outputs_dir / file_name,
        )
    logger.info(f"Saved performance plots to {outputs_dir}")


def main() -> int:
    """
    Main training orchestration.

    Workflow:
        1. Load training and validation data
        2. Build model (CNN or transfer learning)
        3. Train warmup phase (frozen backbone if transfer model)
        4. (Optional) Fine-tune phase (unfreeze last N backbone layers)
        5. Promote best checkpoint and clean up stage-specific checkpoints
        6. Save training history and performance plots

    Returns:
        Exit code (0 = success).
    """
    try:
        args = parse_args()
        logger.info("=" * 70)
        logger.info("TRAINING PACKAGE DAMAGE CLASSIFIER")
        logger.info("=" * 70)
        logger.info(f"Model type: {args.model_type}, Architecture: {args.architecture}")
        logger.info(f"Epochs: {args.epochs}, Batch size: {args.batch_size}, Image size: {args.image_size}")
        logger.info(f"Monitor: {args.monitor}, Patience: {args.patience}")
        
        tf.keras.utils.set_random_seed(args.seed)
        np.random.seed(args.seed)
        logger.info(f"Random seed set to {args.seed}")

        preprocess_mode = _resolve_preprocess_mode(args.model_type, args.preprocess_mode)
        learning_rate = _resolve_learning_rate(args.model_type, args.learning_rate)
        logger.info(f"Preprocess mode: {preprocess_mode}, Learning rate: {learning_rate}")

        data_dir = resolve_path(args.data_dir)
        model_path = resolve_path(args.model_path)
        outputs_dir = resolve_path(args.outputs_dir)
        target_size = (args.image_size, args.image_size)

        logger.info(f"Data directory: {data_dir}")
        logger.info(f"Model output: {model_path}")
        logger.info(f"Outputs directory: {outputs_dir}")

        train_generator = get_train_generator(
            data_dir=data_dir,
            target_size=target_size,
            batch_size=args.batch_size,
            seed=args.seed,
            preprocess_mode=preprocess_mode,
            aggressive_aug=args.aggressive_aug,
        )
        validation_generator = get_validation_generator(
            data_dir=data_dir,
            target_size=target_size,
            batch_size=args.batch_size,
            seed=args.seed,
            shuffle=False,
            preprocess_mode=preprocess_mode,
        )
        logger.info(f"Train generator: {len(train_generator)} batches, Val generator: {len(validation_generator)} batches")

        class_weight = _compute_class_weight(train_generator)

        model = build_model(
            input_shape=(args.image_size, args.image_size, 3),
            learning_rate=learning_rate,
            model_type=args.model_type,
            label_smoothing=args.label_smoothing,
        )

        model_path.parent.mkdir(parents=True, exist_ok=True)
        warmup_checkpoint_path = model_path.with_name(f"{model_path.stem}_warmup{model_path.suffix}")
        finetune_checkpoint_path = model_path.with_name(f"{model_path.stem}_finetune{model_path.suffix}")
        callbacks = _build_callbacks(
            checkpoint_path=warmup_checkpoint_path,
            monitor=args.monitor,
            patience=args.patience,
        )

        history_chunks: list[dict[str, list[float]]] = []
        warmup_epochs = args.epochs
        if args.model_type == "transfer" and args.fine_tune_epochs > 0:
            warmup_epochs = max(1, args.epochs - args.fine_tune_epochs)

        logger.info(f"Starting warmup phase ({warmup_epochs} epochs)")
        history_warmup = model.fit(
            train_generator,
            validation_data=validation_generator,
            epochs=warmup_epochs,
            callbacks=callbacks,
            class_weight=class_weight,
            verbose=1,
        )
        history_chunks.append(history_warmup.history)
        best_monitor_value = _best_metric_value(history_warmup.history, args.monitor)
        best_checkpoint_path = warmup_checkpoint_path
        logger.info(f"Warmup phase complete. Best {args.monitor}: {best_monitor_value:.4f}")

        if args.model_type == "transfer" and args.fine_tune_epochs > 0:
            logger.info(f"Starting fine-tuning phase ({args.fine_tune_epochs} epochs)")
            did_unfreeze = set_fine_tune_layers(
                model=model,
                model_type=args.model_type,
                trainable_layers=args.fine_tune_layers,
            )
            if did_unfreeze:
                model.compile(
                    optimizer=tf.keras.optimizers.Adam(learning_rate=args.fine_tune_learning_rate),
                    loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=args.fine_tune_label_smoothing),
                    metrics=[
                        "accuracy",
                        tf.keras.metrics.AUC(name="auc"),
                        tf.keras.metrics.Precision(name="precision"),
                        tf.keras.metrics.Recall(name="recall"),
                    ],
                )
                logger.info(f"Model recompiled for fine-tuning with learning_rate={args.fine_tune_learning_rate}")

                completed_epochs = len(history_warmup.history.get("loss", []))
                fine_tune_end_epoch = min(args.epochs, completed_epochs + args.fine_tune_epochs)
                if fine_tune_end_epoch > completed_epochs:
                    fine_tune_callbacks = _build_callbacks(
                        checkpoint_path=finetune_checkpoint_path,
                        monitor=args.monitor,
                        patience=max(2, args.patience // 2),
                    )
                    history_finetune = model.fit(
                        train_generator,
                        validation_data=validation_generator,
                        initial_epoch=completed_epochs,
                        epochs=fine_tune_end_epoch,
                        callbacks=fine_tune_callbacks,
                        class_weight=class_weight,
                        verbose=1,
                    )
                    history_chunks.append(history_finetune.history)
                    fine_tune_best = _best_metric_value(history_finetune.history, args.monitor)
                    if _is_better(fine_tune_best, best_monitor_value, args.monitor):
                        best_monitor_value = fine_tune_best
                        best_checkpoint_path = finetune_checkpoint_path
                    logger.info(f"Fine-tuning phase complete. Best {args.monitor}: {fine_tune_best:.4f}")

        history = _merge_histories(history_chunks)

        if not best_checkpoint_path.exists():
            logger.error(f"Expected checkpoint not found: {best_checkpoint_path}")
            raise FileNotFoundError(f"Expected checkpoint not found: {best_checkpoint_path}")
        if best_checkpoint_path != model_path:
            logger.info(f"Promoting best checkpoint {best_checkpoint_path} to {model_path}")
            shutil.copy2(best_checkpoint_path, model_path)

        # Remove stage checkpoints after promoting the best model.
        for checkpoint_path in (warmup_checkpoint_path, finetune_checkpoint_path):
            if checkpoint_path.exists() and checkpoint_path != model_path:
                checkpoint_path.unlink()
                logger.debug(f"Removed temporary checkpoint {checkpoint_path}")

        save_training_artifacts(history, outputs_dir)

        best_val_accuracy = max(history.get("val_accuracy", [0.0]))
        best_val_auc = max(history.get("val_auc", [0.0]))

        logger.info("=" * 70)
        logger.info("TRAINING SUMMARY")
        logger.info("=" * 70)
        logger.info(f"Class mapping: {train_generator.class_indices}")
        logger.info(f"Class weights: {class_weight}")
        logger.info(f"Best val_accuracy: {best_val_accuracy:.4f}")
        logger.info(f"Best val_auc: {best_val_auc:.4f}")
        logger.info(f"Model saved to: {model_path}")
        logger.info(f"Training artifacts saved to: {outputs_dir}")
        logger.info("=" * 70)
        
        return 0
    except Exception as exc:
        logger.exception("Training failed with error")
        return 1

if __name__ == "__main__":
    exit_code = main()
    exit(exit_code)
