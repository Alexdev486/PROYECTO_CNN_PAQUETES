"""CNN model definition for package damage classification."""

from __future__ import annotations

import logging

import tensorflow as tf
from tensorflow.keras import layers, models

logger = logging.getLogger(__name__)

DEFAULT_LABEL_SMOOTHING = 0.02


def build_model(
    input_shape: tuple[int, int, int] = (224, 224, 3),
    learning_rate: float = 1e-3,
    model_type: str = "transfer",
    label_smoothing: float = DEFAULT_LABEL_SMOOTHING,
    architecture: str = "mobilenetv2",
) -> tf.keras.Model:
    """
    Build and compile a binary classification model.

    Args:
        input_shape: Image input shape (height, width, channels).
        learning_rate: Adam optimizer learning rate.
        model_type: Model architecture ('cnn' or 'transfer' for pre-trained backbones).
        label_smoothing: Label smoothing factor for loss computation.
        architecture: Backbone architecture for transfer learning:
            - 'mobilenetv2' (default, lightweight, ~3.5M params)
            - 'efficientnetb0' (balanced, ~4M params)
            - 'efficientnetb1' (better accuracy, ~7M params)
            - 'resnet50' (larger, more capacity, ~23M params)

    Returns:
        Compiled TensorFlow/Keras model ready for training.

    Raises:
        ValueError: If model_type or architecture is invalid.
    """
    model_key = model_type.strip().lower()
    if model_key == "cnn":
        logger.info("Building baseline CNN model")
        model = _build_cnn_model(input_shape=input_shape)
    elif model_key == "transfer":
        arch_key = architecture.strip().lower()
        logger.info(f"Building transfer learning model ({arch_key} backbone)")
        model = _build_transfer_model(input_shape=input_shape, architecture=arch_key)
    else:
        raise ValueError(f"Unsupported model_type '{model_type}'. Use 'cnn' or 'transfer'.")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=label_smoothing),
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    logger.info(f"Model compiled with learning_rate={learning_rate}, label_smoothing={label_smoothing}")
    return model


def set_fine_tune_layers(model: tf.keras.Model, model_type: str, trainable_layers: int) -> bool:
    """
    Unfreeze the last N layers of the transfer feature extractor for fine-tuning.

    BatchNorm layers are kept frozen to maintain stability on small datasets.

    Args:
        model: Compiled TensorFlow/Keras model with a 'feature_extractor' layer.
        model_type: Model type identifier ('transfer' will unfreeze, others return False).
        trainable_layers: Number of last layers to unfreeze (0 = all frozen).

    Returns:
        True if unfreezing was applied, False otherwise.
    """
    if model_type.strip().lower() != "transfer":
        return False

    feature_extractor = model.get_layer("feature_extractor")
    feature_extractor.trainable = True

    total_layers = len(feature_extractor.layers)
    trainable_layers = max(0, min(trainable_layers, total_layers))
    freeze_until = total_layers - trainable_layers

    for index, layer in enumerate(feature_extractor.layers):
        layer.trainable = index >= freeze_until
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    
    logger.info(f"Unfroze last {trainable_layers} feature extractor layers (kept {freeze_until} frozen, all BatchNorm frozen)")
    return True


def _build_cnn_model(input_shape: tuple[int, int, int]) -> tf.keras.Model:
    """
    Baseline CNN architecture for binary classification.

    Architecture:
        - Conv2D blocks (32, 64, 128 filters) with BatchNorm and MaxPooling
        - Dropout layers for regularization
        - Dense(128) head with sigmoid output
        - L2 regularization throughout
    """
    regularizer = tf.keras.regularizers.l2(1e-4)
    logger.debug("Building CNN model with Conv2D blocks and L2 regularization")
    return models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv2D(32, (3, 3), activation="relu", padding="same", kernel_regularizer=regularizer),
            layers.BatchNormalization(),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu", padding="same", kernel_regularizer=regularizer),
            layers.BatchNormalization(),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Conv2D(128, (3, 3), activation="relu", padding="same", kernel_regularizer=regularizer),
            layers.BatchNormalization(),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Dropout(0.35),
            layers.GlobalAveragePooling2D(),
            layers.Dense(128, activation="relu", kernel_regularizer=regularizer),
            layers.Dropout(0.45),
            layers.Dense(1, activation="sigmoid"),
        ],
        name="package_damage_cnn",
    )


def _build_transfer_model(
    input_shape: tuple[int, int, int],
    architecture: str = "mobilenetv2",
) -> tf.keras.Model:
    """
    Transfer learning model with configurable backbone.

    Supported backbones:
        - 'mobilenetv2': Lightweight (3.5M params), good for edge devices
        - 'efficientnetb0': Balanced (4M params), good accuracy/speed trade-off
        - 'efficientnetb1': Better accuracy (7M params), recommended for accuracy
        - 'resnet50': Larger capacity (23M params), for maximum accuracy

    Strategy:
        - Pre-trained backbone on ImageNet (frozen in warmup phase)
        - Custom binary head with BatchNorm, Dropout, and Dense(128)
        - L2 regularization on custom head layers
        - Fine-tuning layer unfreezing supported via set_fine_tune_layers()
    """
    try:
        if architecture == "mobilenetv2":
            backbone = tf.keras.applications.MobileNetV2(
                include_top=False,
                weights="imagenet",
                input_shape=input_shape,
            )
        elif architecture == "efficientnetb0":
            backbone = tf.keras.applications.EfficientNetB0(
                include_top=False,
                weights="imagenet",
                input_shape=input_shape,
            )
        elif architecture == "efficientnetb1":
            backbone = tf.keras.applications.EfficientNetB1(
                include_top=False,
                weights="imagenet",
                input_shape=input_shape,
            )
        elif architecture == "resnet50":
            backbone = tf.keras.applications.ResNet50(
                include_top=False,
                weights="imagenet",
                input_shape=input_shape,
            )
        else:
            raise ValueError(
                f"Unsupported architecture '{architecture}'. "
                "Use 'mobilenetv2', 'efficientnetb0', 'efficientnetb1', or 'resnet50'."
            )
    except (OSError, ValueError) as exc:
        logger.error(f"Failed to load {architecture} ImageNet weights")
        raise RuntimeError(
            f"Could not load {architecture} ImageNet weights. "
            "Run with model_type='cnn' if you need an offline-only fallback."
        ) from exc

    feature_extractor = tf.keras.Model(backbone.input, backbone.output, name="feature_extractor")
    feature_extractor.trainable = False
    regularizer = tf.keras.regularizers.l2(1e-4)

    logger.debug(f"Building transfer model with frozen {architecture} backbone")
    inputs = tf.keras.Input(shape=input_shape)
    x = feature_extractor(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.35)(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=regularizer)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.35)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.Model(inputs, outputs, name="package_damage_transfer")

