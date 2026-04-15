# Package Damage Binary Classification with TensorFlow CNN

A production-ready deep learning project for binary classification of package damage using TensorFlow/Keras. The project implements a modular, scalable architecture with transfer learning capabilities and comprehensive logging.

## Project Structure

```
proyecto_cnn_paquetes/
├── src/                           # Main source code
│   ├── __init__.py
│   ├── data_loader.py            # Data loading and augmentation utilities
│   ├── model.py                  # Model architectures (CNN and transfer learning)
│   ├── train.py                  # Training orchestration with 2-stage pipeline
│   └── evaluate.py               # Evaluation and metrics computation
├── data/                         # Dataset directory
│   ├── train/
│   │   ├── damaged/              # Training damaged packages
│   │   └── intact/               # Training intact packages
│   └── validation/
│       ├── damaged/              # Validation damaged packages
│       └── intact/               # Validation intact packages
├── models/                       # Trained model artifacts
│   └── model.keras              # Best trained model (Keras format)
├── outputs/                      # Training and evaluation artifacts
│   ├── history.json             # Training history metrics
│   ├── accuracy_curve.png       # Training curves
│   ├── loss_curve.png
│   ├── auc_curve.png
│   ├── precision_curve.png
│   ├── recall_curve.png
│   ├── confusion_matrix.png     # Evaluation confusion matrix
│   ├── classification_report.txt # Evaluation report
│   └── evaluation_metrics.json   # Final evaluation metrics
└── README.md                    # This file
```

## Features

- **Transfer Learning**: MobileNetV2 pre-trained backbone for efficient learning on small datasets
- **CNN Baseline**: Standalone CNN architecture for comparison
- **Two-Stage Training**: Warmup phase (frozen backbone) → Fine-tuning phase (selective unfreezing)
- **Advanced Regularization**: Batch normalization, L2 regularization, dropout, label smoothing
- **Data Augmentation**: Rotation, zoom, shift, shear, brightness jitter for robustness
- **Comprehensive Logging**: Structured logging with timestamps for production monitoring
- **Automatic Checkpointing**: Best model selection with EarlyStopping and ModelCheckpoint callbacks
- **Threshold Optimization**: Automatic selection of optimal classification threshold via macro-F1
- **Class Balancing**: Computed class weights for imbalanced datasets

## Installation

### Requirements
- Python 3.8+
- TensorFlow 2.x
- scikit-learn
- matplotlib
- numpy

### Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install tensorflow scikit-learn matplotlib numpy

# GPU support (optional)
pip install tensorflow[and-cuda]
```

## Usage

### Training

Basic training with default parameters:
```bash
python src/train.py
```

Custom training configuration:
```bash
python src/train.py \
  --epochs 20 \
  --batch-size 32 \
  --image-size 224 \
  --model-type transfer \
  --learning-rate 8e-4 \
  --fine-tune-epochs 5 \
  --fine-tune-learning-rate 5e-6
```

**Key training parameters:**
- `--epochs`: Total number of training epochs (default: 15)
- `--batch-size`: Batch size (default: 16)
- `--image-size`: Square input image size (default: 224)
- `--model-type`: Model architecture: 'transfer' (MobileNetV2) or 'cnn' (default: transfer)
- `--label-smoothing`: Label smoothing for warmup phase (default: 0.04)
- `--fine-tune-epochs`: Epochs for fine-tuning stage (default: 5)
- `--fine-tune-layers`: Number of backbone layers to unfreeze (default: 20)
- `--fine-tune-learning-rate`: Learning rate for fine-tuning (default: 5e-6)
- `--monitor`: Metric for early stopping: 'val_accuracy', 'val_auc', 'val_loss' (default: val_accuracy)
- `--patience`: Early stopping patience (default: 5)

**Output:**
- Model saved to `models/model.keras`
- Training history and plots saved to `outputs/`
- Console and log output with detailed training progress

### Evaluation

Evaluate the trained model on validation data:
```bash
python src/evaluate.py
```

Custom evaluation:
```bash
python src/evaluate.py \
  --model-path models/model.keras \
  --image-size 224 \
  --batch-size 32 \
  --threshold 0.5
```

**Key evaluation parameters:**
- `--model-path`: Path to trained model (default: models/model.keras)
- `--image-size`: Input image size. If omitted, inferred from model (default: None)
- `--batch-size`: Batch size for inference (default: 32)
- `--threshold`: Classification threshold [0, 1]. If omitted, selected by macro-F1 (default: None)
- `--preprocess-mode`: Image preprocessing: 'mobilenet_v2' or 'rescale' (default: mobilenet_v2)

**Output:**
- Confusion matrix plot saved to `outputs/confusion_matrix.png`
- Classification report saved to `outputs/classification_report.txt`
- Evaluation metrics (JSON) saved to `outputs/evaluation_metrics.json`
- Console output with summary statistics

## Architecture Details

### CNN Model

Baseline CNN architecture as per specifications:
- Conv2D (32) → BatchNorm → MaxPool
- Conv2D (64) → BatchNorm → MaxPool
- Conv2D (128) → BatchNorm → MaxPool
- Dropout (0.35)
- GlobalAveragePooling2D
- Dense (128) + ReLU → BatchNorm → Dropout (0.45)
- Dense (1) + Sigmoid (binary output)

**Regularization:**
- L2 kernel regularization (1e-4)
- Batch normalization
- Dropout layers

### Transfer Learning Model

MobileNetV2 backbone with custom binary head:
- Frozen MobileNetV2 (ImageNet pre-trained) in warmup phase
- Custom head: GlobalAveragePooling → BatchNorm → Dropout → Dense(128) → Dropout → Dense(1)
- L2 regularization on custom layers
- Selective fine-tuning: Last N backbone layers unfrozen in fine-tune phase (BatchNorm always frozen)

## Training Strategy

### Warmup Phase
- Frozen backbone (if transfer model)
- Trains only the custom head
- Full label smoothing (0.04)
- Monitors validation accuracy

### Fine-Tuning Phase (Transfer Model Only)
- Unfreezes last N backbone layers (default: 20)
- Keeps BatchNorm frozen for stability
- Reduced learning rate (5e-6 default)
- Reduced label smoothing (0.01)
- Monitors validation metrics with shorter patience

### Callbacks
- **EarlyStopping**: Stops training if monitored metric plateaus
- **ModelCheckpoint**: Saves best model per stage
- **ReduceLROnPlateau**: Reduces learning rate if validation loss stagnates

## Logging

All modules use Python's `logging` module with standardized output format:
```
TIMESTAMP - MODULE_NAME - LOG_LEVEL - MESSAGE
```

Example:
```
2026-04-13 17:43:17,542 - __main__ - INFO - Model type: transfer
2026-04-13 17:43:17,542 - data_loader - INFO - Creating train generator from ...
```

Log levels: DEBUG, INFO, WARNING, ERROR, CRITICAL

## Data Requirements

### Dataset Structure
```
data/
├── train/
│   ├── damaged/     # Training images of damaged packages
│   └── intact/      # Training images of intact packages
└── validation/
    ├── damaged/     # Validation images of damaged packages
    └── intact/      # Validation images of intact packages
```

### Image Formats
Supported: JPG, JPEG, PNG, BMP, TIF, TIFF, WEBP

### Minimum Dataset Size
- Recommended: 300+ training images per class
- Current test: 320 training + 80 validation (balanced)
- Class balance: Automatically computed weights applied during training

## Environment Variables

- `USE_TF_GPU=1`: Enable GPU support (default: CPU-only to avoid CUDA warnings on non-GPU systems)
- `TF_CPP_MIN_LOG_LEVEL=3`: Suppress TensorFlow startup logs
- `TF_ENABLE_ONEDNN_OPTS=0`: Disable oneDNN warnings

## Performance Notes

- Transfer learning (MobileNetV2) typically achieves 65-70% validation accuracy on small datasets
- CNN baseline may require more data to reach transfer learning performance
- Two-stage fine-tuning helps prevent overfitting on small datasets
- Threshold optimization (macro-F1 selection) balances precision/recall trade-off

## Production Deployment

### Model Serialization
Models are saved in native Keras format (`.keras`) instead of legacy HDF5 for better compatibility.

### Inference Example
```python
from tensorflow.keras.models import load_model
from src.data_loader import get_validation_generator

# Load model
model = load_model('models/model.keras')

# Load data
val_gen = get_validation_generator()

# Predict
predictions = model.predict(val_gen)
```

### Threshold Selection
Optimal threshold is determined during evaluation via macro-F1 optimization and saved in `evaluation_metrics.json`.

## Troubleshooting

### GPU Not Found
If TensorFlow can't find GPU drivers, the project automatically falls back to CPU. To force CPU:
```bash
export CUDA_VISIBLE_DEVICES=-1
python src/train.py
```

### Out of Memory
Reduce batch size:
```bash
python src/train.py --batch-size 8
```

### Model Not Found
Ensure model exists at specified path:
```bash
ls models/model.keras
python src/evaluate.py --model-path models/model.keras
```

## License

This project is provided as-is for educational and commercial use.

## Author

Senior ML Engineer - 2026
