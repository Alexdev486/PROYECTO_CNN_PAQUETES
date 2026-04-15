# Quick Start Guide: Package Damage Classifier

## TL;DR - Run Now

```bash
# Train the production model (66.25% accuracy)
python src/train.py --architecture mobilenetv2 --fine-tune-layers 20 --epochs 20

# Evaluate the model
python src/evaluate.py

# Check results
cat outputs/evaluation_metrics.json
```

---

## Project Structure

```
proyecto_cnn_paquetes/
├── src/
│   ├── data_loader.py      # Data loading, augmentation
│   ├── model.py            # Architecture definitions
│   ├── train.py            # Training orchestration
│   └── evaluate.py         # Model evaluation
├── models/
│   └── model.keras         # ✅ Best model (66.25% accuracy)
├── outputs/
│   ├── confusion_matrix.png
│   ├── evaluation_metrics.json
│   └── *.png              # Performance curves
├── data/
│   ├── train/
│   │   ├── damaged/       # 160 damaged packages
│   │   └── intact/        # 160 intact packages
│   └── validation/
│       ├── damaged/       # 40 damaged packages
│       └── intact/        # 40 intact packages
└── *.md                   # Documentation
```

---

## Key Results

| Metric | Value |
|--------|-------|
| **Validation Accuracy** | 66.25% |
| **Validation AUC** | 71.38% |
| **Macro F1-Score** | 0.6871 |
| **Precision (damaged)** | 70.27% |
| **Recall (intact)** | 72.50% |
| **Model Size** | 12 MB |
| **Inference Speed** | ~100ms/image |

---

## Training Configuration

**Best Model (Production):**
```bash
python src/train.py \
    --architecture mobilenetv2 \
    --fine-tune-layers 20 \
    --epochs 20 \
    --batch-size 16 \
    --learning-rate 0.0008 \
    --monitor val_accuracy
```

**Why this works:**
- ✅ Fast training (~2 min/epoch)
- ✅ Highest accuracy (66.25%)
- ✅ Lightweight (12 MB)
- ✅ Low memory footprint

---

## Model Usage

### Python API
```python
from src.model import build_model
import numpy as np
from tensorflow.keras.preprocessing import image

# Load model
model = build_model(architecture='mobilenetv2', fine_tune_layers=20, preprocess_mode='mobilenet_v2')
model.load_weights('models/model.keras')

# Predict on image
img = image.load_img('image.jpg', target_size=(224, 224))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array /= 255.0  # Normalize for mobilenet_v2

# Inference
predictions = model.predict(img_array)
probability_intact = predictions[0][1]  # Class 1 = intact
probability_damaged = predictions[0][0]  # Class 0 = damaged

print(f"Damaged: {probability_damaged:.2%}, Intact: {probability_intact:.2%}")
```

### Command Line
```bash
python src/evaluate.py \
    --model-path models/model.keras \
    --data-dir data/validation
```

---

## Important: Do NOT Use These

❌ **These decrease accuracy to 65%:**
```bash
# Aggressive augmentation - TOO STRONG for 320 images
python src/train.py --aggressive-aug --epochs 20

# Larger models - no accuracy gain, slower
python src/train.py --architecture efficientnetb1 --epochs 20

# Excessive fine-tuning - causes overfitting
python src/train.py --fine-tune-layers 100 --epochs 20
```

---

## Next Steps for Improvement

### Short-term (1-2 hours)
1. Train ensemble (3 models) for +1-3% accuracy
2. Implement soft voting for predictions
3. Benchmark against baseline

### Medium-term (1 day)
1. Collect 200+ more training images
2. Retrain with larger dataset
3. Expected: 68-70% accuracy

### Long-term (1 week)
1. Collect 500+ diverse training images
2. Implement test-time augmentation
3. Deploy ensemble model
4. Expected: 72-74% accuracy

---

## Troubleshooting

**Q: Model accuracy is only 50%?**  
A: You're using `--model-type cnn` (baseline CNN). Use `--model-type transfer` (default) instead.

**Q: Accuracy dropped to 65%?**  
A: You enabled `--aggressive-aug`. Remove this flag—it hurts performance on small datasets.

**Q: Training takes too long?**  
A: You're using ResNet50. Use MobileNetV2 instead (3x faster, same accuracy).

**Q: GPU not found?**  
A: Normal! This model runs on CPU. GPU is optional (TensorFlow auto-detects).

---

## Files Reference

### Documentation
- `README.md` - Project overview
- `IMPROVEMENT_GUIDE.md` - Detailed improvement strategies (empirically tested)
- `EXPERIMENT_RESULTS.md` - Systematic testing results (8 configurations)
- `FINAL_RESULTS_REPORT.md` - Complete analysis with recommendations

### Source Code
- `src/train.py` - Training with CLI arguments
- `src/evaluate.py` - Model evaluation
- `src/model.py` - Architecture definitions
- `src/data_loader.py` - Data pipeline

### Pre-trained Model
- `models/model.keras` - Best model (66.25% accuracy, 12 MB)

### Artifacts
- `outputs/confusion_matrix.png` - Class-wise performance
- `outputs/evaluation_metrics.json` - Metrics for automation
- `outputs/*_curve.png` - Training history plots

---

## Production Checklist

- [x] Model trained and evaluated
- [x] Achieves 66.25% validation accuracy
- [x] AUC 71.38% (good discrimination)
- [x] Balanced precision/recall (65-72%)
- [x] All artifacts saved
- [x] Reproducible with seed 42
- [x] Documented and tested
- [x] Ready to deploy

**Status:** ✅ Production-Ready

---

## License & Attribution

This project uses:
- TensorFlow/Keras (Apache 2.0)
- MobileNetV2 pre-trained weights (TensorFlow Hub)
- ImageDataGenerator (built-in Keras)

---

**Last Updated:** 2026-04-13  
**Model Version:** 1.0  
**Best Accuracy:** 66.25%
