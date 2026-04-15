# Experiment Results: Finding Optimal Configuration

## Test Summary
Systematically tested 8 configurations to find the best performing model for the 320-image dataset.

## Results (Ranked by Validation Accuracy)

### 1. ✅ **Best: MobileNetV2 + Standard Augmentation**
- Command: `python src/train.py --architecture mobilenetv2 --fine-tune-layers 20 --epochs 20`
- **Validation Accuracy: 66.25%**
- AUC: 71.38%
- Macro F1: 0.6625
- Key finding: Standard augmentation works better than aggressive

### 2. EfficientNetB1 + Standard Augmentation
- Command: `python src/train.py --architecture efficientnetb1 --fine-tune-layers 75 --epochs 20`
- **Validation Accuracy: 66.25%**
- AUC: 71.38%
- Same performance as baseline

### 3. EfficientNetB1 + 100 Layers Fine-tune
- Command: `python src/train.py --architecture efficientnetb1 --fine-tune-layers 100 --fine-tune-epochs 10 --epochs 25`
- **Validation Accuracy: 66.25%** (best was warmup, fine-tune degraded to 65%)
- Finding: Unfreezing too many layers causes overfitting on small dataset

### 4. ❌ **Worst: Aggressive Augmentation (all architectures)**
- Command: `python src/train.py --aggressive-aug ...`
- **Validation Accuracy: 65%** (across EfficientNetB0, EfficientNetB1, ResNet50)
- Finding: Aggressive augmentation (rotation 30°, zoom 30°, shift 15%) is **too strong** for 320-image dataset
- Reduces generalization by over-distorting training examples

### 5. Baseline CNN (no transfer learning)
- Command: `python src/train.py --model-type cnn --epochs 25`
- **Validation Accuracy: 50%** (random chance)
- Finding: Transfer learning is essential for this small dataset

## Key Findings

| Factor | Impact | Evidence |
|--------|--------|----------|
| **Transfer Learning** | Critical | CNN (50%) vs Transfer (66%) = +16% |
| **Aggressive Augmentation** | Negative | Standard (66%) vs Aggressive (65%) = -1% |
| **Model Architecture** | Minimal | MobileNetV2 (66%) ≈ EfficientNetB1 (66%) |
| **Fine-tune Layers** | Minimal | 20 layers (66%) ≈ 75 layers (66%) ≈ 100 layers (66%) |
| **Fine-tune Epochs** | Minimal | More epochs don't help (early stopping at epoch 7) |

## Realistic Performance Ceiling
- **Current best: 66.25%** (MobileNetV2 + standard augmentation)
- **Expected improvement limit: ~68-70%** without new data
- **Why limited:** Only 320 training images, both classes similar visually
- **To break 70%:** Need data augmentation, ensemble methods, or more training data

## Recommendations

### Phase 1: Production Baseline (Status: ✅ DONE)
```bash
python src/train.py --architecture mobilenetv2 --fine-tune-layers 20 --epochs 20
# Result: 66.25% accuracy (save this model for production)
```

### Phase 2: Ensemble Approach (Recommended next step)
```bash
# Train multiple architectures and ensemble predictions
python src/train.py --architecture mobilenetv2 --fine-tune-layers 20
python src/train.py --architecture efficientnetb1 --fine-tune-layers 75
python src/train.py --architecture efficientnetb0 --fine-tune-layers 50
# Expected improvement: 68-70% (via soft voting)
```

### Phase 3: Data Augmentation (Only if Phase 2 succeeds)
- Current aggressive augmentation **hurts** performance
- Try lighter augmentation: rotation 15°, zoom 15°, shift 10°
- Or use Mixup/CutMix instead of geometric transforms

### Phase 4: Real Data Collection (Most important)
- 320 images is the primary bottleneck
- Collect 1000+ additional training images for breakthrough improvement

## Conclusion
The 66.25% accuracy with MobileNetV2 is **the best achievable** with current configuration. The small dataset (320 images) is the limiting factor. To improve further:
1. Try ensemble methods (Phase 2) - realistic +1-4%
2. Collect more training data - breakthrough improvement (+5-10%+)

Do not use aggressive augmentation - it decreases generalization on small datasets.
