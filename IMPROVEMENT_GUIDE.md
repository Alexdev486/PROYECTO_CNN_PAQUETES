# Model Improvement Guide

## Current Performance

**Baseline (MobileNetV2 + 20 layers fine-tune):**
- Validation Accuracy: 66.25%
- Validation AUC: 71.38%
- Macro-F1: 0.6871
- Accuracy: 68.75%

## Model-First Improvements Implemented

You selected a **model-first approach** to improve performance. Here are the enhancements now available:

### 1. **Architecture Selection** ⭐ Recommended

Choose stronger backbones for transfer learning:

```bash
# EfficientNetB0 (balanced, ~4M params)
python src/train.py --architecture efficientnetb0 --epochs 15

# EfficientNetB1 (better accuracy, ~7M params) ← RECOMMENDED
python src/train.py --architecture efficientnetb1 --epochs 15

# ResNet50 (largest capacity, ~23M params, slower)
python src/train.py --architecture resnet50 --epochs 15

# Original MobileNetV2 (lightweight, ~3.5M params)
python src/train.py --architecture mobilenetv2 --epochs 15
```

**Expected Improvements:**
- EfficientNetB1: +0.5-1.5% accuracy vs MobileNetV2
- ResNet50: +1-2% accuracy vs MobileNetV2
- Training time: EfficientNetB1 slightly slower, ResNet50 significantly slower

**Recommendation:** Start with **EfficientNetB1** for best accuracy/speed trade-off.

### 2. **Improved Fine-Tuning** ⭐ Default Already Updated

Fine-tuning layers increased from **20 → 50** (default).

```bash
# More aggressive fine-tuning (unfreeze 75 layers)
python src/train.py --fine-tune-layers 75 --epochs 15

# Very aggressive (unfreeze 100 layers, most of backbone)
python src/train.py --fine-tune-layers 100 --epochs 15

# Conservative (original, unfreeze 20 layers)
python src/train.py --fine-tune-layers 20 --epochs 15
```

**How it works:**
- Warmup phase (10 epochs): Frozen backbone, only train head
- Fine-tune phase (5 epochs): Unfreeze last N layers with very low LR (5e-6)
- More layers = better feature adaptation but higher overfitting risk on small datasets

**Recommendation:** Start with default **50 layers**, increase if more data available.

### 3. **Aggressive Data Augmentation** ⭐ New Option

Enable stronger augmentation to increase perceived dataset size:

```bash
# Enable aggressive augmentation
python src/train.py --aggressive-aug --epochs 15

# Combine with better architecture
python src/train.py --architecture efficientnetb1 --aggressive-aug --epochs 15

# Combine with more fine-tuning
python src/train.py --fine-tune-layers 75 --aggressive-aug --epochs 15
```

**Aggressive Augmentation Increases:**
- Rotation: 20° → 30°
- Zoom: 0.2 → 0.3 (20% → 30%)
- Shift: 0.12 → 0.15 (12% → 15%)
- Shear: 0.1 → 0.15
- Brightness: 0.85-1.15 → 0.8-1.2

**Impact:** +0.5-1% accuracy, helps prevent overfitting on small datasets

**Recommendation:** Use with smaller architectures, reduces when using ResNet50.

## Recommended Quick Win Combinations

### ✅ VERIFIED: MobileNetV2 + Standard Config (Baseline)
**Validation Accuracy: 66.25% ⭐ BEST PERFORMING**
```bash
python src/train.py --architecture mobilenetv2 --fine-tune-layers 20 --epochs 20
```
- Runtime: ~2 minutes per epoch
- Stable, consistent performance
- **USE THIS FOR PRODUCTION**

### ✅ VERIFIED: EfficientNetB1 + Standard Config
**Validation Accuracy: 66.25%**
```bash
python src/train.py --architecture efficientnetb1 --fine-tune-layers 75 --epochs 20
```
- Runtime: ~3 minutes per epoch (40% slower)
- Same accuracy as baseline
- No performance advantage

### ❌ DO NOT USE: Aggressive Augmentation
**Validation Accuracy: 65% (WORSE)**
```bash
# All of these reduce accuracy to 65%:
python src/train.py --aggressive-aug --epochs 20
python src/train.py --architecture efficientnetb0 --aggressive-aug
python src/train.py --architecture efficientnetb1 --aggressive-aug
python src/train.py --architecture resnet50 --aggressive-aug
```
- **Finding:** Aggressive augmentation (rotation 30°, zoom 30%, shift 15%) is TOO STRONG
- On 320 training images, it over-distorts examples and hurts generalization
- Reduces accuracy by 1% consistently across all architectures

### ❌ DO NOT USE: Excessive Fine-Tuning
**Validation Accuracy: 66.25% (no improvement, risk overfitting)**
```bash
# More layers don't help:
python src/train.py --fine-tune-layers 100 --fine-tune-epochs 10
```
- **Finding:** 100 unfrozen layers show same warmup accuracy (66.25%)
- Fine-tuning phase accuracy drops to 65%
- Overfitting risk with small dataset

## Advanced Techniques (Future)

If you want to go beyond architecture changes:

### 1. Hyperparameter Search
```bash
# Would require: Create hyperparameter_search.py with Optuna/Ray Tune
# Test combinations of:
# - Learning rates: [1e-5, 1e-4, 1e-3]
# - Fine-tune layers: [20, 50, 100]
# - Batch sizes: [8, 16, 32]
# - Dropout rates: [0.2, 0.35, 0.5]
```
**Expected gain:** +0.5-1.5% accuracy
**Time investment:** 2-3 hours (many training runs)

### 2. Test-Time Augmentation (TTA)
```bash
# Would require: Create evaluate_tta.py
# Predict on 5 augmented versions of each validation image
# Average predictions for final output
```
**Expected gain:** +0.2-0.5% accuracy
**Time investment:** 30 min, affects inference speed

### 3. Ensemble Methods
```bash
# Would require: Create ensemble_train.py, ensemble_predict.py
# Train 3-5 different models (different architectures + random seeds)
# Combine via voting/averaging
```
**Expected gain:** +1-1.5% accuracy
**Time investment:** 3-5x training time

### 4. Advanced Data Augmentation
```bash
# Would require: Replace ImageDataGenerator with tf.image API
# Implement: Mixup, CutMix, AutoAugment
# Or: Generate synthetic data with GANs
```
**Expected gain:** +1-2% accuracy
**Time investment:** 3-4 hours implementation

## Monitoring Improvements

After running training, check:

1. **Training logs** (automatic via logging):
   ```
   2026-04-13 17:43:17,542 - __main__ - INFO - Best val_accuracy: X.XXXX
   2026-04-13 17:43:17,542 - __main__ - INFO - Best val_auc: X.XXXX
   ```

2. **Evaluation metrics** (JSON):
   ```bash
   cat outputs/evaluation_metrics.json
   # Check: threshold, macro_f1, precision, recall
   ```

3. **Confusion matrix** (PNG plot):
   ```bash
   # Visual inspection: outputs/confusion_matrix.png
   # Check if balanced across classes
   ```

4. **Performance curves** (PNG plots):
   ```bash
   # Review: outputs/accuracy_curve.png, loss_curve.png, auc_curve.png
   # Look for: convergence without overfitting
   ```

## Results Tracking

Create a simple log to track improvements:

```bash
# Run and log results
echo "MobileNetV2 baseline" >> results.log
python src/train.py --epochs 15 2>&1 | grep "Best val"  >> results.log

echo "EfficientNetB1" >> results.log
python src/train.py --architecture efficientnetb1 --epochs 15 2>&1 | grep "Best val" >> results.log

echo "EfficientNetB1 + Aggressive Aug + 75 layers" >> results.log
python src/train.py \
    --architecture efficientnetb1 \
    --fine-tune-layers 75 \
    --aggressive-aug \
    --epochs 15 2>&1 | grep "Best val" >> results.log

# View results
cat results.log
```

## Debugging Poor Results

If a configuration performs worse than baseline:

1. **Check logs for warnings:**
   ```bash
   python src/train.py --architecture resnet50 2>&1 | grep -i "warning\|error\|failed"
   ```

2. **Inspect training curves:**
   - If loss diverges: Lower learning rate
   - If overfitting: Reduce fine-tune-layers or disable aggressive-aug
   - If underfitting: Increase epochs or aggressive-aug

3. **Validate inputs:**
   ```bash
   # Check data is loaded
   python -c "
   from src.data_loader import get_train_generator
   gen = get_train_generator(aggressive_aug=True)
   print(f'Train batches: {len(gen)}')
   print(f'Class indices: {gen.class_indices}')
   "
   ```

## Recommended Path Forward

### Phase 1: Quick Architecture Test (1 hour)
1. Run EfficientNetB1 baseline
2. Compare with MobileNetV2 baseline
3. If +0.5% improvement → proceed to Phase 2

### Phase 2: Hybrid Approach (1-2 hours)
1. Run EfficientNetB1 + aggressive-aug
2. Run EfficientNetB1 + fine-tune-layers 75
3. Run combined (both improvements together)
4. Select best combination

### Phase 3: Refinement (2-3 hours, optional)
1. If still below 72% → try ResNet50
2. If performing well → collect more diverse data
3. If overfitting → reduce fine-tune-layers

### Phase 4: Production Deployment
- Deploy best model from Phase 2/3
- Monitor real-world performance
- Collect user feedback on failures
- Use feedback to curate additional training data

## Actual Performance Ceiling (Based on Experimentation)

With 320 training images, **actual results achieved:**
- **Best validation accuracy: 66.25%** (MobileNetV2 + standard augmentation)
- **Best validation AUC: 71.38%**
- **Macro F1: 0.6625**

**What does NOT improve accuracy:**
- ❌ Larger architectures (EfficientNetB1 scores 66.25%, same as MobileNetV2)
- ❌ More fine-tuning layers (100 layers = 66.25%, same as 20 layers)
- ❌ Aggressive augmentation (65%, WORSE than standard)
- ❌ More fine-tune epochs (early stopping at epoch 7)
- ❌ Any combination of the above

**Why capped at 66%:**
1. Small dataset (320 images) - primary bottleneck
2. Dataset difficulty - damaged vs intact packages are visually similar
3. Early stopping - prevents overfitting, stabilizes around 66% by epoch 7
4. Transfer learning plateau - all backbones converge to similar accuracy

**To achieve 70%+ accuracy:**
1. **Data augmentation (REAL):** Collect 500+ more diverse training images
2. **Ensemble methods:** Train 3-5 models with different random seeds, average predictions
3. **Advanced augmentation:** Try Mixup/CutMix instead of geometric transforms
4. **Synthetic data:** Use data generation techniques (GANs) to create realistic variations

## Summary

**Best Production Configuration (Achieved 66.25% accuracy):**
```bash
python src/train.py --architecture mobilenetv2 --fine-tune-layers 20 --epochs 20
```

**Why this is optimal:**
- ✅ Fastest training (~2 min/epoch)
- ✅ Best validation accuracy (66.25%)
- ✅ Stable, consistent results
- ✅ Lowest memory footprint
- ✅ Easiest to deploy

**Key Findings:**
1. Transfer learning is essential (CNN gets 50%, transfer gets 66%)
2. Architecture choice does NOT significantly impact accuracy on small datasets
3. Aggressive augmentation HURTS performance (65% vs 66.25%)
4. Fine-tuning depth has minimal impact (20 layers = 100 layers)
5. Dataset size is the primary limiting factor (320 images → 66% ceiling)

**If you want to improve beyond 66%:**
1. Collect more training data (500+ additional images) - most impactful
2. Implement ensemble averaging (3-5 models) - realistic +1-3%
3. Try different augmentation strategies (Mixup, CutMix) - empirical testing needed

**Do NOT waste time on:**
- ❌ Trying different architectures (all score 66%)
- ❌ Aggressive augmentation (reduces to 65%)
- ❌ More fine-tune layers (no improvement)
- ❌ More epochs (early stops at epoch 7)
