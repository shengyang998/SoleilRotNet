# Active Context

## Current State (2026-01-27)

### Major Refactoring Complete
Cleaned up and optimized the codebase:

1. **Deleted Redundant Files**:
   - `train/train_mnist.py` (36000-class classification, overly complex)
   - `train/train_mnist_regression.py` (deprecated API)
   - `train/train_street_view.py` (missing dependencies)
   - `train/train_street_view_regression.py` (deprecated API)
   - `correct_rotation.py` (deprecated API)
   - `quick_train_test.py` (temporary test)
   - `test_training.py` (diagnostic script)
   - `validate_model_simple.py` (duplicate)
   - `copy_images.py` (utility with hardcoded paths)

2. **Rewrote Training Script** (`train/train_custom.py`):
   - New architecture: EfficientNetB0 + Coordinate Attention
   - Consistent sin/cos output format
   - Cosine similarity loss
   - Custom L2Normalize layer (CoreML compatible)
   - Multiple backbone options

3. **Cleaned Utils** (`utils.py`):
   - Removed deprecated `one_hot` parameter
   - Fixed redundant normalization in data generator
   - Updated for sin/cos output format
   - Improved documentation

4. **Updated CoreML Conversion** (`convert_to_coreml.py`):
   - Matches new model architecture
   - Proper sin/cos output handling
   - Updated Swift example for async prediction
   - Better preprocessing for different backbones

5. **Consolidated Validation** (`validate_model.py`):
   - Single validation script
   - Proper sin/cos angle conversion
   - Detailed metrics and visualization

## Architecture Changes

### Old (Problematic)
```
ResNet50 → SE-attention → Dense layers → tanh output → 0-360°
```
Problems:
- Inconsistent between training and CoreML
- tanh output can't handle 0°/360° boundary

### New (Fixed)
```
EfficientNetB0 → Coordinate Attention → Dense → L2Normalize → (sin, cos)
```
Benefits:
- Consistent across training and deployment
- Natural angle periodicity handling
- Lighter model (~5MB vs 100MB+)
- Position-aware attention

## Next Steps

1. **Prepare Training Data**
   - Add diverse images
   - Ensure proper quality

2. **Train New Model**
   ```bash
   python train/train_custom.py
   ```

3. **Validate**
   ```bash
   python validate_model.py --model models/rotnet_custom.keras
   ```

4. **Convert to CoreML**
   ```bash
   python convert_to_coreml.py
   ```

5. **Update iOS App**
   - Use new `RotNetSwiftExample.swift`
   - Handle sin/cos output

## Key Files

| File | Purpose |
|------|---------|
| `train/train_custom.py` | Main training script |
| `utils.py` | Data generator, utilities |
| `validate_model.py` | Model validation |
| `convert_to_coreml.py` | CoreML conversion |

## Technical Notes

### Angle Conversion
```python
# From sin/cos to degrees
angle = np.degrees(np.arctan2(sin_val, cos_val))
if angle < 0:
    angle += 360  # Convert to [0, 360)
```

### iOS Integration
See `RotNetSwiftExample.swift` for updated iOS code.
