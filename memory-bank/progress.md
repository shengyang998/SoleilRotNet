# Progress

## What's Done

### Code Cleanup (2026-01-27)
- [x] Deleted 9 redundant/deprecated files
- [x] Rewrote `train/train_custom.py` with improved architecture
- [x] Cleaned `utils.py` - removed deprecated code, fixed bugs
- [x] Updated `convert_to_coreml.py` to match new architecture
- [x] Consolidated validation into single `validate_model.py`
- [x] Updated Memory Bank documentation

### Previous Work
- [x] iOS app project created (app/RotationCorrection/)
- [x] iOS app Clean Architecture implementation
- [x] iOS app runs successfully on device
- [x] Photo gallery browsing works
- [x] CoreML model integration works
- [x] Save corrected images to gallery works

## Current Architecture

### Model: RotNet v2.0
```
EfficientNetB0 → Coordinate Attention → Dense(512) → Dense(256) → L2Normalize
Output: (sin θ, cos θ) unit vector
Loss: Cosine Similarity Loss
```

### Key Improvements
1. **Lighter backbone**: EfficientNetB0 (~5MB vs 100MB+ ResNet50)
2. **Coordinate Attention**: Position-sensitive features
3. **Sin/Cos output**: Handles angle periodicity naturally
4. **Cosine similarity loss**: Better for angle optimization
5. **Consistent architecture**: Same for training and CoreML

## Files Changed

### Deleted (Redundant/Deprecated)
| File | Reason |
|------|--------|
| `train/train_mnist.py` | 36000-class overdesign, deprecated API |
| `train/train_mnist_regression.py` | Deprecated `fit_generator` |
| `train/train_street_view.py` | Missing dependencies |
| `train/train_street_view_regression.py` | Deprecated API |
| `correct_rotation.py` | Deprecated `predict_generator` |
| `quick_train_test.py` | Temporary test script |
| `test_training.py` | Diagnostic script |
| `validate_model_simple.py` | Duplicate of validate_model.py |
| `copy_images.py` | Hardcoded Windows path |

### Modified
| File | Changes |
|------|---------|
| `train/train_custom.py` | Complete rewrite with new architecture |
| `utils.py` | Cleaned deprecated code, fixed bugs |
| `convert_to_coreml.py` | Updated for sin/cos output |
| `validate_model.py` | Consolidated from two scripts |

## What's Left

### High Priority
1. [ ] Prepare training data
2. [ ] Train new model
3. [ ] Validate accuracy
4. [ ] Convert to CoreML
5. [ ] Update iOS app for new output format

### Medium Priority
1. [ ] Benchmark inference speed on iOS
2. [ ] Add data augmentation options
3. [ ] Add iOS 13 compatibility (neuralnetwork format)

### Low Priority
1. [ ] Model quantization for smaller size
2. [ ] Multi-resolution support
3. [ ] Batch prediction optimization

## Known Issues

1. **Model not yet trained**: Need to run training with new architecture
2. **iOS app needs update**: Must handle (sin, cos) output instead of tanh

## Generated Artifacts

| File | Description |
|------|-------------|
| `models/rotnet_custom.keras` | Trained model (after training) |
| `rotnet_custom.mlpackage` | CoreML model (after conversion) |
| `RotNetSwiftExample.swift` | iOS integration example |
| `validation_results.png` | Validation visualization |
| `training_history.png` | Training curves |
