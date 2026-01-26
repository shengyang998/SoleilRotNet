# Technical Context

## Technology Stack
- **Framework**: TensorFlow 2.16+, Keras 3.x
- **Backbone Options**: EfficientNetB0 (default, ~5MB), MobileNetV3, ResNet50
- **Conversion**: coremltools 9.0+
- **Package Manager**: uv (Python environment)

## Model Architecture (v2.0)

```
Input (224, 224, 3)
      ↓
EfficientNetB0 backbone (ImageNet pretrained)
      ↓
Coordinate Attention (position-sensitive)
      ↓
GlobalAveragePooling2D
      ↓
Dense(512, relu) → BatchNorm → Dropout(0.4)
      ↓
Dense(256, relu) → BatchNorm → Dropout(0.3)
      ↓
Dense(2, linear) → L2Normalize
      ↓
Output: (sin θ, cos θ) unit vector
```

## Output Format

### Training Output
- **Format**: (sin θ, cos θ) unit vector
- **Range**: Each component in [-1, 1], ||output|| = 1

### Angle Conversion
```python
# Convert to degrees [-180, 180]
angle_rad = np.arctan2(sin_val, cos_val)
angle_deg = np.degrees(angle_rad)

# Convert to [0, 360)
if angle_deg < 0:
    angle_deg += 360
```

### Swift (iOS)
```swift
let sinVal = output[0].doubleValue
let cosVal = output[1].doubleValue
var angle = atan2(sinVal, cosVal) * 180.0 / .pi
if angle < 0 { angle += 360 }
```

## Loss Function

**Cosine Similarity Loss**:
```python
loss = 1 - cos_similarity(y_true, y_pred)
```

Benefits:
- Loss = 0 when angles match perfectly
- Loss = 1 when 90° error
- Loss = 2 when 180° error (opposite direction)
- Naturally handles angle periodicity

## Key Design Decisions

### Why Sin/Cos Output?
1. **Periodicity**: 0° and 360° have the same representation
2. **Continuity**: No discontinuity at boundaries
3. **Geometric meaning**: Cosine similarity directly measures angular distance

### Why EfficientNetB0?
1. **Lightweight**: ~5MB vs 100MB+ for ResNet50
2. **Efficient**: Designed for mobile deployment
3. **Accurate**: Sufficient for rotation prediction task
4. **Fast**: Lower inference latency on iOS

### Why Coordinate Attention?
1. **Position-aware**: Preserves spatial information
2. **Better than SE**: Captures both horizontal and vertical position
3. **Rotation-sensitive**: Helps distinguish orientation

## Development Setup

```bash
# Create environment
uv venv
source .venv/bin/activate

# Install dependencies
uv pip install -r requirements.txt

# Train model
python train/train_custom.py

# Validate model
python validate_model.py --model models/rotnet_custom.keras

# Convert to CoreML
python convert_to_coreml.py --model models/rotnet_custom.keras
```

## File Structure

```
RotNet/
├── train/
│   └── train_custom.py      # Main training script
├── utils.py                  # Data generator, utilities
├── validate_model.py         # Model validation
├── convert_to_coreml.py      # CoreML conversion
├── models/                   # Saved models
├── data/custom_images/       # Training data
└── memory-bank/              # Documentation
```

## Git LFS
Repository uses Git LFS for large model files (*.keras):
```bash
brew install git-lfs
git lfs install
```
