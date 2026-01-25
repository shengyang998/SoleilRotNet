# Technical Context

## Technology Stack
- **Framework**: TensorFlow 2.16.2, Keras 3.7.0
- **Base Model**: ResNet50 (ImageNet pretrained)
- **Conversion**: coremltools 9.0
- **Package Manager**: uv (Python environment)

## Model Architecture (rotnet_custom_resnet50_regression.keras)
```
ResNet50 base (conv5_block3_out)
├── Conv2D(512, 3x3) → BatchNorm → LeakyReLU
├── MaxPooling2D(2x2)
├── Conv2D(512, 1x1, sigmoid) → Multiply (SE attention)
├── GlobalAveragePooling2D
├── Dense(1024) → LeakyReLU → BatchNorm → Dropout
├── Dense(512) → LeakyReLU → BatchNorm → Dropout
├── Dense(256) → LeakyReLU → BatchNorm → Dropout
└── Dense(1, tanh) → angle_output
```

## Output Format
- **Activation**: tanh (range -1 to 1)
- **Conversion**: `angle = (tanh_output + 1) * 180` → 0-360 degrees

## Critical Technical Issues

### Mixed Precision Problem
The model was trained with mixed precision (fp16 compute, fp32 weights). This causes coremltools to fail with:
```
ValueError: alpha has dtype fp32 whereas x has dtype fp16
```

### LeakyReLU Incompatibility
LeakyReLU in TensorFlow 2.16 has dtype mismatch issues with coremltools 9.0.

### Solution
Rebuild model with:
1. Pure float32 (no mixed precision)
2. ReLU instead of LeakyReLU
3. Exact same layer names for weight transfer

## Development Setup
```bash
# Create environment
uv venv
source .venv/bin/activate

# Install dependencies
uv pip install -r requirements.txt coremltools

# Convert model
python convert_to_coreml.py
```

## Git LFS
Repository uses Git LFS for large model files (*.keras). Install with:
```bash
brew install git-lfs
git lfs install
```
