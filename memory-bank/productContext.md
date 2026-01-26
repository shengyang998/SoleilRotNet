# Product Context

## Why This Project Exists
RotNet automatically detects and corrects image rotation. This is useful for:
- Photo organization apps
- Document scanning
- Image preprocessing pipelines
- Camera apps with auto-rotation

## Problem It Solves
Images are often incorrectly rotated due to:
- Camera orientation metadata issues
- Manual photo editing
- Scanning documents at angles

## How It Works
1. Input: 224x224 RGB image
2. Model predicts rotation angle (0-360°)
3. Image can be corrected by rotating by `-predicted_angle`

## User Experience Goals
- **Fast inference**: <100ms on modern iOS devices
- **Accurate prediction**: Within a few degrees of true rotation
- **Easy integration**: Simple Swift API

## Target Platforms
- iOS 15+ (ML Program format, best performance)
- macOS 12+ (same as iOS)
- Future: iOS 13+ (Neural Network format for wider compatibility)

## iOS App: RotationCorrection
SwiftUI-based demo app located at `app/RotationCorrection/`:
- Select image from camera or photo library
- Automatically detect rotation angle
- Display corrected image
- Allow manual adjustment if needed

## Model Output Interpretation
| Output Range | Meaning |
|--------------|---------|
| 0° | No rotation needed |
| 90° | Image rotated 90° clockwise |
| 180° | Image upside down |
| 270° | Image rotated 90° counter-clockwise |
