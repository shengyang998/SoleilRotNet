# RotNet Project Brief

## Overview
RotNet is a deep learning model for predicting image rotation angles. The project includes training scripts for various datasets (MNIST, Street View, custom images) and tools for model conversion to Apple's CoreML format.

## Core Requirements
1. Train rotation prediction models using ResNet50 backbone
2. Support multiple output formats (classification, regression, sin/cos)
3. Convert trained models to CoreML for iOS/macOS deployment
4. Provide Swift integration examples

## Project Scope
- **Training**: TensorFlow/Keras-based training pipelines
- **Inference**: Model validation and testing utilities
- **Deployment**: CoreML conversion for Apple platforms

## Key Constraints
- Models use mixed precision (fp16) during training
- CoreML conversion requires careful handling of LeakyReLU and mixed precision
- Target iOS 15+ / macOS 12+ for ML Program format
