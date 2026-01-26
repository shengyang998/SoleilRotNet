# Active Context

## Current State
iOS app runs successfully but rotation detection accuracy is poor. Need to optimize model architecture and training.

## Recent Changes (2026-01-26)
1. **iOS App Complete and Running**:
   - Clean Architecture implementation working
   - Photo gallery browsing functional
   - CoreML model integrated and running
   - Save to gallery working
   - **Issue**: Rotation predictions are inaccurate

2. **Bug Fixes**:
   - Added missing `import Photos` to FetchPhotosUseCase.swift
   - Added `import Combine` to ViewModels
   - Fixed async model prediction call

## App Features Working
- Photo gallery grid with thumbnails
- Rotation detection using CoreML model (runs but inaccurate)
- Before/after image comparison (hold to compare)
- Manual rotation adjustment slider
- Quick 90° rotation buttons
- Auto-correction with wand button
- Save corrected image to photo library

## Key Issue: Model Accuracy
The current RotNet model (ResNet50-based) does not produce accurate rotation predictions on real-world photos. Possible causes:
1. **Training data mismatch**: Model trained on specific dataset, not generalized
2. **Preprocessing differences**: iOS image preprocessing may differ from training
3. **Model architecture**: May need different backbone or training approach
4. **Data augmentation**: Training may lack sufficient variety

## Next Focus: Model Optimization
1. Review training data and augmentation
2. Experiment with different architectures
3. Add more diverse training images
4. Validate preprocessing consistency between training and inference
5. Consider fine-tuning on real-world photo datasets

## App Folder Structure
```
RotationCorrection/
├── App/DependencyContainer.swift
├── Domain/
│   ├── Entities/ (Photo, RotationResult, RotationError)
│   ├── Repositories/ (PhotoRepositoryProtocol, RotationRepositoryProtocol)
│   └── UseCases/ (FetchPhotos, PredictRotation, ApplyCorrection, SavePhoto)
├── Data/
│   ├── DataSources/ (PhotoKitDataSource, CoreMLDataSource)
│   └── Repositories/ (PhotoRepositoryImpl, RotationRepositoryImpl)
├── Presentation/
│   ├── Views/ (MainView, GalleryView, EditorView)
│   ├── ViewModels/ (GalleryViewModel, EditorViewModel)
│   └── Components/ (ImageGridItem, LoadingOverlay)
└── Extensions/ (UIImage+PixelBuffer, UIImage+Rotation)
```
