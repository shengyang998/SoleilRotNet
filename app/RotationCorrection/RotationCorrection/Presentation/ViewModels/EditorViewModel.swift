//
//  EditorViewModel.swift
//  RotationCorrection
//
//  ViewModel for the image rotation editor view.
//

import Combine
import Photos
import SwiftUI
import UIKit

/// ViewModel for the rotation editor
@MainActor
final class EditorViewModel: ObservableObject {
    // Published state
    @Published var originalImage: UIImage?
    @Published var correctedImage: UIImage?
    @Published var rotationResult: RotationResult?
    @Published var manualAdjustment: Double = 0
    @Published var isProcessing = false
    @Published var isSaving = false
    @Published var errorMessage: String?
    @Published var saveSuccess = false
    
    // Private properties
    private let photo: Photo
    private let fetchPhotosUseCase: FetchPhotosUseCaseProtocol
    private let predictRotationUseCase: PredictRotationUseCaseProtocol
    private let applyCorrectionUseCase: ApplyCorrectionUseCaseProtocol
    private let savePhotoUseCase: SavePhotoUseCaseProtocol
    
    /// Total rotation to apply (auto + manual)
    var totalRotation: Double {
        (rotationResult?.correctionAngle ?? 0) + manualAdjustment
    }
    
    init(
        photo: Photo,
        fetchPhotosUseCase: FetchPhotosUseCaseProtocol,
        predictRotationUseCase: PredictRotationUseCaseProtocol,
        applyCorrectionUseCase: ApplyCorrectionUseCaseProtocol,
        savePhotoUseCase: SavePhotoUseCaseProtocol
    ) {
        self.photo = photo
        self.fetchPhotosUseCase = fetchPhotosUseCase
        self.predictRotationUseCase = predictRotationUseCase
        self.applyCorrectionUseCase = applyCorrectionUseCase
        self.savePhotoUseCase = savePhotoUseCase
    }
    
    /// Analyze the image to detect rotation
    func analyzeImage() async {
        isProcessing = true
        errorMessage = nil
        
        do {
            // Load full resolution image
            originalImage = try await fetchPhotosUseCase.fetchFullImage(for: photo)
            
            // Predict rotation
            if let image = originalImage {
                rotationResult = try await predictRotationUseCase.execute(image: image)
                
                // Automatically apply correction preview
                applyCorrection()
            }
        } catch {
            errorMessage = error.localizedDescription
        }
        
        isProcessing = false
    }
    
    /// Apply auto correction based on prediction
    func applyAutoCorrection() {
        manualAdjustment = 0
        applyCorrection()
    }
    
    /// Reset to original (no correction)
    func resetCorrection() {
        manualAdjustment = -(rotationResult?.correctionAngle ?? 0)
        correctedImage = originalImage
    }
    
    /// Apply current rotation (auto + manual)
    func applyCorrection() {
        guard let original = originalImage else { return }
        
        let rotation = totalRotation
        
        if abs(rotation) < 0.1 {
            correctedImage = original
        } else {
            correctedImage = applyCorrectionUseCase.execute(
                image: original,
                rotationAngle: rotation
            )
        }
    }
    
    /// Update manual adjustment and reapply correction
    func updateManualAdjustment(_ angle: Double) {
        manualAdjustment = angle
        applyCorrection()
    }
    
    /// Rotate by 90 degrees clockwise
    func rotate90Clockwise() {
        manualAdjustment += 90
        if manualAdjustment > 180 {
            manualAdjustment -= 360
        }
        applyCorrection()
    }
    
    /// Rotate by 90 degrees counter-clockwise
    func rotate90CounterClockwise() {
        manualAdjustment -= 90
        if manualAdjustment < -180 {
            manualAdjustment += 360
        }
        applyCorrection()
    }
    
    /// Save the corrected image to the photo library
    func saveToGallery() async {
        guard let imageToSave = correctedImage ?? originalImage else {
            errorMessage = "No image to save"
            return
        }
        
        isSaving = true
        errorMessage = nil
        
        do {
            _ = try await savePhotoUseCase.execute(
                image: imageToSave,
                originalAsset: photo.asset
            )
            saveSuccess = true
        } catch {
            errorMessage = error.localizedDescription
        }
        
        isSaving = false
    }
}
