//
//  SavePhotoUseCase.swift
//  RotationCorrection
//
//  Use case for saving corrected photos to the library.
//

import Photos
import UIKit

/// Protocol for save photo use case
protocol SavePhotoUseCaseProtocol {
    /// Save a corrected image to the photo library
    /// - Parameters:
    ///   - image: The corrected image to save
    ///   - originalAsset: Optional reference to original asset (for metadata)
    /// - Returns: Local identifier of saved photo
    func execute(image: UIImage, originalAsset: PHAsset?) async throws -> String
}

/// Implementation of save photo use case
final class SavePhotoUseCase: SavePhotoUseCaseProtocol {
    private let repository: PhotoRepositoryProtocol
    
    init(repository: PhotoRepositoryProtocol) {
        self.repository = repository
    }
    
    func execute(image: UIImage, originalAsset: PHAsset?) async throws -> String {
        // Ensure we have write access
        let status = await repository.requestAuthorization()
        
        guard status == .authorized || status == .limited else {
            throw RotationError.photoLibraryAccessDenied
        }
        
        return try await repository.saveImage(image)
    }
}
