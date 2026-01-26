//
//  FetchPhotosUseCase.swift
//  RotationCorrection
//
//  Use case for fetching photos from the library.
//

import Photos
import UIKit

/// Protocol for fetching photos use case
protocol FetchPhotosUseCaseProtocol {
    /// Fetch photos from the library
    func execute(limit: Int?) async throws -> [Photo]
    
    /// Fetch full resolution image for a photo
    func fetchFullImage(for photo: Photo) async throws -> UIImage
}

/// Implementation of fetch photos use case
final class FetchPhotosUseCase: FetchPhotosUseCaseProtocol {
    private let repository: PhotoRepositoryProtocol
    
    init(repository: PhotoRepositoryProtocol) {
        self.repository = repository
    }
    
    func execute(limit: Int? = nil) async throws -> [Photo] {
        // Check authorization first
        let status = await repository.requestAuthorization()
        
        guard status == .authorized || status == .limited else {
            throw RotationError.photoLibraryAccessDenied
        }
        
        return try await repository.fetchPhotos(limit: limit)
    }
    
    func fetchFullImage(for photo: Photo) async throws -> UIImage {
        try await repository.loadFullImage(for: photo.asset)
    }
}
