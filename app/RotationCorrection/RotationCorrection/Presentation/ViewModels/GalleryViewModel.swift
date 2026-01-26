//
//  GalleryViewModel.swift
//  RotationCorrection
//
//  ViewModel for the photo gallery view.
//

import Combine
import Photos
import SwiftUI
import UIKit

/// ViewModel for managing the photo gallery
@MainActor
final class GalleryViewModel: ObservableObject {
    @Published var photos: [Photo] = []
    @Published var isLoading = false
    @Published var errorMessage: String?
    @Published var thumbnails: [String: UIImage] = [:]
    
    private let fetchPhotosUseCase: FetchPhotosUseCaseProtocol
    private let photoRepository: PhotoRepositoryProtocol
    private let thumbnailSize = CGSize(width: 200, height: 200)
    
    init(
        fetchPhotosUseCase: FetchPhotosUseCaseProtocol,
        photoRepository: PhotoRepositoryProtocol
    ) {
        self.fetchPhotosUseCase = fetchPhotosUseCase
        self.photoRepository = photoRepository
    }
    
    /// Load photos from the library
    func loadPhotos() async {
        isLoading = true
        errorMessage = nil
        
        do {
            photos = try await fetchPhotosUseCase.execute(limit: 100)
            
            // Load thumbnails for visible photos
            await loadThumbnails(for: photos)
        } catch {
            errorMessage = error.localizedDescription
        }
        
        isLoading = false
    }
    
    /// Load thumbnails for a batch of photos
    private func loadThumbnails(for photos: [Photo]) async {
        await withTaskGroup(of: (String, UIImage?).self) { group in
            for photo in photos {
                group.addTask { [weak self] in
                    guard let self = self else { return (photo.id, nil) }
                    let thumbnail = try? await self.photoRepository.loadThumbnail(
                        for: photo.asset,
                        size: self.thumbnailSize
                    )
                    return (photo.id, thumbnail)
                }
            }
            
            for await (id, thumbnail) in group {
                if let thumbnail = thumbnail {
                    thumbnails[id] = thumbnail
                }
            }
        }
    }
    
    /// Get thumbnail for a photo (loading on demand if needed)
    func thumbnail(for photo: Photo) -> UIImage? {
        thumbnails[photo.id]
    }
    
    /// Refresh the photo list
    func refresh() async {
        await loadPhotos()
    }
}
