//
//  PhotoRepositoryProtocol.swift
//  RotationCorrection
//
//  Protocol defining photo library operations.
//

import Photos
import UIKit

/// Protocol for photo library operations
protocol PhotoRepositoryProtocol {
    /// Fetch photos from the library
    /// - Parameter limit: Maximum number of photos to fetch (nil for all)
    /// - Returns: Array of Photo entities
    func fetchPhotos(limit: Int?) async throws -> [Photo]
    
    /// Load full resolution image for a photo asset
    /// - Parameter asset: The PHAsset to load
    /// - Returns: Full resolution UIImage
    func loadFullImage(for asset: PHAsset) async throws -> UIImage
    
    /// Load thumbnail image for a photo asset
    /// - Parameters:
    ///   - asset: The PHAsset to load
    ///   - size: Target thumbnail size
    /// - Returns: Thumbnail UIImage
    func loadThumbnail(for asset: PHAsset, size: CGSize) async throws -> UIImage
    
    /// Save an image to the photo library
    /// - Parameter image: The UIImage to save
    /// - Returns: Local identifier of the saved asset
    func saveImage(_ image: UIImage) async throws -> String
    
    /// Request authorization to access photo library
    /// - Returns: Current authorization status
    func requestAuthorization() async -> PHAuthorizationStatus
}
