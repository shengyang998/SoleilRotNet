//
//  PhotoKitDataSource.swift
//  RotationCorrection
//
//  Data source for accessing photos via PhotoKit.
//

import Photos
import UIKit

/// Data source for PhotoKit operations
final class PhotoKitDataSource {
    private let imageManager = PHCachingImageManager()
    
    /// Request authorization to access photo library
    func requestAuthorization() async -> PHAuthorizationStatus {
        await PHPhotoLibrary.requestAuthorization(for: .readWrite)
    }
    
    /// Fetch all photo assets from library
    /// - Parameter limit: Maximum number of photos to fetch
    /// - Returns: Array of PHAsset
    func fetchAllPhotos(limit: Int?) async -> [PHAsset] {
        let fetchOptions = PHFetchOptions()
        fetchOptions.sortDescriptors = [NSSortDescriptor(key: "creationDate", ascending: false)]
        
        if let limit = limit {
            fetchOptions.fetchLimit = limit
        }
        
        let fetchResult = PHAsset.fetchAssets(with: .image, options: fetchOptions)
        
        var assets: [PHAsset] = []
        fetchResult.enumerateObjects { asset, _, _ in
            assets.append(asset)
        }
        
        return assets
    }
    
    /// Request image for a photo asset
    /// - Parameters:
    ///   - asset: The PHAsset to load
    ///   - targetSize: Target size for the image
    ///   - contentMode: Content mode for scaling
    ///   - options: Request options
    /// - Returns: UIImage
    func requestImage(
        for asset: PHAsset,
        targetSize: CGSize,
        contentMode: PHImageContentMode = .aspectFill,
        options: PHImageRequestOptions? = nil
    ) async throws -> UIImage {
        try await withCheckedThrowingContinuation { continuation in
            let requestOptions = options ?? {
                let opts = PHImageRequestOptions()
                opts.isSynchronous = false
                opts.deliveryMode = .highQualityFormat
                opts.isNetworkAccessAllowed = true
                return opts
            }()
            
            imageManager.requestImage(
                for: asset,
                targetSize: targetSize,
                contentMode: contentMode,
                options: requestOptions
            ) { image, info in
                if let error = info?[PHImageErrorKey] as? Error {
                    continuation.resume(throwing: error)
                    return
                }
                
                // Check if this is a degraded image (low quality placeholder)
                let isDegraded = (info?[PHImageResultIsDegradedKey] as? Bool) ?? false
                if isDegraded {
                    // Wait for high quality version
                    return
                }
                
                if let image = image {
                    continuation.resume(returning: image)
                } else {
                    continuation.resume(throwing: RotationError.photoNotFound)
                }
            }
        }
    }
    
    /// Request full-size image for a photo asset
    /// - Parameter asset: The PHAsset to load
    /// - Returns: Full resolution UIImage
    func requestFullImage(for asset: PHAsset) async throws -> UIImage {
        let targetSize = CGSize(width: asset.pixelWidth, height: asset.pixelHeight)
        
        let options = PHImageRequestOptions()
        options.isSynchronous = false
        options.deliveryMode = .highQualityFormat
        options.isNetworkAccessAllowed = true
        options.resizeMode = .exact
        
        return try await requestImage(
            for: asset,
            targetSize: targetSize,
            contentMode: .aspectFit,
            options: options
        )
    }
    
    /// Save an image to the photo library
    /// - Parameter image: The UIImage to save
    /// - Returns: Local identifier of the saved asset
    func saveImage(_ image: UIImage) async throws -> String {
        var localIdentifier: String?
        
        try await PHPhotoLibrary.shared().performChanges {
            let request = PHAssetChangeRequest.creationRequestForAsset(from: image)
            localIdentifier = request.placeholderForCreatedAsset?.localIdentifier
        }
        
        guard let identifier = localIdentifier else {
            throw RotationError.saveFailed("Failed to get identifier for saved photo")
        }
        
        return identifier
    }
}
