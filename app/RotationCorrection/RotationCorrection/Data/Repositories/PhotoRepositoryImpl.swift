//
//  PhotoRepositoryImpl.swift
//  RotationCorrection
//
//  Implementation of PhotoRepositoryProtocol using PhotoKit.
//

import Photos
import UIKit

/// Implementation of photo repository using PhotoKit
final class PhotoRepositoryImpl: PhotoRepositoryProtocol {
    private let dataSource: PhotoKitDataSource
    
    init(dataSource: PhotoKitDataSource) {
        self.dataSource = dataSource
    }
    
    func fetchPhotos(limit: Int?) async throws -> [Photo] {
        let assets = await dataSource.fetchAllPhotos(limit: limit)
        
        return assets.map { asset in
            Photo(
                id: asset.localIdentifier,
                asset: asset,
                thumbnail: nil,
                fullImage: nil
            )
        }
    }
    
    func loadFullImage(for asset: PHAsset) async throws -> UIImage {
        try await dataSource.requestFullImage(for: asset)
    }
    
    func loadThumbnail(for asset: PHAsset, size: CGSize) async throws -> UIImage {
        try await dataSource.requestImage(for: asset, targetSize: size)
    }
    
    func saveImage(_ image: UIImage) async throws -> String {
        try await dataSource.saveImage(image)
    }
    
    func requestAuthorization() async -> PHAuthorizationStatus {
        await dataSource.requestAuthorization()
    }
}
