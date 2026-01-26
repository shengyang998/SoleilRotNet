//
//  Photo.swift
//  RotationCorrection
//
//  Domain entity representing a photo from the user's library.
//

import Photos
import UIKit

/// Domain entity representing a photo from the user's library
struct Photo: Identifiable, Equatable {
    let id: String
    let asset: PHAsset
    var thumbnail: UIImage?
    var fullImage: UIImage?
    
    var creationDate: Date? {
        asset.creationDate
    }
    
    var pixelWidth: Int {
        asset.pixelWidth
    }
    
    var pixelHeight: Int {
        asset.pixelHeight
    }
    
    static func == (lhs: Photo, rhs: Photo) -> Bool {
        lhs.id == rhs.id
    }
}
