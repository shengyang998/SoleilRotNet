//
//  RotationRepositoryImpl.swift
//  RotationCorrection
//
//  Implementation of RotationRepositoryProtocol using CoreML.
//

import UIKit

/// Implementation of rotation repository using CoreML
final class RotationRepositoryImpl: RotationRepositoryProtocol {
    private let dataSource: CoreMLDataSource
    
    init(dataSource: CoreMLDataSource) {
        self.dataSource = dataSource
    }
    
    var isModelReady: Bool {
        dataSource.isReady
    }
    
    func predictRotation(from image: UIImage) async throws -> RotationResult {
        let (angle, processingTime) = try await dataSource.predict(image: image)
        
        return RotationResult(
            predictedAngle: angle,
            processingTime: processingTime
        )
    }
}
