//
//  PredictRotationUseCase.swift
//  RotationCorrection
//
//  Use case for predicting image rotation using CoreML.
//

import UIKit

/// Protocol for rotation prediction use case
protocol PredictRotationUseCaseProtocol {
    /// Predict rotation angle for an image
    func execute(image: UIImage) async throws -> RotationResult
}

/// Implementation of rotation prediction use case
final class PredictRotationUseCase: PredictRotationUseCaseProtocol {
    private let repository: RotationRepositoryProtocol
    
    init(repository: RotationRepositoryProtocol) {
        self.repository = repository
    }
    
    func execute(image: UIImage) async throws -> RotationResult {
        guard repository.isModelReady else {
            throw RotationError.modelNotLoaded
        }
        
        return try await repository.predictRotation(from: image)
    }
}
