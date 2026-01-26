//
//  RotationRepositoryProtocol.swift
//  RotationCorrection
//
//  Protocol defining rotation prediction operations.
//

import UIKit

/// Protocol for rotation prediction operations using CoreML
protocol RotationRepositoryProtocol {
    /// Whether the ML model is loaded and ready
    var isModelReady: Bool { get }
    
    /// Predict rotation angle for an image
    /// - Parameter image: The UIImage to analyze
    /// - Returns: RotationResult containing predicted angle and timing
    func predictRotation(from image: UIImage) async throws -> RotationResult
}
