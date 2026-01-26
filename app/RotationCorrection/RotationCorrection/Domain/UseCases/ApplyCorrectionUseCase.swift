//
//  ApplyCorrectionUseCase.swift
//  RotationCorrection
//
//  Use case for applying rotation correction to an image.
//

import UIKit

/// Protocol for applying rotation correction use case
protocol ApplyCorrectionUseCaseProtocol {
    /// Apply rotation correction to an image
    /// - Parameters:
    ///   - image: The original image
    ///   - rotationAngle: Angle to rotate in degrees (positive = clockwise)
    /// - Returns: Rotated image
    func execute(image: UIImage, rotationAngle: Double) -> UIImage
}

/// Implementation of apply correction use case
final class ApplyCorrectionUseCase: ApplyCorrectionUseCaseProtocol {
    func execute(image: UIImage, rotationAngle: Double) -> UIImage {
        // Handle zero rotation
        guard abs(rotationAngle) > 0.1 else {
            return image
        }
        
        return image.rotated(by: rotationAngle)
    }
}
