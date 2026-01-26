//
//  RotationResult.swift
//  RotationCorrection
//
//  Domain entity representing the result of rotation prediction.
//

import Foundation

/// Result of rotation angle prediction from the CoreML model
struct RotationResult {
    /// Predicted rotation angle in degrees (0-360)
    let predictedAngle: Double
    
    /// Time taken for inference
    let processingTime: TimeInterval
    
    /// The angle needed to correct the rotation (negate predicted)
    var correctionAngle: Double {
        -predictedAngle
    }
    
    /// Rounds to nearest 90-degree quadrant
    var nearestQuadrant: Int {
        let quadrant = Int(round(predictedAngle / 90.0)) % 4
        return quadrant * 90
    }
    
    /// Human-readable description of the rotation
    var rotationDescription: String {
        switch nearestQuadrant {
        case 0:
            return "No rotation needed"
        case 90:
            return "Rotated 90° clockwise"
        case 180:
            return "Upside down"
        case 270:
            return "Rotated 90° counter-clockwise"
        default:
            return "Rotated \(Int(predictedAngle))°"
        }
    }
}
