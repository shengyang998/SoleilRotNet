//
//  UIImage+Rotation.swift
//  RotationCorrection
//
//  Extension for rotating UIImage by degrees.
//

import UIKit

extension UIImage {
    /// Rotate image by specified degrees
    /// - Parameter degrees: Rotation angle in degrees (positive = clockwise)
    /// - Returns: Rotated image
    func rotated(by degrees: Double) -> UIImage {
        let radians = CGFloat(degrees * .pi / 180)
        
        // Calculate bounding box for rotated image
        var newSize = CGRect(origin: .zero, size: size)
            .applying(CGAffineTransform(rotationAngle: radians))
            .integral
            .size
        
        // Ensure positive dimensions
        newSize.width = abs(newSize.width)
        newSize.height = abs(newSize.height)
        
        // Create drawing context
        UIGraphicsBeginImageContextWithOptions(newSize, false, scale)
        defer { UIGraphicsEndImageContext() }
        
        guard let context = UIGraphicsGetCurrentContext() else {
            return self
        }
        
        // Move origin to center, rotate, then draw
        context.translateBy(x: newSize.width / 2, y: newSize.height / 2)
        context.rotate(by: radians)
        
        draw(in: CGRect(
            x: -size.width / 2,
            y: -size.height / 2,
            width: size.width,
            height: size.height
        ))
        
        return UIGraphicsGetImageFromCurrentImageContext() ?? self
    }
    
    /// Rotate image to nearest 90-degree angle
    /// - Parameter quadrant: Rotation in 90-degree increments (0, 90, 180, 270)
    /// - Returns: Rotated image
    func rotatedToQuadrant(_ quadrant: Int) -> UIImage {
        let normalizedQuadrant = ((quadrant % 360) + 360) % 360
        
        guard normalizedQuadrant != 0 else {
            return self
        }
        
        guard let cgImage = cgImage else {
            return self
        }
        
        let orientation: UIImage.Orientation
        switch normalizedQuadrant {
        case 90:
            orientation = .right
        case 180:
            orientation = .down
        case 270:
            orientation = .left
        default:
            return rotated(by: Double(normalizedQuadrant))
        }
        
        return UIImage(cgImage: cgImage, scale: scale, orientation: orientation)
    }
}
