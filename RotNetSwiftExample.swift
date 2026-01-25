import CoreML
import Vision
import UIKit

/// RotNet predictor for image rotation angle detection
class RotNetPredictor {
    private var model: MLModel?
    
    init() {
        guard let modelURL = Bundle.main.url(forResource: "rotnet_custom_resnet50", withExtension: "mlpackage"),
              let compiledURL = try? MLModel.compileModel(at: modelURL) else {
            print("Failed to find or compile RotNet model")
            return
        }
        
        do {
            self.model = try MLModel(contentsOf: compiledURL)
        } catch {
            print("Failed to load model: \(error)")
        }
    }
    
    /// Predict rotation angle (0-360 degrees)
    func predictRotation(image: UIImage) -> Double? {
        guard let model = self.model,
              let pixelBuffer = image.pixelBuffer(width: 224, height: 224) else {
            return nil
        }
        
        do {
            let input = try MLDictionaryFeatureProvider(dictionary: [
                "input_image": MLFeatureValue(pixelBuffer: pixelBuffer)
            ])
            
            let output = try model.prediction(from: input)
            
            guard let outputFeature = output.featureValue(for: output.featureNames.first ?? ""),
                  let multiArray = outputFeature.multiArrayValue else {
                return nil
            }
            
            // Convert tanh output (-1 to 1) to degrees (0 to 360)
            let tanhOutput = multiArray[0].doubleValue
            return (tanhOutput + 1.0) * 180.0
            
        } catch {
            print("Prediction error: \(error)")
            return nil
        }
    }
}

extension UIImage {
    func pixelBuffer(width: Int, height: Int) -> CVPixelBuffer? {
        let attrs = [
            kCVPixelBufferCGImageCompatibilityKey: kCFBooleanTrue,
            kCVPixelBufferCGBitmapContextCompatibilityKey: kCFBooleanTrue
        ] as CFDictionary
        
        var pixelBuffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(kCFAllocatorDefault, width, height,
                                         kCVPixelFormatType_32ARGB, attrs, &pixelBuffer)
        
        guard status == kCVReturnSuccess, let buffer = pixelBuffer else { return nil }
        
        CVPixelBufferLockBaseAddress(buffer, CVPixelBufferLockFlags(rawValue: 0))
        defer { CVPixelBufferUnlockBaseAddress(buffer, CVPixelBufferLockFlags(rawValue: 0)) }
        
        guard let context = CGContext(
            data: CVPixelBufferGetBaseAddress(buffer),
            width: width, height: height,
            bitsPerComponent: 8,
            bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue
        ) else { return nil }
        
        context.translateBy(x: 0, y: CGFloat(height))
        context.scaleBy(x: 1, y: -1)
        
        UIGraphicsPushContext(context)
        self.draw(in: CGRect(x: 0, y: 0, width: width, height: height))
        UIGraphicsPopContext()
        
        return buffer
    }
}

// Usage:
// let predictor = RotNetPredictor()
// if let angle = predictor.predictRotation(image: myImage) {
//     print("Rotation: \(angle)°")
// }
