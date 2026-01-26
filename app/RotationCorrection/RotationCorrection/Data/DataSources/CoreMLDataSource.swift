//
//  CoreMLDataSource.swift
//  RotationCorrection
//
//  Data source for CoreML rotation prediction.
//

import CoreML
import UIKit

/// Data source for CoreML model operations
final class CoreMLDataSource {
    private var model: MLModel?
    private let modelInputSize = CGSize(width: 224, height: 224)
    
    /// Whether the model is loaded and ready
    var isReady: Bool {
        model != nil
    }
    
    init() {
        loadModel()
    }
    
    /// Load the CoreML model
    private func loadModel() {
        // Try to load compiled model first
        guard let modelURL = Bundle.main.url(forResource: "rotnet_custom_resnet50", withExtension: "mlmodelc") ??
              Bundle.main.url(forResource: "rotnet_custom_resnet50", withExtension: "mlpackage") else {
            print("CoreMLDataSource: Model file not found in bundle")
            return
        }
        
        do {
            let config = MLModelConfiguration()
            config.computeUnits = .all // Use Neural Engine when available
            
            if modelURL.pathExtension == "mlmodelc" {
                self.model = try MLModel(contentsOf: modelURL, configuration: config)
            } else {
                // Compile mlpackage at runtime (slower first load)
                let compiledURL = try MLModel.compileModel(at: modelURL)
                self.model = try MLModel(contentsOf: compiledURL, configuration: config)
            }
            
            print("CoreMLDataSource: Model loaded successfully")
        } catch {
            print("CoreMLDataSource: Failed to load model - \(error)")
        }
    }
    
    /// Predict rotation angle for an image
    /// - Parameter image: The UIImage to analyze
    /// - Returns: Tuple of (angle in degrees, processing time)
    func predict(image: UIImage) async throws -> (angle: Double, processingTime: TimeInterval) {
        guard let model = model else {
            throw RotationError.modelNotLoaded
        }
        
        guard let pixelBuffer = image.pixelBuffer(
            width: Int(modelInputSize.width),
            height: Int(modelInputSize.height)
        ) else {
            throw RotationError.imageConversionFailed
        }
        
        let startTime = CFAbsoluteTimeGetCurrent()
        
        do {
            let input = try MLDictionaryFeatureProvider(dictionary: [
                "input_image": MLFeatureValue(pixelBuffer: pixelBuffer)
            ])
            
            let output = try await model.prediction(from: input)
            
            guard let outputName = output.featureNames.first,
                  let outputFeature = output.featureValue(for: outputName),
                  let multiArray = outputFeature.multiArrayValue else {
                throw RotationError.predictionFailed("Invalid model output")
            }
            
            let processingTime = CFAbsoluteTimeGetCurrent() - startTime
            
            // Convert tanh output (-1 to 1) to degrees (0 to 360)
            let tanhOutput = multiArray[0].doubleValue
            let angleDegrees = (tanhOutput + 1.0) * 180.0
            
            return (angleDegrees, processingTime)
            
        } catch let error as RotationError {
            throw error
        } catch {
            throw RotationError.predictionFailed(error.localizedDescription)
        }
    }
}
