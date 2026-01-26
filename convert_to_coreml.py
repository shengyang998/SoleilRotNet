#!/usr/bin/env python3
"""
Convert RotNet Keras model to CoreML format for iOS/macOS deployment.

This script converts the trained RotNet model (with sin/cos output) to CoreML.

Model output:
- (sin θ, cos θ) unit vector
- iOS side converts to degrees: atan2(sin, cos) * 180 / π
- To get [0, 360] range: add 360 if negative

Usage:
    python convert_to_coreml.py [--model PATH] [--output NAME] [--backbone TYPE]
"""

import os
import sys
import shutil
import argparse
import numpy as np

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import (
    Dense, Input, GlobalAveragePooling2D, BatchNormalization,
    Dropout, Conv2D, Multiply, Activation, Layer
)
import coremltools as ct


class L2Normalize(Layer):
    """Custom L2 normalization layer."""
    
    def __init__(self, **kwargs):
        super(L2Normalize, self).__init__(**kwargs)
    
    def call(self, inputs):
        return tf.math.l2_normalize(inputs, axis=-1)
    
    def get_config(self):
        return super(L2Normalize, self).get_config()


def rebuild_model_float32(original_model_path, backbone='efficientnet'):
    """
    Rebuild model with pure float32 for CoreML conversion.
    
    CoreML doesn't handle mixed precision well, so we rebuild
    the model architecture and transfer weights.
    """
    print("=" * 60)
    print("Step 1: Rebuilding model in float32")
    print("=" * 60)
    
    # Ensure float32 policy
    tf.keras.mixed_precision.set_global_policy('float32')
    
    # Load original model with custom objects
    custom_objects = {'L2Normalize': L2Normalize}
    
    # Try loading the model
    print(f"Loading original model: {original_model_path}")
    try:
        original_model = load_model(original_model_path, custom_objects=custom_objects, compile=False)
        print("Model loaded successfully")
    except Exception as e:
        print(f"Error loading model: {e}")
        raise
    
    # Get backbone
    print(f"\nRebuilding with backbone: {backbone}")
    
    inputs = Input(shape=(224, 224, 3), name='input_image')
    
    if backbone == 'efficientnet':
        from tensorflow.keras.applications import EfficientNetB0
        base_model = EfficientNetB0(weights='imagenet', include_top=False, input_tensor=inputs)
    elif backbone == 'mobilenet':
        from tensorflow.keras.applications import MobileNetV3Small
        base_model = MobileNetV3Small(weights='imagenet', include_top=False, input_tensor=inputs)
    else:
        from tensorflow.keras.applications import ResNet50
        base_model = ResNet50(weights='imagenet', include_top=False, input_tensor=inputs)
    
    x = base_model.output
    
    # Simplified attention for CoreML compatibility
    # Using squeeze-excitation instead of coordinate attention
    channels = x.shape[-1]
    se = GlobalAveragePooling2D(keepdims=True)(x)
    se = Conv2D(channels // 16, 1, activation='relu', name='se_reduce')(se)
    se = Conv2D(channels, 1, activation='sigmoid', name='se_expand')(se)
    x = Multiply(name='se_multiply')([x, se])
    
    # Global pooling
    x = GlobalAveragePooling2D(name='global_pool')(x)
    
    # Dense layers (no dropout for inference)
    x = Dense(512, activation='relu', name='fc1')(x)
    x = BatchNormalization(name='bn1')(x)
    
    x = Dense(256, activation='relu', name='fc2')(x)
    x = BatchNormalization(name='bn2')(x)
    
    # Output: sin and cos components with L2 normalization
    angle_raw = Dense(2, activation='linear', name='angle_raw')(x)
    angle_output = L2Normalize(name='angle_output')(angle_raw)
    
    new_model = Model(inputs=inputs, outputs=angle_output, name='RotNet_CoreML')
    
    print(f"\nNew model created:")
    print(f"  Input shape: {new_model.input_shape}")
    print(f"  Output shape: {new_model.output_shape}")
    print(f"  Parameters: {new_model.count_params():,}")
    
    # Transfer weights from original model
    print("\nTransferring weights...")
    weights_transferred = 0
    weights_skipped = []
    
    for layer in new_model.layers:
        try:
            original_layer = original_model.get_layer(layer.name)
            weights = original_layer.get_weights()
            if weights:
                weights_f32 = [w.astype(np.float32) for w in weights]
                layer.set_weights(weights_f32)
                weights_transferred += 1
        except ValueError:
            weights_skipped.append(layer.name)
    
    print(f"  Transferred: {weights_transferred} layers")
    print(f"  Skipped: {len(weights_skipped)} layers (backbone or new layers)")
    
    return new_model


def export_to_savedmodel(model, output_dir):
    """Export model to SavedModel format with proper signature."""
    print("\n" + "=" * 60)
    print("Step 2: Exporting to SavedModel")
    print("=" * 60)
    
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    
    @tf.function(input_signature=[
        tf.TensorSpec(shape=[1, 224, 224, 3], dtype=tf.float32, name='input_image')
    ])
    def serve_fn(input_image):
        return {'angle_output': model(input_image, training=False)}
    
    tf.saved_model.save(model, output_dir, signatures={'serving_default': serve_fn})
    print(f"Saved to: {output_dir}")


def convert_to_coreml(savedmodel_dir, output_name, backbone='efficientnet'):
    """Convert SavedModel to CoreML format."""
    print("\n" + "=" * 60)
    print("Step 3: Converting to CoreML")
    print("=" * 60)
    
    output_file = f"{output_name}.mlpackage"
    
    # Determine preprocessing based on backbone
    if backbone == 'efficientnet':
        # EfficientNet uses torch preprocessing: normalize by ImageNet stats
        # mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        # Converted to [-127.5, 127.5] scale:
        bias = [-0.485 * 255, -0.456 * 255, -0.406 * 255]
        scale = 1.0 / (0.229 * 255)
    elif backbone == 'mobilenet':
        # MobileNet uses tf preprocessing: [-1, 1]
        bias = [-1.0, -1.0, -1.0]
        scale = 2.0 / 255.0
    else:
        # ResNet uses caffe preprocessing: subtract ImageNet mean
        bias = [-103.939, -116.779, -123.68]  # BGR order
        scale = 1.0
    
    image_input = ct.ImageType(
        name="input_image",
        shape=(1, 224, 224, 3),
        bias=bias,
        scale=scale,
        color_layout=ct.colorlayout.RGB
    )
    
    print(f"Using preprocessing for {backbone}:")
    print(f"  Bias: {bias}")
    print(f"  Scale: {scale}")
    
    coreml_model = ct.convert(
        savedmodel_dir,
        source="tensorflow",
        inputs=[image_input],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS15,
        compute_precision=ct.precision.FLOAT32,
    )
    
    # Set metadata
    coreml_model.author = "RotNet Project"
    coreml_model.short_description = (
        "RotNet: Image rotation angle prediction. "
        "Output is (sin θ, cos θ) unit vector. "
        "Convert to degrees: atan2(sin, cos) * 180 / π"
    )
    coreml_model.version = "2.0"
    
    # Add output description
    spec = coreml_model.get_spec()
    output = spec.description.output[0]
    output.shortDescription = "Unit vector [sin(θ), cos(θ)] representing rotation angle"
    coreml_model = ct.models.MLModel(spec)
    
    coreml_model.save(output_file)
    
    # Calculate size
    total_size = sum(
        os.path.getsize(os.path.join(dp, f))
        for dp, dn, fn in os.walk(output_file) for f in fn
    )
    print(f"\nCoreML model saved: {output_file}")
    print(f"Size: {total_size/1024/1024:.1f} MB")
    
    return output_file


def sincos_to_degrees(sin_val, cos_val):
    """Convert sin/cos values to degrees [0, 360)."""
    angle = np.degrees(np.arctan2(sin_val, cos_val))
    if angle < 0:
        angle += 360
    return angle


def verify_model(keras_model, coreml_path, backbone='efficientnet'):
    """Verify CoreML model matches Keras model predictions."""
    print("\n" + "=" * 60)
    print("Step 4: Verifying model accuracy")
    print("=" * 60)
    
    from PIL import Image
    
    # Get preprocessing function
    if backbone == 'efficientnet':
        from tensorflow.keras.applications.efficientnet import preprocess_input
    elif backbone == 'mobilenet':
        from tensorflow.keras.applications.mobilenet_v3 import preprocess_input
    else:
        from tensorflow.keras.applications.resnet50 import preprocess_input
    
    coreml_model = ct.models.MLModel(coreml_path)
    
    np.random.seed(42)
    errors = []
    
    print("\nTest results:")
    for i in range(5):
        # Create test image
        test_img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        
        # Keras prediction
        keras_input = preprocess_input(test_img.astype(np.float32)[np.newaxis, ...])
        keras_pred = keras_model.predict(keras_input, verbose=0)[0]
        keras_angle = sincos_to_degrees(keras_pred[0], keras_pred[1])
        
        # CoreML prediction
        pil_img = Image.fromarray(test_img)
        coreml_pred = coreml_model.predict({"input_image": pil_img})
        coreml_out = list(coreml_pred.values())[0].flatten()
        coreml_angle = sincos_to_degrees(coreml_out[0], coreml_out[1])
        
        # Calculate angular difference
        diff = abs(keras_angle - coreml_angle)
        if diff > 180:
            diff = 360 - diff
        errors.append(diff)
        
        print(f"  Test {i+1}: Keras={keras_angle:.1f}°, CoreML={coreml_angle:.1f}°, Diff={diff:.2f}°")
    
    mean_error = np.mean(errors)
    max_error = np.max(errors)
    
    print(f"\nMean difference: {mean_error:.2f}°")
    print(f"Max difference: {max_error:.2f}°")
    
    if mean_error < 5.0:
        print("✓ Verification PASSED")
        return True
    else:
        print("⚠ Warning: Large differences detected")
        print("  This may be due to preprocessing differences.")
        return False


def create_swift_example():
    """Create Swift usage example for iOS integration."""
    swift_code = '''import CoreML
import Vision
import UIKit

/// RotNet predictor for image rotation angle detection
/// 
/// Usage:
/// ```swift
/// let predictor = RotNetPredictor()
/// if let angle = try? await predictor.predictRotation(image: myImage) {
///     print("Rotation: \\(angle)°")
/// }
/// ```
class RotNetPredictor {
    private var model: MLModel?
    
    init() {
        loadModel()
    }
    
    private func loadModel() {
        guard let modelURL = Bundle.main.url(forResource: "rotnet_custom", withExtension: "mlpackage"),
              let compiledURL = try? MLModel.compileModel(at: modelURL) else {
            print("Failed to find or compile RotNet model")
            return
        }
        
        do {
            let config = MLModelConfiguration()
            config.computeUnits = .cpuAndNeuralEngine
            self.model = try MLModel(contentsOf: compiledURL, configuration: config)
        } catch {
            print("Failed to load model: \\(error)")
        }
    }
    
    /// Predict rotation angle from image
    /// - Parameter image: Input UIImage
    /// - Returns: Rotation angle in degrees [0, 360), or nil on error
    func predictRotation(image: UIImage) async throws -> Double {
        guard let model = self.model,
              let pixelBuffer = image.pixelBuffer(width: 224, height: 224) else {
            throw RotNetError.modelNotLoaded
        }
        
        let input = try MLDictionaryFeatureProvider(dictionary: [
            "input_image": MLFeatureValue(pixelBuffer: pixelBuffer)
        ])
        
        let output = try await model.prediction(from: input)
        
        guard let outputFeature = output.featureValue(for: "angle_output"),
              let multiArray = outputFeature.multiArrayValue,
              multiArray.count >= 2 else {
            throw RotNetError.invalidOutput
        }
        
        // Get sin and cos values
        let sinVal = multiArray[0].doubleValue
        let cosVal = multiArray[1].doubleValue
        
        // Convert to degrees using atan2
        var angleDegrees = atan2(sinVal, cosVal) * 180.0 / .pi
        
        // Convert from [-180, 180] to [0, 360)
        if angleDegrees < 0 {
            angleDegrees += 360.0
        }
        
        return angleDegrees
    }
    
    /// Synchronous prediction (for compatibility)
    func predictRotationSync(image: UIImage) -> Double? {
        guard let model = self.model,
              let pixelBuffer = image.pixelBuffer(width: 224, height: 224) else {
            return nil
        }
        
        do {
            let input = try MLDictionaryFeatureProvider(dictionary: [
                "input_image": MLFeatureValue(pixelBuffer: pixelBuffer)
            ])
            
            let output = try model.prediction(from: input)
            
            guard let outputFeature = output.featureValue(for: "angle_output"),
                  let multiArray = outputFeature.multiArrayValue,
                  multiArray.count >= 2 else {
                return nil
            }
            
            let sinVal = multiArray[0].doubleValue
            let cosVal = multiArray[1].doubleValue
            
            var angleDegrees = atan2(sinVal, cosVal) * 180.0 / .pi
            if angleDegrees < 0 {
                angleDegrees += 360.0
            }
            
            return angleDegrees
        } catch {
            print("Prediction error: \\(error)")
            return nil
        }
    }
}

enum RotNetError: Error {
    case modelNotLoaded
    case invalidOutput
    case imageProcessingFailed
}

extension UIImage {
    func pixelBuffer(width: Int, height: Int) -> CVPixelBuffer? {
        let attrs = [
            kCVPixelBufferCGImageCompatibilityKey: kCFBooleanTrue,
            kCVPixelBufferCGBitmapContextCompatibilityKey: kCFBooleanTrue
        ] as CFDictionary
        
        var pixelBuffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            width, height,
            kCVPixelFormatType_32ARGB,
            attrs,
            &pixelBuffer
        )
        
        guard status == kCVReturnSuccess, let buffer = pixelBuffer else { 
            return nil 
        }
        
        CVPixelBufferLockBaseAddress(buffer, CVPixelBufferLockFlags(rawValue: 0))
        defer { 
            CVPixelBufferUnlockBaseAddress(buffer, CVPixelBufferLockFlags(rawValue: 0)) 
        }
        
        guard let context = CGContext(
            data: CVPixelBufferGetBaseAddress(buffer),
            width: width, 
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue
        ) else { 
            return nil 
        }
        
        context.translateBy(x: 0, y: CGFloat(height))
        context.scaleBy(x: 1, y: -1)
        
        UIGraphicsPushContext(context)
        self.draw(in: CGRect(x: 0, y: 0, width: width, height: height))
        UIGraphicsPopContext()
        
        return buffer
    }
}
'''
    
    with open("RotNetSwiftExample.swift", 'w') as f:
        f.write(swift_code)
    print("\nSwift example created: RotNetSwiftExample.swift")


def main():
    parser = argparse.ArgumentParser(description='Convert RotNet to CoreML')
    parser.add_argument('--model', default='models/rotnet_custom.keras',
                        help='Path to Keras model')
    parser.add_argument('--output', default='rotnet_custom',
                        help='Output CoreML model name (without extension)')
    parser.add_argument('--backbone', default='efficientnet',
                        choices=['efficientnet', 'mobilenet', 'resnet50'],
                        help='Backbone architecture')
    args = parser.parse_args()
    
    print("=" * 60)
    print("RotNet Keras to CoreML Converter")
    print("=" * 60)
    print(f"\nInput: {args.model}")
    print(f"Output: {args.output}.mlpackage")
    print(f"Backbone: {args.backbone}")
    
    if not os.path.exists(args.model):
        print(f"\nError: Model not found: {args.model}")
        print("Please train a model first using train/train_custom.py")
        sys.exit(1)
    
    savedmodel_dir = "savedmodel_temp"
    
    try:
        # Step 1: Rebuild model in float32
        new_model = rebuild_model_float32(args.model, args.backbone)
        
        # Step 2: Export to SavedModel
        export_to_savedmodel(new_model, savedmodel_dir)
        
        # Step 3: Convert to CoreML
        mlpackage_path = convert_to_coreml(savedmodel_dir, args.output, args.backbone)
        
        # Step 4: Verify
        verify_model(new_model, mlpackage_path, args.backbone)
        
        # Step 5: Create Swift example
        create_swift_example()
        
    finally:
        # Cleanup
        if os.path.exists(savedmodel_dir):
            shutil.rmtree(savedmodel_dir)
    
    print("\n" + "=" * 60)
    print("Conversion Complete!")
    print("=" * 60)
    print(f"\nOutput files:")
    print(f"  - {args.output}.mlpackage (CoreML model)")
    print(f"  - RotNetSwiftExample.swift (iOS integration example)")
    print(f"\nModel output format:")
    print(f"  - [sin(θ), cos(θ)] unit vector")
    print(f"  - Convert to degrees: atan2(sin, cos) * 180 / π")
    print(f"  - For [0, 360) range: add 360 if negative")


if __name__ == "__main__":
    main()
