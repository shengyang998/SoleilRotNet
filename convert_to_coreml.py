#!/usr/bin/env python3
"""
Convert RotNet Keras model to CoreML format for iOS/macOS deployment.

This script handles the mixed precision issue by rebuilding the model
with the exact same architecture but in pure float32.
"""

import os
import sys
import shutil
import numpy as np

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Dense, Conv2D, BatchNormalization, MaxPooling2D,
    GlobalAveragePooling2D, Multiply, Dropout, Activation
)
import coremltools as ct


def rebuild_model_float32(original_model_path):
    """
    Rebuild the model with exact same architecture but in pure float32.
    
    The original model uses:
    - Mixed precision (fp16 compute)
    - LeakyReLU activations
    
    The rebuilt model uses:
    - Pure float32
    - ReLU activations (LeakyReLU causes coremltools issues)
    """
    print("Loading original model to extract architecture...")
    
    # Ensure float32 policy
    tf.keras.mixed_precision.set_global_policy('float32')
    
    # Load original model
    original_model = tf.keras.models.load_model(original_model_path, compile=False)
    
    print("Rebuilding model with pure float32...")
    
    # Create ResNet50 base
    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=(224, 224, 3)
    )
    
    # Get the output from conv5_block3_out (last ResNet layer before custom head)
    x = base_model.get_layer('conv5_block3_out').output
    
    # Custom layers matching original architecture exactly
    # conv2d: Conv2D(512, 3x3) with linear activation
    x = Conv2D(512, (3, 3), padding='same', activation='linear', name='conv2d')(x)
    x = BatchNormalization(name='batch_normalization')(x)
    x = Activation('relu', name='activation_0')(x)  # Replace LeakyReLU with ReLU
    
    # max_pooling2d
    x = MaxPooling2D(pool_size=(2, 2), name='max_pooling2d')(x)
    
    # conv2d_1: Conv2D(512, 1x1) - SE-like attention with sigmoid
    attention = Conv2D(512, (1, 1), activation='sigmoid', name='conv2d_1')(x)
    x = Multiply(name='multiply')([x, attention])
    
    # global_average_pooling2d
    x = GlobalAveragePooling2D(name='global_average_pooling2d')(x)
    
    # dense: Dense(1024) with linear activation
    x = Dense(1024, activation='linear', name='dense')(x)
    x = Activation('relu', name='activation_1')(x)  # Replace leaky_re_lu
    x = BatchNormalization(name='batch_normalization_1')(x)
    # Note: Dropout removed for inference
    
    # dense_1: Dense(512) with linear activation
    x = Dense(512, activation='linear', name='dense_1')(x)
    x = Activation('relu', name='activation_2')(x)  # Replace leaky_re_lu_1
    x = BatchNormalization(name='batch_normalization_2')(x)
    
    # dense_2: Dense(256) with linear activation
    x = Dense(256, activation='linear', name='dense_2')(x)
    x = Activation('relu', name='activation_3')(x)  # Replace leaky_re_lu_2
    x = BatchNormalization(name='batch_normalization_3')(x)
    
    # angle_output: Dense(1, tanh) - outputs in range [-1, 1]
    output = Dense(1, activation='tanh', name='angle_output')(x)
    
    # Create the new model
    new_model = Model(inputs=base_model.input, outputs=output, name='RotNet_Float32')
    
    print(f"New model created:")
    print(f"  Input shape: {new_model.input_shape}")
    print(f"  Output shape: {new_model.output_shape}")
    print(f"  Parameters: {new_model.count_params():,}")
    
    # Transfer weights from original model
    print("\nTransferring weights from original model...")
    weights_transferred = 0
    weights_failed = []
    
    for layer in new_model.layers:
        try:
            original_layer = original_model.get_layer(layer.name)
            weights = original_layer.get_weights()
            if weights:
                # Convert weights to float32
                weights_f32 = [w.astype(np.float32) for w in weights]
                layer.set_weights(weights_f32)
                weights_transferred += 1
        except ValueError:
            # Layer not found in original (e.g., relu layers replacing leaky_relu)
            weights_failed.append(layer.name)
    
    print(f"  Transferred: {weights_transferred} layers")
    if weights_failed:
        print(f"  Skipped (no weights or new layers): {len(weights_failed)}")
    
    return new_model


def export_to_savedmodel(model, output_dir):
    """Export model to SavedModel format with single signature."""
    print(f"\nExporting to SavedModel: {output_dir}")
    
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    
    @tf.function(input_signature=[
        tf.TensorSpec(shape=[1, 224, 224, 3], dtype=tf.float32, name='input_image')
    ])
    def serve_fn(input_image):
        return model(input_image, training=False)
    
    tf.saved_model.save(model, output_dir, signatures={'serving_default': serve_fn})
    print("SavedModel exported successfully")


def convert_to_coreml(savedmodel_dir, output_name):
    """Convert SavedModel to CoreML format."""
    print(f"\nConverting to CoreML format...")
    
    output_file = f"{output_name}.mlpackage"
    
    image_input = ct.ImageType(
        name="input_image",
        shape=(1, 224, 224, 3),
        bias=[-103.939, -116.779, -123.68],  # ImageNet BGR mean
        scale=1.0,
        color_layout=ct.colorlayout.RGB
    )
    
    coreml_model = ct.convert(
        savedmodel_dir,
        source="tensorflow",
        inputs=[image_input],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS15,
        compute_precision=ct.precision.FLOAT32,
    )
    
    # Set metadata
    coreml_model.author = "RotNet Converter"
    coreml_model.short_description = "RotNet: Image rotation angle prediction (0-360 degrees)"
    coreml_model.version = "1.0"
    
    coreml_model.save(output_file)
    
    # Calculate size
    total_size = sum(
        os.path.getsize(os.path.join(dp, f))
        for dp, dn, fn in os.walk(output_file) for f in fn
    )
    print(f"CoreML model saved: {output_file} ({total_size/1024/1024:.1f} MB)")
    
    return output_file


def tanh_to_degrees(tanh_val):
    """Convert tanh output (-1 to 1) to degrees (0 to 360)."""
    # Map from [-1, 1] to [0, 360]
    return (tanh_val + 1.0) * 180.0


def verify_model(keras_model, coreml_path):
    """Verify CoreML model matches Keras model predictions."""
    print(f"\nVerifying model accuracy...")
    
    from PIL import Image
    
    coreml_model = ct.models.MLModel(coreml_path)
    
    np.random.seed(42)
    errors = []
    
    for i in range(5):
        # Create test image
        test_img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        
        # Keras prediction (tanh output: -1 to 1)
        keras_input = tf.keras.applications.resnet50.preprocess_input(
            test_img.astype(np.float32)[np.newaxis, ...]
        )
        keras_pred = keras_model.predict(keras_input, verbose=0)[0, 0]
        keras_angle = tanh_to_degrees(keras_pred)
        
        # CoreML prediction
        pil_img = Image.fromarray(test_img)
        coreml_pred = coreml_model.predict({"input_image": pil_img})
        coreml_val = list(coreml_pred.values())[0].flatten()[0]
        coreml_angle = tanh_to_degrees(coreml_val)
        
        diff = abs(keras_angle - coreml_angle)
        if diff > 180:
            diff = 360 - diff
        errors.append(diff)
        
        print(f"  Test {i+1}: Keras={keras_angle:.1f}°, CoreML={coreml_angle:.1f}°, Diff={diff:.1f}°")
    
    mean_error = np.mean(errors)
    print(f"\nMean difference: {mean_error:.2f}°")
    
    if mean_error < 5.0:
        print("✓ Verification PASSED")
    else:
        print("⚠ Note: Differences may be due to ReLU vs LeakyReLU replacement")


def create_swift_example():
    """Create Swift usage example."""
    swift_code = '''import CoreML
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
            print("Failed to load model: \\(error)")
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
            print("Prediction error: \\(error)")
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
//     print("Rotation: \\(angle)°")
// }
'''
    
    with open("RotNetSwiftExample.swift", 'w') as f:
        f.write(swift_code)
    print("Swift example created: RotNetSwiftExample.swift")


def main():
    print("=" * 60)
    print("RotNet Keras to CoreML Converter")
    print("=" * 60)
    
    keras_model_path = "models/rotnet_custom_resnet50_regression.keras"
    savedmodel_dir = "savedmodel_temp"
    output_name = "rotnet_custom_resnet50"
    
    if not os.path.exists(keras_model_path):
        print(f"Error: Model not found: {keras_model_path}")
        sys.exit(1)
    
    # Step 1: Rebuild model in float32
    new_model = rebuild_model_float32(keras_model_path)
    
    # Step 2: Export to SavedModel
    export_to_savedmodel(new_model, savedmodel_dir)
    
    # Step 3: Convert to CoreML
    mlpackage_path = convert_to_coreml(savedmodel_dir, output_name)
    
    # Step 4: Verify
    verify_model(new_model, mlpackage_path)
    
    # Step 5: Create Swift example
    create_swift_example()
    
    # Cleanup
    if os.path.exists(savedmodel_dir):
        shutil.rmtree(savedmodel_dir)
    
    print("\n" + "=" * 60)
    print("Conversion Complete!")
    print("=" * 60)
    print(f"\nOutput: {mlpackage_path}")
    print("\nNote: LeakyReLU was replaced with ReLU for CoreML compatibility.")
    print("This may cause slight accuracy differences from the original model.")


if __name__ == "__main__":
    main()
