#!/usr/bin/env python3
"""
RotNet Model Validation Script

This script validates a trained RotNet model by:
1. Loading test images and applying known rotations
2. Predicting rotation angles
3. Calculating accuracy metrics
4. Generating visualization

Usage:
    python validate_model.py [--model PATH] [--images DIR] [--num-samples N]
"""

import os
import sys
import random
import argparse
import numpy as np
import cv2
import time
import matplotlib.pyplot as plt
from glob import glob

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Layer


class L2Normalize(Layer):
    """Custom L2 normalization layer."""
    
    def __init__(self, **kwargs):
        super(L2Normalize, self).__init__(**kwargs)
    
    def call(self, inputs):
        return tf.math.l2_normalize(inputs, axis=-1)
    
    def get_config(self):
        return super(L2Normalize, self).get_config()


def sincos_to_degrees(sin_val, cos_val):
    """Convert sin/cos to degrees [0, 360)."""
    angle = np.degrees(np.arctan2(sin_val, cos_val))
    if angle < 0:
        angle += 360
    return angle


def load_rotnet_model(model_path):
    """Load RotNet model with custom objects."""
    custom_objects = {
        'L2Normalize': L2Normalize,
        'cosine_similarity_loss': lambda y_true, y_pred: tf.reduce_mean(
            1.0 - tf.reduce_sum(
                tf.math.l2_normalize(y_true, axis=-1) * 
                tf.math.l2_normalize(y_pred, axis=-1), 
                axis=-1
            )
        ),
        'angle_error_metric': lambda y_true, y_pred: tf.constant(0.0)  # Placeholder
    }
    
    try:
        model = load_model(model_path, custom_objects=custom_objects, compile=False)
        print(f"Model loaded: {model_path}")
        print(f"  Input shape: {model.input_shape}")
        print(f"  Output shape: {model.output_shape}")
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        raise


def get_preprocess_func(backbone='efficientnet'):
    """Get preprocessing function for the backbone."""
    if backbone == 'efficientnet':
        from tensorflow.keras.applications.efficientnet import preprocess_input
    elif backbone == 'mobilenet':
        from tensorflow.keras.applications.mobilenet_v3 import preprocess_input
    else:
        from tensorflow.keras.applications.resnet50 import preprocess_input
    return preprocess_input


def create_test_data(image_paths, test_angles=None, target_size=(224, 224)):
    """
    Create test data with known rotation angles.
    
    Args:
        image_paths: List of image file paths
        test_angles: List of angles to test (default: [0, 45, 90, 135, 180, 225, 270, 315])
        target_size: Target image size
    
    Returns:
        List of test samples with image, true angle, and metadata
    """
    if test_angles is None:
        test_angles = [0, 45, 90, 135, 180, 225, 270, 315]
    
    test_data = []
    
    for image_path in image_paths:
        # Read original image
        original = cv2.imread(image_path)
        if original is None:
            print(f"Warning: Could not read {image_path}")
            continue
        
        original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
        
        for angle in test_angles:
            # Rotate image
            if angle == 0:
                rotated = original.copy()
            else:
                center = (original.shape[1] // 2, original.shape[0] // 2)
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                rotated = cv2.warpAffine(
                    original, M, 
                    (original.shape[1], original.shape[0]),
                    borderMode=cv2.BORDER_REPLICATE
                )
            
            # Resize
            rotated = cv2.resize(rotated, target_size)
            
            # Calculate sin/cos for ground truth
            angle_rad = np.radians(angle)
            sin_val = np.sin(angle_rad)
            cos_val = np.cos(angle_rad)
            
            test_data.append({
                'image': rotated.astype(np.float32),
                'true_angle': angle,
                'true_sincos': np.array([sin_val, cos_val]),
                'original_path': image_path
            })
    
    return test_data


def evaluate_model(model, test_data, preprocess_func):
    """
    Evaluate model on test data.
    
    Returns:
        Dictionary with evaluation results
    """
    print("\n" + "=" * 60)
    print("Evaluating Model")
    print("=" * 60)
    
    # Prepare batch
    images = np.array([d['image'] for d in test_data])
    true_angles = np.array([d['true_angle'] for d in test_data])
    
    # Preprocess
    images_processed = preprocess_func(images.copy())
    
    # Predict
    start_time = time.time()
    predictions = model.predict(images_processed, verbose=0)
    inference_time = time.time() - start_time
    
    # Calculate predicted angles
    predicted_angles = []
    angle_errors = []
    
    for i, pred in enumerate(predictions):
        pred_angle = sincos_to_degrees(pred[0], pred[1])
        predicted_angles.append(pred_angle)
        
        # Calculate angular error
        true_angle = true_angles[i]
        error = abs(pred_angle - true_angle)
        if error > 180:
            error = 360 - error
        angle_errors.append(error)
    
    predicted_angles = np.array(predicted_angles)
    angle_errors = np.array(angle_errors)
    
    # Statistics
    results = {
        'mean_error': np.mean(angle_errors),
        'std_error': np.std(angle_errors),
        'median_error': np.median(angle_errors),
        'max_error': np.max(angle_errors),
        'min_error': np.min(angle_errors),
        'inference_time': inference_time,
        'samples': len(test_data),
        'angle_errors': angle_errors,
        'predicted_angles': predicted_angles,
        'true_angles': true_angles
    }
    
    # Accuracy at different tolerances
    tolerances = [5, 10, 15, 30, 45]
    results['accuracies'] = {}
    for tol in tolerances:
        acc = np.mean(angle_errors <= tol) * 100
        results['accuracies'][tol] = acc
    
    # Print results
    print(f"\nSamples: {results['samples']}")
    print(f"Inference time: {results['inference_time']:.3f}s ({results['inference_time']/results['samples']*1000:.1f}ms/image)")
    print(f"\nAngle Error Statistics:")
    print(f"  Mean:   {results['mean_error']:.2f}°")
    print(f"  Std:    {results['std_error']:.2f}°")
    print(f"  Median: {results['median_error']:.2f}°")
    print(f"  Min:    {results['min_error']:.2f}°")
    print(f"  Max:    {results['max_error']:.2f}°")
    print(f"\nAccuracy:")
    for tol, acc in results['accuracies'].items():
        print(f"  ±{tol}°: {acc:.1f}%")
    
    return results


def print_detailed_results(test_data, results):
    """Print per-sample results."""
    print("\n" + "-" * 80)
    print(f"{'#':<4} {'File':<25} {'True':<8} {'Pred':<8} {'Error':<8}")
    print("-" * 80)
    
    for i in range(len(test_data)):
        filename = os.path.basename(test_data[i]['original_path'])[:24]
        true_angle = results['true_angles'][i]
        pred_angle = results['predicted_angles'][i]
        error = results['angle_errors'][i]
        
        # Highlight large errors
        marker = " " if error <= 15 else "*"
        print(f"{i+1:<4} {filename:<25} {true_angle:<8.1f} {pred_angle:<8.1f} {error:<7.2f}{marker}")


def create_visualization(results, output_path='validation_results.png'):
    """Create visualization of results."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Error histogram
    axes[0, 0].hist(results['angle_errors'], bins=20, alpha=0.7, 
                    color='steelblue', edgecolor='black')
    axes[0, 0].axvline(results['mean_error'], color='red', linestyle='--',
                       label=f'Mean: {results["mean_error"]:.1f}°')
    axes[0, 0].axvline(results['median_error'], color='orange', linestyle=':',
                       label=f'Median: {results["median_error"]:.1f}°')
    axes[0, 0].set_xlabel('Angle Error (degrees)')
    axes[0, 0].set_ylabel('Count')
    axes[0, 0].set_title('Error Distribution')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. True vs Predicted scatter
    axes[0, 1].scatter(results['true_angles'], results['predicted_angles'],
                       alpha=0.6, c='green', s=30)
    axes[0, 1].plot([0, 360], [0, 360], 'r--', label='Perfect', linewidth=2)
    axes[0, 1].set_xlabel('True Angle (degrees)')
    axes[0, 1].set_ylabel('Predicted Angle (degrees)')
    axes[0, 1].set_title('True vs Predicted')
    axes[0, 1].set_xlim(-10, 370)
    axes[0, 1].set_ylim(-10, 370)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Accuracy bar chart
    tolerances = list(results['accuracies'].keys())
    accuracies = list(results['accuracies'].values())
    bars = axes[1, 0].bar([f'±{t}°' for t in tolerances], accuracies,
                          color='coral', alpha=0.8)
    axes[1, 0].set_ylabel('Accuracy (%)')
    axes[1, 0].set_title('Accuracy at Different Tolerances')
    axes[1, 0].set_ylim(0, 105)
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        axes[1, 0].text(bar.get_x() + bar.get_width()/2., height + 1,
                        f'{acc:.1f}%', ha='center', va='bottom', fontsize=10)
    
    # 4. Summary text
    axes[1, 1].axis('off')
    summary = f"""
Model Validation Summary
{'='*40}

Test Samples: {results['samples']}
Inference Time: {results['inference_time']:.3f}s total
               {results['inference_time']/results['samples']*1000:.1f}ms per image

Angle Error:
  Mean:   {results['mean_error']:.2f}°
  Std:    {results['std_error']:.2f}°
  Median: {results['median_error']:.2f}°
  Max:    {results['max_error']:.2f}°

Accuracy:
  ±5°:  {results['accuracies'][5]:.1f}%
  ±10°: {results['accuracies'][10]:.1f}%
  ±15°: {results['accuracies'][15]:.1f}%
  ±30°: {results['accuracies'][30]:.1f}%
  ±45°: {results['accuracies'][45]:.1f}%
"""
    axes[1, 1].text(0.1, 0.9, summary, transform=axes[1, 1].transAxes,
                    fontsize=11, verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\nVisualization saved: {output_path}")


def save_results(results, output_path='validation_summary.txt'):
    """Save results to text file."""
    with open(output_path, 'w') as f:
        f.write("RotNet Model Validation Results\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Test Samples: {results['samples']}\n")
        f.write(f"Inference Time: {results['inference_time']:.4f}s\n")
        f.write(f"Average Time per Image: {results['inference_time']/results['samples']*1000:.2f}ms\n\n")
        
        f.write("Angle Error Statistics:\n")
        f.write(f"  Mean Error:   {results['mean_error']:.2f}°\n")
        f.write(f"  Std Dev:      {results['std_error']:.2f}°\n")
        f.write(f"  Median Error: {results['median_error']:.2f}°\n")
        f.write(f"  Min Error:    {results['min_error']:.2f}°\n")
        f.write(f"  Max Error:    {results['max_error']:.2f}°\n\n")
        
        f.write("Accuracy at Different Tolerances:\n")
        for tol, acc in results['accuracies'].items():
            f.write(f"  ±{tol}°: {acc:.1f}%\n")
    
    print(f"Results saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Validate RotNet model')
    parser.add_argument('--model', default='models/rotnet_custom.keras',
                        help='Path to model file')
    parser.add_argument('--images', default='data/custom_images',
                        help='Path to test images directory')
    parser.add_argument('--num-samples', type=int, default=10,
                        help='Number of images to sample')
    parser.add_argument('--backbone', default='efficientnet',
                        choices=['efficientnet', 'mobilenet', 'resnet50'],
                        help='Backbone architecture')
    parser.add_argument('--angles', nargs='+', type=int,
                        default=[0, 45, 90, 135, 180, 225, 270, 315],
                        help='Angles to test')
    parser.add_argument('--detailed', action='store_true',
                        help='Print detailed per-sample results')
    args = parser.parse_args()
    
    print("=" * 60)
    print("RotNet Model Validation")
    print("=" * 60)
    
    # Check model
    if not os.path.exists(args.model):
        print(f"Error: Model not found: {args.model}")
        return 1
    
    # Check images directory
    if not os.path.exists(args.images):
        print(f"Error: Images directory not found: {args.images}")
        return 1
    
    # Find images
    extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
    image_files = []
    for ext in extensions:
        image_files.extend(glob(os.path.join(args.images, ext)))
    
    if not image_files:
        print(f"Error: No images found in {args.images}")
        return 1
    
    print(f"\nFound {len(image_files)} images")
    
    # Sample images
    random.seed(42)
    selected = random.sample(image_files, min(args.num_samples, len(image_files)))
    print(f"Selected {len(selected)} images for testing")
    
    # Load model
    print("\nLoading model...")
    model = load_rotnet_model(args.model)
    
    # Get preprocessing function
    preprocess_func = get_preprocess_func(args.backbone)
    
    # Create test data
    print(f"\nCreating test data with angles: {args.angles}")
    test_data = create_test_data(selected, args.angles)
    print(f"Total test samples: {len(test_data)}")
    
    # Evaluate
    results = evaluate_model(model, test_data, preprocess_func)
    
    # Detailed results
    if args.detailed:
        print_detailed_results(test_data, results)
    
    # Visualize
    create_visualization(results)
    
    # Save results
    save_results(results)
    
    print("\n" + "=" * 60)
    print("Validation Complete!")
    print("=" * 60)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
