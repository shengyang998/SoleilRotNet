"""
RotNet Training Script - Image Rotation Angle Prediction

This script trains a model to predict the rotation angle of images using
sin/cos representation for handling angle periodicity.

Architecture:
- EfficientNetB0 backbone (lightweight, ~5MB)
- Coordinate-aware attention
- Sin/Cos output with L2 normalization
- Cosine similarity loss for proper angle optimization

Output format:
- (sin θ, cos θ) unit vector
- Angle = atan2(sin, cos) * 180 / π

Author: RotNet Project
"""

from __future__ import print_function

import os
import sys
from glob import glob
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, TensorBoard
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Dense, Input, GlobalAveragePooling2D, BatchNormalization, 
    Dropout, Conv2D, Multiply, Reshape, Activation, Layer
)
from tensorflow.keras.optimizers import AdamW
from concurrent.futures import ThreadPoolExecutor
import datetime

# Add project root to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import RotNetDataGenerator


class L2Normalize(Layer):
    """Custom L2 normalization layer - CoreML compatible."""
    
    def __init__(self, **kwargs):
        super(L2Normalize, self).__init__(**kwargs)
    
    def call(self, inputs):
        return tf.math.l2_normalize(inputs, axis=-1)
    
    def get_config(self):
        return super(L2Normalize, self).get_config()


class CoordinateAttention(Layer):
    """
    Coordinate Attention module for capturing position-sensitive information.
    Better than SE-attention for rotation prediction as it preserves spatial structure.
    
    Reference: "Coordinate Attention for Efficient Mobile Network Design" (CVPR 2021)
    """
    
    def __init__(self, reduction_ratio=32, **kwargs):
        super(CoordinateAttention, self).__init__(**kwargs)
        self.reduction_ratio = reduction_ratio
    
    def build(self, input_shape):
        channels = input_shape[-1]
        reduced_channels = max(8, channels // self.reduction_ratio)
        
        self.pool_h = tf.keras.layers.GlobalAveragePooling2D(keepdims=True)
        self.pool_w = tf.keras.layers.GlobalAveragePooling2D(keepdims=True)
        
        self.conv_reduce = Conv2D(reduced_channels, 1, activation='relu', use_bias=False)
        self.bn = BatchNormalization()
        
        self.conv_h = Conv2D(channels, 1, activation='sigmoid', use_bias=False)
        self.conv_w = Conv2D(channels, 1, activation='sigmoid', use_bias=False)
        
        super(CoordinateAttention, self).build(input_shape)
    
    def call(self, inputs):
        # Get spatial dimensions
        _, h, w, c = inputs.shape
        
        # Pool along height and width separately
        x_h = tf.reduce_mean(inputs, axis=2, keepdims=True)  # (B, H, 1, C)
        x_w = tf.reduce_mean(inputs, axis=1, keepdims=True)  # (B, 1, W, C)
        x_w = tf.transpose(x_w, perm=[0, 2, 1, 3])  # (B, W, 1, C)
        
        # Concatenate and reduce
        concat = tf.concat([x_h, x_w], axis=1)  # (B, H+W, 1, C)
        concat = self.conv_reduce(concat)
        concat = self.bn(concat)
        
        # Split back
        x_h, x_w = tf.split(concat, [tf.shape(x_h)[1], tf.shape(x_w)[1]], axis=1)
        x_w = tf.transpose(x_w, perm=[0, 2, 1, 3])
        
        # Generate attention weights
        a_h = self.conv_h(x_h)
        a_w = self.conv_w(x_w)
        
        # Apply attention
        return inputs * a_h * a_w
    
    def get_config(self):
        config = super(CoordinateAttention, self).get_config()
        config.update({'reduction_ratio': self.reduction_ratio})
        return config


def create_model(input_shape=(224, 224, 3), backbone='efficientnet'):
    """
    Create RotNet model with sin/cos output.
    
    Args:
        input_shape: Input image shape (H, W, C)
        backbone: 'efficientnet' (recommended), 'mobilenet', or 'resnet50'
    
    Returns:
        Keras Model with (sin, cos) output
    """
    inputs = Input(shape=input_shape, name='input_image')
    
    # Select backbone
    if backbone == 'efficientnet':
        from tensorflow.keras.applications import EfficientNetB0
        base_model = EfficientNetB0(
            weights='imagenet',
            include_top=False,
            input_tensor=inputs
        )
        preprocess_mode = 'torch'  # EfficientNet uses torch preprocessing
    elif backbone == 'mobilenet':
        from tensorflow.keras.applications import MobileNetV3Small
        base_model = MobileNetV3Small(
            weights='imagenet',
            include_top=False,
            input_tensor=inputs
        )
        preprocess_mode = 'tf'
    else:  # resnet50 for backward compatibility
        from tensorflow.keras.applications import ResNet50
        base_model = ResNet50(
            weights='imagenet',
            include_top=False,
            input_tensor=inputs
        )
        preprocess_mode = 'caffe'
    
    # Freeze early layers (fine-tune last 30%)
    num_layers = len(base_model.layers)
    freeze_until = int(num_layers * 0.7)
    for layer in base_model.layers[:freeze_until]:
        layer.trainable = False
    
    x = base_model.output
    
    # Coordinate Attention - captures position-sensitive features
    x = CoordinateAttention(reduction_ratio=32, name='coord_attention')(x)
    
    # Global pooling
    x = GlobalAveragePooling2D(name='global_pool')(x)
    
    # Dense layers with BatchNorm and Dropout
    x = Dense(512, activation='relu', name='fc1')(x)
    x = BatchNormalization(name='bn1')(x)
    x = Dropout(0.4, name='dropout1')(x)
    
    x = Dense(256, activation='relu', name='fc2')(x)
    x = BatchNormalization(name='bn2')(x)
    x = Dropout(0.3, name='dropout2')(x)
    
    # Output: sin and cos components
    angle_components = Dense(2, activation='linear', name='angle_raw')(x)
    
    # L2 normalize to ensure unit vector output
    normalized_output = L2Normalize(name='angle_output')(angle_components)
    
    model = Model(inputs=inputs, outputs=normalized_output, name='RotNet')
    
    # Store preprocessing mode for later use
    model.preprocess_mode = preprocess_mode
    
    return model


def cosine_similarity_loss(y_true, y_pred):
    """
    Cosine similarity loss for angle prediction.
    
    Loss = 1 - cos(angle between y_true and y_pred)
    
    This loss is:
    - 0 when vectors are identical (same angle)
    - 1 when vectors are orthogonal (90° error)
    - 2 when vectors are opposite (180° error)
    """
    # Normalize inputs (should already be normalized, but ensure numerical stability)
    y_true_norm = tf.math.l2_normalize(y_true, axis=-1)
    y_pred_norm = tf.math.l2_normalize(y_pred, axis=-1)
    
    # Cosine similarity
    cos_sim = tf.reduce_sum(y_true_norm * y_pred_norm, axis=-1)
    
    # Loss = 1 - cos_sim (range 0 to 2)
    return tf.reduce_mean(1.0 - cos_sim)


def angle_error_metric(y_true, y_pred):
    """
    Calculate mean angle error in degrees.
    
    Handles wrap-around correctly (e.g., 1° and 359° are 2° apart, not 358°).
    """
    # Normalize for numerical stability
    y_true_norm = tf.math.l2_normalize(y_true, axis=-1)
    y_pred_norm = tf.math.l2_normalize(y_pred, axis=-1)
    
    # Convert to angles using atan2
    y_true_angle = tf.math.atan2(y_true_norm[:, 0], y_true_norm[:, 1])
    y_pred_angle = tf.math.atan2(y_pred_norm[:, 0], y_pred_norm[:, 1])
    
    # Convert to degrees
    y_true_deg = y_true_angle * 180.0 / np.pi
    y_pred_deg = y_pred_angle * 180.0 / np.pi
    
    # Calculate angular difference with wrap-around handling
    diff = tf.abs(y_true_deg - y_pred_deg)
    diff = tf.minimum(diff, 360.0 - diff)
    
    return tf.reduce_mean(diff)


def preprocess_image(image_path):
    """Preprocess a single image for training."""
    image = cv2.imread(image_path)
    if image is None:
        print(f"Warning: Could not read image {image_path}")
        return None
    
    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Resize to target size
    image = cv2.resize(image, (224, 224))
    
    # Create processed directory
    processed_dir = os.path.join(os.path.dirname(image_path), 'processed')
    os.makedirs(processed_dir, exist_ok=True)
    
    # Generate processed file path
    filename = os.path.basename(image_path)
    processed_path = os.path.join(processed_dir, f'processed_{filename}')
    
    # Save processed image
    cv2.imwrite(processed_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    return processed_path


def get_custom_filenames(data_path, valid_extensions=('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')):
    """Get all image files from directory and preprocess them."""
    all_files = []
    processed_files = []
    files_to_process = []
    
    # Get all image files
    for ext in valid_extensions:
        all_files.extend(glob(os.path.join(data_path, f'*{ext}')))
    
    if not all_files:
        raise ValueError(f"No image files found in {data_path}")
    
    print(f"Found {len(all_files)} image files")
    
    # Create processed directory
    processed_dir = os.path.join(data_path, 'processed')
    os.makedirs(processed_dir, exist_ok=True)
    
    # Check which files are already processed
    for file_path in all_files:
        processed_path = os.path.join(
            processed_dir, 
            f'processed_{os.path.basename(file_path)}'
        )
        if os.path.exists(processed_path):
            processed_files.append(processed_path)
        else:
            files_to_process.append(file_path)
    
    print(f"Found {len(processed_files)} already processed files")
    print(f"Need to process {len(files_to_process)} new files")
    
    # Process new files using thread pool
    if files_to_process:
        with ThreadPoolExecutor(max_workers=min(32, os.cpu_count() * 2)) as executor:
            from tqdm import tqdm
            futures = list(tqdm(
                executor.map(preprocess_image, files_to_process),
                total=len(files_to_process),
                desc="Processing images"
            ))
            new_processed_files = [f for f in futures if f is not None]
            processed_files.extend(new_processed_files)
    
    if not processed_files:
        raise ValueError(f"No processed images found or created in {processed_dir}")
    
    print(f"Total processed files: {len(processed_files)}")
    
    # Random split into train/test
    import random
    random.shuffle(processed_files)
    split_idx = int(len(processed_files) * 0.8)
    return processed_files[:split_idx], processed_files[split_idx:]


class DebugCallback(tf.keras.callbacks.Callback):
    """Callback to print debug info during training."""
    
    def __init__(self, validation_generator):
        super().__init__()
        self.validation_generator = validation_generator
    
    def on_epoch_end(self, epoch, logs=None):
        # Get a validation batch
        x_val, y_true = next(iter(self.validation_generator))
        y_pred = self.model.predict(x_val, verbose=0)
        
        # Convert to angles
        y_true_angle = np.arctan2(y_true[:, 0], y_true[:, 1]) * 180.0 / np.pi
        y_pred_angle = np.arctan2(y_pred[:, 0], y_pred[:, 1]) * 180.0 / np.pi
        
        print(f"\nEpoch {epoch + 1} Sample Predictions:")
        for i in range(min(3, len(y_true))):
            true_deg = float(y_true_angle[i])
            pred_deg = float(y_pred_angle[i])
            if true_deg < 0:
                true_deg += 360
            if pred_deg < 0:
                pred_deg += 360
            error = abs(true_deg - pred_deg)
            if error > 180:
                error = 360 - error
            print(f"  True: {true_deg:.1f}° | Pred: {pred_deg:.1f}° | Error: {error:.1f}°")


def get_preprocess_func(mode='torch'):
    """Get preprocessing function based on backbone type."""
    if mode == 'torch':
        # EfficientNet preprocessing
        from tensorflow.keras.applications.efficientnet import preprocess_input
    elif mode == 'tf':
        # MobileNet preprocessing
        from tensorflow.keras.applications.mobilenet_v3 import preprocess_input
    else:
        # ResNet/VGG preprocessing (caffe mode)
        from tensorflow.keras.applications.resnet50 import preprocess_input
    return preprocess_input


if __name__ == "__main__":
    # Training configuration
    INPUT_SHAPE = (224, 224, 3)
    BATCH_SIZE = 32
    EPOCHS = 100
    BACKBONE = 'efficientnet'  # 'efficientnet', 'mobilenet', or 'resnet50'
    
    # Get data
    data_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'data', 'custom_images'
    )
    print(f"Looking for images in: {data_path}")
    train_filenames, test_filenames = get_custom_filenames(data_path)
    
    print(f"Training samples: {len(train_filenames)}")
    print(f"Validation samples: {len(test_filenames)}")
    
    # Create model
    model = create_model(INPUT_SHAPE, backbone=BACKBONE)
    preprocess_input = get_preprocess_func(model.preprocess_mode)
    
    print(f"\nModel Summary:")
    print(f"  Backbone: {BACKBONE}")
    print(f"  Input shape: {model.input_shape}")
    print(f"  Output shape: {model.output_shape}")
    print(f"  Total parameters: {model.count_params():,}")
    
    # Create data generators
    train_generator = RotNetDataGenerator(
        train_filenames,
        input_shape=INPUT_SHAPE,
        batch_size=BATCH_SIZE,
        preprocess_func=preprocess_input,
        crop_center=True,
        crop_largest_rect=True,
        shuffle=True,
        seed=42
    )
    
    validation_generator = RotNetDataGenerator(
        test_filenames,
        input_shape=INPUT_SHAPE,
        batch_size=BATCH_SIZE,
        preprocess_func=preprocess_input,
        crop_center=True,
        crop_largest_rect=True,
        shuffle=False
    )
    
    # Calculate steps
    steps_per_epoch = max(1, len(train_filenames) // BATCH_SIZE)
    validation_steps = max(1, len(test_filenames) // BATCH_SIZE)
    
    # Learning rate schedule with warm restarts
    initial_lr = 1e-3
    lr_schedule = tf.keras.optimizers.schedules.CosineDecayRestarts(
        initial_lr,
        first_decay_steps=steps_per_epoch * 10,
        t_mul=2.0,
        m_mul=0.9,
        alpha=1e-6
    )
    
    # Optimizer
    optimizer = AdamW(
        learning_rate=lr_schedule,
        weight_decay=1e-4,
        clipnorm=1.0
    )
    
    # Compile model
    model.compile(
        loss=cosine_similarity_loss,
        optimizer=optimizer,
        metrics=[angle_error_metric]
    )
    
    # Setup directories
    current_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = os.path.join('logs', 'rotnet', current_time)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    # Callbacks
    callbacks = [
        ModelCheckpoint(
            'models/rotnet_custom.keras',
            monitor='val_angle_error_metric',
            save_best_only=True,
            mode='min',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=20,
            restore_best_weights=True,
            verbose=1
        ),
        TensorBoard(
            log_dir=log_dir,
            histogram_freq=1,
            update_freq='epoch'
        ),
        DebugCallback(validation_generator)
    ]
    
    # Train
    print("\nStarting training...")
    history = model.fit(
        train_generator,
        steps_per_epoch=steps_per_epoch,
        epochs=EPOCHS,
        validation_data=validation_generator,
        validation_steps=validation_steps,
        callbacks=callbacks
    )
    
    # Save training history plot
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss
    axes[0].plot(history.history['loss'], label='Train')
    axes[0].plot(history.history['val_loss'], label='Validation')
    axes[0].set_title('Cosine Similarity Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # Angle error
    axes[1].plot(history.history['angle_error_metric'], label='Train')
    axes[1].plot(history.history['val_angle_error_metric'], label='Validation')
    axes[1].set_title('Angle Error')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Degrees')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150)
    plt.close()
    
    print("\nTraining complete!")
    print(f"Best model saved to: models/rotnet_custom.keras")
    print(f"Training history saved to: training_history.png")
