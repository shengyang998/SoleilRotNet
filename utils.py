"""
RotNet Utilities

This module provides:
- RotNetDataGenerator: Data generator for training rotation prediction models
- Image rotation and cropping utilities
- Visualization helpers

Output format: (sin θ, cos θ) unit vector where θ is rotation angle in radians
"""

from __future__ import division

import math
import cv2
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing.image import Iterator
from tensorflow.keras.utils import to_categorical
import tensorflow as tf


def angle_difference(x, y):
    """
    Calculate minimum difference between two angles in degrees.
    Handles wrap-around (e.g., difference between 1° and 359° is 2°).
    """
    return 180 - abs(abs(x - y) - 180)


def rotate(image, angle):
    """
    Rotate an image about its center by the given angle (in degrees).
    The returned image will be large enough to hold the entire rotated image.
    
    Source: http://stackoverflow.com/questions/16702966/rotate-image-and-crop-out-black-borders
    """
    image_size = (image.shape[1], image.shape[0])
    image_center = tuple(np.array(image_size) / 2)

    rot_mat = np.vstack(
        [cv2.getRotationMatrix2D(image_center, angle, 1.0), [0, 0, 1]]
    )

    rot_mat_notranslate = np.matrix(rot_mat[0:2, 0:2])

    image_w2 = image_size[0] * 0.5
    image_h2 = image_size[1] * 0.5

    rotated_coords = [
        (np.array([-image_w2,  image_h2]) * rot_mat_notranslate).A[0],
        (np.array([ image_w2,  image_h2]) * rot_mat_notranslate).A[0],
        (np.array([-image_w2, -image_h2]) * rot_mat_notranslate).A[0],
        (np.array([ image_w2, -image_h2]) * rot_mat_notranslate).A[0]
    ]

    x_coords = [pt[0] for pt in rotated_coords]
    x_pos = [x for x in x_coords if x > 0]
    x_neg = [x for x in x_coords if x < 0]

    y_coords = [pt[1] for pt in rotated_coords]
    y_pos = [y for y in y_coords if y > 0]
    y_neg = [y for y in y_coords if y < 0]

    right_bound = max(x_pos)
    left_bound = min(x_neg)
    top_bound = max(y_pos)
    bot_bound = min(y_neg)

    new_w = int(abs(right_bound - left_bound))
    new_h = int(abs(top_bound - bot_bound))

    trans_mat = np.matrix([
        [1, 0, int(new_w * 0.5 - image_w2)],
        [0, 1, int(new_h * 0.5 - image_h2)],
        [0, 0, 1]
    ])

    affine_mat = (np.matrix(trans_mat) * np.matrix(rot_mat))[0:2, :]

    result = cv2.warpAffine(
        image,
        affine_mat,
        (new_w, new_h),
        flags=cv2.INTER_LINEAR
    )

    return result


def largest_rotated_rect(w, h, angle):
    """
    Given a rectangle of size wxh that has been rotated by 'angle' (in radians),
    compute the width and height of the largest possible axis-aligned rectangle
    within the rotated rectangle.
    
    Source: http://stackoverflow.com/questions/16702966/rotate-image-and-crop-out-black-borders
    """
    quadrant = int(math.floor(angle / (math.pi / 2))) & 3
    sign_alpha = angle if ((quadrant & 1) == 0) else math.pi - angle
    alpha = (sign_alpha % math.pi + math.pi) % math.pi

    bb_w = w * math.cos(alpha) + h * math.sin(alpha)
    bb_h = w * math.sin(alpha) + h * math.cos(alpha)

    gamma = math.atan2(bb_w, bb_w) if (w < h) else math.atan2(bb_w, bb_w)

    delta = math.pi - alpha - gamma

    length = h if (w < h) else w

    d = length * math.cos(alpha)
    a = d * math.sin(alpha) / math.sin(delta)

    y = a * math.cos(gamma)
    x = y * math.tan(gamma)

    return (bb_w - 2 * x, bb_h - 2 * y)


def crop_around_center(image, width, height):
    """
    Crop image around its center to the given width and height.
    
    Source: http://stackoverflow.com/questions/16702966/rotate-image-and-crop-out-black-borders
    """
    image_size = (image.shape[1], image.shape[0])
    image_center = (int(image_size[0] * 0.5), int(image_size[1] * 0.5))

    if width > image_size[0]:
        width = image_size[0]

    if height > image_size[1]:
        height = image_size[1]

    x1 = int(image_center[0] - width * 0.5)
    x2 = int(image_center[0] + width * 0.5)
    y1 = int(image_center[1] - height * 0.5)
    y2 = int(image_center[1] + height * 0.5)

    return image[y1:y2, x1:x2]


def crop_largest_rectangle(image, angle, height, width):
    """
    Crop the largest possible rectangle from a rotated image.
    """
    return crop_around_center(
        image,
        *largest_rotated_rect(
            width,
            height,
            math.radians(angle)
        )
    )


def generate_rotated_image(image, angle, size=None, crop_center=False,
                           crop_largest_rect=False):
    """
    Generate a rotated image for training.
    
    Args:
        image: Input image (numpy array)
        angle: Rotation angle in degrees
        size: Target size (width, height) or None
        crop_center: If True, crop to square before rotation
        crop_largest_rect: If True, crop out black borders after rotation
    
    Returns:
        Rotated image
    """
    height, width = image.shape[:2]
    
    if crop_center:
        # Make image square by cropping to smaller dimension
        if width < height:
            height = width
        else:
            width = height

    image = rotate(image, angle)

    if crop_largest_rect:
        image = crop_largest_rectangle(image, angle, height, width)

    if size:
        image = cv2.resize(image, size)

    return image


class RotNetDataGenerator(Iterator):
    """
    Data generator for rotation prediction training.
    
    Given a NumPy array of images or a list of image paths,
    generates batches of rotated images and their rotation angles
    represented as (sin θ, cos θ) unit vectors.
    
    Output format:
        batch_x: (batch_size, height, width, channels) - rotated images
        batch_y: (batch_size, 2) - [sin(θ), cos(θ)] unit vectors
    
    To convert output to degrees:
        angle_rad = np.arctan2(y[:, 0], y[:, 1])
        angle_deg = np.degrees(angle_rad)  # Range: [-180, 180]
        # For [0, 360] range:
        angle_deg = np.where(angle_deg < 0, angle_deg + 360, angle_deg)
    """

    def __init__(self, input, input_shape=None, color_mode='rgb', batch_size=64,
                 preprocess_func=None, rotate=True, crop_center=False,
                 crop_largest_rect=False, shuffle=False, seed=None, **kwargs):
        """
        Initialize the data generator.
        
        Args:
            input: NumPy array of images OR list of image file paths
            input_shape: Target shape (H, W, C). Required for file paths.
            color_mode: 'rgb' or 'grayscale'
            batch_size: Number of samples per batch
            preprocess_func: Preprocessing function (e.g., ResNet preprocess_input)
            rotate: If True, apply random rotation (for training)
            crop_center: Crop to square before rotation
            crop_largest_rect: Crop black borders after rotation
            shuffle: Shuffle data each epoch
            seed: Random seed for reproducibility
        """
        self.images = None
        self.filenames = None
        self.input_shape = input_shape
        self.color_mode = color_mode
        self.batch_size = batch_size
        self.preprocess_func = preprocess_func
        self.rotate = rotate
        self.crop_center = crop_center
        self.crop_largest_rect = crop_largest_rect
        self.shuffle = shuffle

        if isinstance(input, np.ndarray):
            self.images = input
            N = self.images.shape[0]
            if not self.input_shape:
                self.input_shape = self.images.shape[1:]
                if len(self.input_shape) == 2:
                    self.input_shape = self.input_shape + (1,)
        else:
            self.filenames = input
            N = len(self.filenames)

        self.n = N
        self.total = N
        self.base = 0
        
        super(RotNetDataGenerator, self).__init__(
            n=self.n,
            batch_size=batch_size,
            shuffle=shuffle,
            seed=seed
        )

    def __len__(self):
        return (self.n + self.batch_size - 1) // self.batch_size

    def on_epoch_end(self):
        if self.shuffle and self.filenames is not None:
            np.random.shuffle(self.filenames)

    def _get_batches_of_transformed_samples(self, index_array):
        """Generate a batch of rotated samples."""
        batch_x = np.zeros((len(index_array),) + self.input_shape, dtype='float32')
        batch_y = np.zeros((len(index_array), 2), dtype='float32')
        
        for i, j in enumerate(index_array):
            # Load image
            if self.filenames is None:
                image = self.images[j]
            else:
                is_color = int(self.color_mode == 'rgb')
                image = cv2.imread(self.filenames[j], is_color)
                if image is None:
                    # Use black image as fallback
                    image = np.zeros(self.input_shape, dtype=np.uint8)
                elif is_color:
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Generate rotation angle and labels
            if self.rotate:
                # Random angle in [0, 360) degrees
                rotation_angle = np.random.uniform(0, 360.0)
                angle_rad = np.radians(rotation_angle)
                
                # Store as (sin, cos) - this is already a unit vector
                batch_y[i, 0] = np.sin(angle_rad)
                batch_y[i, 1] = np.cos(angle_rad)
            else:
                # No rotation (0 degrees)
                rotation_angle = 0.0
                batch_y[i, 0] = 0.0  # sin(0)
                batch_y[i, 1] = 1.0  # cos(0)
            
            # Apply rotation
            rotated_image = generate_rotated_image(
                image,
                rotation_angle,
                size=self.input_shape[:2],
                crop_center=self.crop_center,
                crop_largest_rect=self.crop_largest_rect
            )
            
            # Handle grayscale images
            if rotated_image.ndim == 2:
                rotated_image = np.expand_dims(rotated_image, axis=2)
            
            batch_x[i] = rotated_image
        
        # Apply preprocessing
        if self.preprocess_func:
            batch_x = self.preprocess_func(batch_x)
        
        return batch_x, batch_y

    def next(self):
        """Get next batch."""
        with self.lock:
            index_array = next(self.index_generator)
        return self._get_batches_of_transformed_samples(index_array)


def display_examples(model, input, num_images=5, size=None, crop_center=False,
                     crop_largest_rect=False, preprocess_func=None, save_path=None):
    """
    Display example predictions from a trained model.
    
    Shows original, rotated, and corrected images side by side.
    
    Args:
        model: Trained RotNet model with (sin, cos) output
        input: NumPy array of images or list of image paths
        num_images: Number of examples to display
        size: Target size for images
        crop_center: Crop to square before rotation
        crop_largest_rect: Crop black borders after rotation
        preprocess_func: Preprocessing function for model input
        save_path: Path to save the figure (optional)
    """
    # Prepare images
    if isinstance(input, np.ndarray):
        images = input
        N, h, w = images.shape[:3]
        if not size:
            size = (h, w)
        indexes = np.random.choice(N, num_images, replace=False)
        images = images[indexes, ...]
    else:
        images = []
        filenames = input
        N = len(filenames)
        indexes = np.random.choice(N, num_images, replace=False)
        for i in indexes:
            image = cv2.imread(filenames[i])
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            images.append(image)
        images = np.asarray(images)
        if not size:
            size = (images.shape[1], images.shape[2])

    x = []
    y_true = []
    
    for image in images:
        # Generate random rotation
        rotation_angle = np.random.uniform(0, 360)
        angle_rad = np.radians(rotation_angle)
        
        rotated_image = generate_rotated_image(
            image,
            rotation_angle,
            size=size,
            crop_center=crop_center,
            crop_largest_rect=crop_largest_rect
        )
        x.append(rotated_image)
        y_true.append([np.sin(angle_rad), np.cos(angle_rad)])

    x = np.asarray(x, dtype='float32')
    y_true = np.asarray(y_true, dtype='float32')

    if x.ndim == 3:
        x = np.expand_dims(x, axis=3)

    x_rot = np.copy(x)

    if preprocess_func:
        x = preprocess_func(x)

    # Convert sin/cos to angles
    y_true_angles = np.degrees(np.arctan2(y_true[:, 0], y_true[:, 1]))
    
    # Get predictions
    y_pred = model.predict(x)
    y_pred_angles = np.degrees(np.arctan2(y_pred[:, 0], y_pred[:, 1]))

    # Create figure
    plt.figure(figsize=(10.0, 2 * num_images))

    title_fontdict = {'fontsize': 14, 'fontweight': 'bold'}

    fig_number = 0
    for i, (rotated_image, true_angle, pred_angle) in enumerate(
            zip(x_rot, y_true_angles, y_pred_angles)):
        
        # Correct for negative angles
        if true_angle < 0:
            true_angle += 360
        if pred_angle < 0:
            pred_angle += 360
        
        # Calculate error
        error = abs(true_angle - pred_angle)
        if error > 180:
            error = 360 - error
        
        # Original image (unrotated)
        original_image = rotate(rotated_image, -true_angle)
        if crop_largest_rect:
            original_image = crop_largest_rectangle(original_image, -true_angle, *size)

        # Corrected image (using prediction)
        corrected_image = rotate(rotated_image, -pred_angle)
        if crop_largest_rect:
            corrected_image = crop_largest_rectangle(corrected_image, -pred_angle, *size)

        # Plot options
        if x.shape[3] == 1:
            options = {'cmap': 'gray'}
        else:
            options = {}

        # Original
        fig_number += 1
        plt.subplot(num_images, 3, fig_number)
        if fig_number == 1:
            plt.title('Original\n', fontdict=title_fontdict)
        plt.imshow(np.squeeze(original_image).astype('uint8'), **options)
        plt.axis('off')

        # Rotated
        fig_number += 1
        ax = plt.subplot(num_images, 3, fig_number)
        if fig_number == 2:
            plt.title('Rotated\n', fontdict=title_fontdict)
        ax.text(0.5, 1.03, f'True: {true_angle:.1f}°',
                horizontalalignment='center',
                transform=ax.transAxes, fontsize=11)
        plt.imshow(np.squeeze(rotated_image).astype('uint8'), **options)
        plt.axis('off')

        # Corrected
        fig_number += 1
        ax = plt.subplot(num_images, 3, fig_number)
        if fig_number == 3:
            plt.title('Corrected\n', fontdict=title_fontdict)
        ax.text(0.5, 1.03, f'Pred: {pred_angle:.1f}° (Err: {error:.1f}°)',
                horizontalalignment='center',
                transform=ax.transAxes, fontsize=11)
        plt.imshow(np.squeeze(corrected_image).astype('uint8'), **options)
        plt.axis('off')

    plt.tight_layout(pad=0.4, w_pad=0.5, h_pad=1.0)

    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
