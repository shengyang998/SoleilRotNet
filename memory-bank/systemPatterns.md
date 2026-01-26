# System Patterns

## Angle Representation Pattern

### Problem
Angles have discontinuity at 0°/360° boundary. Using direct angle values causes:
- Large gradient at boundary (359° to 1° seems like 358° change)
- Difficulty learning periodic patterns

### Solution: Sin/Cos Encoding
```python
# Encode angle
sin_val = np.sin(np.radians(angle))
cos_val = np.cos(np.radians(angle))
output = [sin_val, cos_val]

# Decode angle
angle_rad = np.arctan2(sin_val, cos_val)
angle_deg = np.degrees(angle_rad)
if angle_deg < 0:
    angle_deg += 360  # Convert to [0, 360)
```

Benefits:
- 0° and 360° have identical representation
- Continuous gradient across all angles
- Natural geometric interpretation

## Loss Function Pattern

### Problem
MSE loss on angle values doesn't respect angle geometry:
- 1° and 359° have MSE of (358)² but angular distance of only 2°

### Solution: Cosine Similarity Loss
```python
def cosine_similarity_loss(y_true, y_pred):
    y_true_norm = tf.math.l2_normalize(y_true, axis=-1)
    y_pred_norm = tf.math.l2_normalize(y_pred, axis=-1)
    cos_sim = tf.reduce_sum(y_true_norm * y_pred_norm, axis=-1)
    return tf.reduce_mean(1.0 - cos_sim)
```

Properties:
- Loss = 0 when angles match
- Loss = 1 when 90° error
- Loss = 2 when 180° error
- Symmetric and continuous

## Model Conversion Pattern

### Problem
Keras models with custom layers don't convert directly to CoreML.

### Solution: Rebuild and Transfer
```python
# 1. Set float32 policy
tf.keras.mixed_precision.set_global_policy('float32')

# 2. Rebuild model with same architecture
new_model = create_model_for_coreml()

# 3. Transfer weights by layer name
for layer in new_model.layers:
    try:
        original_layer = original_model.get_layer(layer.name)
        weights = original_layer.get_weights()
        if weights:
            layer.set_weights([w.astype(np.float32) for w in weights])
    except ValueError:
        pass  # New layer

# 4. Export with single signature
@tf.function(input_signature=[...])
def serve_fn(input):
    return model(input, training=False)

tf.saved_model.save(model, dir, signatures={'serving_default': serve_fn})

# 5. Convert with ImageType
ct.convert(savedmodel, inputs=[ct.ImageType(...)])
```

## Data Generator Pattern

### Problem
Need to generate rotated images with corresponding labels on-the-fly.

### Solution: Custom Iterator
```python
class RotNetDataGenerator(Iterator):
    def _get_batches_of_transformed_samples(self, index_array):
        batch_x = np.zeros((len(index_array),) + self.input_shape)
        batch_y = np.zeros((len(index_array), 2))
        
        for i, j in enumerate(index_array):
            image = self.load_image(j)
            angle = np.random.uniform(0, 360)
            
            # Apply rotation
            rotated = self.rotate_image(image, angle)
            batch_x[i] = rotated
            
            # Create sin/cos label
            batch_y[i] = [np.sin(np.radians(angle)), 
                         np.cos(np.radians(angle))]
        
        return batch_x, batch_y
```

## Attention Mechanism Pattern

### Why Coordinate Attention?
For rotation prediction, position matters:
- Objects at different positions indicate different orientations
- Standard SE-attention loses positional information

### Implementation
```python
class CoordinateAttention(Layer):
    def call(self, inputs):
        # Pool along height (keep width position)
        x_h = tf.reduce_mean(inputs, axis=2, keepdims=True)
        
        # Pool along width (keep height position)
        x_w = tf.reduce_mean(inputs, axis=1, keepdims=True)
        
        # Generate position-aware attention
        # ... (details in train_custom.py)
        
        return inputs * attention
```

## iOS Integration Pattern

### Output Handling
```swift
// Model output: [sin(θ), cos(θ)]
let sinVal = output[0].doubleValue
let cosVal = output[1].doubleValue

// Convert to degrees
var angle = atan2(sinVal, cosVal) * 180.0 / .pi

// Normalize to [0, 360)
if angle < 0 {
    angle += 360
}
```

### Async Prediction
```swift
func predictRotation(image: UIImage) async throws -> Double {
    guard let pixelBuffer = image.pixelBuffer(width: 224, height: 224) else {
        throw RotNetError.imageProcessingFailed
    }
    
    let input = try MLDictionaryFeatureProvider(dictionary: [
        "input_image": MLFeatureValue(pixelBuffer: pixelBuffer)
    ])
    
    let output = try await model.prediction(from: input)
    // ... process output
}
```
