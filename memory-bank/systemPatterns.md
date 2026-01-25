# System Patterns

## Model Conversion Pattern

### Problem
TensorFlow/Keras models with mixed precision and LeakyReLU cannot be directly converted to CoreML.

### Solution Pattern
```python
# 1. Set float32 policy BEFORE loading
tf.keras.mixed_precision.set_global_policy('float32')

# 2. Rebuild model with EXACT same architecture
#    - Same layer names (for weight transfer)
#    - Replace LeakyReLU with ReLU
#    - Remove Dropout (not needed for inference)

# 3. Transfer weights by layer name
for layer in new_model.layers:
    try:
        original_layer = original_model.get_layer(layer.name)
        weights = original_layer.get_weights()
        if weights:
            layer.set_weights([w.astype(np.float32) for w in weights])
    except ValueError:
        pass  # New layer (e.g., ReLU replacing LeakyReLU)

# 4. Export with single signature (coremltools requirement)
@tf.function(input_signature=[
    tf.TensorSpec(shape=[1, 224, 224, 3], dtype=tf.float32, name='input_image')
])
def serve_fn(input_image):
    return model(input_image, training=False)

tf.saved_model.save(model, output_dir, signatures={'serving_default': serve_fn})

# 5. Convert with ImageType input
ct.convert(savedmodel_dir, inputs=[ct.ImageType(...)])
```

## Output Conversion Pattern

### tanh to Degrees
```python
# Model outputs tanh: -1 to 1
# Convert to degrees: 0 to 360
angle_degrees = (tanh_output + 1.0) * 180.0
```

### Swift Implementation
```swift
let tanhOutput = multiArray[0].doubleValue
let angleDegrees = (tanhOutput + 1.0) * 180.0
```

## Debugging Pattern

### Verify Weight Transfer
Compare intermediate layer outputs between original and rebuilt models:
```python
orig_gap = tf.keras.Model(original.input, original.get_layer('layer_name').output)
rebuilt_gap = tf.keras.Model(rebuilt.input, rebuilt.get_layer('layer_name').output)
# Compare outputs - should be nearly identical
```
