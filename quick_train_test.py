import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.optimizers import AdamW
import matplotlib.pyplot as plt

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import RotNetDataGenerator
from train.train_custom import create_model, angle_loss, angle_error

# 简化的调试回调
class SimpleDebugCallback(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        print(f"\nEpoch {epoch + 1} - Loss: {logs.get('loss', 0):.4f}, "
              f"Angle Error: {logs.get('angle_error', 0):.2f}°, "
              f"Val Loss: {logs.get('val_loss', 0):.4f}, "
              f"Val Angle Error: {logs.get('val_angle_error', 0):.2f}°")

# 创建一些合成图像数据用于快速测试
def create_test_data(num_images=100):
    """创建简单的测试图像"""
    images = []
    for i in range(num_images):
        # 创建带有不同模式的图像
        img = np.zeros((224, 224, 3), dtype=np.uint8)
        
        # 添加一些几何图形
        pattern_type = i % 4
        if pattern_type == 0:
            # 水平线
            img[100:124, :] = 255
        elif pattern_type == 1:
            # 垂直线
            img[:, 100:124] = 255
        elif pattern_type == 2:
            # 对角线
            for j in range(224):
                if 0 <= j < 224:
                    img[j, j] = 255
                    if j < 223:
                        img[j, j+1] = 255
                    if j > 0:
                        img[j, j-1] = 255
        else:
            # 正方形
            img[80:144, 80:144] = 255
            
        # 添加一些噪声
        noise = np.random.randint(0, 50, size=(224, 224, 3))
        img = np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)
        
        images.append(img)
    
    return np.array(images)

# 设置参数
input_shape = (224, 224, 3)
batch_size = 8
nb_epoch = 20

# 创建测试数据
print("Creating synthetic test data...")
test_images = create_test_data(100)

# 分割数据
split_idx = int(len(test_images) * 0.8)
train_images = test_images[:split_idx]
val_images = test_images[split_idx:]

print(f"Training images: {len(train_images)}")
print(f"Validation images: {len(val_images)}")

# 创建数据生成器
train_generator = RotNetDataGenerator(
    train_images,
    input_shape=input_shape,
    batch_size=batch_size,
    preprocess_func=preprocess_input,
    crop_center=True,
    crop_largest_rect=True,
    shuffle=True,
    seed=42
)

validation_generator = RotNetDataGenerator(
    val_images,
    input_shape=input_shape,
    batch_size=batch_size,
    preprocess_func=preprocess_input,
    crop_center=True,
    crop_largest_rect=True,
    shuffle=False
)

# 创建模型
print("\nCreating model...")
model = create_model(input_shape)

# 配置优化器 - 使用更简单的配置
optimizer = AdamW(
    learning_rate=1e-3,  # 较高的学习率用于快速测试
    weight_decay=1e-5
)

# 编译模型
model.compile(
    loss=angle_loss,
    optimizer=optimizer,
    metrics=[angle_error]
)

# 创建回调
callbacks = [
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-5,
        verbose=1
    ),
    EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    ),
    SimpleDebugCallback()
]

# 开始训练
print("\nStarting training...")
history = model.fit(
    train_generator,
    steps_per_epoch=len(train_images) // batch_size,
    epochs=nb_epoch,
    validation_data=validation_generator,
    validation_steps=len(val_images) // batch_size,
    callbacks=callbacks,
    verbose=1
)

# 绘制训练曲线
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history.history['angle_error'], label='Training Angle Error')
plt.plot(history.history['val_angle_error'], label='Validation Angle Error')
plt.title('Angle Error')
plt.xlabel('Epoch')
plt.ylabel('Angle Error (degrees)')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('quick_training_test.png')
print("\nTraining curves saved to quick_training_test.png")

# 输出最终结果
print(f"\nFinal training loss: {history.history['loss'][-1]:.4f}")
print(f"Final validation loss: {history.history['val_loss'][-1]:.4f}")
print(f"Final training angle error: {history.history['angle_error'][-1]:.2f}°")
print(f"Final validation angle error: {history.history['val_angle_error'][-1]:.2f}°")

# 测试模型预测
print("\nTesting model predictions...")
test_batch, test_labels = next(validation_generator)
predictions = model.predict(test_batch[:5], verbose=0)

for i in range(5):
    true_angle = np.arctan2(test_labels[i, 0], test_labels[i, 1]) * 180 / np.pi
    pred_angle = np.arctan2(predictions[i, 0], predictions[i, 1]) * 180 / np.pi
    error = np.abs(true_angle - pred_angle)
    if error > 180:
        error = 360 - error
    print(f"Sample {i+1}: True angle: {true_angle:.1f}°, Predicted: {pred_angle:.1f}°, Error: {error:.1f}°") 