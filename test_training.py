import os
import sys
import numpy as np
import tensorflow as tf
from glob import glob

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import RotNetDataGenerator
from tensorflow.keras.applications.resnet50 import preprocess_input

def test_data_generator():
    """测试数据生成器是否正确生成归一化的标签"""
    print("Testing data generator...")
    
    # 创建一些测试图像路径
    test_path = 'data/custom_images'
    test_files = glob(os.path.join(test_path, 'processed', '*.jpg'))[:10]
    
    if not test_files:
        print("No test files found. Creating dummy data...")
        # 创建虚拟数据进行测试
        test_images = np.random.rand(10, 224, 224, 3) * 255
        test_images = test_images.astype(np.uint8)
        generator = RotNetDataGenerator(
            test_images,
            input_shape=(224, 224, 3),
            batch_size=5,
            preprocess_func=preprocess_input,
            crop_center=True,
            crop_largest_rect=True,
            shuffle=False
        )
    else:
        generator = RotNetDataGenerator(
            test_files,
            input_shape=(224, 224, 3),
            batch_size=5,
            preprocess_func=preprocess_input,
            crop_center=True,
            crop_largest_rect=True,
            shuffle=False
        )
    
    # 测试几个批次
    for i in range(3):
        batch_x, batch_y = next(generator)
        print(f"\nBatch {i+1}:")
        print(f"  Batch X shape: {batch_x.shape}")
        print(f"  Batch Y shape: {batch_y.shape}")
        
        # 检查标签是否归一化
        norms = np.sqrt(np.sum(batch_y**2, axis=1))
        print(f"  Label norms: {norms}")
        print(f"  All norms ≈ 1.0: {np.allclose(norms, 1.0, rtol=1e-5)}")
        
        # 检查角度分布
        angles = np.arctan2(batch_y[:, 0], batch_y[:, 1]) * 180 / np.pi
        print(f"  Angles (degrees): {angles}")

def test_loss_function():
    """测试损失函数"""
    print("\nTesting loss function...")
    
    # 导入训练脚本中的损失函数
    from train.train_custom import angle_loss, angle_error
    
    # 创建测试数据
    y_true = tf.constant([[0.0, 1.0], [1.0, 0.0], [0.707, 0.707]], dtype=tf.float32)
    y_pred_same = tf.constant([[0.0, 1.0], [1.0, 0.0], [0.707, 0.707]], dtype=tf.float32)
    y_pred_opposite = tf.constant([[0.0, -1.0], [-1.0, 0.0], [-0.707, -0.707]], dtype=tf.float32)
    y_pred_random = tf.constant([[0.5, 0.866], [0.866, 0.5], [0.5, 0.866]], dtype=tf.float32)
    
    # 测试损失
    loss_same = angle_loss(y_true, y_pred_same)
    loss_opposite = angle_loss(y_true, y_pred_opposite)
    loss_random = angle_loss(y_true, y_pred_random)
    
    print(f"Loss (same): {loss_same.numpy():.4f} (should be ≈ 0)")
    print(f"Loss (opposite): {loss_opposite.numpy():.4f} (should be ≈ 2)")
    print(f"Loss (random): {loss_random.numpy():.4f} (should be between 0 and 2)")
    
    # 测试角度误差
    error_same = angle_error(y_true, y_pred_same)
    error_opposite = angle_error(y_true, y_pred_opposite)
    error_random = angle_error(y_true, y_pred_random)
    
    print(f"\nAngle error (same): {error_same.numpy():.2f}° (should be ≈ 0)")
    print(f"Angle error (opposite): {error_opposite.numpy():.2f}° (should be ≈ 180)")
    print(f"Angle error (random): {error_random.numpy():.2f}°")

def test_model_output():
    """测试模型输出是否归一化"""
    print("\nTesting model output normalization...")
    
    from train.train_custom import create_model
    
    # 创建模型
    model = create_model((224, 224, 3))
    
    # 创建随机输入
    test_input = np.random.rand(5, 224, 224, 3).astype(np.float32)
    
    # 获取模型输出
    output = model.predict(test_input, verbose=0)
    
    print(f"Output shape: {output.shape}")
    
    # 检查输出是否归一化
    norms = np.sqrt(np.sum(output**2, axis=1))
    print(f"Output norms: {norms}")
    print(f"All norms ≈ 1.0: {np.allclose(norms, 1.0, rtol=1e-5)}")
    
    # 检查输出范围
    print(f"Output min: {np.min(output):.4f}, max: {np.max(output):.4f}")
    print(f"Output values in [-1, 1]: {np.all(np.abs(output) <= 1.0)}")

if __name__ == "__main__":
    print("Running RotNet training diagnostics...\n")
    
    # 运行测试
    test_data_generator()
    test_loss_function()
    test_model_output()
    
    print("\nDiagnostics complete!") 