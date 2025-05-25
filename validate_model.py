#!/usr/bin/env python3
"""
模型验证脚本 - 使用随机10张图像测试RotNet模型性能
"""

import os
import sys
import random
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.layers import Lambda
import matplotlib.pyplot as plt
from glob import glob
import time

# 启用不安全的反序列化
tf.keras.config.enable_unsafe_deserialization()

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import RotNetDataGenerator

def angle_loss(y_true, y_pred):
    """自定义损失函数 - 需要在加载模型时定义"""
    cosine_loss = 1.0 - tf.reduce_sum(y_true * y_pred, axis=1)
    mse_loss = tf.reduce_mean(tf.square(y_true - y_pred), axis=1)
    return tf.reduce_mean(cosine_loss + 0.1 * mse_loss)

def angle_error(y_true, y_pred):
    """计算角度误差（度）"""
    y_true = y_true / (tf.norm(y_true, axis=1, keepdims=True) + 1e-8)
    y_pred = y_pred / (tf.norm(y_pred, axis=1, keepdims=True) + 1e-8)
    
    y_true_angle = tf.math.atan2(y_true[:, 0], y_true[:, 1])
    y_pred_angle = tf.math.atan2(y_pred[:, 0], y_pred[:, 1])
    
    y_true_deg = y_true_angle * 180.0 / np.pi
    y_pred_deg = y_pred_angle * 180.0 / np.pi
    
    diff = tf.abs(y_true_deg - y_pred_deg)
    diff = tf.where(diff > 180.0, 360.0 - diff, diff)
    return tf.reduce_mean(diff)

def normalize_lambda(x):
    """Lambda层的归一化函数"""
    return x / (tf.norm(x, axis=1, keepdims=True) + 1e-8)

def preprocess_image_for_prediction(image_path, target_size=(224, 224)):
    """预处理单张图像用于预测"""
    # 读取图像
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"无法读取图像: {image_path}")
    
    # 转换为RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # 调整大小
    image = cv2.resize(image, target_size)
    
    # 转换为float32并归一化
    image = image.astype(np.float32)
    
    # 应用ResNet50预处理
    image = preprocess_input(image)
    
    # 添加batch维度
    image = np.expand_dims(image, axis=0)
    
    return image

def predict_rotation_angle(model, image_path):
    """预测单张图像的旋转角度"""
    # 预处理图像
    processed_image = preprocess_image_for_prediction(image_path)
    
    # 预测
    prediction = model.predict(processed_image, verbose=0)
    
    # 转换sin/cos为角度
    sin_val, cos_val = prediction[0]
    angle_rad = np.arctan2(sin_val, cos_val)
    angle_deg = np.degrees(angle_rad)
    
    # 确保角度在0-360范围内
    if angle_deg < 0:
        angle_deg += 360
    
    return angle_deg, sin_val, cos_val

def create_rotated_test_images(image_paths, num_rotations=4):
    """为测试图像创建已知角度的旋转版本"""
    test_data = []
    
    for image_path in image_paths:
        # 读取原始图像
        original_image = cv2.imread(image_path)
        if original_image is None:
            continue
            
        original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
        
        # 创建不同角度的旋转
        angles = [0, 90, 180, 270]
        
        for angle in angles:
            # 旋转图像
            if angle == 0:
                rotated_image = original_image.copy()
            else:
                center = (original_image.shape[1] // 2, original_image.shape[0] // 2)
                rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
                rotated_image = cv2.warpAffine(original_image, rotation_matrix, 
                                             (original_image.shape[1], original_image.shape[0]))
            
            # 调整大小并预处理
            rotated_image = cv2.resize(rotated_image, (224, 224))
            rotated_image = rotated_image.astype(np.float32)
            rotated_image = preprocess_input(rotated_image)
            
            # 转换角度为sin/cos表示
            angle_rad = np.radians(angle)
            sin_val = np.sin(angle_rad)
            cos_val = np.cos(angle_rad)
            
            test_data.append({
                'image': rotated_image,
                'true_angle': angle,
                'true_sin_cos': np.array([sin_val, cos_val]),
                'original_path': image_path
            })
    
    return test_data

def evaluate_model_performance(model, test_data):
    """评估模型性能"""
    print("=" * 60)
    print("模型性能评估")
    print("=" * 60)
    
    # 准备批量数据
    images = np.array([data['image'] for data in test_data])
    true_angles = np.array([data['true_angle'] for data in test_data])
    true_sin_cos = np.array([data['true_sin_cos'] for data in test_data])
    
    # 批量预测
    start_time = time.time()
    predictions = model.predict(images, verbose=0)
    prediction_time = time.time() - start_time
    
    # 计算预测角度
    predicted_angles = []
    angle_errors = []
    
    for i, pred in enumerate(predictions):
        sin_val, cos_val = pred
        angle_rad = np.arctan2(sin_val, cos_val)
        angle_deg = np.degrees(angle_rad)
        
        if angle_deg < 0:
            angle_deg += 360
            
        predicted_angles.append(angle_deg)
        
        # 计算角度误差
        true_angle = true_angles[i]
        error = abs(angle_deg - true_angle)
        if error > 180:
            error = 360 - error
        angle_errors.append(error)
    
    predicted_angles = np.array(predicted_angles)
    angle_errors = np.array(angle_errors)
    
    # 计算统计指标
    mean_error = np.mean(angle_errors)
    std_error = np.std(angle_errors)
    max_error = np.max(angle_errors)
    min_error = np.min(angle_errors)
    median_error = np.median(angle_errors)
    
    # 计算准确率（在不同容差范围内）
    tolerance_ranges = [5, 10, 15, 30, 45]
    accuracies = {}
    
    for tolerance in tolerance_ranges:
        accurate_predictions = np.sum(angle_errors <= tolerance)
        accuracy = accurate_predictions / len(angle_errors) * 100
        accuracies[tolerance] = accuracy
    
    # 打印结果
    print(f"测试样本数量: {len(test_data)}")
    print(f"预测时间: {prediction_time:.4f}秒")
    print(f"平均预测时间: {prediction_time/len(test_data)*1000:.2f}毫秒/图像")
    print()
    
    print("角度误差统计:")
    print(f"  平均误差: {mean_error:.2f}°")
    print(f"  标准差: {std_error:.2f}°")
    print(f"  中位数误差: {median_error:.2f}°")
    print(f"  最大误差: {max_error:.2f}°")
    print(f"  最小误差: {min_error:.2f}°")
    print()
    
    print("不同容差下的准确率:")
    for tolerance in tolerance_ranges:
        print(f"  ±{tolerance}°内: {accuracies[tolerance]:.1f}%")
    print()
    
    # 详细预测结果
    print("详细预测结果:")
    print("-" * 80)
    print(f"{'序号':<4} {'原始文件':<20} {'真实角度':<8} {'预测角度':<8} {'误差':<8}")
    print("-" * 80)
    
    for i in range(len(test_data)):
        filename = os.path.basename(test_data[i]['original_path'])
        true_angle = true_angles[i]
        pred_angle = predicted_angles[i]
        error = angle_errors[i]
        
        print(f"{i+1:<4} {filename:<20} {true_angle:<8.1f} {pred_angle:<8.1f} {error:<8.2f}")
    
    return {
        'mean_error': mean_error,
        'std_error': std_error,
        'median_error': median_error,
        'max_error': max_error,
        'min_error': min_error,
        'accuracies': accuracies,
        'prediction_time': prediction_time,
        'angle_errors': angle_errors,
        'predicted_angles': predicted_angles,
        'true_angles': true_angles
    }

def create_visualization(results, output_path='model_validation_results.png'):
    """创建可视化图表"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. 角度误差分布直方图
    axes[0, 0].hist(results['angle_errors'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0, 0].set_xlabel('角度误差 (度)')
    axes[0, 0].set_ylabel('频次')
    axes[0, 0].set_title('角度误差分布')
    axes[0, 0].axvline(results['mean_error'], color='red', linestyle='--', 
                       label=f'平均误差: {results["mean_error"]:.2f}°')
    axes[0, 0].legend()
    
    # 2. 真实角度 vs 预测角度散点图
    axes[0, 1].scatter(results['true_angles'], results['predicted_angles'], 
                       alpha=0.7, color='green')
    axes[0, 1].plot([0, 360], [0, 360], 'r--', label='完美预测线')
    axes[0, 1].set_xlabel('真实角度 (度)')
    axes[0, 1].set_ylabel('预测角度 (度)')
    axes[0, 1].set_title('真实角度 vs 预测角度')
    axes[0, 1].legend()
    axes[0, 1].set_xlim(0, 360)
    axes[0, 1].set_ylim(0, 360)
    
    # 3. 不同容差下的准确率柱状图
    tolerances = list(results['accuracies'].keys())
    accuracies = list(results['accuracies'].values())
    
    bars = axes[1, 0].bar([f'±{t}°' for t in tolerances], accuracies, 
                          color='orange', alpha=0.7)
    axes[1, 0].set_ylabel('准确率 (%)')
    axes[1, 0].set_title('不同容差下的准确率')
    axes[1, 0].set_ylim(0, 100)
    
    # 在柱状图上添加数值标签
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        axes[1, 0].text(bar.get_x() + bar.get_width()/2., height + 1,
                        f'{acc:.1f}%', ha='center', va='bottom')
    
    # 4. 性能统计摘要
    axes[1, 1].axis('off')
    stats_text = f"""
模型性能摘要

测试样本数: {len(results['angle_errors'])}
预测时间: {results['prediction_time']:.4f}秒
平均预测时间: {results['prediction_time']/len(results['angle_errors'])*1000:.2f}ms/图像

角度误差统计:
• 平均误差: {results['mean_error']:.2f}°
• 标准差: {results['std_error']:.2f}°
• 中位数误差: {results['median_error']:.2f}°
• 最大误差: {results['max_error']:.2f}°
• 最小误差: {results['min_error']:.2f}°

准确率 (±5°): {results['accuracies'][5]:.1f}%
准确率 (±10°): {results['accuracies'][10]:.1f}%
准确率 (±15°): {results['accuracies'][15]:.1f}%
    """
    
    axes[1, 1].text(0.1, 0.9, stats_text, transform=axes[1, 1].transAxes,
                     fontsize=11, verticalalignment='top', fontfamily='monospace')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"可视化结果已保存到: {output_path}")

def main():
    """主函数"""
    print("RotNet模型验证脚本")
    print("=" * 60)
    
    # 检查模型文件
    model_path = 'models/rotnet_custom_resnet50.keras'
    if not os.path.exists(model_path):
        print(f"错误: 模型文件不存在: {model_path}")
        return
    
    # 检查图像目录
    images_dir = 'data/custom_images'
    if not os.path.exists(images_dir):
        print(f"错误: 图像目录不存在: {images_dir}")
        return
    
    # 获取所有图像文件
    image_files = glob(os.path.join(images_dir, '*.JPG'))
    if len(image_files) == 0:
        print(f"错误: 在 {images_dir} 中没有找到JPG文件")
        return
    
    print(f"找到 {len(image_files)} 张图像")
    
    # 随机选择10张图像
    random.seed(42)  # 设置随机种子以确保可重复性
    selected_images = random.sample(image_files, min(10, len(image_files)))
    
    print(f"随机选择了 {len(selected_images)} 张图像进行测试")
    print("选择的图像:")
    for i, img_path in enumerate(selected_images, 1):
        print(f"  {i}. {os.path.basename(img_path)}")
    print()
    
    # 加载模型
    print("加载模型...")
    try:
        model = load_model(model_path, custom_objects={
            'angle_loss': angle_loss,
            'angle_error': angle_error,
            'normalize_lambda': normalize_lambda
        })
        print("模型加载成功!")
        print(f"模型输入形状: {model.input_shape}")
        print(f"模型输出形状: {model.output_shape}")
        print()
    except Exception as e:
        print(f"模型加载失败: {e}")
        return
    
    # 创建测试数据（包含已知旋转角度的图像）
    print("创建测试数据...")
    test_data = create_rotated_test_images(selected_images)
    print(f"创建了 {len(test_data)} 个测试样本")
    print()
    
    # 评估模型性能
    results = evaluate_model_performance(model, test_data)
    
    # 创建可视化
    create_visualization(results)
    
    print("=" * 60)
    print("验证完成!")
    
    # 保存结果到文件
    results_file = 'model_validation_summary.txt'
    with open(results_file, 'w', encoding='utf-8') as f:
        f.write("RotNet模型验证结果\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"测试时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"模型文件: {model_path}\n")
        f.write(f"测试样本数: {len(test_data)}\n")
        f.write(f"选择的原始图像: {len(selected_images)}\n\n")
        
        f.write("性能指标:\n")
        f.write(f"  平均角度误差: {results['mean_error']:.2f}°\n")
        f.write(f"  标准差: {results['std_error']:.2f}°\n")
        f.write(f"  中位数误差: {results['median_error']:.2f}°\n")
        f.write(f"  最大误差: {results['max_error']:.2f}°\n")
        f.write(f"  最小误差: {results['min_error']:.2f}°\n")
        f.write(f"  预测时间: {results['prediction_time']:.4f}秒\n")
        f.write(f"  平均预测时间: {results['prediction_time']/len(test_data)*1000:.2f}毫秒/图像\n\n")
        
        f.write("准确率:\n")
        for tolerance, accuracy in results['accuracies'].items():
            f.write(f"  ±{tolerance}°内: {accuracy:.1f}%\n")
    
    print(f"详细结果已保存到: {results_file}")

if __name__ == "__main__":
    main() 