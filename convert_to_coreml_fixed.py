#!/usr/bin/env python3
"""
将RotNet Keras模型转换为Core ML格式，用于iOS/macOS部署
修复版本 - 重新构建模型架构并加载权重，避免自定义函数问题

Core ML Tools是苹果官方推荐的模型转换工具，支持：
- 将TensorFlow/Keras模型转换为Core ML格式
- 模型压缩和优化
- 支持iOS 15+/macOS 12+的ML Program格式
- 支持iOS 11+/macOS 10.13+的Neural Network格式
"""

import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications.resnet50 import ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Lambda

def install_coremltools():
    """安装coremltools"""
    try:
        import coremltools as ct
        print(f"✓ coremltools已安装，版本: {ct.__version__}")
        return ct
    except ImportError:
        print("正在安装coremltools...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "coremltools"])
        import coremltools as ct
        print(f"✓ coremltools安装完成，版本: {ct.__version__}")
        return ct

def create_rotnet_model(input_shape=(224, 224, 3)):
    """
    重新创建RotNet模型结构（基于validate_model_simple.py）
    """
    print("重新构建RotNet模型架构...")
    
    # 创建ResNet50基础模型
    base_model = ResNet50(
        weights='imagenet', 
        include_top=False,
        input_shape=input_shape,
        pooling='avg'
    )
    
    # 冻结部分基础模型层
    for layer in base_model.layers[:-50]:
        layer.trainable = False
    
    x = base_model.output
    
    # 特征处理层
    x = Dense(1024, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    
    x = Dense(512, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    
    # 输出sin和cos
    angle_output = Dense(2, activation='tanh', name='angle_components')(x)
    
    # 归一化sin和cos向量
    normalized = Lambda(
        lambda x: x / (tf.norm(x, axis=1, keepdims=True) + 1e-8),
        output_shape=(2,),
        name='normalized_components'
    )(angle_output)
    
    model = Model(inputs=base_model.input, outputs=normalized)
    return model

def create_rotnet_regression_model(input_shape=(224, 224, 3)):
    """
    创建回归版本的RotNet模型结构
    """
    print("重新构建RotNet回归模型架构...")
    
    # 创建ResNet50基础模型
    base_model = ResNet50(
        weights='imagenet', 
        include_top=False,
        input_shape=input_shape,
        pooling='avg'
    )
    
    # 冻结部分基础模型层
    for layer in base_model.layers[:-50]:
        layer.trainable = False
    
    x = base_model.output
    
    # 特征处理层
    x = Dense(1024, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    
    x = Dense(512, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    
    # 直接输出角度（回归）
    angle_output = Dense(1, activation='linear', name='angle_output')(x)
    
    model = Model(inputs=base_model.input, outputs=angle_output)
    return model

def load_model_weights(model, weights_path):
    """
    加载模型权重
    """
    try:
        print(f"正在加载权重: {weights_path}")
        model.load_weights(weights_path)
        print("✓ 权重加载成功!")
        return True
    except Exception as e:
        print(f"❌ 权重加载失败: {e}")
        return False

def convert_keras_to_coreml(model_path, output_name=None, target_format="mlprogram"):
    """
    将Keras模型转换为Core ML格式
    
    Args:
        model_path: Keras模型文件路径
        output_name: 输出文件名（不含扩展名）
        target_format: 目标格式 ("mlprogram" 或 "neuralnetwork")
    """
    # 安装coremltools
    ct = install_coremltools()
    
    print(f"正在处理模型: {model_path}")
    
    # 根据模型文件名判断模型类型
    if 'regression' in model_path:
        print("检测到回归模型")
        model = create_rotnet_regression_model()
    else:
        print("检测到分类模型")
        model = create_rotnet_model()
    
    # 加载权重
    if not load_model_weights(model, model_path):
        return None
    
    print(f"✓ 模型重建成功")
    print(f"  - 输入形状: {model.input_shape}")
    print(f"  - 输出形状: {model.output_shape}")
    print(f"  - 参数数量: {model.count_params():,}")
    
    # 设置输出文件名
    if output_name is None:
        base_name = os.path.splitext(os.path.basename(model_path))[0]
        output_name = f"{base_name}_coreml"
    
    # 确定输出格式和扩展名
    if target_format == "mlprogram":
        output_file = f"{output_name}.mlpackage"
        min_deployment_target = ct.target.iOS15  # iOS 15+/macOS 12+
        print("目标格式: ML Program (.mlpackage) - 支持iOS 15+/macOS 12+")
    else:
        output_file = f"{output_name}.mlmodel"
        min_deployment_target = ct.target.iOS13  # iOS 13+/macOS 10.15+
        print("目标格式: Neural Network (.mlmodel) - 支持iOS 13+/macOS 10.15+")
    
    print(f"正在转换模型...")
    
    try:
        # 定义输入类型 - 图像输入
        input_shape = model.input_shape
        if len(input_shape) == 4:  # (batch, height, width, channels)
            height, width, channels = input_shape[1], input_shape[2], input_shape[3]
            
            # 定义图像输入类型
            # ResNet50使用ImageNet预处理，需要特定的归一化
            image_input = ct.ImageType(
                name="image",
                shape=(1, height, width, channels),
                bias=[-103.939, -116.779, -123.68],  # ImageNet mean (BGR order)
                scale=1.0,
                color_layout=ct.colorlayout.BGR  # ResNet50期望BGR输入
            )
            inputs = [image_input]
        else:
            # 如果不是图像输入，使用通用张量类型
            inputs = None
        
        # 转换模型
        coreml_model = ct.convert(
            model,
            inputs=inputs,
            convert_to=target_format,
            minimum_deployment_target=min_deployment_target,
            compute_precision=ct.precision.FLOAT16,  # 使用FP16减少模型大小
        )
        
        # 设置模型元数据
        coreml_model.author = "RotNet Model Converter"
        if 'regression' in model_path:
            coreml_model.short_description = "RotNet rotation angle regression model (outputs angle in degrees)"
        else:
            coreml_model.short_description = "RotNet rotation angle prediction model (outputs sin/cos components)"
        coreml_model.version = "1.0"
        
        # 设置输入输出描述
        if hasattr(coreml_model, 'input_description'):
            for input_name in coreml_model.input_description:
                coreml_model.input_description[input_name] = "Input image for rotation angle prediction (224x224 RGB)"
        
        if hasattr(coreml_model, 'output_description'):
            for output_name in coreml_model.output_description:
                if 'regression' in model_path:
                    coreml_model.output_description[output_name] = "Predicted rotation angle in degrees"
                else:
                    coreml_model.output_description[output_name] = "Normalized sin/cos components of rotation angle"
        
        # 保存模型
        coreml_model.save(output_file)
        print(f"✓ 模型转换成功!")
        print(f"  - 输出文件: {output_file}")
        print(f"  - 文件大小: {os.path.getsize(output_file) / (1024*1024):.1f} MB")
        
        # 验证转换（仅在macOS上可用）
        if sys.platform == "darwin":
            try:
                print("正在验证转换结果...")
                # 创建测试输入
                if len(input_shape) == 4:
                    # 创建随机测试图像
                    test_input = np.random.randint(0, 255, (height, width, channels), dtype=np.uint8)
                    
                    if inputs:  # 图像输入
                        coreml_output = coreml_model.predict({"image": test_input})
                        print("✓ 模型验证成功 - Core ML模型可以正常预测")
                        
                        # 显示输出信息
                        for key, value in coreml_output.items():
                            print(f"  输出 '{key}': shape={value.shape}, dtype={value.dtype}")
                            if 'regression' in model_path:
                                print(f"    预测角度: {value[0]:.2f}°")
                            else:
                                sin_val, cos_val = value[0]
                                angle = np.degrees(np.arctan2(sin_val, cos_val))
                                if angle < 0:
                                    angle += 360
                                print(f"    sin/cos: [{sin_val:.3f}, {cos_val:.3f}] -> 角度: {angle:.2f}°")
                    else:
                        test_input_batch = np.expand_dims(test_input, axis=0)
                        coreml_output = coreml_model.predict({model.input.name: test_input_batch})
                        print("✓ 模型验证成功 - Core ML模型可以正常预测")
                else:
                    print("⚠ 跳过验证 - 非标准输入形状")
            except Exception as e:
                print(f"⚠ 验证失败（但转换成功）: {e}")
        else:
            print("⚠ 非macOS系统，跳过模型验证")
        
        return output_file
        
    except Exception as e:
        print(f"❌ 模型转换失败: {e}")
        print("\n可能的解决方案:")
        print("1. 检查模型架构是否包含Core ML不支持的层")
        print("2. 尝试使用不同的转换参数")
        print("3. 检查Lambda层是否可以被Core ML支持")
        return None

def convert_with_compression(model_path, output_name=None):
    """
    转换模型并应用压缩优化
    """
    ct = install_coremltools()
    
    print("正在进行压缩转换...")
    
    # 首先进行标准转换
    standard_output = convert_keras_to_coreml(model_path, output_name, "mlprogram")
    
    if standard_output is None:
        return None
    
    try:
        # 加载转换后的模型进行压缩
        coreml_model = ct.models.MLModel(standard_output)
        
        # 应用权重量化压缩
        print("正在应用模型压缩...")
        
        # 配置压缩参数
        op_config = ct.optimize.coreml.OpLinearQuantizerConfig(
            mode="linear_symmetric",
            dtype=np.int8,  # 8位量化
            granularity="per_channel"
        )
        
        config = ct.optimize.coreml.OptimizationConfig(
            global_config=op_config
        )
        
        # 应用压缩
        compressed_model = ct.optimize.coreml.linear_quantize_weights(coreml_model, config)
        
        # 保存压缩后的模型
        compressed_output = standard_output.replace('.mlpackage', '_compressed.mlpackage')
        compressed_model.save(compressed_output)
        
        original_size = os.path.getsize(standard_output) / (1024*1024)
        compressed_size = os.path.getsize(compressed_output) / (1024*1024)
        compression_ratio = (1 - compressed_size/original_size) * 100
        
        print(f"✓ 压缩完成!")
        print(f"  - 原始模型: {original_size:.1f} MB")
        print(f"  - 压缩模型: {compressed_size:.1f} MB")
        print(f"  - 压缩率: {compression_ratio:.1f}%")
        print(f"  - 压缩文件: {compressed_output}")
        
        return compressed_output
        
    except Exception as e:
        print(f"⚠ 压缩失败: {e}")
        print("返回标准转换结果")
        return standard_output

def create_simple_model_for_coreml(model_path, output_name=None):
    """
    创建一个简化的模型版本，移除可能导致Core ML转换问题的层
    """
    ct = install_coremltools()
    
    print("创建简化版本模型...")
    
    # 根据模型文件名判断模型类型
    if 'regression' in model_path:
        print("创建简化回归模型")
        model = create_rotnet_regression_model()
    else:
        print("创建简化分类模型")
        # 创建不包含Lambda层的简化版本
        base_model = ResNet50(
            weights='imagenet', 
            include_top=False,
            input_shape=(224, 224, 3),
            pooling='avg'
        )
        
        # 冻结部分基础模型层
        for layer in base_model.layers[:-50]:
            layer.trainable = False
        
        x = base_model.output
        
        # 特征处理层
        x = Dense(1024, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dropout(0.5)(x)
        
        x = Dense(512, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dropout(0.3)(x)
        
        # 直接输出sin和cos，不使用Lambda层
        angle_output = Dense(2, activation='tanh', name='angle_components')(x)
        
        model = Model(inputs=base_model.input, outputs=angle_output)
    
    # 加载权重
    if not load_model_weights(model, model_path):
        return None
    
    # 设置输出文件名
    if output_name is None:
        base_name = os.path.splitext(os.path.basename(model_path))[0]
        output_name = f"{base_name}_simple_coreml"
    
    # 转换为Core ML
    output_file = f"{output_name}.mlpackage"
    
    try:
        # 定义图像输入类型
        image_input = ct.ImageType(
            name="image",
            shape=(1, 224, 224, 3),
            bias=[-103.939, -116.779, -123.68],  # ImageNet mean (BGR order)
            scale=1.0,
            color_layout=ct.colorlayout.BGR
        )
        
        # 转换模型
        coreml_model = ct.convert(
            model,
            inputs=[image_input],
            convert_to="mlprogram",
            minimum_deployment_target=ct.target.iOS15,
            compute_precision=ct.precision.FLOAT16,
        )
        
        # 设置模型元数据
        coreml_model.author = "RotNet Model Converter (Simplified)"
        if 'regression' in model_path:
            coreml_model.short_description = "RotNet rotation angle regression model (simplified for Core ML)"
        else:
            coreml_model.short_description = "RotNet rotation angle prediction model (simplified, outputs raw sin/cos)"
        coreml_model.version = "1.0"
        
        # 保存模型
        coreml_model.save(output_file)
        print(f"✓ 简化模型转换成功!")
        print(f"  - 输出文件: {output_file}")
        print(f"  - 文件大小: {os.path.getsize(output_file) / (1024*1024):.1f} MB")
        
        return output_file
        
    except Exception as e:
        print(f"❌ 简化模型转换失败: {e}")
        return None

def main():
    """主函数"""
    print("=" * 60)
    print("RotNet Keras模型转Core ML转换工具 (修复版)")
    print("=" * 60)
    
    # 检查模型文件
    model_files = [
        "models/rotnet_custom_resnet50.keras",
        "models/rotnet_custom_resnet50_regression.keras"
    ]
    
    available_models = [f for f in model_files if os.path.exists(f)]
    
    if not available_models:
        print("❌ 未找到模型文件")
        print("请确保以下文件存在:")
        for f in model_files:
            print(f"  - {f}")
        return
    
    print(f"找到 {len(available_models)} 个模型文件:")
    for i, model_file in enumerate(available_models):
        size_mb = os.path.getsize(model_file) / (1024*1024)
        print(f"  {i+1}. {model_file} ({size_mb:.1f} MB)")
    
    # 转换每个模型
    for model_file in available_models:
        print(f"\n{'='*60}")
        print(f"转换模型: {model_file}")
        print(f"{'='*60}")
        
        # 1. 标准转换 (重建模型架构)
        print("\n1. 标准转换 (重建模型架构)")
        output_file = convert_keras_to_coreml(model_file)
        
        # 2. 简化版本转换 (移除可能有问题的层)
        print(f"\n2. 简化版本转换")
        base_name = os.path.splitext(os.path.basename(model_file))[0]
        simple_file = create_simple_model_for_coreml(model_file, f"{base_name}_simple")
        
        # 3. 兼容性转换 (Neural Network格式)
        if output_file:
            print(f"\n3. 兼容性转换 (Neural Network格式)")
            convert_keras_to_coreml(model_file, f"{base_name}_compatible", "neuralnetwork")
        
        # 4. 压缩优化
        if output_file:
            print(f"\n4. 压缩优化")
            compressed_file = convert_with_compression(model_file, f"{base_name}_optimized")
    
    print(f"\n{'='*60}")
    print("转换完成!")
    print("=" * 60)
    print("\n生成的文件说明:")
    print("- .mlpackage: ML Program格式，支持iOS 15+/macOS 12+，功能最全")
    print("- .mlmodel: Neural Network格式，支持iOS 13+/macOS 10.15+，兼容性更好")
    print("- _simple: 简化版本，移除了可能有问题的Lambda层")
    print("- _compressed: 压缩优化版本，文件更小，适合移动设备")
    print("- _compatible: 兼容性版本，支持更多iOS版本")
    print("\n集成到iOS/macOS应用:")
    print("1. 将.mlpackage或.mlmodel文件拖入Xcode项目")
    print("2. 使用Core ML框架加载和使用模型")
    print("3. 对于分类模型输出，需要将sin/cos转换为角度:")
    print("   let angle = atan2(sinValue, cosValue) * 180 / .pi")
    print("4. 参考Apple官方文档: https://developer.apple.com/machine-learning/core-ml/")

if __name__ == "__main__":
    main() 