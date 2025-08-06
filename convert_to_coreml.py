#!/usr/bin/env python3
"""
将RotNet Keras模型转换为Core ML格式，用于iOS/macOS部署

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
    
    print(f"正在加载Keras模型: {model_path}")
    
    # 加载Keras模型
    try:
        keras_model = keras.models.load_model(model_path)
        print(f"✓ 模型加载成功")
        print(f"  - 输入形状: {keras_model.input_shape}")
        print(f"  - 输出形状: {keras_model.output_shape}")
        print(f"  - 参数数量: {keras_model.count_params():,}")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return None
    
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
        # RotNet模型通常接受224x224的RGB图像
        input_shape = keras_model.input_shape
        if len(input_shape) == 4:  # (batch, height, width, channels)
            height, width, channels = input_shape[1], input_shape[2], input_shape[3]
            
            # 定义图像输入类型
            # 对于图像分类，通常需要归一化到[0,1]或[-1,1]
            image_input = ct.ImageType(
                name="image",
                shape=(1, height, width, channels),
                bias=[0, 0, 0],  # 假设输入已经归一化到[0,1]
                scale=1.0
            )
            inputs = [image_input]
        else:
            # 如果不是图像输入，使用通用张量类型
            inputs = None
        
        # 转换模型
        coreml_model = ct.convert(
            keras_model,
            inputs=inputs,
            convert_to=target_format,
            minimum_deployment_target=min_deployment_target,
            compute_precision=ct.precision.FLOAT16,  # 使用FP16减少模型大小
        )
        
        # 设置模型元数据
        coreml_model.author = "RotNet Model Converter"
        coreml_model.short_description = "RotNet rotation angle prediction model"
        coreml_model.version = "1.0"
        
        # 设置输入输出描述
        if hasattr(coreml_model, 'input_description'):
            for input_name in coreml_model.input_description:
                coreml_model.input_description[input_name] = "Input image for rotation angle prediction"
        
        if hasattr(coreml_model, 'output_description'):
            for output_name in coreml_model.output_description:
                coreml_model.output_description[output_name] = "Predicted rotation angle or class probabilities"
        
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
                    test_input = np.random.rand(height, width, channels).astype(np.float32)
                    if inputs:  # 图像输入
                        coreml_output = coreml_model.predict({"image": test_input})
                    else:
                        test_input_batch = np.expand_dims(test_input, axis=0)
                        coreml_output = coreml_model.predict({keras_model.input.name: test_input_batch})
                    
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
        print("1. 确保模型文件完整且可加载")
        print("2. 检查模型架构是否包含Core ML不支持的层")
        print("3. 尝试使用不同的转换参数")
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

def main():
    """主函数"""
    print("=" * 60)
    print("RotNet Keras模型转Core ML转换工具")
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
        
        # 标准转换
        print("\n1. 标准转换 (ML Program格式)")
        output_file = convert_keras_to_coreml(model_file)
        
        if output_file:
            print(f"\n2. 兼容性转换 (Neural Network格式)")
            # 也创建兼容性更好的Neural Network格式
            base_name = os.path.splitext(os.path.basename(model_file))[0]
            convert_keras_to_coreml(model_file, f"{base_name}_compatible", "neuralnetwork")
            
            print(f"\n3. 压缩优化")
            # 尝试压缩优化
            compressed_file = convert_with_compression(model_file, f"{base_name}_optimized")
    
    print(f"\n{'='*60}")
    print("转换完成!")
    print("=" * 60)
    print("\n生成的文件说明:")
    print("- .mlpackage: ML Program格式，支持iOS 15+/macOS 12+，功能最全")
    print("- .mlmodel: Neural Network格式，支持iOS 13+/macOS 10.15+，兼容性更好")
    print("- _compressed: 压缩优化版本，文件更小，适合移动设备")
    print("\n集成到iOS/macOS应用:")
    print("1. 将.mlpackage或.mlmodel文件拖入Xcode项目")
    print("2. 使用Core ML框架加载和使用模型")
    print("3. 参考Apple官方文档: https://developer.apple.com/machine-learning/core-ml/")

if __name__ == "__main__":
    main() 