#!/usr/bin/env python3
"""
将RotNet Keras模型转换为Core ML格式，用于iOS/macOS部署
最终版本 - 简化转换过程，明确指定源框架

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
from tensorflow.keras.layers import Dense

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

def create_simple_rotnet_model(input_shape=(224, 224, 3)):
    """
    创建简化的RotNet模型结构（移除Lambda层和复杂操作）
    """
    print("创建简化RotNet模型架构...")
    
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
    
    # 简化的特征处理层
    x = Dense(1024, activation='relu')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    
    x = Dense(512, activation='relu')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    
    # 输出sin和cos（不使用Lambda层）
    angle_output = Dense(2, activation='tanh', name='angle_components')(x)
    
    model = Model(inputs=base_model.input, outputs=angle_output)
    return model

def create_simple_regression_model(input_shape=(224, 224, 3)):
    """
    创建简化的回归模型结构
    """
    print("创建简化回归模型架构...")
    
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
    
    # 简化的特征处理层
    x = Dense(1024, activation='relu')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    
    x = Dense(512, activation='relu')(x)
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

def convert_to_coreml_simple(model_path, output_name=None):
    """
    简化的Core ML转换函数
    """
    ct = install_coremltools()
    
    print(f"正在处理模型: {model_path}")
    
    # 根据模型文件名判断模型类型
    if 'regression' in model_path:
        print("检测到回归模型")
        model = create_simple_regression_model()
    else:
        print("检测到分类模型")
        model = create_simple_rotnet_model()
    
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
    
    output_file = f"{output_name}.mlpackage"
    
    print(f"正在转换模型...")
    
    try:
        # 定义图像输入类型
        # 使用标准的ImageNet预处理参数
        image_input = ct.ImageType(
            name="image",
            shape=(1, 224, 224, 3),
            bias=[-103.939, -116.779, -123.68],  # ImageNet mean (BGR order)
            scale=1.0,
            color_layout=ct.colorlayout.BGR
        )
        
        # 转换模型，明确指定源框架
        coreml_model = ct.convert(
            model,
            source="tensorflow",  # 明确指定源框架
            inputs=[image_input],
            convert_to="mlprogram",
            minimum_deployment_target=ct.target.iOS15,
            compute_precision=ct.precision.FLOAT16,
        )
        
        # 设置模型元数据
        coreml_model.author = "RotNet Model Converter"
        if 'regression' in model_path:
            coreml_model.short_description = "RotNet rotation angle regression model"
        else:
            coreml_model.short_description = "RotNet rotation angle prediction model (sin/cos output)"
        coreml_model.version = "1.0"
        
        # 设置输入输出描述
        coreml_model.input_description["image"] = "Input image for rotation angle prediction (224x224 RGB)"
        
        for output_name in coreml_model.output_description:
            if 'regression' in model_path:
                coreml_model.output_description[output_name] = "Predicted rotation angle in degrees"
            else:
                coreml_model.output_description[output_name] = "Sin/cos components of rotation angle"
        
        # 保存模型
        coreml_model.save(output_file)
        print(f"✓ 模型转换成功!")
        print(f"  - 输出文件: {output_file}")
        print(f"  - 文件大小: {os.path.getsize(output_file) / (1024*1024):.1f} MB")
        
        return output_file
        
    except Exception as e:
        print(f"❌ 模型转换失败: {e}")
        return None

def convert_to_neuralnetwork(model_path, output_name=None):
    """
    转换为Neural Network格式（更好的兼容性）
    """
    ct = install_coremltools()
    
    print(f"正在转换为Neural Network格式: {model_path}")
    
    # 根据模型文件名判断模型类型
    if 'regression' in model_path:
        model = create_simple_regression_model()
    else:
        model = create_simple_rotnet_model()
    
    # 加载权重
    if not load_model_weights(model, model_path):
        return None
    
    # 设置输出文件名
    if output_name is None:
        base_name = os.path.splitext(os.path.basename(model_path))[0]
        output_name = f"{base_name}_neuralnet"
    
    output_file = f"{output_name}.mlmodel"
    
    try:
        # 定义图像输入类型
        image_input = ct.ImageType(
            name="image",
            shape=(1, 224, 224, 3),
            bias=[-103.939, -116.779, -123.68],
            scale=1.0,
            color_layout=ct.colorlayout.BGR
        )
        
        # 转换为Neural Network格式
        coreml_model = ct.convert(
            model,
            source="tensorflow",
            inputs=[image_input],
            convert_to="neuralnetwork",
            minimum_deployment_target=ct.target.iOS13,
        )
        
        # 设置模型元数据
        coreml_model.author = "RotNet Model Converter"
        if 'regression' in model_path:
            coreml_model.short_description = "RotNet rotation angle regression model (Neural Network)"
        else:
            coreml_model.short_description = "RotNet rotation angle prediction model (Neural Network)"
        coreml_model.version = "1.0"
        
        # 保存模型
        coreml_model.save(output_file)
        print(f"✓ Neural Network模型转换成功!")
        print(f"  - 输出文件: {output_file}")
        print(f"  - 文件大小: {os.path.getsize(output_file) / (1024*1024):.1f} MB")
        
        return output_file
        
    except Exception as e:
        print(f"❌ Neural Network模型转换失败: {e}")
        return None

def create_usage_example():
    """
    创建使用示例代码
    """
    swift_code = '''
// iOS/macOS Swift代码示例
import CoreML
import Vision

class RotNetPredictor {
    private var model: MLModel?
    
    init() {
        guard let modelURL = Bundle.main.url(forResource: "rotnet_custom_resnet50_coreml", withExtension: "mlpackage"),
              let model = try? MLModel(contentsOf: modelURL) else {
            print("Failed to load model")
            return
        }
        self.model = model
    }
    
    func predictRotation(image: UIImage) -> Double? {
        guard let model = self.model,
              let pixelBuffer = image.pixelBuffer(width: 224, height: 224) else {
            return nil
        }
        
        do {
            let input = try MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(pixelBuffer: pixelBuffer)])
            let output = try model.prediction(from: input)
            
            // 对于分类模型（sin/cos输出）
            if let sinCosArray = output.featureValue(for: "angle_components")?.multiArrayValue {
                let sinValue = sinCosArray[0].doubleValue
                let cosValue = sinCosArray[1].doubleValue
                let angle = atan2(sinValue, cosValue) * 180 / .pi
                return angle < 0 ? angle + 360 : angle
            }
            
            // 对于回归模型（直接角度输出）
            if let angleValue = output.featureValue(for: "angle_output")?.doubleValue {
                return angleValue
            }
            
        } catch {
            print("Prediction error: \\(error)")
        }
        
        return nil
    }
}

extension UIImage {
    func pixelBuffer(width: Int, height: Int) -> CVPixelBuffer? {
        // 实现图像转换为CVPixelBuffer的代码
        // 这里需要实现具体的转换逻辑
        return nil
    }
}
'''
    
    with open('RotNetUsageExample.swift', 'w') as f:
        f.write(swift_code)
    
    print("✓ 已创建Swift使用示例: RotNetUsageExample.swift")

def main():
    """主函数"""
    print("=" * 60)
    print("RotNet Keras模型转Core ML转换工具 (最终版)")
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
    
    successful_conversions = []
    
    # 转换每个模型
    for model_file in available_models:
        print(f"\n{'='*60}")
        print(f"转换模型: {model_file}")
        print(f"{'='*60}")
        
        base_name = os.path.splitext(os.path.basename(model_file))[0]
        
        # 1. ML Program格式转换
        print("\n1. ML Program格式转换 (iOS 15+/macOS 12+)")
        mlprogram_file = convert_to_coreml_simple(model_file, f"{base_name}_coreml")
        if mlprogram_file:
            successful_conversions.append(mlprogram_file)
        
        # 2. Neural Network格式转换
        print(f"\n2. Neural Network格式转换 (iOS 13+/macOS 10.15+)")
        neuralnet_file = convert_to_neuralnetwork(model_file, f"{base_name}_neuralnet")
        if neuralnet_file:
            successful_conversions.append(neuralnet_file)
    
    # 创建使用示例
    if successful_conversions:
        print(f"\n{'='*60}")
        print("创建使用示例")
        print("=" * 60)
        create_usage_example()
    
    print(f"\n{'='*60}")
    print("转换完成!")
    print("=" * 60)
    
    if successful_conversions:
        print(f"\n✓ 成功转换了 {len(successful_conversions)} 个模型:")
        for file in successful_conversions:
            size_mb = os.path.getsize(file) / (1024*1024)
            print(f"  - {file} ({size_mb:.1f} MB)")
        
        print("\n生成的文件说明:")
        print("- .mlpackage: ML Program格式，支持iOS 15+/macOS 12+，功能最全")
        print("- .mlmodel: Neural Network格式，支持iOS 13+/macOS 10.15+，兼容性更好")
        
        print("\n集成到iOS/macOS应用:")
        print("1. 将.mlpackage或.mlmodel文件拖入Xcode项目")
        print("2. 使用提供的Swift示例代码")
        print("3. 对于分类模型，输出是sin/cos值，需要转换为角度")
        print("4. 对于回归模型，输出直接是角度值")
        print("5. 参考Apple官方文档: https://developer.apple.com/machine-learning/core-ml/")
    else:
        print("\n❌ 没有成功转换任何模型")
        print("请检查错误信息并尝试解决问题")

if __name__ == "__main__":
    main() 