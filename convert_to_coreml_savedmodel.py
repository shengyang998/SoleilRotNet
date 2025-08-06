#!/usr/bin/env python3
"""
将RotNet Keras模型转换为Core ML格式，用于iOS/macOS部署
使用SavedModel格式作为中间步骤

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
    
    # 简化的特征处理层（移除正则化和Dropout）
    x = Dense(1024, activation='relu', name='dense_1024')(x)
    x = tf.keras.layers.BatchNormalization(name='bn_1024')(x)
    
    x = Dense(512, activation='relu', name='dense_512')(x)
    x = tf.keras.layers.BatchNormalization(name='bn_512')(x)
    
    # 输出sin和cos（不使用Lambda层）
    angle_output = Dense(2, activation='tanh', name='angle_components')(x)
    
    model = Model(inputs=base_model.input, outputs=angle_output, name='RotNet_Simple')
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
    
    # 简化的特征处理层（移除正则化和Dropout）
    x = Dense(1024, activation='relu', name='dense_1024')(x)
    x = tf.keras.layers.BatchNormalization(name='bn_1024')(x)
    
    x = Dense(512, activation='relu', name='dense_512')(x)
    x = tf.keras.layers.BatchNormalization(name='bn_512')(x)
    
    # 直接输出角度（回归）
    angle_output = Dense(1, activation='linear', name='angle_output')(x)
    
    model = Model(inputs=base_model.input, outputs=angle_output, name='RotNet_Regression_Simple')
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

def save_as_savedmodel(model, model_path, output_dir):
    """
    将模型保存为SavedModel格式
    """
    try:
        print(f"正在保存为SavedModel格式: {output_dir}")
        
        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存为SavedModel
        model.save(output_dir, save_format='tf')
        print(f"✓ SavedModel保存成功: {output_dir}")
        return True
    except Exception as e:
        print(f"❌ SavedModel保存失败: {e}")
        return False

def convert_savedmodel_to_coreml(savedmodel_dir, output_name, target_format="mlprogram"):
    """
    将SavedModel转换为Core ML格式
    """
    ct = install_coremltools()
    
    print(f"正在从SavedModel转换为Core ML: {savedmodel_dir}")
    
    # 设置输出文件
    if target_format == "mlprogram":
        output_file = f"{output_name}.mlpackage"
        min_deployment_target = ct.target.iOS15
        print("目标格式: ML Program (.mlpackage) - 支持iOS 15+/macOS 12+")
    else:
        output_file = f"{output_name}.mlmodel"
        min_deployment_target = ct.target.iOS13
        print("目标格式: Neural Network (.mlmodel) - 支持iOS 13+/macOS 10.15+")
    
    try:
        # 定义图像输入类型
        image_input = ct.ImageType(
            name="input_1",  # ResNet50的默认输入名称
            shape=(1, 224, 224, 3),
            bias=[-103.939, -116.779, -123.68],  # ImageNet mean (BGR order)
            scale=1.0,
            color_layout=ct.colorlayout.BGR
        )
        
        # 转换模型
        coreml_model = ct.convert(
            savedmodel_dir,
            source="tensorflow",
            inputs=[image_input],
            convert_to=target_format,
            minimum_deployment_target=min_deployment_target,
            compute_precision=ct.precision.FLOAT16,
        )
        
        # 设置模型元数据
        coreml_model.author = "RotNet Model Converter"
        if 'regression' in output_name:
            coreml_model.short_description = "RotNet rotation angle regression model"
        else:
            coreml_model.short_description = "RotNet rotation angle prediction model (sin/cos output)"
        coreml_model.version = "1.0"
        
        # 设置输入输出描述
        coreml_model.input_description["input_1"] = "Input image for rotation angle prediction (224x224 RGB)"
        
        for output_key in coreml_model.output_description:
            if 'regression' in output_name:
                coreml_model.output_description[output_key] = "Predicted rotation angle in degrees"
            else:
                coreml_model.output_description[output_key] = "Sin/cos components of rotation angle"
        
        # 保存模型
        coreml_model.save(output_file)
        print(f"✓ Core ML模型转换成功!")
        print(f"  - 输出文件: {output_file}")
        print(f"  - 文件大小: {os.path.getsize(output_file) / (1024*1024):.1f} MB")
        
        return output_file
        
    except Exception as e:
        print(f"❌ Core ML转换失败: {e}")
        return None

def convert_model_complete(model_path):
    """
    完整的模型转换流程
    """
    print(f"开始转换模型: {model_path}")
    
    # 根据模型文件名判断模型类型
    if 'regression' in model_path:
        print("检测到回归模型")
        model = create_simple_regression_model()
        model_type = "regression"
    else:
        print("检测到分类模型")
        model = create_simple_rotnet_model()
        model_type = "classification"
    
    # 加载权重
    if not load_model_weights(model, model_path):
        return []
    
    print(f"✓ 模型重建成功")
    print(f"  - 输入形状: {model.input_shape}")
    print(f"  - 输出形状: {model.output_shape}")
    print(f"  - 参数数量: {model.count_params():,}")
    
    # 设置文件名
    base_name = os.path.splitext(os.path.basename(model_path))[0]
    savedmodel_dir = f"savedmodel_{base_name}"
    
    # 保存为SavedModel
    if not save_as_savedmodel(model, model_path, savedmodel_dir):
        return []
    
    successful_conversions = []
    
    # 转换为ML Program格式
    print(f"\n转换为ML Program格式...")
    mlprogram_file = convert_savedmodel_to_coreml(
        savedmodel_dir, 
        f"{base_name}_coreml", 
        "mlprogram"
    )
    if mlprogram_file:
        successful_conversions.append(mlprogram_file)
    
    # 转换为Neural Network格式
    print(f"\n转换为Neural Network格式...")
    neuralnet_file = convert_savedmodel_to_coreml(
        savedmodel_dir, 
        f"{base_name}_neuralnet", 
        "neuralnetwork"
    )
    if neuralnet_file:
        successful_conversions.append(neuralnet_file)
    
    # 清理临时文件
    try:
        import shutil
        shutil.rmtree(savedmodel_dir)
        print(f"✓ 清理临时文件: {savedmodel_dir}")
    except Exception as e:
        print(f"⚠ 清理临时文件失败: {e}")
    
    return successful_conversions

def create_usage_example():
    """
    创建使用示例代码
    """
    swift_code = '''
// iOS/macOS Swift代码示例
import CoreML
import Vision
import UIKit

class RotNetPredictor {
    private var model: MLModel?
    
    init(modelName: String) {
        guard let modelURL = Bundle.main.url(forResource: modelName, withExtension: "mlpackage"),
              let model = try? MLModel(contentsOf: modelURL) else {
            print("Failed to load model: \\(modelName)")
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
            let input = try MLDictionaryFeatureProvider(dictionary: ["input_1": MLFeatureValue(pixelBuffer: pixelBuffer)])
            let output = try model.prediction(from: input)
            
            // 获取输出名称（可能因模型而异）
            let outputNames = output.featureNames
            
            for outputName in outputNames {
                if let outputValue = output.featureValue(for: outputName) {
                    if let multiArray = outputValue.multiArrayValue {
                        // 检查输出维度
                        if multiArray.count == 2 {
                            // 分类模型（sin/cos输出）
                            let sinValue = multiArray[0].doubleValue
                            let cosValue = multiArray[1].doubleValue
                            let angle = atan2(sinValue, cosValue) * 180 / .pi
                            return angle < 0 ? angle + 360 : angle
                        } else if multiArray.count == 1 {
                            // 回归模型（直接角度输出）
                            return multiArray[0].doubleValue
                        }
                    }
                }
            }
            
        } catch {
            print("Prediction error: \\(error)")
        }
        
        return nil
    }
}

extension UIImage {
    func pixelBuffer(width: Int, height: Int) -> CVPixelBuffer? {
        let attrs = [kCVPixelBufferCGImageCompatibilityKey: kCFBooleanTrue,
                     kCVPixelBufferCGBitmapContextCompatibilityKey: kCFBooleanTrue] as CFDictionary
        var pixelBuffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(kCFAllocatorDefault,
                                       width,
                                       height,
                                       kCVPixelFormatType_32ARGB,
                                       attrs,
                                       &pixelBuffer)
        
        guard status == kCVReturnSuccess else {
            return nil
        }
        
        CVPixelBufferLockBaseAddress(pixelBuffer!, CVPixelBufferLockFlags(rawValue: 0))
        let pixelData = CVPixelBufferGetBaseAddress(pixelBuffer!)
        
        let rgbColorSpace = CGColorSpaceCreateDeviceRGB()
        let context = CGContext(data: pixelData,
                              width: width,
                              height: height,
                              bitsPerComponent: 8,
                              bytesPerRow: CVPixelBufferGetBytesPerRow(pixelBuffer!),
                              space: rgbColorSpace,
                              bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue)
        
        context?.translateBy(x: 0, y: CGFloat(height))
        context?.scaleBy(x: 1, y: -1)
        
        UIGraphicsPushContext(context!)
        self.draw(in: CGRect(x: 0, y: 0, width: width, height: height))
        UIGraphicsPopContext()
        CVPixelBufferUnlockBaseAddress(pixelBuffer!, CVPixelBufferLockFlags(rawValue: 0))
        
        return pixelBuffer
    }
}

// 使用示例
class ViewController: UIViewController {
    private let rotnetPredictor = RotNetPredictor(modelName: "rotnet_custom_resnet50_coreml")
    
    func analyzeImage(_ image: UIImage) {
        if let angle = rotnetPredictor.predictRotation(image: image) {
            print("Predicted rotation angle: \\(angle)°")
        } else {
            print("Failed to predict rotation")
        }
    }
}
'''
    
    with open('RotNetUsageExample.swift', 'w') as f:
        f.write(swift_code)
    
    print("✓ 已创建Swift使用示例: RotNetUsageExample.swift")

def main():
    """主函数"""
    print("=" * 60)
    print("RotNet Keras模型转Core ML转换工具 (SavedModel版)")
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
    
    all_successful_conversions = []
    
    # 转换每个模型
    for model_file in available_models:
        print(f"\n{'='*60}")
        print(f"转换模型: {model_file}")
        print(f"{'='*60}")
        
        successful_conversions = convert_model_complete(model_file)
        all_successful_conversions.extend(successful_conversions)
    
    # 创建使用示例
    if all_successful_conversions:
        print(f"\n{'='*60}")
        print("创建使用示例")
        print("=" * 60)
        create_usage_example()
    
    print(f"\n{'='*60}")
    print("转换完成!")
    print("=" * 60)
    
    if all_successful_conversions:
        print(f"\n✓ 成功转换了 {len(all_successful_conversions)} 个模型:")
        for file in all_successful_conversions:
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