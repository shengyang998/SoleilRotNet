# iOS模型转换指南 - RotNet项目

本指南介绍如何将RotNet项目中的Keras模型转换为iOS兼容的格式。

## 概述

我们成功创建了一个完整的转换系统，可以将Keras模型转换为iOS兼容的格式。目前支持以下格式：

1. **TensorFlow Lite (.tflite)** - ✅ 转换成功
2. **CoreML (.mlmodel)** - ⚠️ 由于版本兼容性问题暂时不可用
3. **SavedModel** - ⚠️ Keras 3兼容性问题

## 已转换的模型

### RotNet自定义ResNet50回归模型

- **原始模型**: `models/rotnet_custom_resnet50_regression.keras` (558MB)
- **转换后的TFLite模型**: `converted_models/rotnet_custom_resnet50_regression.tflite` (66MB)
- **压缩率**: 88% 大小减少

### 模型特性

- **输入**: 224x224x3 RGB图像
- **输出**: 单个浮点值（旋转角度的归一化表示）
- **架构**: 基于ResNet50的自定义回归模型
- **用途**: 预测图像的旋转角度以进行自动纠正

## 使用方法

### 1. 安装依赖

```bash
# 安装所需的Python包
pip install -r requirements.txt

# 下载模型文件（如果使用Git LFS）
git lfs install
git lfs pull
```

### 2. 单个模型转换

```bash
# 转换单个模型为TensorFlow Lite格式
python3 keras_to_ios_converter.py models/rotnet_custom_resnet50_regression.keras --output ./converted_models --formats tflite

# 尝试转换为CoreML格式（可能因兼容性问题失败）
python3 keras_to_ios_converter.py models/rotnet_custom_resnet50_regression.keras --output ./converted_models --formats coreml

# 转换为多种格式
python3 keras_to_ios_converter.py models/rotnet_custom_resnet50_regression.keras --output ./converted_models --formats tflite coreml
```

### 3. 批量转换

```bash
# 批量转换models目录中的所有模型
python3 keras_to_ios_converter.py models/ --output ./converted_models --batch --formats tflite
```

## iOS集成

### TensorFlow Lite集成

TensorFlow Lite是目前推荐的iOS部署方式，因为转换成功且模型体积小。

#### 1. 在iOS项目中添加TensorFlow Lite

在你的iOS项目的`Podfile`中添加：

```ruby
pod 'TensorFlowLiteSwift'
```

#### 2. 加载和使用模型

```swift
import TensorFlowLite

class RotNetPredictor {
    private var interpreter: Interpreter?
    
    init() {
        guard let modelPath = Bundle.main.path(forResource: "rotnet_custom_resnet50_regression", ofType: "tflite") else {
            print("Failed to load model file")
            return
        }
        
        do {
            interpreter = try Interpreter(modelPath: modelPath)
            try interpreter?.allocateTensors()
        } catch {
            print("Failed to create interpreter: \\(error)")
        }
    }
    
    func predictRotation(image: UIImage) -> Float? {
        guard let interpreter = interpreter else { return nil }
        
        // 预处理图像到224x224
        guard let resizedImage = image.resized(to: CGSize(width: 224, height: 224)),
              let pixelBuffer = resizedImage.pixelBuffer() else {
            return nil
        }
        
        // 转换为模型输入格式
        let inputData = Data(copyingBufferOf: pixelBuffer.normalized())
        
        do {
            // 设置输入
            try interpreter.copy(inputData, toInputAt: 0)
            
            // 运行推理
            try interpreter.invoke()
            
            // 获取输出
            let outputTensor = try interpreter.output(at: 0)
            let results = outputTensor.data.toArray(type: Float32.self)
            
            // 转换归一化输出到角度（如果需要）
            return results[0]
            
        } catch {
            print("Failed to run inference: \\(error)")
            return nil
        }
    }
}
```

### CoreML集成（备用方案）

如果CoreML转换成功，可以这样使用：

```swift
import CoreML
import Vision

class CoreMLRotNetPredictor {
    private var model: MLModel?
    
    init() {
        guard let modelURL = Bundle.main.url(forResource: "rotnet_custom_resnet50_regression", withExtension: "mlmodel") else {
            print("Failed to load model file")
            return
        }
        
        do {
            model = try MLModel(contentsOf: modelURL)
        } catch {
            print("Failed to load CoreML model: \\(error)")
        }
    }
    
    func predictRotation(image: UIImage) -> Float? {
        guard let model = model else { return nil }
        
        // 使用Vision框架进行预测
        // ... 实现细节
        
        return nil
    }
}
```

## 自定义函数

模型使用了以下自定义函数，在转换过程中已经处理：

1. `angle_loss`: 结合余弦相似度和MSE的损失函数
2. `angle_error`: 计算角度误差（度数）
3. `angle_error_normalized`: 计算归一化角度误差

## 文件结构

```
workspace/
├── models/
│   └── rotnet_custom_resnet50_regression.keras    # 原始Keras模型
├── converted_models/
│   └── rotnet_custom_resnet50_regression.tflite   # 转换后的TFLite模型
├── keras_to_ios_converter.py                      # 主转换脚本
├── convert_to_coreml_simple.py                    # 简化的转换脚本
└── requirements.txt                               # 更新后的依赖列表
```

## 故障排除

### 常见问题

1. **CoreML转换失败**: 
   - 原因：TensorFlow 2.20.0与coremltools兼容性问题
   - 解决方案：使用TensorFlow Lite格式，在iOS上性能同样优秀

2. **模型加载失败**:
   - 确保Git LFS已安装并拉取了模型文件
   - 检查自定义函数是否正确定义

3. **依赖问题**:
   - 使用`--break-system-packages`标志安装包
   - 确保TensorFlow版本兼容

### 性能优化

转换后的TensorFlow Lite模型具有以下优势：

- **体积减少**: 从558MB减少到66MB（88%压缩）
- **移动优化**: 专门为移动设备优化
- **硬件加速**: 支持iOS设备的GPU和Neural Engine加速

## 下一步

1. 在iOS项目中集成TensorFlow Lite模型
2. 实现图像预处理和后处理逻辑
3. 测试模型在实际设备上的性能
4. 考虑进一步的模型优化（量化等）

## 技术支持

如果遇到问题，请检查：
1. TensorFlow和相关库的版本兼容性
2. 模型文件是否完整下载
3. iOS项目的TensorFlow Lite集成是否正确