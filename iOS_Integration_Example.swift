import UIKit
import TensorFlowLite

/**
 * RotNet iOS集成示例
 * 展示如何在iOS应用中使用转换后的TensorFlow Lite模型
 */

class RotNetPredictor {
    private var interpreter: Interpreter?
    private let modelFileName = "rotnet_custom_resnet50_regression"
    
    init() {
        setupModel()
    }
    
    private func setupModel() {
        guard let modelPath = Bundle.main.path(forResource: modelFileName, ofType: "tflite") else {
            print("❌ 无法找到模型文件: \(modelFileName).tflite")
            return
        }
        
        do {
            // 创建解释器
            interpreter = try Interpreter(modelPath: modelPath)
            
            // 分配张量
            try interpreter?.allocateTensors()
            
            print("✅ RotNet模型加载成功")
            
            // 打印模型信息
            if let interpreter = interpreter {
                print("📊 模型信息:")
                print("   输入张量数量: \(interpreter.inputTensorCount)")
                print("   输出张量数量: \(interpreter.outputTensorCount)")
                
                if let inputTensor = try? interpreter.input(at: 0) {
                    print("   输入形状: \(inputTensor.shape)")
                    print("   输入数据类型: \(inputTensor.dataType)")
                }
                
                if let outputTensor = try? interpreter.output(at: 0) {
                    print("   输出形状: \(outputTensor.shape)")
                    print("   输出数据类型: \(outputTensor.dataType)")
                }
            }
            
        } catch {
            print("❌ 模型加载失败: \(error)")
        }
    }
    
    /**
     * 预测图像的旋转角度
     * @param image: 输入的UIImage
     * @return: 预测的旋转角度（归一化值，需要进一步处理）
     */
    func predictRotation(image: UIImage) -> Float? {
        guard let interpreter = interpreter else {
            print("❌ 模型未正确加载")
            return nil
        }
        
        // 1. 预处理图像
        guard let preprocessedData = preprocessImage(image) else {
            print("❌ 图像预处理失败")
            return nil
        }
        
        do {
            // 2. 设置模型输入
            try interpreter.copy(preprocessedData, toInputAt: 0)
            
            // 3. 运行推理
            try interpreter.invoke()
            
            // 4. 获取输出
            let outputTensor = try interpreter.output(at: 0)
            let results = outputTensor.data.toArray(type: Float32.self)
            
            if !results.isEmpty {
                let normalizedAngle = results[0]
                print("🔍 预测结果: \(normalizedAngle) (归一化值)")
                return normalizedAngle
            }
            
        } catch {
            print("❌ 推理失败: \(error)")
        }
        
        return nil
    }
    
    /**
     * 预处理图像为模型输入格式
     * 将图像调整为224x224并归一化到[0,1]范围
     */
    private func preprocessImage(_ image: UIImage) -> Data? {
        // 调整图像大小到224x224
        guard let resizedImage = image.resized(to: CGSize(width: 224, height: 224)) else {
            return nil
        }
        
        // 转换为像素缓冲区
        guard let pixelBuffer = resizedImage.pixelBuffer() else {
            return nil
        }
        
        // 提取RGB像素数据并归一化
        var inputData = Data()
        
        CVPixelBufferLockBaseAddress(pixelBuffer, CVPixelBufferLockFlags(rawValue: 0))
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, CVPixelBufferLockFlags(rawValue: 0)) }
        
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        
        guard let baseAddress = CVPixelBufferGetBaseAddress(pixelBuffer) else {
            return nil
        }
        
        let buffer = baseAddress.assumingMemoryBound(to: UInt8.self)
        
        // 转换BGRA到RGB并归一化
        for y in 0..<height {
            for x in 0..<width {
                let pixelIndex = y * bytesPerRow + x * 4
                
                let blue = Float32(buffer[pixelIndex]) / 255.0
                let green = Float32(buffer[pixelIndex + 1]) / 255.0
                let red = Float32(buffer[pixelIndex + 2]) / 255.0
                
                // 添加RGB值（注意顺序）
                inputData.append(Data(bytes: &red, count: MemoryLayout<Float32>.size))
                inputData.append(Data(bytes: &green, count: MemoryLayout<Float32>.size))
                inputData.append(Data(bytes: &blue, count: MemoryLayout<Float32>.size))
            }
        }
        
        return inputData
    }
    
    /**
     * 将归一化的输出转换为实际角度
     * 根据模型的训练方式，可能需要调整转换公式
     */
    func denormalizeAngle(_ normalizedValue: Float) -> Float {
        // 这里的转换公式取决于训练时的归一化方式
        // 需要根据实际情况调整
        return normalizedValue * 180.0 + 180.0
    }
}

// MARK: - UIImage扩展

extension UIImage {
    /**
     * 调整图像大小
     */
    func resized(to size: CGSize) -> UIImage? {
        UIGraphicsBeginImageContextWithOptions(size, false, 0.0)
        defer { UIGraphicsEndImageContext() }
        
        draw(in: CGRect(origin: .zero, size: size))
        return UIGraphicsGetImageFromCurrentImageContext()
    }
    
    /**
     * 转换为像素缓冲区
     */
    func pixelBuffer() -> CVPixelBuffer? {
        let attrs = [
            kCVPixelBufferCGImageCompatibilityKey: kCFBooleanTrue,
            kCVPixelBufferCGBitmapContextCompatibilityKey: kCFBooleanTrue
        ] as CFDictionary
        
        var pixelBuffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            Int(size.width),
            Int(size.height),
            kCVPixelFormatType_32ARGB,
            attrs,
            &pixelBuffer
        )
        
        guard status == kCVReturnSuccess, let buffer = pixelBuffer else {
            return nil
        }
        
        CVPixelBufferLockBaseAddress(buffer, CVPixelBufferLockFlags(rawValue: 0))
        defer { CVPixelBufferUnlockBaseAddress(buffer, CVPixelBufferLockFlags(rawValue: 0)) }
        
        let pixelData = CVPixelBufferGetBaseAddress(buffer)
        let rgbColorSpace = CGColorSpaceCreateDeviceRGB()
        
        guard let context = CGContext(
            data: pixelData,
            width: Int(size.width),
            height: Int(size.height),
            bitsPerComponent: 8,
            bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
            space: rgbColorSpace,
            bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue
        ) else {
            return nil
        }
        
        context.translateBy(x: 0, y: size.height)
        context.scaleBy(x: 1.0, y: -1.0)
        
        UIGraphicsPushContext(context)
        draw(in: CGRect(origin: .zero, size: size))
        UIGraphicsPopContext()
        
        return buffer
    }
}

// MARK: - Data扩展

extension Data {
    /**
     * 将Data转换为指定类型的数组
     */
    func toArray<T>(type: T.Type) -> [T] where T: ExpressibleByIntegerLiteral {
        var array = Array<T>(repeating: 0, count: count / MemoryLayout<T>.stride)
        _ = array.withUnsafeMutableBytes { copyBytes(to: $0) }
        return array
    }
}

// MARK: - 使用示例

class ViewController: UIViewController {
    private let rotNetPredictor = RotNetPredictor()
    
    @IBAction func analyzeImage(_ sender: UIButton) {
        // 假设你有一个图像
        guard let image = UIImage(named: "test_image") else { return }
        
        // 预测旋转角度
        if let normalizedAngle = rotNetPredictor.predictRotation(image: image) {
            let actualAngle = rotNetPredictor.denormalizeAngle(normalizedAngle)
            print("🎯 预测的旋转角度: \(actualAngle)°")
            
            // 根据预测结果旋转图像
            let correctedImage = image.rotated(by: -actualAngle)
            // 显示纠正后的图像...
        }
    }
}

extension UIImage {
    /**
     * 旋转图像
     */
    func rotated(by degrees: Float) -> UIImage? {
        let radians = CGFloat(degrees * .pi / 180.0)
        
        let rotatedViewBox = UIView(frame: CGRect(origin: .zero, size: size))
        rotatedViewBox.transform = CGAffineTransform(rotationAngle: radians)
        let rotatedSize = rotatedViewBox.frame.size
        
        UIGraphicsBeginImageContextWithOptions(rotatedSize, false, scale)
        defer { UIGraphicsEndImageContext() }
        
        guard let context = UIGraphicsGetCurrentContext() else { return nil }
        
        let origin = CGPoint(x: rotatedSize.width / 2.0, y: rotatedSize.height / 2.0)
        context.translateBy(x: origin.x, y: origin.y)
        context.rotate(by: radians)
        
        draw(in: CGRect(
            x: -size.width / 2.0,
            y: -size.height / 2.0,
            width: size.width,
            height: size.height
        ))
        
        return UIGraphicsGetImageFromCurrentImageContext()
    }
}