#!/usr/bin/env python3
"""
测试转换后的TensorFlow Lite模型
验证模型是否正确转换并可以正常推理
"""

import numpy as np
import tensorflow as tf
from PIL import Image
import os

def load_and_test_tflite_model(model_path):
    """加载并测试TensorFlow Lite模型"""
    
    if not os.path.exists(model_path):
        print(f"❌ 模型文件不存在: {model_path}")
        return False
    
    try:
        # 加载TFLite模型
        interpreter = tf.lite.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()
        
        # 获取输入输出详情
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        print("✅ TensorFlow Lite模型加载成功")
        print(f"📊 模型信息:")
        print(f"   输入形状: {input_details[0]['shape']}")
        print(f"   输入数据类型: {input_details[0]['dtype']}")
        print(f"   输出形状: {output_details[0]['shape']}")
        print(f"   输出数据类型: {output_details[0]['dtype']}")
        
        # 创建测试数据
        input_shape = input_details[0]['shape']
        test_data = np.random.rand(*input_shape).astype(np.float32)
        
        print(f"\n🧪 运行测试推理...")
        
        # 设置输入
        interpreter.set_tensor(input_details[0]['index'], test_data)
        
        # 运行推理
        interpreter.invoke()
        
        # 获取输出
        output_data = interpreter.get_tensor(output_details[0]['index'])
        
        print(f"✅ 推理成功完成")
        print(f"📈 输出值: {output_data[0]}")
        print(f"📏 输出形状: {output_data.shape}")
        
        # 如果输出是归一化的角度值，显示转换后的角度
        if len(output_data[0]) == 1:
            normalized_angle = output_data[0][0]
            # 根据训练时的归一化方式转换（这里假设是tanh输出）
            angle_degrees = (normalized_angle + 1.0) * 180.0
            print(f"🎯 预测角度: {angle_degrees:.2f}°")
        
        return True
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        return False

def create_test_image_and_predict(model_path):
    """创建测试图像并进行预测"""
    try:
        # 创建一个简单的测试图像
        test_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        test_image_pil = Image.fromarray(test_image)
        
        # 保存测试图像
        test_image_path = "test_image.png"
        test_image_pil.save(test_image_path)
        print(f"📸 创建测试图像: {test_image_path}")
        
        # 加载TFLite模型并预测
        interpreter = tf.lite.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()
        
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        # 预处理图像
        input_data = np.array(test_image, dtype=np.float32) / 255.0
        input_data = np.expand_dims(input_data, axis=0)  # 添加batch维度
        
        # 运行推理
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        
        # 获取结果
        output_data = interpreter.get_tensor(output_details[0]['index'])
        predicted_angle = output_data[0][0]
        
        print(f"🎯 对测试图像的预测结果: {predicted_angle:.4f}")
        
        # 清理测试文件
        os.remove(test_image_path)
        
        return True
        
    except Exception as e:
        print(f"❌ 图像测试失败: {e}")
        return False

def main():
    print("🚀 RotNet iOS模型转换测试")
    print("=" * 50)
    
    # 测试转换后的模型
    tflite_model_path = "./converted_models/rotnet_custom_resnet50_regression.tflite"
    
    if load_and_test_tflite_model(tflite_model_path):
        print("\n🧪 运行图像预测测试...")
        create_test_image_and_predict(tflite_model_path)
    
    print("\n" + "=" * 50)
    print("✅ 测试完成！")
    print("\n📋 后续步骤:")
    print("1. 将 .tflite 模型文件复制到iOS项目中")
    print("2. 在iOS项目中添加TensorFlow Lite依赖")
    print("3. 使用提供的Swift代码集成模型")
    print("4. 根据实际需求调整预处理和后处理逻辑")
    
    print(f"\n📁 转换后的文件:")
    if os.path.exists("./converted_models"):
        for file in os.listdir("./converted_models"):
            file_path = os.path.join("./converted_models", file)
            size_mb = os.path.getsize(file_path) / (1024 * 1024)
            print(f"   📄 {file} ({size_mb:.1f}MB)")

if __name__ == "__main__":
    main()