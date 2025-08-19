#!/usr/bin/env python3
"""
Keras到iOS兼容模型转换器
支持CoreML和TensorFlow Lite两种格式
专门为RotNet项目设计
"""

import os
import sys
import numpy as np
import argparse
import tensorflow as tf
from tensorflow.keras.models import load_model
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def angle_loss(y_true, y_pred):
    """改进的损失函数，结合余弦相似度和MSE"""
    cosine_loss = 1.0 - tf.reduce_sum(y_true * y_pred, axis=1)
    mse_loss = tf.reduce_mean(tf.square(y_true - y_pred), axis=1)
    return tf.reduce_mean(cosine_loss + 0.1 * mse_loss)

def angle_error(y_true, y_pred):
    """Calculate angle error in degrees"""
    y_true = y_true / (tf.norm(y_true, axis=1, keepdims=True) + 1e-8)
    y_pred = y_pred / (tf.norm(y_pred, axis=1, keepdims=True) + 1e-8)
    
    y_true_angle = tf.math.atan2(y_true[:, 0], y_true[:, 1])
    y_pred_angle = tf.math.atan2(y_pred[:, 0], y_pred[:, 1])
    
    diff = y_true_angle - y_pred_angle
    diff = tf.math.atan2(tf.sin(diff), tf.cos(diff))
    
    return tf.abs(diff * 180.0 / np.pi)

def angle_error_normalized(y_true, y_pred):
    """Calculate angle error for normalized angles"""
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    
    y_true_angle = (y_true + 1.0) * 180.0
    y_pred_angle = (y_pred + 1.0) * 180.0
    
    diff = tf.abs(y_true_angle - y_pred_angle)
    return tf.minimum(360.0 - diff, diff)

def load_keras_model(model_path):
    """加载Keras模型，处理自定义对象"""
    custom_objects = {
        'angle_loss': angle_loss,
        'angle_error': angle_error,
        'angle_error_normalized': angle_error_normalized
    }
    
    try:
        # 首先尝试正常加载
        model = load_model(model_path, custom_objects=custom_objects)
        logger.info("Model loaded successfully with custom objects")
        return model
    except Exception as e:
        logger.warning(f"Failed to load with custom objects: {e}")
        try:
            # 尝试不编译模式加载
            model = load_model(model_path, custom_objects=custom_objects, compile=False)
            logger.info("Model loaded successfully without compilation")
            return model
        except Exception as e2:
            logger.error(f"Failed to load model: {e2}")
            return None

def convert_to_coreml(model, output_path):
    """转换为CoreML格式"""
    try:
        import coremltools as ct
        logger.info("CoreMLTools imported successfully")
        
        input_shape = model.input_shape[1:]
        logger.info(f"Model input shape: {input_shape}")
        
        # 使用TensorType而不是ImageType来避免兼容性问题
        inputs = [ct.TensorType(name="image", shape=input_shape)]
        
        # 转换模型
        logger.info("Converting to CoreML format...")
        coreml_model = ct.convert(
            model,
            inputs=inputs,
            minimum_deployment_target=ct.target.iOS13,
            convert_to="neuralnetwork"
        )
        
        # 添加元数据
        coreml_model.author = "RotNet Model Converter"
        coreml_model.license = "MIT"
        coreml_model.short_description = "Image rotation angle prediction model"
        coreml_model.version = "1.0"
        
        # 添加描述
        input_name = list(coreml_model.input_description.keys())[0]
        output_name = list(coreml_model.output_description.keys())[0]
        
        coreml_model.input_description[input_name] = "Input image (224x224x3) for rotation prediction"
        coreml_model.output_description[output_name] = "Predicted rotation as normalized value"
        
        # 保存模型
        coreml_model.save(output_path)
        
        # 显示大小信息
        original_size = os.path.getsize(model.filepath if hasattr(model, 'filepath') else 'unknown') / (1024 * 1024)
        converted_size = os.path.getsize(output_path) / (1024 * 1024)
        
        logger.info(f"CoreML model saved to: {output_path}")
        logger.info(f"Converted model size: {converted_size:.2f} MB")
        
        return True
        
    except ImportError:
        logger.warning("CoreMLTools not available, skipping CoreML conversion")
        return False
    except Exception as e:
        logger.error(f"CoreML conversion failed: {e}")
        return False

def convert_to_tflite(model, output_path):
    """转换为TensorFlow Lite格式"""
    try:
        logger.info("Converting to TensorFlow Lite format...")
        
        # 创建转换器
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        
        # 设置优化选项
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        
        # 设置支持的操作
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS,
            tf.lite.OpsSet.SELECT_TF_OPS
        ]
        
        # 转换模型
        tflite_model = converter.convert()
        
        # 保存模型
        tflite_path = output_path.replace('.mlmodel', '.tflite')
        with open(tflite_path, 'wb') as f:
            f.write(tflite_model)
        
        # 显示大小信息
        converted_size = len(tflite_model) / (1024 * 1024)
        
        logger.info(f"TensorFlow Lite model saved to: {tflite_path}")
        logger.info(f"Converted model size: {converted_size:.2f} MB")
        
        return True
        
    except Exception as e:
        logger.error(f"TensorFlow Lite conversion failed: {e}")
        return False

def convert_to_savedmodel(model, output_path):
    """转换为SavedModel格式（也可用于iOS）"""
    try:
        savedmodel_path = output_path.replace('.mlmodel', '_savedmodel')
        
        logger.info(f"Saving as SavedModel format to: {savedmodel_path}")
        
        # 使用tf.saved_model.save来保存模型
        tf.saved_model.save(model, savedmodel_path)
        
        # 计算大小
        total_size = 0
        for dirpath, dirnames, filenames in os.walk(savedmodel_path):
            for filename in filenames:
                filepath = os.path.join(dirpath, filename)
                total_size += os.path.getsize(filepath)
        
        converted_size = total_size / (1024 * 1024)
        logger.info(f"SavedModel saved to: {savedmodel_path}")
        logger.info(f"SavedModel size: {converted_size:.2f} MB")
        
        return True
        
    except Exception as e:
        logger.error(f"SavedModel conversion failed: {e}")
        return False

def convert_model(keras_model_path, output_dir=None, formats=['coreml', 'tflite', 'savedmodel']):
    """
    转换Keras模型到多种iOS兼容格式
    
    Args:
        keras_model_path: Keras模型路径
        output_dir: 输出目录（可选）
        formats: 要转换的格式列表
    """
    if not os.path.exists(keras_model_path):
        logger.error(f"Model file not found: {keras_model_path}")
        return False
    
    # 加载模型
    logger.info(f"Loading Keras model from: {keras_model_path}")
    model = load_keras_model(keras_model_path)
    
    if model is None:
        logger.error("Failed to load Keras model")
        return False
    
    logger.info(f"Model input shape: {model.input_shape}")
    logger.info(f"Model output shape: {model.output_shape}")
    
    # 设置输出目录
    if output_dir is None:
        output_dir = os.path.dirname(keras_model_path)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取基础文件名
    base_name = os.path.splitext(os.path.basename(keras_model_path))[0]
    
    success_count = 0
    
    # 转换为各种格式
    if 'coreml' in formats:
        coreml_path = os.path.join(output_dir, f"{base_name}.mlmodel")
        if convert_to_coreml(model, coreml_path):
            success_count += 1
    
    if 'tflite' in formats:
        tflite_path = os.path.join(output_dir, f"{base_name}.tflite")
        if convert_to_tflite(model, tflite_path):
            success_count += 1
    
    if 'savedmodel' in formats:
        savedmodel_path = os.path.join(output_dir, f"{base_name}_savedmodel")
        if convert_to_savedmodel(model, savedmodel_path):
            success_count += 1
    
    logger.info(f"Conversion completed. {success_count}/{len(formats)} formats converted successfully.")
    
    return success_count > 0

def batch_convert_models(models_dir, output_dir=None, formats=['coreml', 'tflite']):
    """批量转换目录中的所有Keras模型"""
    model_extensions = ['.h5', '.keras', '.hdf5']
    models_found = []
    
    for ext in model_extensions:
        models_found.extend([f for f in os.listdir(models_dir) if f.endswith(ext)])
    
    if not models_found:
        logger.warning(f"No Keras models found in {models_dir}")
        return False
    
    logger.info(f"Found {len(models_found)} models to convert: {models_found}")
    
    success_count = 0
    for model_file in models_found:
        model_path = os.path.join(models_dir, model_file)
        logger.info(f"\n=== Converting {model_file} ===")
        
        if convert_model(model_path, output_dir, formats):
            success_count += 1
    
    logger.info(f"\nBatch conversion completed. {success_count}/{len(models_found)} models converted successfully.")
    return success_count > 0

def main():
    parser = argparse.ArgumentParser(description='Convert Keras models to iOS compatible formats')
    parser.add_argument('input', help='Path to Keras model file or directory containing models')
    parser.add_argument('--output', help='Output directory for converted models')
    parser.add_argument('--formats', nargs='+', choices=['coreml', 'tflite', 'savedmodel'], 
                       default=['coreml', 'tflite'], help='Output formats to generate')
    parser.add_argument('--batch', action='store_true', help='Batch convert all models in directory')
    
    args = parser.parse_args()
    
    if args.batch or os.path.isdir(args.input):
        # 批量转换模式
        success = batch_convert_models(args.input, args.output, args.formats)
    else:
        # 单个文件转换模式
        success = convert_model(args.input, args.output, args.formats)
    
    if not success:
        logger.error("Conversion failed!")
        sys.exit(1)
    else:
        logger.info("All conversions completed successfully!")

if __name__ == "__main__":
    main()