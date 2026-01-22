from __future__ import print_function

import os
import sys
from glob import glob
import cv2
import numpy as np
import tensorflow as tf
# FIX: Removed ReduceLROnPlateau import (conflicts with CosineDecayRestarts schedule)
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, TensorBoard
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Lambda
from tensorflow.keras.optimizers import AdamW
from concurrent.futures import ThreadPoolExecutor
import threading
import datetime

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import RotNetDataGenerator

def preprocess_image(image_path):
    """预处理单个图像"""
    # 读取图像
    image = cv2.imread(image_path)
    if image is None:
        print(f"Warning: Could not read image {image_path}")
        return None
        
    # 转换为RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # 调整大小
    image = cv2.resize(image, (224, 224))
    
    # 创建processed目录
    processed_dir = os.path.join(os.path.dirname(image_path), 'processed')
    os.makedirs(processed_dir, exist_ok=True)
    
    # 生成处理后的文件路径
    filename = os.path.basename(image_path)
    processed_path = os.path.join(processed_dir, f'processed_{filename}')
    
    # 保存处理后的图像
    cv2.imwrite(processed_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    return processed_path

def get_custom_filenames(data_path, valid_extensions=('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')):
    """获取指定目录下的所有图片文件并进行预处理"""
    all_files = []
    processed_files = []
    files_to_process = []
    
    # 获取所有图片文件
    for ext in valid_extensions:
        all_files.extend(glob(os.path.join(data_path, f'*{ext}')))
    
    if not all_files:
        raise ValueError(f"No image files found in {data_path}")
    
    print(f"Found {len(all_files)} image files")
    
    # 创建processed目录
    processed_dir = os.path.join(data_path, 'processed')
    os.makedirs(processed_dir, exist_ok=True)
    
    # 检查每个文件是否已经处理过
    for file_path in all_files:
        processed_path = os.path.join(
            processed_dir, 
            f'processed_{os.path.basename(file_path)}'
        )
        if os.path.exists(processed_path):
            processed_files.append(processed_path)
        else:
            files_to_process.append(file_path)
    
    print(f"Found {len(processed_files)} already processed files")
    print(f"Need to process {len(files_to_process)} new files")
    
    # 如果有需要处理的文件，使用线程池处理
    if files_to_process:
        with ThreadPoolExecutor(max_workers=min(32, os.cpu_count() * 2)) as executor:
            # 使用tqdm显示进度条
            from tqdm import tqdm
            futures = list(tqdm(executor.map(preprocess_image, files_to_process), 
                              total=len(files_to_process),
                              desc="Processing images"))
            
            # 收集新处理的结果
            new_processed_files = [f for f in futures if f is not None]
            processed_files.extend(new_processed_files)
    
    if not processed_files:
        raise ValueError(f"No processed images found or created in {processed_dir}")
    
    print(f"Total processed files: {len(processed_files)}")
    
    # 随机分割训练集和测试集
    import random
    random.shuffle(processed_files)
    split_idx = int(len(processed_files) * 0.8)
    return processed_files[:split_idx], processed_files[split_idx:]

def create_model(input_shape):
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
    
    # 特征处理 - 增加更多层和正则化
    x = Dense(1024, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    
    x = Dense(512, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    
    # 输出sin和cos - 使用tanh激活函数限制输出范围
    angle_output = Dense(2, activation='tanh', name='angle_components')(x)
    
    # 归一化sin和cos向量 - 添加小的epsilon避免除零
    normalized = Lambda(
        lambda x: x / (tf.norm(x, axis=1, keepdims=True) + 1e-8),
        name='normalized_components'
    )(angle_output)
    
    model = Model(inputs=base_model.input, outputs=normalized)
    return model

def angle_loss(y_true, y_pred):
    """改进的损失函数，结合余弦相似度和MSE"""
    # 余弦相似度损失
    cosine_loss = 1.0 - tf.reduce_sum(y_true * y_pred, axis=1)
    
    # MSE损失作为辅助
    mse_loss = tf.reduce_mean(tf.square(y_true - y_pred), axis=1)
    
    # 组合损失
    return tf.reduce_mean(cosine_loss + 0.1 * mse_loss)

def angle_error(y_true, y_pred):
    """Calculate angle error in degrees"""
    # 确保向量归一化
    y_true = y_true / (tf.norm(y_true, axis=1, keepdims=True) + 1e-8)
    y_pred = y_pred / (tf.norm(y_pred, axis=1, keepdims=True) + 1e-8)
    
    # Convert from sin/cos to angle
    y_true_angle = tf.math.atan2(y_true[:, 0], y_true[:, 1])
    y_pred_angle = tf.math.atan2(y_pred[:, 0], y_pred[:, 1])
    
    # Convert to degrees
    y_true_deg = y_true_angle * 180.0 / np.pi
    y_pred_deg = y_pred_angle * 180.0 / np.pi
    
    # Calculate error - 处理角度环绕
    diff = tf.abs(y_true_deg - y_pred_deg)
    # 处理 359° 和 1° 这种情况
    diff = tf.where(diff > 180.0, 360.0 - diff, diff)
    return tf.reduce_mean(diff)

# 修改调试回调
# FIX: Accept validation_generator as constructor parameter instead of using global
class DebugCallback(tf.keras.callbacks.Callback):
    def __init__(self, validation_generator):
        super().__init__()
        self.validation_generator = validation_generator
    
    def on_epoch_end(self, epoch, logs=None):
        # 获取一个批次的验证数据
        # FIX: Use instance variable instead of global
        x_val, y_true = next(iter(self.validation_generator))
        y_pred = self.model.predict(x_val, verbose=0)
        
        # 转换为角度
        y_true_angle = tf.math.atan2(y_true[:, 0], y_true[:, 1]) * 180.0 / np.pi
        y_pred_angle = tf.math.atan2(y_pred[:, 0], y_pred[:, 1]) * 180.0 / np.pi
        
        print("\nEpoch {} Debug Info:".format(epoch))
        for i in range(min(5, len(y_true))):
            true_deg = float(y_true_angle[i].numpy())
            pred_deg = float(y_pred_angle[i].numpy())
            print(f"True: {true_deg:.1f}° Pred: {pred_deg:.1f}°")
            
        # 计算平均误差
        diff = tf.abs(y_true_angle - y_pred_angle)
        # FIX: Consistent angle wrap handling using tf.where (same as angle_error function)
        diff = tf.where(diff > 180.0, 360.0 - diff, diff)
        mean_error = float(tf.reduce_mean(diff).numpy())
        print(f"Mean angle error: {mean_error:.2f}°")
        print(f"Current loss: {logs.get('loss', 'N/A')}")

if __name__ == "__main__":
    # 设置训练参数
    input_shape = (224, 224, 3)
    batch_size = 32
    nb_epoch = 100

    # 获取数据
    data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'custom_images')
    print(f"Looking for images in: {data_path}")
    train_filenames, test_filenames = get_custom_filenames(data_path)

    # 创建数据生成器
    train_generator = RotNetDataGenerator(
        train_filenames,
        input_shape=input_shape,
        batch_size=batch_size,
        preprocess_func=preprocess_input,
        crop_center=True,
        crop_largest_rect=True,
        shuffle=True,
        seed=42  # 添加种子以确保可重复性
    )

    validation_generator = RotNetDataGenerator(
        test_filenames,
        input_shape=input_shape,
        batch_size=batch_size,
        preprocess_func=preprocess_input,
        crop_center=True,
        crop_largest_rect=True,
        shuffle=False  # 验证集不需要shuffle
    )

    # 创建模型
    model = create_model(input_shape)

    # FIX: Calculate steps_per_epoch safely with max(1, ...) to avoid zero steps
    steps_per_epoch = max(1, len(train_filenames) // batch_size)
    validation_steps = max(1, len(test_filenames) // batch_size)
    
    # 配置学习率调度器
    initial_learning_rate = 1e-4
    lr_schedule = tf.keras.optimizers.schedules.CosineDecayRestarts(
        initial_learning_rate,
        first_decay_steps=steps_per_epoch * 10,  # 10 epochs
        t_mul=2.0,
        m_mul=0.9,
        alpha=1e-6
    )

    # 配置优化器
    optimizer = AdamW(
        learning_rate=lr_schedule,
        weight_decay=1e-5,
        clipnorm=1.0,
        beta_1=0.9,
        beta_2=0.999,
        epsilon=1e-7
    )

    # 编译模型
    model.compile(
        loss=angle_loss,
        optimizer=optimizer,
        metrics=[angle_error]
    )

    # 创建回调
    current_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = os.path.join('logs', 'rotnet_custom', current_time)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    # FIX: Create models directory if it doesn't exist (prevents FileNotFoundError)
    models_dir = 'models'
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)

    callbacks = [
        ModelCheckpoint(
            'models/rotnet_custom_resnet50.keras',
            monitor='val_angle_error',
            save_best_only=True,
            mode='min',
            verbose=1
        ),
        # FIX: Removed ReduceLROnPlateau as it conflicts with CosineDecayRestarts schedule.
        # The schedule already handles LR decay; using both causes unpredictable behavior.
        EarlyStopping(
            monitor='val_loss',  # 改为监控val_loss
            patience=20,
            restore_best_weights=True,
            verbose=1
        ),
        TensorBoard(
            log_dir=log_dir,
            histogram_freq=1,
            update_freq='batch',
            profile_batch=0  # 禁用性能分析以节省资源
        ),
        # FIX: Pass validation_generator to DebugCallback constructor
        DebugCallback(validation_generator)
    ]

    # 开始训练
    # FIX: Use pre-calculated steps_per_epoch and validation_steps variables
    history = model.fit(
        train_generator,
        steps_per_epoch=steps_per_epoch,
        epochs=nb_epoch,
        validation_data=validation_generator,
        validation_steps=validation_steps,
        callbacks=callbacks
    )

    # 保存训练历史
    import matplotlib.pyplot as plt

    plt.figure(figsize=(15, 5))

    # 绘制损失曲线
    plt.subplot(1, 3, 1)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    # 绘制角度误差曲线
    plt.subplot(1, 3, 2)
    plt.plot(history.history['angle_error'], label='Training Angle Error')
    plt.plot(history.history['val_angle_error'], label='Validation Angle Error')
    plt.title('Angle Error')
    plt.xlabel('Epoch')
    plt.ylabel('Angle Error (degrees)')
    plt.legend()

    # 绘制学习率曲线
    plt.subplot(1, 3, 3)
    # FIX: Check if 'lr' key exists in history (may not exist with LR schedules)
    if 'lr' in history.history:
        plt.plot(history.history['lr'], label='Learning Rate')
    elif 'learning_rate' in history.history:
        plt.plot(history.history['learning_rate'], label='Learning Rate')
    else:
        # Reconstruct LR from schedule for visualization
        lr_values = [float(lr_schedule(step * steps_per_epoch)) 
                     for step in range(len(history.history['loss']))]
        plt.plot(lr_values, label='Learning Rate (from schedule)')
    plt.title('Learning Rate')
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.yscale('log')
    plt.legend()

    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.close()
