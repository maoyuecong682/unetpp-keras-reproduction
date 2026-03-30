#!/usr/bin/env python
# coding: utf-8

import os
import numpy as np
from glob import glob
from skimage.io import imread
from skimage.transform import resize
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import helper_functions

# 设置GPU
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    tf.config.experimental.set_memory_growth(physical_devices[0], True)

print("="*60)
print("UNet++ 训练 - 添加数据增强")
print("="*60)

# 参数设置
INPUT_SIZE = (96, 96)
BATCH_SIZE = 16
EPOCHS = 500
LEARNING_RATE = 3e-4
DATA_DIR = '/root/unetpp_reproduction/datasets/cell_nuclei'

# 加载固定的划分
train_idx = np.load('train_indices.npy')
val_idx = np.load('val_indices.npy')

def load_samples(idx_list):
    images, masks = [], []
    sample_dirs = glob(DATA_DIR + '/*')
    
    for idx in idx_list:
        sample_dir = sample_dirs[idx]
        
        # 读取图片
        img_path = glob(sample_dir + '/images/*.png')[0]
        img = imread(img_path)
        if len(img.shape) == 3:
            if img.shape[-1] == 4:
                img = img[:,:,:3]
            img = np.mean(img, axis=-1)
        img = resize(img, INPUT_SIZE, preserve_range=True, anti_aliasing=True).astype(np.uint8)
        
        # 读取mask
        mask_files = glob(sample_dir + '/masks/*.png')
        if mask_files:
            h, w = img.shape
            mask = np.zeros((h, w), dtype=np.uint8)
            for mf in mask_files:
                m = imread(mf, as_gray=True)
                m = resize(m, INPUT_SIZE, preserve_range=True, anti_aliasing=True)
                mask = np.maximum(mask, (m > 0).astype(np.uint8))
        else:
            mask = np.zeros(INPUT_SIZE, dtype=np.uint8)
        
        # 添加通道维度 (height, width) -> (height, width, 1)
        images.append(img[..., np.newaxis])
        masks.append(mask[..., np.newaxis])
    
    return np.array(images), np.array(masks)

# 加载数据
print("\n加载数据...")
x_train_raw, y_train_raw = load_samples(train_idx)
x_val, y_val = load_samples(val_idx)

# 归一化
x_train_raw = x_train_raw / 255.0
x_val = x_val / 255.0
y_train_raw = y_train_raw.astype(np.float32)
y_val = y_val.astype(np.float32)

print(f"训练集形状: {x_train_raw.shape}")
print(f"验证集形状: {x_val.shape}")

# 创建数据增强生成器
datagen = ImageDataGenerator(
    rotation_range=90,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    vertical_flip=True,
    fill_mode='nearest'
)

# 创建训练生成器
def create_train_generator(x, y, batch_size):
    # 合并x和y以便同时增强
    combined = np.concatenate([x, y], axis=-1)  # 在通道维合并
    
    def generator():
        for batch_x, batch_y in datagen.flow(combined, None, batch_size=batch_size):
            # 分离x和y
            yield batch_x[..., :1], batch_y[..., 1:]
    
    return generator

print(f"\n训练集: {len(x_train_raw)} 样本")
print(f"验证集: {len(x_val)} 样本")

# 构建模型
print("\n构建UNet++模型...")
model = helper_functions.UNetPlusPlus(
    img_rows=INPUT_SIZE[0],
    img_cols=INPUT_SIZE[1],
    color_type=1,
    num_class=1,
    deep_supervision=False
)

model.compile(
    optimizer=Adam(learning_rate=LEARNING_RATE),
    loss=helper_functions.bce_dice_loss,
    metrics=[helper_functions.dice_coef]
)

model.summary()

# 回调函数
checkpoint = ModelCheckpoint(
    'best_model_aug.h5',
    monitor='val_dice_coef',
    mode='max',
    save_best_only=True,
    verbose=1
)

early_stop = EarlyStopping(
    monitor='val_dice_coef',
    mode='max',
    patience=50,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_dice_coef',
    mode='max',
    factor=0.5,
    patience=20,
    min_lr=1e-7,
    verbose=1
)

# 训练（使用数据增强）
print("\n开始训练...")
steps_per_epoch = len(x_train_raw) // BATCH_SIZE

history = model.fit(
    create_train_generator(x_train_raw, y_train_raw, BATCH_SIZE)(),
    steps_per_epoch=steps_per_epoch,
    epochs=EPOCHS,
    validation_data=(x_val, y_val),
    callbacks=[checkpoint, early_stop, reduce_lr],
    verbose=1
)

print("\n✅ 训练完成！最佳模型保存为 best_model_aug.h5")

# 保存训练历史
import pickle
with open('aug_history.pkl', 'wb') as f:
    pickle.dump(history.history, f)
