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
import helper_functions

# 设置GPU
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    tf.config.experimental.set_memory_growth(physical_devices[0], True)

print("="*60)
print("论文标准版 UNet++ 训练 - 使用固定验证集")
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
# 测试集暂时不用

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
        
        images.append(img[..., np.newaxis])
        masks.append(mask[..., np.newaxis].astype(np.float32))
    
    return np.array(images)/255.0, np.array(masks)

# 加载数据
print("\n加载数据...")
x_train, y_train = load_samples(train_idx)
x_val, y_val = load_samples(val_idx)

print(f"训练集: {len(x_train)} 样本")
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

# 回调函数 - 用验证集调参
checkpoint = ModelCheckpoint(
    'best_model_val.h5',
    monitor='val_dice_coef',
    mode='max',
    save_best_only=True,
    verbose=1
)

early_stop = EarlyStopping(
    monitor='val_dice_coef',
    mode='max',
    patience=30,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_dice_coef',
    mode='max',
    factor=0.5,
    patience=10,
    min_lr=1e-7,
    verbose=1
)

# 训练
print("\n开始训练...")
history = model.fit(
    x_train, y_train,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_data=(x_val, y_val),
    callbacks=[checkpoint, early_stop, reduce_lr],
    verbose=1
)

print("\n✅ 训练完成！最佳模型保存为 best_model_val.h5")
