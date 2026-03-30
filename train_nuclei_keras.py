#!/usr/bin/env python
# coding: utf-8
"""
Keras版UNet++训练脚本 - 细胞核分割
基于论文官方 helper_functions.py 修改版
"""

import os
import numpy as np
from glob import glob
from skimage.io import imread
from skimage.transform import resize
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import helper_functions  # 导入官方实现

# 设置GPU
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    tf.config.experimental.set_memory_growth(physical_devices[0], True)

print("="*50)
print("开始训练UNet++ - 细胞核分割")
print("="*50)

# 配置参数
INPUT_SIZE = (256, 256)  # 论文是96x96，但你的数据是256x256
BATCH_SIZE = 8
EPOCHS = 100
DATA_DIR = '/root/unetpp_reproduction/datasets/cell_nuclei'

# 加载数据函数
def load_data(data_dir, input_size=INPUT_SIZE):
    sample_dirs = glob(os.path.join(data_dir, '*'))
    print(f"找到 {len(sample_dirs)} 个样本")
    
    images, masks = [], []
    
    for i, sample_dir in enumerate(sample_dirs):
        # 读取图片
        img_path = glob(os.path.join(sample_dir, 'images', '*.png'))[0]
        img = imread(img_path)
        
        # 如果是RGBA转RGB再转灰度
        if len(img.shape) == 3:
            if img.shape[-1] == 4:
                img = img[:,:,:3]
            img = np.mean(img, axis=-1).astype(np.uint8)
        
        # resize
        img = resize(img, input_size, preserve_range=True).astype(np.uint8)
        
        # 合并所有mask
        mask_files = glob(os.path.join(sample_dir, 'masks', '*.png'))
        if mask_files:
            h, w = img.shape
            mask = np.zeros((h, w), dtype=np.uint8)
            for mask_file in mask_files:
                m = imread(mask_file, as_gray=True)
                m = resize(m, input_size, preserve_range=True)
                mask = np.maximum(mask, (m > 0).astype(np.uint8))
        else:
            mask = np.zeros(input_size, dtype=np.uint8)
        
        images.append(img[..., np.newaxis])  # 加通道维度
        masks.append(mask[..., np.newaxis].astype(np.float32))
        
        if (i+1) % 100 == 0:
            print(f"已加载 {i+1}/{len(sample_dirs)} 个样本")
    
    return np.array(images), np.array(masks)

# 加载数据
print("\n加载数据中...")
X, Y = load_data(DATA_DIR)
X = X / 255.0  # 归一化

print(f"数据形状: X {X.shape}, Y {Y.shape}")
print(f"值范围: X [{X.min():.3f}, {X.max():.3f}], Y [{Y.min()}, {Y.max()}]")

# 划分训练验证集
np.random.seed(42)
indices = np.random.permutation(len(X))
split = int(0.8 * len(X))
train_idx, val_idx = indices[:split], indices[split:]

x_train, y_train = X[train_idx], Y[train_idx]
x_val, y_val = X[val_idx], Y[val_idx]

print(f"\n训练集: {len(x_train)} 样本")
print(f"验证集: {len(x_val)} 样本")

# 构建模型
print("\n构建UNet++模型...")
model = helper_functions.UNetPlusPlus(
    img_rows=INPUT_SIZE[0],
    img_cols=INPUT_SIZE[1],
    color_type=1,  # 灰度图
    num_class=1,
    deep_supervision=False  # 先用单输出
)

# 编译模型
model.compile(
    optimizer=Adam(learning_rate=3e-4),
    loss=helper_functions.bce_dice_loss,
    metrics=[helper_functions.dice_coef]
)

model.summary()

# 回调函数
checkpoint = ModelCheckpoint(
    'best_unetpp_nuclei.h5',
    monitor='val_loss',
    save_best_only=True,
    mode='min',
    verbose=1
)

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=20,
    mode='min',
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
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

print("\n训练完成！最佳模型已保存为 best_unetpp_nuclei.h5")
