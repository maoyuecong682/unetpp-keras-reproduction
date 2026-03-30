#!/usr/bin/env python
# coding: utf-8
"""
论文标准版UNet++训练脚本 - 严格遵循论文细节
输入尺寸: 96x96 (论文表1)
"""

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
print("论文标准版 UNet++ 训练 - 细胞核分割")
print("严格按照论文 Table 1 设置: 96x96 输入")
print("="*60)

# ===== 论文标准参数 =====
INPUT_SIZE = (96, 96)  # 论文表1: cell nuclei 96×96
BATCH_SIZE = 16        # 根据RTX 5090调整，可更大
EPOCHS = 500           # 给足够轮数，让早停决定
LEARNING_RATE = 3e-4   # 论文第6页: Adam with lr=3e-4
DATA_DIR = '/root/unetpp_reproduction/datasets/cell_nuclei'

def load_data(data_dir, input_size=INPUT_SIZE):
    """加载数据并按论文要求预处理"""
    sample_dirs = glob(os.path.join(data_dir, '*'))
    print(f"找到 {len(sample_dirs)} 个样本")
    
    images, masks = [], []
    
    for i, sample_dir in enumerate(sample_dirs):
        # 读取图片
        img_path = glob(os.path.join(sample_dir, 'images', '*.png'))[0]
        img = imread(img_path)
        
        # 转灰度 (论文用的应该是灰度图)
        if len(img.shape) == 3:
            if img.shape[-1] == 4:
                img = img[:,:,:3]
            img = np.mean(img, axis=-1).astype(np.uint8)
        
        # resize到论文指定尺寸 96x96
        img = resize(img, input_size, preserve_range=True, anti_aliasing=True).astype(np.uint8)
        
        # 合并所有mask (论文中应该是二值mask)
        mask_files = glob(os.path.join(sample_dir, 'masks', '*.png'))
        if mask_files:
            h, w = img.shape
            mask = np.zeros((h, w), dtype=np.uint8)
            for mask_file in mask_files:
                m = imread(mask_file, as_gray=True)
                m = resize(m, input_size, preserve_range=True, anti_aliasing=True)
                # 二值化
                mask = np.maximum(mask, (m > 0).astype(np.uint8))
        else:
            mask = np.zeros(input_size, dtype=np.uint8)
        
        images.append(img[..., np.newaxis])
        masks.append(mask[..., np.newaxis].astype(np.float32))
        
        if (i+1) % 100 == 0:
            print(f"已加载 {i+1}/{len(sample_dirs)} 个样本")
    
    return np.array(images), np.array(masks)

# 加载数据
print("\n加载数据中...")
X, Y = load_data(DATA_DIR)
X = X / 255.0  # 归一化到 [0,1]

print(f"\n数据形状: X {X.shape}, Y {Y.shape}")
print(f"数据类型: X {X.dtype}, Y {Y.dtype}")
print(f"值范围: X [{X.min():.3f}, {X.max():.3f}], Y [{Y.min()}, {Y.max()}]")

# 划分训练验证集 (论文可能用5折，这里先用80/20)
np.random.seed(42)
indices = np.random.permutation(len(X))
split = int(0.8 * len(X))
train_idx, val_idx = indices[:split], indices[split:]

x_train, y_train = X[train_idx], Y[train_idx]
x_val, y_val = X[val_idx], Y[val_idx]

print(f"\n训练集: {len(x_train)} 样本")
print(f"验证集: {len(x_val)} 样本")

# 构建UNet++模型 (论文核心)
print("\n构建UNet++模型...")
model = helper_functions.UNetPlusPlus(
    img_rows=INPUT_SIZE[0],
    img_cols=INPUT_SIZE[1],
    color_type=1,        # 灰度图
    num_class=1,          # 二分类
    deep_supervision=False  # 先用无深度监督版本
)

# 编译模型 (论文用的loss)
model.compile(
    optimizer=Adam(learning_rate=LEARNING_RATE),
    loss=helper_functions.bce_dice_loss,  # 论文公式(2)
    metrics=[helper_functions.dice_coef]
)

model.summary()

# 回调函数 (论文用early stopping)
checkpoint = ModelCheckpoint(
    'best_unetpp_nuclei_paper.h5',
    monitor='val_dice_coef',
    save_best_only=True,
    mode='max',
    verbose=1
)

early_stop = EarlyStopping(
    monitor='val_dice_coef',
    patience=30,          # 论文第5页: used early-stop
    mode='max',
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_dice_coef',
    factor=0.5,
    patience=10,
    min_lr=1e-7,
    verbose=1
)

# 训练
print("\n开始训练 (严格按论文设置)...")
history = model.fit(
    x_train, y_train,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_data=(x_val, y_val),
    callbacks=[checkpoint, early_stop, reduce_lr],
    verbose=1
)

# 保存训练历史
import pickle
with open('training_history.pkl', 'wb') as f:
    pickle.dump(history.history, f)

print("\n✅ 训练完成！")
print(f"最佳模型已保存为 best_unetpp_nuclei_paper.h5")
print(f"训练历史保存为 training_history.pkl")
