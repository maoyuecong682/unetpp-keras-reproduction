#!/usr/bin/env python
# coding: utf-8
"""
L1 vs L4 对比测试 - 在细胞核数据集上计算 IoU
"""

import os
import numpy as np
from glob import glob
from skimage.io import imread
from skimage.transform import resize
import tensorflow as tf
from tensorflow.keras.models import load_model
import helper_functions

print("="*60)
print("L1 vs L4 对比测试 - 细胞核数据集")
print("="*60)

# 设置GPU
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    tf.config.experimental.set_memory_growth(physical_devices[0], True)

# ===== 配置 =====
INPUT_SIZE = (96, 96)
DATA_DIR = '/root/unetpp_reproduction/datasets/cell_nuclei'

# 加载模型
def find_model():
    model_files = glob('best_model_fold*.h5')
    if model_files:
        return model_files[0]
    if os.path.exists('best_unetpp_ds_fold1.h5'):
        return 'best_unetpp_ds_fold1.h5'
    return None

model_file = find_model()
if not model_file:
    print("❌ 未找到模型文件，请先训练模型")
    exit()

print(f"加载模型: {model_file}")
model = load_model(model_file, custom_objects={
    'bce_dice_loss': helper_functions.bce_dice_loss,
    'dice_coef': helper_functions.dice_coef
})

print(f"模型输出数量: {len(model.outputs)}")

# 加载测试集
print("\n加载测试数据...")
sample_dirs = glob(DATA_DIR + '/*')
np.random.seed(42)
indices = np.random.permutation(len(sample_dirs))
test_idx = indices[int(0.8*len(sample_dirs)):]  # 后20%作为测试集

print(f"测试集样本数: {len(test_idx)}")

def load_test_data():
    images, masks = [], []
    for idx in test_idx:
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
        masks.append(mask[..., np.newaxis])
    
    return np.array(images)/255.0, np.array(masks)

x_test, y_test = load_test_data()
print(f"测试集形状: {x_test.shape}")

# 计算 IoU 的函数
def compute_iou(y_true, y_pred):
    y_pred_binary = (y_pred > 0.5).astype(np.uint8)
    y_true_binary = y_true.astype(np.uint8)
    intersection = np.logical_and(y_true_binary, y_pred_binary).sum()
    union = np.logical_or(y_true_binary, y_pred_binary).sum()
    return intersection / (union + 1e-6)

print("\n开始预测...")
all_preds = model.predict(x_test, verbose=1)
print(f"预测结果数量: {len(all_preds)}")

# 计算 L1（第一个输出）和 L4（最后一个输出）
l1_preds = all_preds[0]      # 浅层分支
l4_preds = all_preds[3]      # 最深分支（平均）

# 计算每个样本的 IoU
l1_ious = []
l4_ious = []

for i in range(len(x_test)):
    l1_iou = compute_iou(y_test[i], l1_preds[i])
    l4_iou = compute_iou(y_test[i], l4_preds[i])
    l1_ious.append(l1_iou)
    l4_ious.append(l4_iou)

# 统计结果
l1_mean_iou = np.mean(l1_ious)
l4_mean_iou = np.mean(l4_ious)
l1_std_iou = np.std(l1_ious)
l4_std_iou = np.std(l4_ious)

print("\n" + "="*60)
print("L1 vs L4 对比结果")
print("="*60)
print(f"{'模型':<10} {'平均 IoU':<12} {'标准差':<10} {'最小':<10} {'最大':<10}")
print("-"*50)
print(f"{'L1 (浅层)':<10} {l1_mean_iou*100:>8.2f}%    {l1_std_iou*100:>7.2f}%   {np.min(l1_ious)*100:>7.2f}%   {np.max(l1_ious)*100:>7.2f}%")
print(f"{'L4 (平均)':<10} {l4_mean_iou*100:>8.2f}%    {l4_std_iou*100:>7.2f}%   {np.min(l4_ious)*100:>7.2f}%   {np.max(l4_ious)*100:>7.2f}%")

# 差异
diff = (l4_mean_iou - l1_mean_iou) * 100
print(f"\n📊 L4 比 L1 提升: {diff:+.2f}%")

# 保存结果
import pickle
results = {
    'l1_ious': l1_ious,
    'l4_ious': l4_ious,
    'l1_mean': l1_mean_iou,
    'l4_mean': l4_mean_iou,
    'l1_std': l1_std_iou,
    'l4_std': l4_std_iou,
    'diff': diff
}
with open('l1_l4_comparison.pkl', 'wb') as f:
    pickle.dump(results, f)

print("\n✅ 结果已保存到 l1_l4_comparison.pkl")
