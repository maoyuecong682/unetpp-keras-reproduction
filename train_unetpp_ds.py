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
from sklearn.model_selection import KFold
import helper_functions
import pickle

# 设置GPU
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    tf.config.experimental.set_memory_growth(physical_devices[0], True)

print("="*60)
print("UNet++ 训练 - 深度监督版")
print("="*60)

# 参数设置
INPUT_SIZE = (96, 96)
BATCH_SIZE = 16
EPOCHS = 300
LEARNING_RATE = 3e-4
N_FOLDS = 5
DATA_DIR = '/root/unetpp_reproduction/datasets/cell_nuclei'

def load_all_data():
    sample_dirs = glob(DATA_DIR + '/*')
    print(f"总样本数: {len(sample_dirs)}")
    
    all_images, all_masks = [], []
    
    for i, sample_dir in enumerate(sample_dirs):
        img_path = glob(sample_dir + '/images/*.png')[0]
        img = imread(img_path)
        if len(img.shape) == 3:
            if img.shape[-1] == 4:
                img = img[:,:,:3]
            img = np.mean(img, axis=-1)
        img = resize(img, INPUT_SIZE, preserve_range=True, anti_aliasing=True).astype(np.uint8)
        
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
        
        all_images.append(img[..., np.newaxis])
        all_masks.append(mask[..., np.newaxis])
        
        if (i+1) % 100 == 0:
            print(f"已加载 {i+1}/{len(sample_dirs)} 个样本")
    
    X = np.array(all_images) / 255.0
    Y = np.array(all_masks).astype(np.float32)
    return X, Y

def create_augmented_generator(x, y, batch_size):
    datagen = ImageDataGenerator(
        rotation_range=90,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        vertical_flip=True,
        fill_mode='nearest'
    )
    
    def generator():
        seed = np.random.randint(0, 1000)
        gen_x = datagen.flow(x, batch_size=batch_size, seed=seed)
        gen_y = datagen.flow(y, batch_size=batch_size, seed=seed)
        while True:
            x_batch = next(gen_x)
            y_batch = next(gen_y)
            yield x_batch, y_batch
    
    return generator

print("\n加载全部数据...")
X, Y = load_all_data()
print(f"数据形状: X {X.shape}, Y {Y.shape}")

kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
fold_scores = []

for fold, (train_idx, val_idx) in enumerate(kfold.split(X)):
    print("\n" + "="*60)
    print(f"训练第 {fold+1}/{N_FOLDS} 折")
    print("="*60)
    
    x_train, x_val = X[train_idx], X[val_idx]
    y_train, y_val = Y[train_idx], Y[val_idx]
    
    print(f"训练集: {len(x_train)} 样本")
    print(f"验证集: {len(x_val)} 样本")
    
    model = helper_functions.UNetPlusPlus(
        img_rows=INPUT_SIZE[0],
        img_cols=INPUT_SIZE[1],
        color_type=1,
        num_class=1,
        deep_supervision=True
    )
    
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss=helper_functions.bce_dice_loss,
        metrics=[helper_functions.dice_coef]
    )
    
    checkpoint = ModelCheckpoint(
        f'best_model_fold{fold+1}.h5',
        monitor='val_loss',
        mode='min',
        save_best_only=True,
        verbose=1
    )
    
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=50,
        mode='min',
        verbose=1
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=20,
        min_lr=1e-7,
        verbose=1
    )
    
    steps_per_epoch = len(x_train) // BATCH_SIZE
    history = model.fit(
        create_augmented_generator(x_train, y_train, BATCH_SIZE)(),
        steps_per_epoch=steps_per_epoch,
        epochs=EPOCHS,
        validation_data=(x_val, y_val),
        callbacks=[checkpoint, early_stop, reduce_lr],
        verbose=1
    )
    
    # 保存训练历史
    with open('training_history.pkl', 'wb') as f:
        pickle.dump(history.history, f)
    print("✅ 训练历史已保存到 training_history.pkl")
    
    val_metrics = model.evaluate(x_val, y_val, verbose=0)
    val_dice = val_metrics[-1]
    
    y_pred_list = model.predict(x_val)
    y_pred = y_pred_list[-1]
    y_pred_binary = (y_pred > 0.5).astype(np.uint8)
    y_val_binary = y_val.astype(np.uint8)
    
    intersection = np.logical_and(y_val_binary, y_pred_binary).sum()
    union = np.logical_or(y_val_binary, y_pred_binary).sum()
    val_iou = intersection / (union + 1e-6)
    
    fold_scores.append({'fold': fold+1, 'dice': val_dice, 'iou': val_iou})
    
    print(f"\n第 {fold+1} 折结果:")
    print(f"  Dice: {val_dice:.4f}")
    print(f"  IoU: {val_iou:.4f}")

print("\n" + "="*60)
print("5折交叉验证结果汇总")
print("="*60)

dice_scores = [s['dice'] for s in fold_scores]
iou_scores = [s['iou'] for s in fold_scores]

for i in range(N_FOLDS):
    print(f"第 {i+1} 折: Dice={dice_scores[i]:.4f}, IoU={iou_scores[i]:.4f}")

print(f"\n平均 Dice: {np.mean(dice_scores):.4f} ± {np.std(dice_scores):.4f}")
print(f"平均 IoU: {np.mean(iou_scores):.4f} ± {np.std(iou_scores):.4f}")
print(f"\n🎯 论文目标 IoU: 92.63%")
print(f"   差距: {92.63 - np.mean(iou_scores)*100:.2f}%")

with open('unetpp_ds_cv_results.pkl', 'wb') as f:
    pickle.dump({
        'fold_scores': fold_scores,
        'mean_dice': np.mean(dice_scores),
        'std_dice': np.std(dice_scores),
        'mean_iou': np.mean(iou_scores),
        'std_iou': np.std(iou_scores)
    }, f)

print("\n✅ 5折交叉验证完成！")
