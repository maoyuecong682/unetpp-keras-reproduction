#!/usr/bin/env python
# coding: utf-8
from __future__ import print_function

"""
细胞核分割训练脚本 (Data Science Bowl 2018)
直接使用 helper_functions 中的 UNetPlusPlus 模型
"""

import warnings
warnings.filterwarnings('ignore')
import os
import keras
print("Keras = {}".format(keras.__version__))
import tensorflow as tf
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import numpy as np
import sys
import math
from glob import glob
from skimage.transform import resize
from skimage.io import imread
from optparse import OptionParser
import random

# 导入 helper_functions 中的模型和损失函数
import helper_functions

sys.setrecursionlimit(40000)

parser = OptionParser()

parser.add_option("--run", dest="run", help="the index of gpu are used", default=1, type="int")
parser.add_option("--arch", dest="arch", help="Unet/Nestnet/Xnet (这里固定为Xnet)", default="Xnet", type="string")
parser.add_option("--init", dest="init", help="random | finetune", default="random", type="string")
parser.add_option("--backbone", dest="backbone", help="the backbones (此处无效，保留兼容)", default="vgg16", type="string")
parser.add_option("--decoder", dest="decoder_block_type", help="transpose | upsampling (此处无效)", default="transpose", type="string")
parser.add_option("--input_rows", dest="input_rows", help="input rows", default=256, type="int")
parser.add_option("--input_cols", dest="input_cols", help="input cols", default=256, type="int")
parser.add_option("--input_channels", dest="input_channels", help="input channels", default=3, type="int")
parser.add_option("--nb_class", dest="nb_class", help="number of class", default=1, type="int")
parser.add_option("--verbose", dest="verbose", help="verbose", default=1, type="int")
parser.add_option("--weights", dest="weights", help="pre-trained weights (无效)", default=None, type="string")
parser.add_option("--data", dest="DATA_DIR", help="data set location", default="./data/stage1_train", type="string")
parser.add_option("--batch_size", dest="batch_size", help="batch size", default=8, type="int")
parser.add_option("--epochs", dest="epochs", help="number of epochs", default=100, type="int")

(options, args) = parser.parse_args()

# 创建保存目录
model_path = "trained_weights/nuclei/run_"+str(options.run)+"/"
if not os.path.exists(model_path):
    os.makedirs(model_path)

print("\n" + "="*50)
print("开始训练细胞核分割模型")
print("="*50)
print("数据路径: {}".format(options.DATA_DIR))
print("模型架构: UNet++ (from helper_functions)")
print("输入尺寸: {}x{}".format(options.input_rows, options.input_cols))
print("Batch size: {}".format(options.batch_size))
print("Epochs: {}".format(options.epochs))
print("="*50 + "\n")

# 加载数据
def load_nuclei_data(data_dir, input_size=(256,256)):
    """加载细胞核数据集"""
    sample_dirs = glob(os.path.join(data_dir, "*"))
    print("找到 {} 个样本".format(len(sample_dirs)))
    
    images = []
    masks = []
    
    for sample_dir in sample_dirs:
        # 读取图片
        img_path = glob(os.path.join(sample_dir, "images", "*.png"))[0]
        img = imread(img_path)
        # 如果是RGBA，转换为RGB
        if img.shape[-1] == 4:
            img = img[:,:,:3]
        # resize到指定大小
        img = resize(img, input_size + (3,), preserve_range=True).astype(np.uint8)
        
        # 读取所有mask并合并
        mask_files = glob(os.path.join(sample_dir, "masks", "*.png"))
        if len(mask_files) > 0:
            mask = np.zeros(img.shape[:2], dtype=np.uint8)
            for mask_file in mask_files:
                m = imread(mask_file, as_gray=True)
                m = resize(m, input_size, preserve_range=True)
                mask = np.maximum(mask, (m > 0).astype(np.uint8))
        else:
            mask = np.zeros(img.shape[:2], dtype=np.uint8)
        
        images.append(img)
        masks.append(mask)
    
    return np.array(images), np.array(masks)

# 加载数据
print("加载数据中...")
X, Y = load_nuclei_data(options.DATA_DIR, (options.input_rows, options.input_cols))
print("数据形状: X = {}, Y = {}".format(X.shape, Y.shape))

# 归一化
X = X / 255.0
Y = np.expand_dims(Y, -1)  # 添加通道维度

# 划分训练集和验证集
nb_cases = X.shape[0]
indices = list(range(nb_cases))
random.shuffle(indices)
nb_valid = int(nb_cases * 0.2)

valid_indices = indices[:nb_valid]
train_indices = indices[nb_valid:]

x_train, y_train = X[train_indices], Y[train_indices]
x_valid, y_valid = X[valid_indices], Y[valid_indices]

print("训练集: {} 样本".format(len(x_train)))
print("验证集: {} 样本".format(len(x_valid)))

# 构建 UNet++ 模型（使用 helper_functions 中的实现）
print("构建模型中...")
model = helper_functions.UNetPlusPlus(
    img_rows=options.input_rows,
    img_cols=options.input_cols,
    color_type=options.input_channels,
    num_class=options.nb_class,
    deep_supervision=False  # 先不使用 deep supervision
)

# 编译模型
model.compile(
    optimizer="Adam",
    loss=helper_functions.bce_dice_loss,
    metrics=[helper_functions.dice_coef]  # 不使用 mean_iou 避免兼容性问题
)

# 回调函数
from keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

checkpoint = ModelCheckpoint(
    os.path.join(model_path, "best_model.h5"),
    monitor='val_loss',
    mode='min',
    save_best_only=True,
    verbose=1
)

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=30,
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
    batch_size=options.batch_size,
    epochs=options.epochs,
    verbose=options.verbose,
    validation_data=(x_valid, y_valid),
    callbacks=[checkpoint, early_stop, reduce_lr]
)

# 保存最终模型
model.save(os.path.join(model_path, "final_model.h5"))
print("\n训练完成！模型保存在: {}".format(model_path))
