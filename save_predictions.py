import os
import numpy as np
from glob import glob
from skimage.io import imread
from skimage.transform import resize
import tensorflow as tf
from tensorflow.keras.models import load_model
import helper_functions
import cv2

# 加载模型
model_file = 'best_model_fold1.h5'
if not os.path.exists(model_file):
    model_file = 'best_unetpp_ds_fold1.h5'
if not os.path.exists(model_file):
    print("找不到模型文件")
    exit()

print(f"加载模型: {model_file}")
model = load_model(model_file, custom_objects={
    'bce_dice_loss': helper_functions.bce_dice_loss,
    'dice_coef': helper_functions.dice_coef
})

# 加载一张真实图片
DATA_DIR = '/root/unetpp_reproduction/datasets/cell_nuclei'
sample_dirs = glob(DATA_DIR + '/*')
sample_dir = sample_dirs[0]
img_path = glob(sample_dir + '/images/*.png')[0]
mask_path = glob(sample_dir + '/masks/*.png')[0]

# 读取图片
img = imread(img_path)
if len(img.shape) == 3:
    if img.shape[-1] == 4:
        img = img[:,:,:3]
    img = np.mean(img, axis=-1)
img = resize(img, (96, 96), preserve_range=True, anti_aliasing=True).astype(np.uint8)

# 读取真实 mask
mask = imread(mask_path, as_gray=True)
mask = resize(mask, (96, 96), preserve_range=True, anti_aliasing=True)
mask_binary = (mask > 0.5).astype(np.uint8) * 255

# 预测
x_input = img[np.newaxis, ..., np.newaxis] / 255.0
all_preds = model.predict(x_input, verbose=0)

# 保存输入图片
cv2.imwrite('test_input_real.png', img)
print("✅ 已保存: test_input_real.png")

# 保存真实 mask
cv2.imwrite('test_gt_mask.png', mask_binary)
print("✅ 已保存: test_gt_mask.png")

# 保存 L1 和 L4 预测结果
for i, level in zip([0, 3], ['L1', 'L4']):
    pred_tensor = all_preds[i]
    if len(pred_tensor.shape) == 4:
        pred = pred_tensor[0, :, :, 0]
    else:
        pred = pred_tensor[0, :, :]
    pred_binary = (pred > 0.5).astype(np.uint8) * 255
    filename = f'test_{level}_result_real.png'
    cv2.imwrite(filename, pred_binary)
    print(f"✅ 已保存: {filename}")

print("\n🚀 所有图片已生成，执行以下命令下载到本地：")
print("scp -P 45664 root@connect.westb.seetacloud.com:/root/autodl-tmp/unetpp_project/UNetPlusPlus/keras/test_*_real.png ./")
