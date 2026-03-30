import numpy as np
from glob import glob
from skimage.io import imread
from skimage.transform import resize
import tensorflow as tf
from tensorflow.keras.models import load_model
import helper_functions

# 加载模型
model = load_model('best_unetpp_nuclei_paper.h5',
                   custom_objects={'bce_dice_loss': helper_functions.bce_dice_loss,
                                  'dice_coef': helper_functions.dice_coef})

# 加载验证集 (同训练划分)
def load_val_data():
    data_dir = '/root/unetpp_reproduction/datasets/cell_nuclei'
    sample_dirs = glob(data_dir + '/*')
    np.random.seed(42)
    indices = np.random.permutation(len(sample_dirs))
    val_indices = indices[int(0.8*len(sample_dirs)):]
    
    images, masks = [], []
    for idx in val_indices:
        sample_dir = sample_dirs[idx]
        img_path = glob(sample_dir + '/images/*.png')[0]
        img = imread(img_path)
        if len(img.shape) == 3:
            if img.shape[-1] == 4:
                img = img[:,:,:3]
            img = np.mean(img, axis=-1)
        img = resize(img, (96, 96), preserve_range=True, anti_aliasing=True).astype(np.uint8)
        
        mask_files = glob(sample_dir + '/masks/*.png')
        if mask_files:
            h, w = img.shape
            mask = np.zeros((h, w), dtype=np.uint8)
            for mf in mask_files:
                m = imread(mf, as_gray=True)
                m = resize(m, (96, 96), preserve_range=True, anti_aliasing=True)
                mask = np.maximum(mask, (m > 0).astype(np.uint8))
        else:
            mask = np.zeros((96, 96), dtype=np.uint8)
        
        images.append(img[..., np.newaxis])
        masks.append(mask[..., np.newaxis].astype(np.float32))
    
    return np.array(images)/255.0, np.array(masks)

x_val, y_val = load_val_data()
print(f"验证集大小: {len(x_val)} 张")

# 评估
loss, dice = model.evaluate(x_val, y_val, verbose=1)
print(f"\n📊 论文标准版验证集结果:")
print(f"   Loss: {loss:.4f}")
print(f"   Dice Coefficient: {dice:.4f}")

# 计算IoU
y_pred = model.predict(x_val)
y_pred_binary = (y_pred > 0.5).astype(np.uint8)
y_val_binary = y_val.astype(np.uint8)

intersection = np.logical_and(y_val_binary, y_pred_binary).sum()
union = np.logical_or(y_val_binary, y_pred_binary).sum()
iou = intersection / (union + 1e-6)

print(f"   IoU (Intersection over Union): {iou:.4f}")
print(f"\n🎯 论文目标 IoU: 92.63%")
print(f"   差距: {92.63 - iou*100:.2f}%")
