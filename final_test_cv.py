import numpy as np
from glob import glob
from skimage.io import imread
from skimage.transform import resize
from tensorflow.keras.models import load_model
import helper_functions

# 加载所有5个模型
models = []
for fold in range(5):
    model = load_model(f'best_model_fold{fold+1}.h5',
                       custom_objects={'bce_dice_loss': helper_functions.bce_dice_loss,
                                      'dice_coef': helper_functions.dice_coef})
    models.append(model)

# 加载测试集（15%的数据，从未见过）
test_idx = np.load('test_indices.npy')
DATA_DIR = '/root/unetpp_reproduction/datasets/cell_nuclei'
INPUT_SIZE = (96, 96)

def load_test_data():
    images, masks = [], []
    sample_dirs = glob(DATA_DIR + '/*')
    
    for idx in test_idx:
        sample_dir = sample_dirs[idx]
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
        
        images.append(img[..., np.newaxis])
        masks.append(mask[..., np.newaxis])
    
    return np.array(images)/255.0, np.array(masks).astype(np.float32)

x_test, y_test = load_test_data()
print(f"测试集大小: {len(x_test)}")

# 用5个模型集成预测
print("\n用5个模型集成预测...")
all_preds = []
for i, model in enumerate(models):
    pred = model.predict(x_test, verbose=0)
    all_preds.append(pred)
    print(f"模型 {i+1} 完成")

# 平均预测
ensemble_pred = np.mean(all_preds, axis=0)
ensemble_binary = (ensemble_pred > 0.5).astype(np.uint8)

# 计算指标
intersection = np.logical_and(y_test, ensemble_binary).sum()
union = np.logical_or(y_test, ensemble_binary).sum()
iou = intersection / (union + 1e-6)

dice = 2 * intersection / ((y_test.sum() + ensemble_binary.sum()) + 1e-6)

print("\n" + "="*60)
print("最终测试集结果（5模型集成）")
print("="*60)
print(f"Dice Coefficient: {dice:.4f}")
print(f"IoU: {iou:.4f}")
print(f"\n🎯 论文目标 IoU: 92.63%")
print(f"   差距: {92.63 - iou*100:.2f}%")
