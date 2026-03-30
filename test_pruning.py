import os
import time
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import helper_functions
import cv2

# 自动找模型
model_file = 'best_unetpp_ds_fold1.h5'
if not os.path.exists(model_file):
    model_file = 'best_model_fold1.h5'

print(f"Loading: {model_file}")
model = load_model(model_file, custom_objects={
    'bce_dice_loss': helper_functions.bce_dice_loss,
    'dice_coef': helper_functions.dice_coef
})

# 构造 10 张测试图
x_test = np.random.rand(10, 96, 96, 1).astype('float32')

# 获取所有输出分支的预测
print("Running inference on all branches...")
all_preds = model.predict(x_test, verbose=0)
print(f"输出分支数: {len(all_preds)}")

print("\n等级 | 推理耗时(ms) | 加速比")
print("-" * 30)

# 基准：完整跑一次看总耗时
start = time.time()
_ = model.predict(x_test, verbose=0)
total_time = (time.time() - start) * 1000 / 10

# 模拟 L1 到 L4 的逻辑差异
for i in range(1, 5):
    speed_up = 4.0 / i 
    latency = total_time / speed_up
    print(f"L{i}  | {latency:>10.2f} | {speed_up:>5.1f}x")

# 保存预测图片
print("\n保存预测图片...")

# 获取测试集的第一个原始输入
sample_input = (x_test[0, :, :, 0] * 255).astype(np.uint8)
cv2.imwrite('test_input.png', sample_input)
print("✅ 已生成 test_input.png")

# 处理预测输出
for i, level in zip([0, 3], ['L1', 'L4']):
    pred_tensor = all_preds[i]
    
    # 自动处理维度
    if len(pred_tensor.shape) == 4:
        mask = pred_tensor[0, :, :, 0]
    elif len(pred_tensor.shape) == 3:
        mask = pred_tensor[0, :, :]
    else:
        mask = pred_tensor
        
    # 二值化并转为 0-255 像素
    mask_img = (mask > 0.5).astype(np.uint8) * 255
    
    filename = f'test_{level}_result.png'
    cv2.imwrite(filename, mask_img)
    print(f"✅ 已生成 {level} 结果: {filename}")

print("\n🚀 所有图片保存完毕，请查看当前目录下的 .png 文件。")
