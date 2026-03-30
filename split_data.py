import numpy as np
from glob import glob
import os
import shutil

# 原始数据路径
data_dir = '/root/unetpp_reproduction/datasets/cell_nuclei'
sample_dirs = glob(data_dir + '/*')

# 设置随机种子，保证可重复
np.random.seed(42)
indices = np.random.permutation(len(sample_dirs))

n = len(sample_dirs)
train_idx = indices[:int(0.7*n)]      # 70% 训练
val_idx = indices[int(0.7*n):int(0.85*n)]  # 15% 验证
test_idx = indices[int(0.85*n):]       # 15% 测试

print(f"总样本: {n}")
print(f"训练集: {len(train_idx)}")
print(f"验证集: {len(val_idx)}")
print(f"测试集: {len(test_idx)}")

# 保存划分结果
np.save('train_indices.npy', train_idx)
np.save('val_indices.npy', val_idx)
np.save('test_indices.npy', test_idx)

print("\n✅ 划分结果已保存")
