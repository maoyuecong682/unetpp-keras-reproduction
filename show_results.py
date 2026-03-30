import pickle
import os

print("="*60)
print("细胞核分割结果汇总")
print("="*60)

# 模型配置
models = [
    ('U-Net', 'unet_cv_results.pkl'),
    ('UNet++ w/o DS', 'cv_results.pkl'),
    ('UNet++ w/ DS', 'unetpp_ds_cv_results.pkl')
]

for name, filename in models:
    if os.path.exists(filename):
        with open(filename, 'rb') as f:
            results = pickle.load(f)
        
        print(f"\n{name}:")
        print(f"  平均 Dice: {results['mean_dice']:.4f} ± {results['std_dice']:.4f}")
        print(f"  平均 IoU:  {results['mean_iou']:.4f} ± {results['std_iou']:.4f}")
        
        # 打印每折结果
        for fold in results['fold_scores']:
            print(f"    第{fold['fold']}折: Dice={fold['dice']:.4f}, IoU={fold['iou']:.4f}")
    else:
        print(f"\n{name}: 文件不存在 ({filename})")

# 对比表格
print("\n" + "="*60)
print("模型对比 (IoU)")
print("="*60)
print(f"{'模型':<18} {'你的IoU':<12} {'论文IoU':<12} {'差距':<10}")
print("-"*60)

paper_iou = 92.63
for name, filename in models:
    if os.path.exists(filename):
        with open(filename, 'rb') as f:
            results = pickle.load(f)
        my_iou = results['mean_iou'] * 100
        gap = paper_iou - my_iou
        print(f"{name:<18} {my_iou:>8.2f}%    {paper_iou:>8.2f}%    {gap:>+8.2f}%")
