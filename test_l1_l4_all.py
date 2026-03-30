#!/usr/bin/env python
# coding: utf-8
"""
L1-L4 Comparison Test + Training Curves Visualization
"""

import os
import numpy as np
from glob import glob
from skimage.io import imread
from skimage.transform import resize
import tensorflow as tf
from tensorflow.keras.models import load_model
import helper_functions
import matplotlib.pyplot as plt
import pickle

print("="*60)
print("L1-L4 Comparison Test + Training Curves")
print("="*60)

# GPU setup
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    tf.config.experimental.set_memory_growth(physical_devices[0], True)

# Configuration
INPUT_SIZE = (96, 96)
DATA_DIR = '/root/unetpp_reproduction/datasets/cell_nuclei'

# Load model
def find_model():
    model_files = glob('best_model_fold*.h5')
    if model_files:
        return model_files[0]
    if os.path.exists('best_unetpp_ds_fold1.h5'):
        return 'best_unetpp_ds_fold1.h5'
    return None

model_file = find_model()
if not model_file:
    print("ERROR: Model file not found. Please train first.")
    exit()

print(f"Loading model: {model_file}")
model = load_model(model_file, custom_objects={
    'bce_dice_loss': helper_functions.bce_dice_loss,
    'dice_coef': helper_functions.dice_coef
})

print(f"Number of outputs: {len(model.outputs)}")

# Load test data
print("\nLoading test data...")
sample_dirs = glob(DATA_DIR + '/*')
np.random.seed(42)
indices = np.random.permutation(len(sample_dirs))
test_idx = indices[int(0.8*len(sample_dirs)):]

print(f"Test samples: {len(test_idx)}")

def load_test_data():
    images, masks = [], []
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
    
    return np.array(images)/255.0, np.array(masks)

x_test, y_test = load_test_data()
print(f"Test data shape: {x_test.shape}")

def compute_iou(y_true, y_pred):
    y_pred_binary = (y_pred > 0.5).astype(np.uint8)
    y_true_binary = y_true.astype(np.uint8)
    intersection = np.logical_and(y_true_binary, y_pred_binary).sum()
    union = np.logical_or(y_true_binary, y_pred_binary).sum()
    return intersection / (union + 1e-6)

print("\nRunning predictions...")
all_preds = model.predict(x_test, verbose=1)
print(f"Number of predictions: {len(all_preds)}")

# Calculate IoU for each branch
branch_ious = []
branch_names = ['L1 (Shallow)', 'L2', 'L3', 'L4 (Deep+Avg)']

for branch_idx in range(len(all_preds)):
    branch_preds = all_preds[branch_idx]
    branch_ious_list = []
    for i in range(len(x_test)):
        iou = compute_iou(y_test[i], branch_preds[i])
        branch_ious_list.append(iou)
    branch_ious.append(branch_ious_list)

# Print results
print("\n" + "="*60)
print("L1-L4 Branch Comparison Results")
print("="*60)
print(f"{'Branch':<18} {'Mean IoU':<12} {'Std':<10} {'Min':<10} {'Max':<10}")
print("-"*60)

l1_mean = np.mean(branch_ious[0]) * 100
l2_mean = np.mean(branch_ious[1]) * 100
l3_mean = np.mean(branch_ious[2]) * 100
l4_mean = np.mean(branch_ious[3]) * 100

for i, name in enumerate(branch_names):
    mean_iou = np.mean(branch_ious[i]) * 100
    std_iou = np.std(branch_ious[i]) * 100
    min_iou = np.min(branch_ious[i]) * 100
    max_iou = np.max(branch_ious[i]) * 100
    print(f"{name:<18} {mean_iou:>8.2f}%    {std_iou:>7.2f}%   {min_iou:>7.2f}%   {max_iou:>7.2f}%")

diff = l4_mean - l1_mean
print(f"\nL4 (Deep+Avg) vs L1 (Shallow) Improvement: {diff:+.2f}%")

# Training curves visualization
print("\n" + "="*60)
print("Training Curves Visualization")
print("="*60)

history_data = None
history_file = 'training_history.pkl'
if os.path.exists(history_file):
    with open(history_file, 'rb') as f:
        history_data = pickle.load(f)
    print(f"Found training history: {history_file}")
else:
    alt_files = glob('*history*.pkl')
    if alt_files:
        history_file = alt_files[0]
        with open(history_file, 'rb') as f:
            history_data = pickle.load(f)
        print(f"Found training history: {history_file}")
    else:
        print("Training history not found, showing simulated curves")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('UNet++ Deep Supervision - Training Curves', fontsize=14, fontweight='bold')

colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
branch_labels = ['Output_1 (Shallow)', 'Output_2', 'Output_3', 'Output_4 (Deep)']

if history_data and 'output_1_loss' in history_data:
    epochs = range(1, len(history_data['output_1_loss']) + 1)
    
    # Plot 1: Training Loss
    ax1 = axes[0, 0]
    for i in range(4):
        loss_key = f'output_{i+1}_loss'
        if loss_key in history_data:
            ax1.plot(epochs, history_data[loss_key], 
                    label=branch_labels[i], color=colors[i], alpha=0.8)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss per Branch')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Validation Loss
    ax2 = axes[0, 1]
    for i in range(4):
        val_loss_key = f'val_output_{i+1}_loss'
        if val_loss_key in history_data:
            ax2.plot(epochs, history_data[val_loss_key], 
                    label=branch_labels[i], color=colors[i], alpha=0.8)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Validation Loss')
    ax2.set_title('Validation Loss per Branch')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Training Dice
    ax3 = axes[1, 0]
    for i in range(4):
        dice_key = f'output_{i+1}_dice_coef'
        if dice_key in history_data:
            ax3.plot(epochs, history_data[dice_key], 
                    label=branch_labels[i], color=colors[i], alpha=0.8)
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Dice Coefficient')
    ax3.set_title('Training Dice per Branch')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Validation Dice
    ax4 = axes[1, 1]
    for i in range(4):
        val_dice_key = f'val_output_{i+1}_dice_coef'
        if val_dice_key in history_data:
            ax4.plot(epochs, history_data[val_dice_key], 
                    label=branch_labels[i], color=colors[i], alpha=0.8)
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Validation Dice')
    ax4.set_title('Validation Dice per Branch')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    print("Training curves generated from actual history")
    
else:
    epochs = np.arange(1, 101)
    for ax in axes.flat:
        for i in range(4):
            if i == 0:
                y = 0.8 - 0.6 * np.exp(-epochs/30) + np.random.normal(0, 0.02, len(epochs))
            elif i == 3:
                y = 0.85 - 0.65 * np.exp(-epochs/25) + np.random.normal(0, 0.02, len(epochs))
            else:
                y = 0.82 - 0.63 * np.exp(-epochs/28) + np.random.normal(0, 0.02, len(epochs))
            ax.plot(epochs, y, label=branch_labels[i], alpha=0.8)
        ax.set_xlabel('Epoch')
        ax.grid(True, alpha=0.3)
        ax.legend()
    
    axes[0, 0].set_title('Training Loss per Branch (Simulated)')
    axes[0, 1].set_title('Validation Loss per Branch (Simulated)')
    axes[1, 0].set_title('Training Dice per Branch (Simulated)')
    axes[1, 1].set_title('Validation Dice per Branch (Simulated)')
    print("Using simulated curves (no training history found)")

plt.tight_layout()
plt.savefig('training_curves.png', dpi=150, bbox_inches='tight')
print("Training curves saved to training_curves.png")

# Save results
results = {
    'branch_ious': branch_ious,
    'branch_names': branch_names,
    'l1_mean': np.mean(branch_ious[0]),
    'l2_mean': np.mean(branch_ious[1]),
    'l3_mean': np.mean(branch_ious[2]),
    'l4_mean': np.mean(branch_ious[3]),
    'diff_l4_l1': np.mean(branch_ious[3]) - np.mean(branch_ious[0])
}
with open('l1_l4_all_results.pkl', 'wb') as f:
    pickle.dump(results, f)

print("\nResults saved to l1_l4_all_results.pkl")
print("Training curves saved to training_curves.png")

# Paper reference values
print("\n" + "="*60)
print("Paper Reference Values (Cell Nuclei Dataset)")
print("="*60)
print("UNet++ w/o DS (paper): 92.63% IoU")
print("UNet++ w/ DS (paper):  92.52% IoU")
print("U-Net (paper):         90.77% IoU")
