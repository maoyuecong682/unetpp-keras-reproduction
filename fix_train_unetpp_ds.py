import re

with open('train_unetpp_ds.py', 'r') as f:
    content = f.read()

# 修复 evaluate 部分
content = content.replace(
    'val_loss, val_dice = model.evaluate(x_val, y_val, verbose=0)',
    'val_metrics = model.evaluate(x_val, y_val, verbose=0); val_dice = val_metrics[-1]'
)

# 修复 predict 部分 - 处理多输出
content = content.replace(
    'y_pred = model.predict(x_val)',
    'y_pred_list = model.predict(x_val); y_pred = y_pred_list[-1]  # 取最后一个输出分支'
)

# 修复 print 部分
content = content.replace(
    'print(f"  Dice: {val_dice:.4f}")',
    'print(f"  Dice (最后分支): {val_dice:.4f}")'
)

with open('train_unetpp_ds.py', 'w') as f:
    f.write(content)

print("✅ 修复完成")
