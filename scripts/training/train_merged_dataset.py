#!/usr/bin/env python3
"""
训练合并数据集的 YOLO 模型
"""

from ultralytics import YOLO
from pathlib import Path
import torch

print("=" * 70)
print("🚀 开始训练合并数据集 YOLO 模型")
print("=" * 70)

# 检查 CUDA
print(f"\n📊 系统信息:")
print(f"  PyTorch: {torch.__version__}")
print(f"  CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  CUDA 版本: {torch.version.cuda}")

# 配置
data_yaml = str(Path.home() / 'competition/projects/yolo/merged_dataset/data.yaml')
model_name = 'yolo11n.pt'  # 使用 nano 模型快速训练
project_dir = str(Path.home() / 'competition/projects/yolo/merged_dataset/runs')
name = 'merged_detection'

print(f"\n📦 训练配置:")
print(f"  数据集: {data_yaml}")
print(f"  模型: {model_name}")
print(f"  输出: {project_dir}/{name}")

# 加载模型
print(f"\n📥 加载模型...")
model = YOLO(model_name)

print(f"\n🎯 开始训练...")
print("=" * 70)

# 训练
# 自动检测设备
device = 0 if torch.cuda.is_available() else 'cpu'
batch_size = 16 if torch.cuda.is_available() else 8  # CPU 使用较小 batch

print(f"  使用设备: {device}")
print(f"  Batch size: {batch_size}")

results = model.train(
    data=data_yaml,
    epochs=50,  # 减少 epoch 数量
    imgsz=640,
    batch=batch_size,
    name=name,
    project=project_dir,
    patience=15,
    save=True,
    plots=True,
    device=device,
    workers=4 if device == 'cpu' else 8,
    optimizer='AdamW',
    verbose=True,
    amp=False if device == 'cpu' else True,  # CPU 不使用混合精度
    cache=False,  # 不缓存以节省内存
)

print("\n" + "=" * 70)
print("✅ 训练完成！")
print("=" * 70)

# 打印结果
print(f"\n📊 训练结果:")
print(f"  最佳模型: {project_dir}/{name}/weights/best.pt")
print(f"  最后模型: {project_dir}/{name}/weights/last.pt")

# 验证最佳模型
print(f"\n🔍 验证最佳模型...")
best_model = YOLO(f"{project_dir}/{name}/weights/best.pt")
metrics = best_model.val()

print(f"\n📈 验证指标:")
print(f"  mAP@0.5: {metrics.box.map50:.4f}")
print(f"  mAP@0.5:0.95: {metrics.box.map:.4f}")
print(f"  Precision: {metrics.box.mp:.4f}")
print(f"  Recall: {metrics.box.mr:.4f}")

print("\n" + "=" * 70)
print("🎉 所有任务完成！")
print("=" * 70)
