#!/usr/bin/env python3
"""
YOLOv11 训练脚本 - Pen 检测
数据集: My First Project (笔检测)
"""

import os
import sys

def main():
    # 数据集路径
    # 数据集配置文件路径
    data_yaml = "/home/luka/competition/projects/yolo/pen_detection/data.yaml"
    project_dir = "/home/luka/competition/my_first_project"
    
    # 检查数据集
    if not os.path.exists(data_yaml):
        print(f"❌ 数据集配置文件不存在: {data_yaml}")
        return
    
    print("=" * 60)
    print("YOLOv11 训练 - Pen 检测")
    print("=" * 60)
    print(f"数据集: {project_dir}")
    print(f"配置文件: {data_yaml}")
    
    try:
        from ultralytics import YOLO
        print("✓ Ultralytics YOLO 导入成功")
    except ImportError as e:
        print(f"❌ 无法导入 Ultralytics: {e}")
        print("\n请在正确的环境中运行:")
        print("  conda activate competition")
        print("  pip install ultralytics")
        return
    
    # 创建模型（使用预训练的 YOLOv11n）
    print("\n加载 YOLOv11n 预训练模型...")
    model = YOLO("yolo11n.pt")  # 最小的 YOLOv11 模型
    
    # 训练参数
    print("\n开始训练...")
    print("训练参数:")
    print("  - Epochs: 50")
    print("  - Image size: 640")
    print("  - Batch size: 8")
    print("  - Device: GPU (CUDA)")
    
    # 开始训练
    results = model.train(
        data=data_yaml,
        epochs=50,
        imgsz=640,
        batch=8,
        name="pen_detection",
        project=f"{project_dir}/runs",
        device=0,  # GPU
        patience=10,  # Early stopping
        save=True,
        plots=True,
        verbose=True
    )
    
    print("\n" + "=" * 60)
    print("✓ 训练完成!")
    print(f"模型保存位置: {project_dir}/runs/pen_detection")
    print("=" * 60)
    
    # 验证模型
    print("\n在验证集上测试...")
    metrics = model.val()
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")

if __name__ == "__main__":
    main()
