#!/usr/bin/env python3
"""
训练 YOLO11 模型 - 合并数据集（当前41类，自动从data.yaml读取）
Training script for merged dataset (automatically reads class count from data.yaml)
"""

import os
import re
import yaml
from pathlib import Path
from ultralytics import YOLO
from datetime import datetime

# 配置
DATA_YAML = Path.home() / 'competition/data/datasets/merged_new_dataset_aligned/data.yaml'

# 优先使用已有的最佳模型作为预训练权重，否则使用 YOLO11n 预训练模型
PREVIOUS_BEST = Path.home() / 'competition/data/datasets/merged_new_dataset_aligned/runs/train_36classes_aligned_20251101_215645/weights/best.pt'
if PREVIOUS_BEST.exists():
    MODEL_SIZE = PREVIOUS_BEST
    print(f"💡 使用已有最佳模型作为预训练: {MODEL_SIZE}")
else:
    MODEL_SIZE = 'yolo11n.pt'  # 也可以使用: 'yolo11s.pt', 'yolo11m.pt', 'yolo11l.pt', 'yolo11x.pt'
    print(f"💡 使用 YOLO11n 预训练模型作为起点")

PROJECT_DIR = Path.home() / 'competition/data/datasets/merged_new_dataset_aligned/runs'

# 自动从data.yaml读取类别数
DATA_YAML = Path.home() / 'competition/data/datasets/merged_new_dataset_aligned/data.yaml'
if DATA_YAML.exists():
    with DATA_YAML.open('r') as f:
        data_cfg = yaml.safe_load(f)
    num_classes = data_cfg.get('nc', 36)
    RUN_NAME_PREFIX = f'train_{num_classes}classes_aligned'
else:
    RUN_NAME_PREFIX = 'train_36classes_aligned'
    num_classes = 36

RUN_NAME_TIMESTAMP = datetime.now().strftime('%Y%m%d_%H%M%S')
RUN_NAME = f"{RUN_NAME_PREFIX}_{RUN_NAME_TIMESTAMP}"
RUN_DIR = PROJECT_DIR / RUN_NAME

# 训练参数
EPOCHS = 100
BATCH_SIZE = 16
IMG_SIZE = 640
DEVICE = 0  # GPU 0, 或 'cpu'
PATIENCE = 300  # 大于训练轮数的耐心值，确保完整跑完 100 轮


def update_inference_scripts(run_name: str):
    """自动更新推理脚本中的模型路径"""
    scripts = [
        Path.home() / 'competition/scripts/inference/yolo_merged_inference.py',
        Path.home() / 'competition/scripts/inference/yolo_anygrasp_inference.py',
    ]
    
    for script_path in scripts:
        if not script_path.exists():
            continue
        
        with open(script_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 匹配模型路径模式（匹配 train_XXclasses_aligned_XXXXXXXX_XXXXXX 格式，支持任意类别数）
        # 需要匹配 '/ 'train_XXclasses_aligned_...' 这种格式
        pattern = r"(/ 'train_\d+classes_aligned_\d{8}_\d{6}')"
        
        # 替换路径中的运行名称
        replacement = f"/ '{run_name}'"
        new_content = re.sub(pattern, replacement, content)
        
        if new_content != content:
            with open(script_path, 'w', encoding='utf-8') as f:
                f.write(new_content)
            print(f"  ✓ 已更新: {script_path.name}")
        else:
            print(f"  ⚠️  未找到需要替换的路径: {script_path.name}")


print("=" * 70)
print(f"🚀 YOLO11 训练 - {num_classes}类合并数据集")
print("=" * 70)
print(f"\n📋 配置:")
print(f"  数据集: {DATA_YAML}")
print(f"  模型: {MODEL_SIZE}")
print(f"  图像大小: {IMG_SIZE}")
print(f"  批次大小: {BATCH_SIZE}")
print(f"  训练轮数: {EPOCHS}")
print(f"  早停耐心: {PATIENCE}")
print(f"  设备: GPU {DEVICE}")
print(f"  输出目录: {RUN_DIR}")

# 检查数据集
if not DATA_YAML.exists():
    raise FileNotFoundError(f"数据集配置文件不存在: {DATA_YAML}")

print(f"\n✓ 数据集配置文件已找到")

# 确保输出目录存在
PROJECT_DIR.mkdir(parents=True, exist_ok=True)
print(f"✓ 输出目录已就绪: {PROJECT_DIR}")

# 加载模型
print(f"\n📦 加载模型: {MODEL_SIZE}")
model = YOLO(str(MODEL_SIZE))

# 开始训练
print("\n" + "=" * 70)
print("🔥 开始训练...")
print("=" * 70)
print()

start_time = datetime.now()

try:
    results = model.train(
        data=str(DATA_YAML),
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        project=str(PROJECT_DIR),
        name=RUN_NAME,
        exist_ok=True,
        # 优化参数
    patience=PATIENCE,
        save=True,
        save_period=10,  # 每10个epoch保存一次
        # 数据增强
        augment=True,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.0,
        # 优化器
        optimizer='AdamW',
        lr0=0.001,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        # 其他
        verbose=True,
        seed=42,
        deterministic=False,
        single_cls=False,
        rect=False,
        cos_lr=True,
        close_mosaic=10,
        amp=True,  # 自动混合精度
        fraction=1.0,
        profile=False,
        freeze=None,
        # 验证
        val=True,
        plots=True,
    )
    
    end_time = datetime.now()
    duration = end_time - start_time
    
    print("\n" + "=" * 70)
    print("✅ 训练完成!")
    print("=" * 70)
    print(f"\n⏱️  总耗时: {duration}")
    print(f"\n📊 最佳结果:")
    print(f"  mAP@0.5: {results.results_dict.get('metrics/mAP50(B)', 'N/A')}")
    print(f"  mAP@0.5:0.95: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A')}")
    
    best_model_path = RUN_DIR / 'weights' / 'best.pt'
    print(f"\n📦 最佳模型: {best_model_path}")
    
    # 在测试集上评估
    if best_model_path.exists():
        print("\n" + "=" * 70)
        print("📈 在测试集上评估最佳模型...")
        print("=" * 70)

        best_model = YOLO(str(best_model_path))
        test_results = best_model.val(
            data=str(DATA_YAML),
            split='test',
            batch=BATCH_SIZE,
            imgsz=IMG_SIZE,
            device=DEVICE,
            plots=True,
            save_json=True,
        )

        print(f"\n📊 测试集结果:")
        print(f"  mAP@0.5: {test_results.results_dict.get('metrics/mAP50(B)', 'N/A')}")
        print(f"  mAP@0.5:0.95: {test_results.results_dict.get('metrics/mAP50-95(B)', 'N/A')}")
    
    print("\n" + "=" * 70)
    print("🎉 所有任务完成!")
    print("=" * 70)
    print(f"\n查看训练结果:")
    print(f"  tensorboard --logdir {RUN_DIR}")
    print(f"\n使用模型推理:")
    print(f"  yolo predict model={best_model_path} source=你的图片.jpg")
    
    # 自动更新推理脚本中的模型路径
    print(f"\n" + "=" * 70)
    print("🔄 更新推理脚本中的模型路径...")
    print("=" * 70)
    try:
        update_inference_scripts(RUN_NAME)
        print(f"✅ 推理脚本已更新为使用新模型: {RUN_NAME}")
    except Exception as e:
        print(f"⚠️  自动更新推理脚本失败: {e}")
        print(f"   请手动更新以下文件中的模型路径:")
        print(f"   - ~/competition/scripts/inference/yolo_merged_inference.py")
        print(f"   - ~/competition/scripts/inference/yolo_anygrasp_inference.py")
        print(f"   新模型路径: {best_model_path}")
    print("\n" + "=" * 70)

except KeyboardInterrupt:
    print("\n\n⚠️  训练被用户中断")
    print(f"部分训练结果保存在: {PROJECT_DIR}/{RUN_NAME}")
    
except Exception as e:
    print(f"\n\n❌ 训练出错: {e}")
    import traceback
    traceback.print_exc()
    raise
