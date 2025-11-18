#!/usr/bin/env python3
"""
合并两个 YOLO 数据集
"""

import os
import shutil
from pathlib import Path

# 数据集 1: Banana Detection v3
dataset1_classes = ['adjustable_wrench', 'ba-na-na', 'cheez_it', 'coca_cola_half', 'nail', 'scissor', 'scotch_tape']

# 数据集 2: My First Project v4
dataset2_classes = ['basket', 'bo-w-l', 'brick', 'candy', 'chips', 'cola', 'cup', 'diece', 'glue', 'goblet', 'keylock', 'milk', 'mustard', 'noname', 'peg', 'pen', 'pen holder']

# 合并后的类别列表（去重）
merged_classes = list(dataset1_classes)
class_id_mapping = {}

# 为数据集 2 的类别分配新的 ID
for idx, cls in enumerate(dataset2_classes):
    if cls not in merged_classes:
        merged_classes.append(cls)
        class_id_mapping[idx] = len(merged_classes) - 1
    else:
        # 如果类别已存在，映射到已有 ID
        class_id_mapping[idx] = merged_classes.index(cls)

print(f"合并后的类别数量: {len(merged_classes)}")
print(f"类别列表: {merged_classes}")
print(f"\n数据集 2 的类别 ID 映射:")
for old_id, new_id in class_id_mapping.items():
    print(f"  {old_id} ({dataset2_classes[old_id]}) -> {new_id} ({merged_classes[new_id]})")

# 处理数据集 2 的标签文件
source_dir = Path.home() / 'Downloads/project_v4_temp'
target_dir = Path.home() / 'competition/projects/yolo/merged_dataset'

def process_labels(split_name):
    """处理并复制标签文件，重新映射类别 ID"""
    source_label_dir = source_dir / split_name / 'labels'
    source_image_dir = source_dir / split_name / 'images'
    target_label_dir = target_dir / split_name / 'labels'
    target_image_dir = target_dir / split_name / 'images'
    
    if not source_label_dir.exists():
        print(f"⚠️ {split_name} 标签目录不存在")
        return
    
    count = 0
    for label_file in source_label_dir.glob('*.txt'):
        # 读取原始标签
        with open(label_file, 'r') as f:
            lines = f.readlines()
        
        # 重新映射类别 ID
        new_lines = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 5:
                old_class_id = int(parts[0])
                new_class_id = class_id_mapping[old_class_id]
                new_line = f"{new_class_id} {' '.join(parts[1:])}\n"
                new_lines.append(new_line)
        
        # 写入新标签文件（添加前缀避免文件名冲突）
        new_label_path = target_label_dir / f"v4_{label_file.name}"
        with open(new_label_path, 'w') as f:
            f.writelines(new_lines)
        
        # 复制对应的图片（添加前缀）
        image_file = source_image_dir / label_file.with_suffix('.jpg').name
        if image_file.exists():
            new_image_path = target_image_dir / f"v4_{image_file.name}"
            shutil.copy2(image_file, new_image_path)
            count += 1
    
    print(f"✓ {split_name}: 处理 {count} 个文件")

# 处理三个分割
for split in ['train', 'valid', 'test']:
    process_labels(split)

# 创建新的 data.yaml
data_yaml_content = f"""# 合并数据集配置
# Banana Detection v3 + My First Project v4

train: train/images
val: valid/images
test: test/images

nc: {len(merged_classes)}
names: {merged_classes}
"""

data_yaml_path = target_dir / 'data.yaml'
with open(data_yaml_path, 'w') as f:
    f.write(data_yaml_content)

print(f"\n✓ 创建配置文件: {data_yaml_path}")

# 统计最终数据
print("\n" + "="*60)
print("📊 合并后的数据集统计:")
print("="*60)

for split in ['train', 'valid', 'test']:
    img_dir = target_dir / split / 'images'
    lbl_dir = target_dir / split / 'labels'
    img_count = len(list(img_dir.glob('*.jpg')))
    lbl_count = len(list(lbl_dir.glob('*.txt')))
    print(f"{split:8s}: {img_count:4d} 图片, {lbl_count:4d} 标签")

print("="*60)
print(f"✅ 数据集合并完成！")
print(f"   位置: {target_dir}")
print("="*60)
