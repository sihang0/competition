#!/usr/bin/env python3
"""
合并 Frenches_Mustard.v2i.yolov11 数据集到 merged_new_dataset_aligned
需要更新类别ID：从0改为20（Frenches_Mustard在新数据集中的索引）
"""

import os
import shutil
from pathlib import Path

# 源数据集路径
source_dataset = Path("/home/luka/competition/data/datasets/Frenches_Mustard.v2i.yolov11")
# 目标数据集路径
target_dataset = Path("/home/luka/competition/data/datasets/merged_new_dataset_aligned")

# Frenches_Mustard 在目标数据集中的类别ID（索引从0开始，所以是20）
OLD_CLASS_ID = 0
NEW_CLASS_ID = 20

# 数据集分割
splits = ['train', 'valid', 'test']

def update_label_file(label_path, old_class_id, new_class_id):
    """更新标签文件中的类别ID"""
    with open(label_path, 'r') as f:
        lines = f.readlines()
    
    updated_lines = []
    for line in lines:
        parts = line.strip().split()
        if parts:
            # 第一个数字是类别ID
            if parts[0] == str(old_class_id):
                parts[0] = str(new_class_id)
            updated_lines.append(' '.join(parts) + '\n')
    
    with open(label_path, 'w') as f:
        f.writelines(updated_lines)

def merge_dataset():
    """合并数据集"""
    total_copied = 0
    
    for split in splits:
        source_images_dir = source_dataset / split / "images"
        source_labels_dir = source_dataset / split / "labels"
        target_images_dir = target_dataset / split / "images"
        target_labels_dir = target_dataset / split / "labels"
        
        # 检查源目录是否存在
        if not source_images_dir.exists():
            print(f"跳过 {split}: 源目录不存在")
            continue
        
        # 确保目标目录存在
        target_images_dir.mkdir(parents=True, exist_ok=True)
        target_labels_dir.mkdir(parents=True, exist_ok=True)
        
        # 复制图片文件
        image_files = list(source_images_dir.glob("*.jpg"))
        print(f"\n{split} 分割:")
        print(f"  找到 {len(image_files)} 张图片")
        
        for img_file in image_files:
            # 检查目标文件是否已存在
            target_img = target_images_dir / img_file.name
            if target_img.exists():
                print(f"  警告: {img_file.name} 已存在，跳过")
                continue
            
            # 复制图片
            shutil.copy2(img_file, target_img)
            
            # 复制并更新标签
            label_file = source_labels_dir / (img_file.stem + ".txt")
            if label_file.exists():
                target_label = target_labels_dir / label_file.name
                shutil.copy2(label_file, target_label)
                # 更新类别ID
                update_label_file(target_label, OLD_CLASS_ID, NEW_CLASS_ID)
                total_copied += 1
            else:
                print(f"  警告: 未找到标签文件 {label_file.name}")
    
    print(f"\n完成! 共复制了 {total_copied} 个样本（图片+标签）")

if __name__ == "__main__":
    merge_dataset()


