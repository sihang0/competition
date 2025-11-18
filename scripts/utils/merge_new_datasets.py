#!/usr/bin/env python3
"""
Merge two YOLO datasets (data2 and detect) into a unified dataset.
Handles class remapping and file copying.
"""

import os
import shutil
from pathlib import Path
import yaml

# Source datasets
DATA2_DIR = Path.home() / 'competition/data/datasets/data2_extracted'
DETECT_DIR = Path.home() / 'competition/data/datasets/detect_extracted'

# Output directory
OUTPUT_DIR = Path.home() / 'competition/data/datasets/merged_new_dataset'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Read data.yaml from both datasets
def read_yaml(yaml_path):
    with open(yaml_path, 'r') as f:
        return yaml.safe_load(f)

data2_config = read_yaml(DATA2_DIR / 'data.yaml')
detect_config = read_yaml(DETECT_DIR / 'data.yaml')

# Extract class names
data2_classes = data2_config['names']
detect_classes = detect_config['names']

print("=" * 70)
print("Dataset 1 (data2):")
print(f"  Classes ({len(data2_classes)}): {data2_classes}")
print("\nDataset 2 (detect):")
print(f"  Classes ({len(detect_classes)}): {detect_classes}")

# Merge classes (keep order, add new ones)
merged_classes = list(data2_classes)  # Start with data2 classes
class_mapping_detect = {}  # Map detect old_id -> new_id

for i, cls in enumerate(detect_classes):
    if cls not in merged_classes:
        merged_classes.append(cls)
        class_mapping_detect[i] = len(merged_classes) - 1
    else:
        class_mapping_detect[i] = merged_classes.index(cls)

print("\n" + "=" * 70)
print(f"Merged classes ({len(merged_classes)}):")
for i, cls in enumerate(merged_classes):
    print(f"  {i}: {cls}")

print("\n" + "=" * 70)
print("Class ID remapping for 'detect' dataset:")
for old_id, new_id in class_mapping_detect.items():
    print(f"  {old_id} ({detect_classes[old_id]}) -> {new_id}")

# Copy and merge function
def copy_and_remap(src_dir, dst_dir, split_name, class_mapping=None):
    """
    Copy images and labels from src to dst, optionally remapping class IDs.
    
    Args:
        src_dir: Source dataset directory
        dst_dir: Destination directory
        split_name: 'train', 'valid', or 'test'
        class_mapping: Dict mapping old class ID to new class ID (None = no remapping)
    """
    src_img_dir = src_dir / split_name / 'images'
    src_lbl_dir = src_dir / split_name / 'labels'
    dst_img_dir = dst_dir / split_name / 'images'
    dst_lbl_dir = dst_dir / split_name / 'labels'
    
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all images
    images = list(src_img_dir.glob('*'))
    
    copied_count = 0
    for img_path in images:
        # Copy image
        dst_img_path = dst_img_dir / img_path.name
        shutil.copy2(img_path, dst_img_path)
        
        # Copy and remap label if exists
        lbl_path = src_lbl_dir / (img_path.stem + '.txt')
        if lbl_path.exists():
            dst_lbl_path = dst_lbl_dir / (img_path.stem + '.txt')
            
            if class_mapping is None:
                # No remapping needed
                shutil.copy2(lbl_path, dst_lbl_path)
            else:
                # Remap class IDs
                with open(lbl_path, 'r') as f_in, open(dst_lbl_path, 'w') as f_out:
                    for line in f_in:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            old_cls_id = int(parts[0])
                            new_cls_id = class_mapping.get(old_cls_id, old_cls_id)
                            parts[0] = str(new_cls_id)
                            f_out.write(' '.join(parts) + '\n')
        
        copied_count += 1
    
    return copied_count

# Merge all splits
print("\n" + "=" * 70)
print("Merging datasets...")

total_stats = {
    'train': 0,
    'valid': 0,
    'test': 0
}

for split in ['train', 'valid', 'test']:
    print(f"\n{split.upper()}:")
    
    # Copy data2 (no remapping needed)
    count1 = copy_and_remap(DATA2_DIR, OUTPUT_DIR, split, class_mapping=None)
    print(f"  data2: {count1} images")
    
    # Copy detect (with remapping)
    count2 = copy_and_remap(DETECT_DIR, OUTPUT_DIR, split, class_mapping=class_mapping_detect)
    print(f"  detect: {count2} images")
    
    total = count1 + count2
    total_stats[split] = total
    print(f"  Total: {total} images")

# Create merged data.yaml
merged_yaml = {
    'train': '../train/images',
    'val': '../valid/images',
    'test': '../test/images',
    'nc': len(merged_classes),
    'names': merged_classes
}

yaml_path = OUTPUT_DIR / 'data.yaml'
with open(yaml_path, 'w') as f:
    yaml.dump(merged_yaml, f, default_flow_style=False, sort_keys=False)

print("\n" + "=" * 70)
print("✅ MERGE COMPLETE!")
print("=" * 70)
print(f"\nOutput directory: {OUTPUT_DIR}")
print(f"\nFinal statistics:")
print(f"  Total classes: {len(merged_classes)}")
print(f"  Train images: {total_stats['train']}")
print(f"  Valid images: {total_stats['valid']}")
print(f"  Test images: {total_stats['test']}")
print(f"  Total images: {sum(total_stats.values())}")
print(f"\ndata.yaml saved to: {yaml_path}")
print("\n" + "=" * 70)

# Print merged class list for reference
print("\n📋 Final class list (copy this for reference):")
for i, cls in enumerate(merged_classes):
    print(f"{i:2d}. {cls}")
print("\n" + "=" * 70)
