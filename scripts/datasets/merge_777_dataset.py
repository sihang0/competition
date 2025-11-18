#!/usr/bin/env python3
"""
将777数据集合并到merged_new_dataset_aligned中
注意：正确映射标签序号，新增类别添加到末尾
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Dict, List

import yaml

# 当前merged数据集的36个类别（保持不变）
EXISTING_CLASSES = [
    'Adjustable_Wrench',  # 0
    'Baseball',           # 1
    'Bowl',               # 2
    'Cheez-it',           # 3
    'Chips',              # 4
    'Clamp',              # 5
    'Coca_Cola_Full',     # 6
    'Coca_Cola_Half',     # 7
    'Dice',               # 8
    'E27_Adapter',        # 9
    'Eggs_Plush',         # 10
    'Elmers_Glue',        # 11
    'Flat_screwdriver',   # 12
    'Foam_Brick',         # 13
    'Frenches_Mustard',   # 14
    'GU24_Adapter',       # 15
    'Glove',              # 16
    'Haribo_Golden_Bear', # 17
    'ICRA_Duck',          # 18
    'chips',              # 19
    'Kong_Duck_ Dog_Toy', # 20
    'Meat-Can',           # 21
    'Mug',                # 22
    'Nail',               # 23
    'Padlock',            # 24
    'Paper_Towels',       # 25
    'Plastic_Banana',     # 26
    'Plastic_Strawberry', # 27
    'Plastic_White_Cup',   # 28
    'Scissors',            # 29
    'Scotch_Tape',        # 30
    'Spoon',              # 31
    'Stabilo_OHPen',      # 32
    'Starkist_Tuna',       # 33
    'Tomato_Soup',        # 34
    'Wine_Glass',         # 35
]

# 777数据集的新类别（添加到末尾）
NEW_CLASSES = [
    'Coffee',      # 36
    'Honey',       # 37
    'MoWan',       # 38
    'Pocket Cube', # 39
    'Toothpaste',  # 40
]

# 最终的类别列表（36 + 5 = 41个类别）
FINAL_CLASSES = EXISTING_CLASSES + NEW_CLASSES

# 创建类别名到索引的映射
FINAL_INDEX = {name: idx for idx, name in enumerate(FINAL_CLASSES)}


def load_777_classes(data_yaml_path: Path) -> List[str]:
    """加载777数据集的类别列表"""
    with data_yaml_path.open('r') as f:
        data_cfg = yaml.safe_load(f)
    names = data_cfg['names']
    if isinstance(names, dict):
        names = [names[str(i)] for i in range(len(names))]
    return names


def create_class_mapping(source_classes: List[str]) -> Dict[int, int]:
    """
    创建从777数据集类别索引到最终数据集类别索引的映射
    
    777数据集中的类别：
    - 如果已存在于merged数据集：使用merged中的索引
    - 如果是新类别：添加到末尾（从36开始）
    """
    mapping: Dict[int, int] = {}
    
    for source_idx, class_name in enumerate(source_classes):
        if class_name in FINAL_INDEX:
            # 已存在的类别，使用merged中的索引
            mapping[source_idx] = FINAL_INDEX[class_name]
            print(f"  映射: 777[{source_idx}]={class_name} -> merged[{mapping[source_idx]}] ✓")
        else:
            # 新类别（应该在NEW_CLASSES中）
            if class_name in NEW_CLASSES:
                mapping[source_idx] = FINAL_INDEX[class_name]
                print(f"  映射: 777[{source_idx}]={class_name} -> merged[{mapping[source_idx]}] ✨新类别")
            else:
                raise ValueError(f"未知类别 '{class_name}' 在777数据集中，且不在新增类别列表中")
    
    return mapping


def remap_label_file(src_label_path: Path, dest_label_path: Path, class_map: Dict[int, int]):
    """重映射单个标签文件"""
    with src_label_path.open('r') as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    
    remapped_lines: List[str] = []
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        
        old_cls_idx = int(parts[0])
        if old_cls_idx not in class_map:
            raise KeyError(f"类别索引 {old_cls_idx} 不在映射表中（文件: {src_label_path}）")
        
        # 替换为新的类别索引
        parts[0] = str(class_map[old_cls_idx])
        remapped_lines.append(' '.join(parts))
    
    # 写入新文件
    dest_label_path.parent.mkdir(parents=True, exist_ok=True)
    with dest_label_path.open('w') as f:
        f.write('\n'.join(remapped_lines) + ('\n' if remapped_lines else ''))


def copy_and_remap_777_dataset(src_777_dir: Path, dest_merged_dir: Path, prefix: str = 'ds777'):
    """复制并重映射777数据集到merged目录"""
    print(f"\n处理777数据集: {src_777_dir.name}")
    
    # 加载777的类别
    data_yaml = src_777_dir / 'data.yaml'
    if not data_yaml.exists():
        raise FileNotFoundError(f"找不到data.yaml: {data_yaml}")
    
    source_classes = load_777_classes(data_yaml)
    print(f"777数据集包含 {len(source_classes)} 个类别")
    
    # 创建类别映射
    class_map = create_class_mapping(source_classes)
    
    # 处理每个split
    total_count = 0
    for split in ('train', 'valid', 'test'):
        src_img_dir = src_777_dir / split / 'images'
        src_lbl_dir = src_777_dir / split / 'labels'
        
        if not src_img_dir.exists():
            print(f"  {split}: 跳过（不存在）")
            continue
        
        dest_img_dir = dest_merged_dir / split / 'images'
        dest_lbl_dir = dest_merged_dir / split / 'labels'
        dest_img_dir.mkdir(parents=True, exist_ok=True)
        dest_lbl_dir.mkdir(parents=True, exist_ok=True)
        
        count = 0
        for label_path in sorted(src_lbl_dir.glob('*.txt')):
            base = label_path.stem
            
            # 查找对应的图像
            img_candidates = list(src_img_dir.glob(base + '.*'))
            if not img_candidates:
                print(f"  ⚠️  警告: 找不到 {label_path} 对应的图像，跳过")
                continue
            img_path = img_candidates[0]
            
            # 新的文件名（添加前缀避免冲突）
            new_base = f"{prefix}__{base}"
            dest_img_path = dest_img_dir / f"{prefix}__{img_path.name}"
            dest_lbl_path = dest_lbl_dir / f"{new_base}.txt"
            
            # 复制图像（如果不存在）
            if not dest_img_path.exists():
                shutil.copy2(img_path, dest_img_path)
            
            # 重映射并复制标签
            remap_label_file(label_path, dest_lbl_path, class_map)
            count += 1
        
        print(f"  {split}: {count} 个文件已处理")
        total_count += count
    
    return total_count


def update_data_yaml(merged_dir: Path):
    """更新merged数据集的data.yaml，添加新类别"""
    data_yaml_path = merged_dir / 'data.yaml'
    
    cfg = {
        'train': '../train/images',
        'val': '../valid/images',
        'test': '../test/images',
        'nc': len(FINAL_CLASSES),
        'names': FINAL_CLASSES,
    }
    
    with data_yaml_path.open('w') as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    
    print(f"\n✅ 已更新 data.yaml: {len(EXISTING_CLASSES)} 个原有类别 + {len(NEW_CLASSES)} 个新类别 = {len(FINAL_CLASSES)} 个类别")


def main():
    parser = argparse.ArgumentParser(description='将777数据集合并到merged_new_dataset_aligned中')
    parser.add_argument('--ds777-dir', type=str, default='777.v1-roboflow-instant-1--eval-.yolov11',
                       help='777数据集目录名（在~/competition/data/datasets下）')
    parser.add_argument('--merged-dir', type=str, default='merged_new_dataset_aligned',
                       help='目标merged数据集目录名')
    parser.add_argument('--prefix', type=str, default='ds777',
                       help='文件前缀（避免文件名冲突）')
    args = parser.parse_args()
    
    base_dir = Path.home() / 'competition' / 'data' / 'datasets'
    src_777_dir = base_dir / args.ds777_dir
    dest_merged_dir = base_dir / args.merged_dir
    
    if not src_777_dir.exists():
        raise FileNotFoundError(f"777数据集不存在: {src_777_dir}")
    
    if not dest_merged_dir.exists():
        raise FileNotFoundError(f"merged数据集不存在: {dest_merged_dir}")
    
    print("=" * 70)
    print("🔄 合并777数据集到merged_new_dataset_aligned")
    print("=" * 70)
    print(f"\n源数据集: {src_777_dir}")
    print(f"目标数据集: {dest_merged_dir}")
    print(f"\n新增类别 ({len(NEW_CLASSES)} 个):")
    for i, cls in enumerate(NEW_CLASSES):
        print(f"  {len(EXISTING_CLASSES) + i}: {cls}")
    
    # 确认
    response = input("\n是否继续？(y/n): ")
    if response.lower() != 'y':
        print("已取消")
        return
    
    # 合并数据集
    total = copy_and_remap_777_dataset(src_777_dir, dest_merged_dir, args.prefix)
    
    # 更新data.yaml
    update_data_yaml(dest_merged_dir)
    
    print("\n" + "=" * 70)
    print("✅ 合并完成！")
    print("=" * 70)
    print(f"  总处理文件数: {total}")
    print(f"  最终类别数: {len(FINAL_CLASSES)}")
    print(f"  输出目录: {dest_merged_dir}")
    print("\n💡 下一步：重新训练模型以包含新类别")


if __name__ == '__main__':
    main()

