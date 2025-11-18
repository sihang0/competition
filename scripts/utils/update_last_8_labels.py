#!/usr/bin/env python3
"""
将数据集最后八张图片的标签改为 Frenches_Mustard
"""

from pathlib import Path
import shutil

# 数据集路径
DATASET_ROOT = Path.home() / 'competition' / 'data' / 'datasets' / 'merged_new_dataset_aligned'
TRAIN_IMAGES_DIR = DATASET_ROOT / 'train' / 'images'
TRAIN_LABELS_DIR = DATASET_ROOT / 'train' / 'labels'

# Frenches_Mustard 的类别ID（从 data.yaml 中可以看到是索引 19，因为从0开始计数）
FRENCHES_MUSTARD_CLASS_ID = 19

# 最后8张图片文件名（按修改时间排序）
LAST_8_IMAGES = [
    'detect__rgb_1761564085_png.rf.18581b449b311ec9303daf23a39f90fe.jpg',
    'detect__rgb_1761564739_png.rf.96692ea04d980ccf74824f5e9c790d70.jpg',
    'detect__rgb_1761564782_png.rf.fcd7219a5834b0038eb247ef23303915.jpg',
    'detect__rgb_1761564805_png.rf.037a7d5f6cd7dd8749608d4cd21f2d25.jpg',
    'detect__rgb_1761564835_png.rf.c8b423e705e2aa789b4998330065fbbb.jpg',
    'detect__rgb_1761565578_png.rf.cfb177829978fbc3846d05379b52b718.jpg',
    'detect__rgb_1761565632_png.rf.655ef4962ed125d129448cb23c952938.jpg',
    'detect__rgb_1761565639_png.rf.06ec2071b8481fcc2feddeefe7f8f7e7.jpg',
]


def update_label_file(label_path: Path, new_class_id: int):
    """更新标签文件，将所有标注的类别ID改为指定ID"""
    if not label_path.exists():
        print(f"⚠️  标签文件不存在: {label_path}")
        return False
    
    # 读取原标签文件
    with open(label_path, 'r') as f:
        lines = f.readlines()
    
    if not lines:
        print(f"⚠️  标签文件为空: {label_path}")
        return False
    
    # 创建备份
    backup_path = label_path.with_suffix('.txt.bak')
    shutil.copy2(label_path, backup_path)
    
    # 更新所有行，将类别ID改为新值
    updated_lines = []
    old_class_ids = set()
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        parts = line.split()
        if len(parts) < 5:
            continue
        
        old_class_id = int(parts[0])
        old_class_ids.add(old_class_id)
        
        # 将类别ID改为新值，保留其他坐标信息
        parts[0] = str(new_class_id)
        updated_lines.append(' '.join(parts) + '\n')
    
    # 写入更新后的标签
    with open(label_path, 'w') as f:
        f.writelines(updated_lines)
    
    print(f"✅ 已更新: {label_path.name}")
    if old_class_ids:
        print(f"   原类别ID: {sorted(old_class_ids)} -> 新类别ID: {new_class_id}")
    print(f"   标注数量: {len(updated_lines)}")
    
    return True


def main():
    """主函数"""
    print("=" * 70)
    print("🔄 将数据集最后八张图片的标签改为 Frenches_Mustard")
    print("=" * 70)
    print(f"\n📁 数据集路径: {DATASET_ROOT}")
    print(f"🎯 目标类别ID: {FRENCHES_MUSTARD_CLASS_ID} (Frenches_Mustard)")
    print(f"📸 需要修改的图片数量: {len(LAST_8_IMAGES)}")
    print("\n" + "-" * 70)
    
    success_count = 0
    failed_count = 0
    
    for img_name in LAST_8_IMAGES:
        print(f"\n📸 处理图片: {img_name}")
        
        # 获取对应的标签文件名
        label_name = img_name.replace('.jpg', '.txt')
        label_path = TRAIN_LABELS_DIR / label_name
        
        if not label_path.exists():
            print(f"❌ 标签文件不存在: {label_path}")
            failed_count += 1
            continue
        
        # 更新标签文件
        if update_label_file(label_path, FRENCHES_MUSTARD_CLASS_ID):
            success_count += 1
        else:
            failed_count += 1
    
    print("\n" + "=" * 70)
    print(f"✅ 完成！成功: {success_count} 个，失败: {failed_count} 个")
    print("=" * 70)
    
    if success_count > 0:
        print(f"\n💡 备份文件已保存为 .txt.bak 格式")
        print(f"   如需恢复，可以删除 .txt 文件并将 .txt.bak 重命名为 .txt")


if __name__ == "__main__":
    main()


