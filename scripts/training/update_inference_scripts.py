#!/usr/bin/env python3
"""
手动更新推理脚本中的模型路径
使用方法: python update_inference_scripts.py <run_name>

例如: python update_inference_scripts.py train_36classes_aligned_20251101_223506
"""

import sys
import re
from pathlib import Path

def update_inference_scripts(run_name: str):
    """更新推理脚本中的模型路径"""
    scripts = [
        Path.home() / 'competition/scripts/inference/yolo_merged_inference.py',
        Path.home() / 'competition/scripts/inference/yolo_anygrasp_inference.py',
    ]
    
    updated = []
    for script_path in scripts:
        if not script_path.exists():
            print(f"⚠️  文件不存在: {script_path}")
            continue
        
        with open(script_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 匹配模型路径模式
        pattern = r"(/ 'train_36classes_aligned_\d{8}_\d{6}')"
        
        # 替换路径中的运行名称
        replacement = f"/ '{run_name}'"
        new_content = re.sub(pattern, replacement, content)
        
        if new_content != content:
            with open(script_path, 'w', encoding='utf-8') as f:
                f.write(new_content)
            updated.append(script_path.name)
            print(f"✅ 已更新: {script_path.name}")
        else:
            print(f"⚠️  未找到需要替换的路径: {script_path.name}")
    
    if updated:
        print(f"\n✅ 成功更新 {len(updated)} 个推理脚本")
        print(f"   新模型路径: ~/competition/data/datasets/merged_new_dataset_aligned/runs/{run_name}/weights/best.pt")
    else:
        print("\n❌ 未更新任何文件")

def find_latest_run():
    """自动查找最新的训练运行"""
    runs_dir = Path.home() / 'competition/data/datasets/merged_new_dataset_aligned/runs'
    if not runs_dir.exists():
        return None
    
    runs = [d for d in runs_dir.iterdir() if d.is_dir() and d.name.startswith('train_36classes_aligned_')]
    if not runs:
        return None
    
    # 按名称排序（名称包含时间戳，可以直接排序）
    latest = sorted(runs, key=lambda x: x.name, reverse=True)[0]
    return latest.name

if __name__ == '__main__':
    if len(sys.argv) > 1:
        run_name = sys.argv[1]
    else:
        # 自动查找最新运行
        print("🔍 自动查找最新的训练运行...")
        run_name = find_latest_run()
        if run_name:
            print(f"   找到: {run_name}")
        else:
            print("❌ 未找到训练运行，请手动指定:")
            print("   python update_inference_scripts.py <run_name>")
            sys.exit(1)
    
    print(f"\n📝 更新推理脚本使用模型: {run_name}\n")
    update_inference_scripts(run_name)





