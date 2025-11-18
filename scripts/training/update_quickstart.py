#!/usr/bin/env python3
"""
更新 QUICKSTART.md 中的模型路径
"""

import re
from pathlib import Path
from datetime import datetime

QUICKSTART_PATH = Path.home() / 'competition/QUICKSTART.md'

def update_quickstart_model_path(run_name: str):
    """更新 QUICKSTART.md 中的模型路径"""
    if not QUICKSTART_PATH.exists():
        print(f"❌ QUICKSTART.md 不存在: {QUICKSTART_PATH}")
        return False
    
    with open(QUICKSTART_PATH, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 匹配模式: train_XXclasses_aligned_XXXXXXXX_XXXXXX（支持任意类别数）
    # 直接替换所有匹配的运行名称
    new_content = re.sub(r'train_\d+classes_aligned_\d{8}_\d{6}', run_name, content)
    
    # 更新最后更新日期
    today = datetime.now().strftime('%Y年%m月%d日')
    date_pattern = r'\*\*最后更新\*\*: \d{4}年\d{1,2}月\d{1,2}日'
    new_content = re.sub(date_pattern, f'**最后更新**: {today}', new_content)
    
    # 更新类别数（从run_name中提取）
    class_count_match = re.search(r'train_(\d+)classes', run_name)
    if class_count_match:
        class_count = class_count_match.group(1)
        # 更新标题中的类别数
        title_pattern = r'快速使用指南 - 新训练的合并模型（\d+类）'
        new_content = re.sub(title_pattern, f'快速使用指南 - 新训练的合并模型（{class_count}类）', new_content)
        
        # 更新支持的类别说明
        class_info_pattern = r'支持的类别（\d+ 类）'
        new_content = re.sub(class_info_pattern, f'支持的类别（{class_count} 类）', new_content)
        
        # 更新模型版本信息
        version_pattern = r'\*\*模型版本\*\*: train_\d+classes \(\d+ classes\)'
        new_content = re.sub(version_pattern, f'**模型版本**: train_{class_count}classes ({class_count} classes)', new_content)
    
    if new_content != content:
        with open(QUICKSTART_PATH, 'w', encoding='utf-8') as f:
            f.write(new_content)
        print(f"✅ 已更新 QUICKSTART.md")
        print(f"   新模型运行: {run_name}")
        return True
    else:
        print(f"⚠️  未找到需要更新的路径模式")
        return False


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("用法: python update_quickstart.py <run_name>")
        print("例如: python update_quickstart.py train_41classes_aligned_20251102_123456")
        sys.exit(1)
    
    run_name = sys.argv[1]
    update_quickstart_model_path(run_name)

