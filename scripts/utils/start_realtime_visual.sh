#!/bin/bash
# 快速启动 YOLO 实时可视化检测

# 激活环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate competition

echo "🎯 YOLO 实时可视化检测"
echo "功能特点:"
echo "  ✓ 显示每个检测框的详细置信度"
echo "  ✓ 根据置信度使用不同颜色"
echo "  ✓ 实时 FPS 显示"
echo "  ✓ 检测详情面板"
echo ""
echo "按键操作:"
echo "  q - 退出"
echo "  s - 截图"
echo "  p - 暂停/继续"
echo ""
echo "启动中..."
echo ""

# 启动实时检测
python ~/competition/scripts/inference/yolo_realtime_visual.py --camera 0 "$@"
