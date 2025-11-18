#!/bin/bash
# YOLO 笔检测 - 快速启动脚本

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}=== 🎯 YOLO 笔检测系统 ===${NC}"
echo ""

# 激活环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate competition

if [ $? -ne 0 ]; then
    echo -e "${RED}❌ 无法激活 competition 环境${NC}"
    exit 1
fi

echo -e "${GREEN}✓ 环境已激活: competition${NC}"
echo ""

# 显示菜单
echo "请选择检测模式:"
echo "  1) 图片检测"
echo "  2) 批量图片检测"
echo "  3) 视频检测"
echo "  4) 实时摄像头"
echo "  5) 快速测试"
echo "  0) 退出"
echo ""

read -p "请输入选项 [0-5]: " choice

case $choice in
    1)
        read -p "请输入图片路径: " image_path
        echo ""
        python ~/competition/scripts/inference/yolo_inference.py --source "$image_path" --save
        ;;
    2)
        read -p "请输入图片目录: " image_dir
        read -p "文件匹配模式 [*.jpg]: " pattern
        pattern=${pattern:-*.jpg}
        echo ""
        python ~/competition/scripts/inference/yolo_inference.py --source "$image_dir" --pattern "$pattern" --save
        ;;
    3)
        read -p "请输入视频路径: " video_path
        echo ""
        python ~/competition/scripts/inference/yolo_inference.py --source "$video_path" --save
        ;;
    4)
        read -p "摄像头 ID [0]: " camera_id
        camera_id=${camera_id:-0}
        echo ""
        echo -e "${YELLOW}提示: 按 'q' 退出, 按 's' 截图${NC}"
        python ~/competition/scripts/inference/yolo_inference.py --camera $camera_id --save
        ;;
    5)
        read -p "请输入测试文件路径 (或输入 'camera'): " test_source
        echo ""
        python ~/competition/scripts/inference/yolo_quick_test.py "$test_source"
        ;;
    0)
        echo "退出"
        exit 0
        ;;
    *)
        echo -e "${RED}❌ 无效选项${NC}"
        exit 1
        ;;
esac

echo ""
echo -e "${GREEN}✅ 检测完成！${NC}"
echo -e "📁 结果保存在: runs/detect/"
