#!/bin/bash
# Competition 项目快速测试脚本

echo "=========================================="
echo "  Competition 项目 - 快速测试"
echo "  YOLO + AnyGrasp 集成系统"
echo "=========================================="
echo ""

# 激活环境
source /home/luka/miniconda3/bin/activate competition

# 选项菜单
echo "请选择要测试的模块:"
echo "  1) 测试 YOLOv11 目标检测"
echo "  2) 测试简化集成系统 (YOLO + 深度)"
echo "  3) 测试 AnyGrasp (需要MinkowskiEngine)"
echo "  4) 测试完整集成系统 (YOLO + AnyGrasp)"
echo "  5) 查看测试报告"
echo "  6) 查看生成的结果图像"
echo ""
read -p "请输入选项 (1-6): " choice

case $choice in
    1)
        echo -e "\n=== 测试 YOLOv11 ==="
        cd /home/luka/competition
        python yolo_demo/yolo_detector.py
        ;;
    2)
        echo -e "\n=== 测试简化集成系统 ==="
        cd /home/luka/competition
        python integration/simple_integrated_system.py
        ;;
    3)
        echo -e "\n=== 测试 AnyGrasp ==="
        cd /home/luka/competition
        python anygrasp_demo/anygrasp_detector.py
        ;;
    4)
        echo -e "\n=== 测试完整集成系统 ==="
        cd /home/luka/competition
        python integration/integrated_system.py
        ;;
    5)
        echo -e "\n=== 测试报告 ==="
        cat /home/luka/competition/TEST_REPORT.md
        ;;
    6)
        echo -e "\n=== 生成的结果图像 ==="
        ls -lh /home/luka/competition/data/*.jpg
        echo ""
        echo "使用图像查看器打开:"
        echo "  eog /home/luka/competition/data/simple_integrated_result.jpg"
        ;;
    *)
        echo "无效选项"
        ;;
esac

echo ""
echo "=========================================="
echo "测试完成！"
echo "=========================================="
