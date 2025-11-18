#!/bin/bash
# 快速启动 YOLO + AnyGrasp 集成系统

echo "========================================"
echo "🤖 YOLO + AnyGrasp 集成系统"
echo "========================================"
echo ""

# 激活环境
source ~/miniconda3/bin/activate competition

# 配置路径
YOLO_MODEL="$HOME/competition/projects/yolo/pen_detection/runs/pen_detection6/weights/best.pt"
ANYGRASP_CHECKPOINT="$HOME/anygrasp_sdk/grasp_detection/checkpoint_detection.tar"
ANYGRASP_LICENSE="$HOME/anygrasp_sdk/license/license.zip"

# 检查文件
if [ ! -f "$YOLO_MODEL" ]; then
    echo "❌ YOLO 模型不存在: $YOLO_MODEL"
    exit 1
fi

if [ ! -f "$ANYGRASP_CHECKPOINT" ]; then
    echo "⚠️  AnyGrasp checkpoint 不存在: $ANYGRASP_CHECKPOINT"
    echo "将只运行 YOLO 检测部分"
fi

echo "📦 模型路径:"
echo "  YOLO: $YOLO_MODEL"
echo "  AnyGrasp: $ANYGRASP_CHECKPOINT"
echo ""

# 菜单
echo "选择模式:"
echo "  1) 实时相机模式 (RealSense)"
echo "  2) 单张图片测试模式"
echo "  3) 查看使用文档"
echo "  4) 退出"
echo ""

read -p "请选择 (1-4): " choice

case $choice in
    1)
        echo ""
        echo "🎥 启动实时相机模式..."
        echo ""
        python ~/competition/scripts/inference/realtime_integrated_grasp.py \
            --yolo-model "$YOLO_MODEL" \
            --anygrasp-checkpoint "$ANYGRASP_CHECKPOINT" \
            --anygrasp-license "$ANYGRASP_LICENSE" \
            --target-class pen
        ;;
    2)
        echo ""
        read -p "请输入图片路径: " img_path
        if [ -f "$img_path" ]; then
            echo ""
            echo "🖼️  处理图片: $img_path"
            echo ""
            python ~/competition/projects/anygrasp/integrated_grasp_system.py \
                --image "$img_path"
        else
            echo "❌ 图片不存在: $img_path"
        fi
        ;;
    3)
        echo ""
        cat ~/competition/docs/INTEGRATED_GRASP_GUIDE.md
        ;;
    4)
        echo "👋 退出"
        exit 0
        ;;
    *)
        echo "❌ 无效选择"
        exit 1
        ;;
esac
