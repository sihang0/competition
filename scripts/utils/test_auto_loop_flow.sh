#!/usr/bin/env bash
set -euo pipefail

echo "=========================================="
echo "🔍 验证自动循环抓取流程"
echo "=========================================="

# 检查话题是否存在
echo -e "\n[1/5] 检查 ROS2 话题..."
if source /opt/ros/humble/setup.bash 2>/dev/null; then
    TOPICS=("/changable_grasppoint" "/Start_Identify")
    for topic in "${TOPICS[@]}"; do
        if ros2 topic list 2>/dev/null | grep -q "^${topic}$"; then
            echo "  ✓ 话题存在: ${topic}"
        else
            echo "  ⚠ 话题不存在: ${topic}（可能需要先启动节点）"
        fi
    done
else
    echo "  ⚠ 无法加载 ROS2 环境"
fi

# 检查脚本参数
echo -e "\n[2/5] 检查推理脚本参数..."
SCRIPT="/home/luka/competition/scripts/inference/yolo_anygrasp_inference.py"
if [[ -f "$SCRIPT" ]]; then
    echo "  ✓ 脚本存在: $SCRIPT"
    if python "$SCRIPT" --help 2>/dev/null | grep -q "auto-loop"; then
        echo "  ✓ --auto-loop 参数已支持"
    else
        echo "  ❌ --auto-loop 参数未找到"
    fi
else
    echo "  ❌ 脚本不存在: $SCRIPT"
fi

# 检查桥接脚本
echo -e "\n[3/5] 检查 UDP 桥接脚本..."
BRIDGE_SCRIPT="/home/luka/competition/scripts/utils/ros_udp_bridge.py"
if [[ -f "$BRIDGE_SCRIPT" ]]; then
    echo "  ✓ 桥接脚本存在: $BRIDGE_SCRIPT"
else
    echo "  ❌ 桥接脚本不存在: $BRIDGE_SCRIPT"
fi

# 检查机械臂节点
echo -e "\n[4/5] 检查机械臂节点..."
cd /home/luka/Codroid_ROS2_WS 2>/dev/null || {
    echo "  ⚠ Codroid_ROS2_WS 目录不存在"
}
if source install/setup.bash 2>/dev/null && ros2 pkg list | grep -q "codroid_nodes"; then
    echo "  ✓ codroid_nodes 包已安装"
    if ros2 run codroid_nodes codroid_move_test --help 2>/dev/null &>/dev/null; then
        echo "  ✓ codroid_move_test 节点可用"
    else
        echo "  ⚠ codroid_move_test 节点可能未编译或不存在"
    fi
else
    echo "  ⚠ codroid_nodes 包未找到（可能需要编译）"
fi

# 检查 conda 环境
echo -e "\n[5/5] 检查 conda 环境..."
if command -v conda >/dev/null 2>&1; then
    if conda env list | grep -q "competition"; then
        echo "  ✓ competition 环境存在"
        # 检查关键依赖
        if conda run -n competition python -c "import pyrealsense2, ultralytics" 2>/dev/null; then
            echo "  ✓ 关键依赖可用（pyrealsense2, ultralytics）"
        else
            echo "  ⚠ 部分依赖可能缺失"
        fi
        # 检查 rclpy（自动循环需要）
        if conda run -n competition python -c "import rclpy" 2>/dev/null; then
            echo "  ✓ rclpy 可用（支持自动循环模式）"
        else
            echo "  ⚠ rclpy 不可用（自动循环需要 ROS2 环境，建议使用系统 Python 或 UDP 模式）"
        fi
    else
        echo "  ⚠ competition 环境不存在"
    fi
else
    echo "  ⚠ conda 未安装"
fi

echo -e "\n=========================================="
echo "✅ 验证完成"
echo "=========================================="
echo ""
echo "📋 推荐的启动顺序："
echo "  1. 终端1: cd /home/luka/Codroid_ROS2_WS && source install/setup.bash && ros2 run codroid_nodes codroid_move_test"
echo "  2. 终端2: source /opt/ros/humble/setup.bash && python3 ~/competition/scripts/utils/ros_udp_bridge.py --topic /changable_grasppoint --port 5005"
echo "  3. 终端3: conda activate competition && python ~/competition/scripts/inference/yolo_anygrasp_inference.py --realsense --udp --udp-host 127.0.0.1 --udp-port 5005 --auto-loop"
echo ""
echo "💡 提示：如果 conda 环境没有 rclpy，自动循环模式需要在系统 ROS2 环境运行"

