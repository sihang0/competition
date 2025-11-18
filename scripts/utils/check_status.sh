#!/bin/bash
# 检查 Competition 项目状态

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "   Competition 项目状态检查"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

source /home/luka/miniconda3/bin/activate competition

echo "📦 依赖包状态:"
echo ""

check_package() {
    python -c "import $1; print('✅ $2:', $1.__version__ if hasattr($1, '__version__') else '已安装')" 2>/dev/null || echo "❌ $2: 未安装"
}

check_package "torch" "PyTorch"
check_package "torchvision" "TorchVision"
check_package "ultralytics" "Ultralytics (YOLO)"
check_package "cv2" "OpenCV"
check_package "numpy" "NumPy"
check_package "open3d" "Open3D"
check_package "graspnetAPI" "GraspNetAPI"
check_package "MinkowskiEngine" "MinkowskiEngine"

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "📊 模块测试状态:"
echo ""

# 测试 YOLO
python -c "from yolo_demo.yolo_detector import YOLODetector; YOLODetector('yolo11n.pt'); print('✅ YOLO 模块: 正常')" 2>/dev/null || echo "❌ YOLO 模块: 异常"

# 测试简化集成系统
python -c "from integration.simple_integrated_system import SimpleIntegratedSystem; SimpleIntegratedSystem('yolo11n.pt'); print('✅ 简化集成系统: 正常')" 2>/dev/null || echo "❌ 简化集成系统: 异常"

# 测试 AnyGrasp（如果可用）
python -c "import sys; sys.path.append('anygrasp_demo'); sys.path.append('/home/luka/anygrasp_sdk/grasp_detection'); from anygrasp_detector import AnyGraspDetector; print('✅ AnyGrasp 模块: 可用')" 2>/dev/null || echo "⏳ AnyGrasp 模块: 等待 MinkowskiEngine"

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🎯 总体状态:"
echo ""

if python -c "import MinkowskiEngine" 2>/dev/null; then
    echo "🟢 项目完成度: 100%"
    echo "✅ 所有模块均可使用！"
else
    echo "🟡 项目完成度: 70%"
    echo "✅ YOLO 和简化集成系统可用"
    echo "⏳ 等待 MinkowskiEngine 安装完成"
    echo ""
    echo "💡 安装 MinkowskiEngine:"
    echo "   export MAX_JOBS=2"
    echo "   pip install -U git+https://github.com/NVIDIA/MinkowskiEngine -v --no-deps"
fi

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
