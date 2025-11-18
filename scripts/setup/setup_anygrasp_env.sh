#!/bin/bash
# AnyGrasp 环境完整配置脚本

echo "=========================================="
echo "  配置 AnyGrasp 环境"
echo "=========================================="
echo ""

# 激活环境
source /home/luka/miniconda3/bin/activate anygrasp

echo "环境: anygrasp"
python --version
echo ""

echo "1. 检查现有依赖..."
python << 'PYEOF'
import sys

required = {
    'torch': 'PyTorch',
    'MinkowskiEngine': 'MinkowskiEngine',
    'numpy': 'NumPy', 
    'open3d': 'Open3D',
    'graspnetAPI': 'GraspNetAPI',
    'PIL': 'Pillow',
    'scipy': 'SciPy',
    'cv2': 'OpenCV'
}

missing = []
for pkg, name in required.items():
    try:
        __import__(pkg)
        print(f'  ✅ {name}')
    except ImportError:
        print(f'  ❌ {name} - 需要安装')
        missing.append(name)

if missing:
    print(f'\n需要安装: {", ".join(missing)}')
    sys.exit(1)
else:
    print('\n✅ 所有依赖已安装!')
    sys.exit(0)
PYEOF

# 检查返回值
if [ $? -ne 0 ]; then
    echo ""
    echo "2. 安装缺失的依赖..."
    
    # 检查torch
    python -c "import torch" 2>/dev/null
    if [ $? -ne 0 ]; then
        echo "   安装 PyTorch (这可能需要几分钟)..."
        python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121 --no-cache-dir
    fi
    
    # 检查opencv
    python -c "import cv2" 2>/dev/null
    if [ $? -ne 0 ]; then
        echo "   安装 OpenCV..."
        pip install opencv-python -q
    fi
    
    # 检查pyrealsense2 (如果需要相机支持)
    python -c "import pyrealsense2" 2>/dev/null
    if [ $? -ne 0 ]; then
        echo "   安装 pyrealsense2 (RealSense相机支持)..."
        pip install pyrealsense2 -q
    fi
    
    echo ""
    echo "3. 再次验证..."
    python << 'PYEOF'
import sys

required = ['torch', 'MinkowskiEngine', 'numpy', 'open3d', 'graspnetAPI', 'PIL', 'scipy', 'cv2']

all_ok = True
for pkg in required:
    try:
        __import__(pkg)
        print(f'  ✅ {pkg}')
    except ImportError:
        print(f'  ❌ {pkg}')
        all_ok = False

if not all_ok:
    print('\n⚠️  某些依赖仍未安装')
    sys.exit(1)
PYEOF
fi

echo ""
echo "4. 测试 AnyGrasp 导入..."
cd /home/luka/anygrasp_sdk/grasp_detection
python << 'PYEOF'
import sys
sys.path.insert(0, '.')

try:
    # Fix PyTorch weights_only issue
    import torch
    _original_load = torch.load
    def _patched_load(*args, **kwargs):
        if 'weights_only' not in kwargs:
            kwargs['weights_only'] = False
        return _original_load(*args, **kwargs)
    torch.load = _patched_load
    
    from gsnet import AnyGrasp
    print('  ✅ gsnet 导入成功')
    print('  ✅ AnyGrasp 类可用')
    
    # 检查模型文件
    import os
    checkpoint = 'log/checkpoint_detection.tar'
    if os.path.exists(checkpoint):
        print(f'  ✅ 模型文件存在: {checkpoint}')
    else:
        print(f'  ⚠️  模型文件不存在: {checkpoint}')
    
except Exception as e:
    print(f'  ❌ gsnet 导入失败: {e}')
    sys.exit(1)
PYEOF

if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "  ✅ AnyGrasp 环境配置完成！"
    echo "=========================================="
    echo ""
    echo "现在可以运行:"
    echo "  conda activate anygrasp"
    echo "  cd /home/luka/anygrasp_sdk/grasp_detection"
    echo "  python launcher.py"
else
    echo ""
    echo "=========================================="
    echo "  ❌ 配置失败，请检查错误信息"
    echo "=========================================="
fi
