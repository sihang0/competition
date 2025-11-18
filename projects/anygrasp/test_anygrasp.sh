#!/bin/bash
# AnyGrasp 测试脚本 - 使用 anygrasp 环境

echo "======================================"
echo "  AnyGrasp 环境测试"
echo "======================================"
echo ""

# 激活anygrasp环境
source /home/luka/miniconda3/bin/activate anygrasp

echo "1. 检查 Python 版本"
python --version
echo ""

echo "2. 检查关键依赖"
python << 'EOF'
import sys

packages = {
    'torch': 'PyTorch',
    'MinkowskiEngine': 'MinkowskiEngine', 
    'numpy': 'NumPy',
    'open3d': 'Open3D',
    'graspnetAPI': 'GraspNetAPI',
    'PIL': 'Pillow',
    'scipy': 'SciPy'
}

for pkg, name in packages.items():
    try:
        mod = __import__(pkg)
        ver = getattr(mod, '__version__', '✓')
        print(f'  ✅ {name}: {ver}')
    except ImportError:
        print(f'  ❌ {name}: 未安装')
EOF

echo ""
echo "3. 测试 gsnet 导入"
cd /home/luka/anygrasp_sdk/grasp_detection
python << 'EOF'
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
    print('  ✅ gsnet 导入成功！')
    print('  ✅ AnyGrasp 类可用')
except Exception as e:
    print(f'  ❌ gsnet 导入失败: {e}')
    import traceback
    traceback.print_exc()
EOF

echo ""
echo "======================================"
echo "  测试完成"
echo "======================================"
