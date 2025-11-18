#!/bin/bash
# AnyGrasp 完整安装脚本

echo "════════════════════════════════════════════════════════"
echo "  AnyGrasp 安装脚本"
echo "════════════════════════════════════════════════════════"
echo ""

# 激活环境
source /home/luka/miniconda3/bin/activate competition

echo "1. 检查 CUDA 环境..."
nvcc --version | grep "release"
echo ""

echo "2. 检查已安装的依赖..."
python -c "
import sys
packages = {
    'torch': 'PyTorch',
    'open3d': 'Open3D',
    'graspnetAPI': 'GraspNetAPI',
    'scipy': 'SciPy',
    'tqdm': 'tqdm'
}

for pkg, name in packages.items():
    try:
        mod = __import__(pkg)
        ver = getattr(mod, '__version__', '已安装')
        print(f'✅ {name}: {ver}')
    except:
        print(f'❌ {name}: 未安装')
"
echo ""

echo "3. 安装 MinkowskiEngine..."
echo "   这可能需要 10-30 分钟，请耐心等待..."
echo ""

export MAX_JOBS=2
export BLAS_INCLUDE_DIRS=${CONDA_PREFIX}/include
export BLAS=openblas

pip install -U git+https://github.com/NVIDIA/MinkowskiEngine -v --no-deps

echo ""
echo "4. 验证 MinkowskiEngine 安装..."
python -c "
import MinkowskiEngine as ME
print(f'✅ MinkowskiEngine {ME.__version__} 安装成功!')
" && echo "" || echo "❌ MinkowskiEngine 安装失败"

echo ""
echo "5. 测试 AnyGrasp 导入..."
cd /home/luka/competition
python -c "
import sys
sys.path.append('/home/luka/anygrasp_sdk/grasp_detection')

# Fix PyTorch issue
import torch as _torch
_original_load = _torch.load
def _patched_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)
_torch.load = _patched_load

try:
    from gsnet import AnyGrasp
    print('✅ AnyGrasp 导入成功!')
except Exception as e:
    print(f'❌ AnyGrasp 导入失败: {e}')
"

echo ""
echo "════════════════════════════════════════════════════════"
echo "  安装完成！"
echo "════════════════════════════════════════════════════════"
echo ""
echo "运行测试:"
echo "  python test_anygrasp.py"
echo ""
