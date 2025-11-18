#!/bin/bash
# PyTorch 从源码编译脚本 - 支持 RTX 5090 (sm_120)
# 预计耗时: 2-4 小时

set -e  # 遇到错误立即退出

echo "=========================================="
echo "  PyTorch 源码编译 for RTX 5090 (sm_120)"
echo "=========================================="
echo "开始时间: $(date)"
echo ""

# 激活环境
source /home/luka/miniconda3/bin/activate anygrasp

# 设置编译目录
PYTORCH_DIR="/home/luka/pytorch_source"
LOG_FILE="/home/luka/pytorch_compile.log"

echo "1. 检查 PyTorch 源码..."
if [ ! -d "$PYTORCH_DIR" ]; then
    echo "   克隆 PyTorch 源码 (这需要10-20分钟)..."
    cd /home/luka
    git clone --recursive --branch v2.5.1 https://github.com/pytorch/pytorch.git pytorch_source 2>&1 | tee -a $LOG_FILE
    echo "   ✅ 克隆完成"
else
    echo "   ✅ 源码目录已存在"
fi

cd $PYTORCH_DIR

echo ""
echo "2. 安装编译依赖..."
pip install -r requirements.txt 2>&1 | tee -a $LOG_FILE
echo "   ✅ 依赖安装完成"

echo ""
echo "3. 配置编译选项 (支持 sm_120)..."
export CMAKE_PREFIX_PATH=${CONDA_PREFIX}
export TORCH_CUDA_ARCH_LIST="9.0;12.0"  # sm_90 和 sm_120
export USE_CUDA=1
export USE_CUDNN=1
export USE_MKLDNN=0
export BUILD_TEST=0
export MAX_JOBS=12  # 使用12个并行任务加速编译
export USE_NCCL=0  # 禁用 NCCL 以避免编译问题
export USE_SYSTEM_EIGEN_INSTALL=0
export BUILD_CAFFE2=0  # 禁用 Caffe2 以减少编译时间

echo "   CMAKE_PREFIX_PATH=$CMAKE_PREFIX_PATH"
echo "   TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"
echo "   MAX_JOBS=$MAX_JOBS"
echo "   ✅ 配置完成"

echo ""
echo "4. 开始编译 PyTorch (这是最耗时的部分: 2-4小时)..."
echo "   日志输出到: $LOG_FILE"
echo "   你可以通过 'tail -f $LOG_FILE' 查看实时进度"
echo ""

# 清理旧的构建
python setup.py clean 2>&1 | tee -a $LOG_FILE || true
rm -rf build dist *.egg-info 2>&1 | tee -a $LOG_FILE || true

# 使用 pip install 编译并安装
pip install -v --no-build-isolation -e . 2>&1 | tee -a $LOG_FILE

echo ""
echo "=========================================="
echo "  ✅ PyTorch 编译完成！"
echo "=========================================="
echo "完成时间: $(date)"
echo ""

# 测试安装
echo "5. 测试新编译的 PyTorch..."
python -c "import torch; print('PyTorch版本:', torch.__version__); print('CUDA可用:', torch.cuda.is_available()); print('支持的架构:', torch.cuda.get_arch_list())"

echo ""
echo "=========================================="
echo "  🎉 全部完成！现在需要："
echo "  1. 重新编译 MinkowskiEngine"
echo "  2. 重新编译 pointnet2"
echo "  3. 测试 AnyGrasp"
echo "=========================================="
