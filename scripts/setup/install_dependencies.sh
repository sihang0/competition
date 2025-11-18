#!/bin/bash

# 安装脚本 - Competition 项目依赖
# CUDA 版本: 12.8

echo "=== 激活 competition 环境 ==="
source /home/luka/miniconda3/bin/activate competition

echo "=== 安装 PyTorch (CUDA 12.1 兼容 12.8) ==="
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo "=== 安装 MinkowskiEngine 依赖 ==="
conda install openblas-devel -c anaconda -y

echo "=== 安装 MinkowskiEngine ==="
export MAX_JOBS=2
pip install -U git+https://github.com/NVIDIA/MinkowskiEngine -v --no-deps \
    --install-option="--blas_include_dirs=${CONDA_PREFIX}/include" \
    --install-option="--blas=openblas"

echo "=== 安装 AnyGrasp 依赖 ==="
pip install numpy Pillow scipy tqdm graspnetAPI open3d

echo "=== 安装 YOLOv11 (ultralytics) ==="
pip install ultralytics

echo "=== 安装其他常用库 ==="
pip install opencv-python matplotlib pandas

echo "=== 安装完成 ==="
echo "请运行: conda activate competition"
