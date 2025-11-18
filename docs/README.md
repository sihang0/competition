# Competition 项目

这个项目用于同时运行 AnyGrasp 和 YOLOv11。

## 环境配置

- **虚拟环境名称**: competition
- **Python 版本**: 3.10

## 激活环境

```bash
conda activate competition
```

## 安装依赖

### 1. 安装 PyTorch (CUDA 12.8)

你的系统使用 CUDA 12.8，安装对应的 PyTorch：

```bash
# CUDA 12.1/12.4/12.8 通用版本
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia

# 或使用 pip 安装最新版本
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 2. 安装 MinkowskiEngine

```bash
# 如果使用 CUDA 12.1，可能需要使用特定分支
export MAX_JOBS=2
pip install -U git+https://github.com/NVIDIA/MinkowskiEngine -v --no-deps --install-option="--blas_include_dirs=${CONDA_PREFIX}/include" --install-option="--blas=openblas"
```

### 3. 安装 AnyGrasp 依赖

```bash
pip install numpy Pillow scipy tqdm graspnetAPI open3d
```

### 4. 安装 YOLOv11

```bash
pip install ultralytics
```

## 项目结构

```
competition/
├── README.md
├── anygrasp_demo/     # AnyGrasp 相关代码
├── yolo_demo/         # YOLOv11 相关代码
└── integration/       # 集成代码
```

## 使用说明

1. 激活环境：`conda activate competition`
2. 运行 AnyGrasp 测试
3. 运行 YOLOv11 测试
4. 运行集成程序

## 注意事项

- AnyGrasp 需要许可证文件，请确保已经注册并获取了 license
- MinkowskiEngine 安装可能需要较长时间，请耐心等待
- 如果遇到 CUDA 兼容性问题，可能需要调整 PyTorch 和 CUDA 版本
