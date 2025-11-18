# Competition 项目

这是一个集成 YOLOv11 和 AnyGrasp 的抓取检测项目。

## 快速开始

### 1. 激活环境
```bash
conda activate competition
```

### 2. 安装依赖（如果还没安装）
```bash
cd /home/luka/competition
chmod +x install_dependencies.sh
./install_dependencies.sh
```

或者手动安装：
```bash
# PyTorch
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# MinkowskiEngine
conda install openblas-devel -c anaconda -y
export MAX_JOBS=2
pip install -U git+https://github.com/NVIDIA/MinkowskiEngine -v --no-deps

# 其他依赖
pip install numpy Pillow scipy tqdm graspnetAPI open3d ultralytics opencv-python matplotlib pandas
```

### 3. 运行示例

#### 仅 YOLO 检测
```bash
python yolo_demo/yolo_detector.py
```

#### 仅 AnyGrasp 抓取检测
```bash
python anygrasp_demo/anygrasp_detector.py
```

#### 集成系统（YOLO + AnyGrasp）
```bash
python integration/integrated_system.py
```

## 项目结构

```
competition/
├── README.md                    # 本文件
├── config.py                    # 配置文件
├── install_dependencies.sh      # 依赖安装脚本
│
├── anygrasp_demo/              # AnyGrasp 示例
│   └── anygrasp_detector.py    # AnyGrasp 检测器
│
├── yolo_demo/                  # YOLO 示例
│   └── yolo_detector.py        # YOLO 检测器
│
├── integration/                # 集成系统
│   └── integrated_system.py   # YOLO + AnyGrasp 集成
│
├── data/                       # 数据目录
│   ├── test_rgb.png
│   ├── test_depth.png
│   └── ...
│
└── results/                    # 结果输出
```

## 使用说明

### YOLO 检测器

```python
from yolo_demo.yolo_detector import YOLODetector

# 初始化
detector = YOLODetector('yolo11n.pt')

# 检测
results = detector.detect('image.jpg')

# 获取检测信息
detections = detector.get_detection_info(results)
```

### AnyGrasp 检测器

```python
from anygrasp_demo.anygrasp_detector import AnyGraspDetector

# 初始化
detector = AnyGraspDetector(
    checkpoint_path='checkpoint.tar',
    license_path='license.zip'
)

# 从点云检测
grasps = detector.detect_from_point_cloud(points, colors)
```

### 集成系统

```python
from integration.integrated_system import IntegratedGraspSystem

# 初始化
system = IntegratedGraspSystem(
    yolo_model_path='yolo11n.pt',
    anygrasp_checkpoint_path='checkpoint.tar',
    anygrasp_license_path='license.zip'
)

# 处理 RGB-D 数据
results = system.process_rgbd(rgb_image, depth_image, camera_intrinsics)

# 可视化
system.visualize_results(rgb_image, results, save_path='result.jpg')
```

## 配置

在 `config.py` 中修改配置：
- AnyGrasp 模型和许可证路径
- YOLO 模型选择
- 相机内参
- 目标类别
- 可视化选项

## 系统要求

- **CUDA**: 12.8
- **Python**: 3.10
- **GPU**: RTX 5090 (24GB VRAM)
- **PyTorch**: 2.0+ with CUDA 12.1
- **MinkowskiEngine**: 0.5.4

## 常见问题

### 1. MinkowskiEngine 安装失败
```bash
# 确保设置了 MAX_JOBS
export MAX_JOBS=2

# 重新安装
pip uninstall MinkowskiEngine
pip install -U git+https://github.com/NVIDIA/MinkowskiEngine -v --no-deps
```

### 2. AnyGrasp 许可证问题
确保许可证文件路径正确，并且已经激活。

### 3. CUDA 版本不匹配
PyTorch CUDA 12.1 版本兼容 CUDA 12.8。如果有问题，可以尝试：
```bash
pip uninstall torch torchvision torchaudio
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

## 参考

- [YOLOv11](https://github.com/ultralytics/ultralytics)
- [AnyGrasp](https://graspnet.net/anygrasp.html)
- [MinkowskiEngine](https://github.com/NVIDIA/MinkowskiEngine)
