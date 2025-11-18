# 🚀 Competition Environment - 完整文档# Competition 项目



机器人视觉与抓取竞赛环境 - 集成 AnyGrasp 和 YOLO 检测系统这个项目用于同时运行 AnyGrasp 和 YOLOv11。



**创建日期**: 2025-10-23  ## 环境配置

**环境**: Ubuntu 22.04.5 LTS  

**GPU**: NVIDIA GeForce RTX 5090 Laptop GPU (sm_120)  - **虚拟环境名称**: competition

**Python**: 3.9.24 (Miniconda)- **Python 版本**: 3.10



---## 激活环境



## 📦 目录结构```bash

conda activate competition

``````

~/competition/

├── scripts/              # 所有脚本文件## 安装依赖

│   ├── setup/           # 环境安装和配置脚本

│   ├── training/        # 模型训练脚本### 1. 安装 PyTorch (CUDA 12.8)

│   ├── inference/       # 推理和检测脚本

│   └── utils/           # 工具脚本你的系统使用 CUDA 12.8，安装对应的 PyTorch：

├── projects/            # 项目文件

│   ├── anygrasp/       # AnyGrasp 抓取检测```bash

│   │   ├── demo/       # 示例代码# CUDA 12.1/12.4/12.8 通用版本

│   │   ├── integration/# 集成系统conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia

│   │   ├── test_*.py   # 测试脚本

│   │   └── config.py   # 配置文件# 或使用 pip 安装最新版本

│   └── yolo/           # YOLO 目标检测pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

│       ├── demo/       # 示例代码```

│       └── pen_detection/ # 笔检测项目

├── data/               # 数据目录### 2. 安装 MinkowskiEngine

│   ├── datasets/       # 数据集

│   ├── models/         # 预训练模型```bash

│   └── results/        # 结果输出# 如果使用 CUDA 12.1，可能需要使用特定分支

├── docs/               # 文档export MAX_JOBS=2

├── logs/               # 日志文件pip install -U git+https://github.com/NVIDIA/MinkowskiEngine -v --no-deps --install-option="--blas_include_dirs=${CONDA_PREFIX}/include" --install-option="--blas=openblas"

└── results/            # 临时结果（待清理）```

```

### 3. 安装 AnyGrasp 依赖

---

```bash

## 🎯 快速开始pip install numpy Pillow scipy tqdm graspnetAPI open3d

```

### 1. 环境激活

### 4. 安装 YOLOv11

```bash

conda activate competition```bash

```pip install ultralytics

```

### 2. YOLO 检测

## 项目结构

#### 快速测试

```bash```

# 一键启动实时可视化检测competition/

bash ~/competition/scripts/utils/start_realtime_visual.sh├── README.md

├── anygrasp_demo/     # AnyGrasp 相关代码

# 或使用菜单系统├── yolo_demo/         # YOLOv11 相关代码

bash ~/competition/scripts/utils/yolo_menu.sh└── integration/       # 集成代码

``````



#### 命令行使用## 使用说明

```bash

# 图片检测1. 激活环境：`conda activate competition`

python ~/competition/scripts/inference/yolo_inference.py \2. 运行 AnyGrasp 测试

    --source image.jpg --save3. 运行 YOLOv11 测试

4. 运行集成程序

# 实时摄像头（增强可视化）

python ~/competition/scripts/inference/yolo_realtime_visual.py \## 注意事项

    --camera 0

- AnyGrasp 需要许可证文件，请确保已经注册并获取了 license

# 视频处理- MinkowskiEngine 安装可能需要较长时间，请耐心等待

python ~/competition/scripts/inference/yolo_inference.py \- 如果遇到 CUDA 兼容性问题，可能需要调整 PyTorch 和 CUDA 版本

    --source video.mp4 --save --save-dir output/
```

### 3. AnyGrasp 抓取

```bash
# 测试 AnyGrasp
cd ~/competition/projects/anygrasp
python test_anygrasp.py

# 完整测试
python test_anygrasp_full.py

# 集成系统
cd integration
python integrated_system.py
```

### 4. 模型训练

```bash
# YOLO 训练
python ~/competition/scripts/training/train_yolo_pen.py
```

---

## 📂 详细目录说明

### scripts/ - 脚本集合

#### setup/ - 环境配置
| 文件 | 说明 |
|------|------|
| `install_dependencies.sh` | 安装基础依赖 |
| `install_anygrasp.sh` | 安装 AnyGrasp |
| `setup_anygrasp_env.sh` | 配置 AnyGrasp 环境 |
| `compile_pytorch_sm120.sh` | 编译支持 RTX 5090 的 PyTorch |

#### training/ - 训练脚本
| 文件 | 说明 |
|------|------|
| `train_yolo_pen.py` | YOLO 笔检测训练脚本 |

#### inference/ - 推理脚本
| 文件 | 说明 |
|------|------|
| `yolo_inference.py` | 完整功能推理脚本 |
| `yolo_realtime_visual.py` | 增强可视化实时检测 |
| `yolo_quick_test.py` | 快速测试脚本 |
| `demo_enhanced_visual.py` | 可视化演示 |

#### utils/ - 工具脚本
| 文件 | 说明 |
|------|------|
| `yolo_menu.sh` | YOLO 交互式菜单 |
| `start_realtime_visual.sh` | 启动实时可视化 |
| `monitor_training.sh` | 监控训练进度 |
| `check_status.sh` | 检查系统状态 |
| `quick_test.sh` | 快速测试 |

### projects/ - 项目文件

#### anygrasp/ - AnyGrasp 抓取系统
```
anygrasp/
├── demo/                 # 示例代码
│   └── anygrasp_detector.py
├── integration/          # 集成系统
│   ├── integrated_system.py
│   └── simple_integrated_system.py
├── test_anygrasp.py     # 基础测试
├── test_anygrasp_full.py # 完整测试
└── config.py            # 配置文件
```

**特性**:
- ✅ 点云处理
- ✅ 抓取姿态检测
- ✅ 可视化显示
- ✅ ROS 2 集成准备

#### yolo/ - YOLO 目标检测
```
yolo/
├── demo/                # 示例代码
│   └── yolo_detector.py
└── pen_detection/       # 笔检测项目
    ├── data.yaml        # 数据集配置
    ├── train/           # 训练集 (21 images)
    ├── valid/           # 验证集 (6 images)
    ├── test/            # 测试集 (3 images)
    └── runs/            # 训练结果
        └── pen_detection6/
            └── weights/
                ├── best.pt   # 最佳模型 (mAP@0.5: 99.5%)
                └── last.pt   # 最新模型
```

**特性**:
- ✅ YOLOv11n 轻量级模型
- ✅ 99.5% mAP@0.5 准确率
- ✅ 实时检测 (56ms/图)
- ✅ 增强可视化界面

### data/ - 数据管理

#### datasets/ - 数据集
存放训练数据集

#### models/ - 模型文件
| 文件 | 说明 | 大小 |
|------|------|------|
| `yolo11n.pt` | YOLOv11 Nano 预训练模型 | 5.4 MB |
| `best.pt` | 笔检测最佳模型 | 5.2 MB |

#### results/ - 结果输出
检测结果、可视化图片等

### docs/ - 文档中心

| 文档 | 说明 |
|------|------|
| `README.md` | 主文档（本文件）|
| `YOLO_INFERENCE_GUIDE.md` | YOLO 推理详细指南 |
| `REALTIME_VISUAL_GUIDE.md` | 实时可视化使用指南 |
| `README_INFERENCE.md` | 推理脚本快速入门 |
| `ANYGRASP_INSTALL.md` | AnyGrasp 安装文档 |
| `SUMMARY.md` | 项目总结 |
| `TEST_REPORT.md` | 测试报告 |
| `USAGE.md` | 使用说明 |

---

## 🎨 核心功能

### YOLO 检测系统

#### 标准检测
```bash
python scripts/inference/yolo_inference.py \
    --source test.jpg \
    --save \
    --save-dir output/
```

**特点**:
- 支持图片、视频、摄像头
- 批量处理
- 自动保存结果

#### 增强可视化检测
```bash
python scripts/inference/yolo_realtime_visual.py \
    --camera 0
```

**特点**:
- 🎯 每个检测框显示详细置信度
- 🎨 颜色编码 (绿/黄/橙)
- 📊 实时信息面板
- 🎮 交互控制 (q/s/p)

### AnyGrasp 抓取系统

```bash
cd projects/anygrasp
python test_anygrasp.py
```

**特点**:
- 点云处理
- 抓取姿态估计
- 3D 可视化
- RealSense 相机支持

---

## 📊 模型性能

### YOLO 笔检测模型

| 指标 | 数值 |
|------|------|
| 模型 | YOLOv11n |
| mAP@0.5 | 99.5% |
| mAP@0.5:0.95 | 91.8% |
| Precision | 99.3% |
| Recall | 100% |
| 推理速度 | 56 ms/图 |
| 模型大小 | 5.2 MB |
| 训练时间 | 18 秒 (50 epochs) |

### 训练数据集
- 训练集: 21 张图片
- 验证集: 6 张图片
- 测试集: 3 张图片
- 类别: 1 (pen)

---

## 🔧 技术栈

### 核心依赖
- **Python**: 3.9.24
- **PyTorch**: 2.5.0a0+gita8d6afb (自定义编译，支持 sm_120)
- **torchvision**: 0.20.0a0+afc54f7 (自定义编译)
- **Ultralytics**: 8.3.218 (YOLOv11)
- **OpenCV**: 4.x
- **CUDA**: 12.8 (编译) / 13.0 (驱动)

### 扩展库
- MinkowskiEngine 0.5.4
- pointnet2
- open3d
- numpy, scipy, matplotlib

### ROS 2
- **版本**: Humble Hawksbill (LTS)
- **包**: 271 个 ROS 2 包
- **工具**: rviz2, rqt, colcon

---

## 🚀 常用命令

### YOLO 检测

```bash
# 1. 交互式菜单（推荐新手）
bash scripts/utils/yolo_menu.sh

# 2. 实时检测（增强可视化）
bash scripts/utils/start_realtime_visual.sh

# 3. 快速测试
python scripts/inference/yolo_quick_test.py test.jpg

# 4. 批量处理
python scripts/inference/yolo_inference.py \
    --source images_folder/ \
    --save \
    --pattern "*.jpg"

# 5. 视频处理
python scripts/inference/yolo_inference.py \
    --source video.mp4 \
    --save \
    --save-dir results/

# 6. 调整参数
python scripts/inference/yolo_inference.py \
    --source test.jpg \
    --conf 0.7 \
    --iou 0.5
```

### AnyGrasp 测试

```bash
# 基础测试
cd projects/anygrasp
python test_anygrasp.py

# 完整测试
python test_anygrasp_full.py

# 集成系统
cd integration
python integrated_system.py
```

### 环境管理

```bash
# 激活环境
conda activate competition

# 检查状态
bash scripts/utils/check_status.sh

# 快速测试
bash scripts/utils/quick_test.sh
```

---

## 📝 注意事项

### 1. 路径更新
由于文件重新组织，部分脚本中的路径需要更新：

**旧路径** → **新路径**
```
~/zsh/                     → ~/competition/scripts/
my_first_project/          → projects/yolo/pen_detection/
anygrasp_demo/             → projects/anygrasp/demo/
```

### 2. 环境要求
- 必须激活 `competition` conda 环境
- GPU 推理需要 CUDA 支持
- 摄像头检测需要图形界面支持

### 3. 模型路径
训练好的模型位置：
```
data/models/yolo11n.pt                    # 预训练模型
projects/yolo/pen_detection/runs/pen_detection6/weights/best.pt  # 最佳模型
```

---

## 🎓 学习资源

### 文档
1. **YOLO 推理指南**: `docs/YOLO_INFERENCE_GUIDE.md`
2. **实时可视化指南**: `docs/REALTIME_VISUAL_GUIDE.md`
3. **AnyGrasp 安装**: `docs/ANYGRASP_INSTALL.md`

### 示例代码
1. **YOLO 示例**: `projects/yolo/demo/yolo_detector.py`
2. **AnyGrasp 示例**: `projects/anygrasp/demo/anygrasp_detector.py`
3. **集成系统**: `projects/anygrasp/integration/`

---

## 🔄 版本历史

### v2.0 (2025-10-23) - 当前版本
- ✅ 重新组织目录结构
- ✅ 集成 zsh 脚本到 scripts/
- ✅ 分离 AnyGrasp 和 YOLO 项目
- ✅ 创建完整文档体系
- ✅ 添加增强可视化功能

### v1.0 (2025-10-22)
- ✅ 初始环境搭建
- ✅ PyTorch 自定义编译 (sm_120)
- ✅ YOLO 模型训练完成
- ✅ AnyGrasp 环境配置

---

## 💡 最佳实践

### 1. 使用前检查
```bash
# 检查环境
conda activate competition
python -c "import torch; print(f'PyTorch: {torch.__version__}')"

# 检查 CUDA
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
```

### 2. 组织数据
- 训练数据放在 `data/datasets/`
- 模型文件放在 `data/models/`
- 结果输出到 `data/results/`

### 3. 日志管理
训练和测试日志统一存放在 `logs/` 目录

---

## 🐛 故障排除

### 问题 1: 找不到模型文件
**解决**: 更新脚本中的模型路径
```python
model_path = '/home/luka/competition/projects/yolo/pen_detection/runs/pen_detection6/weights/best.pt'
```

### 问题 2: 摄像头无法打开
**解决**: 
1. 检查摄像头权限
2. 尝试不同的 ID (0, 1, 2...)
3. 确认摄像头未被占用

### 问题 3: CUDA 不可用
**解决**:
1. 检查 GPU 驱动
2. 确认 CUDA 版本兼容
3. 重新激活环境

---

## 📞 联系与支持

- **环境路径**: `/home/luka/competition/`
- **Conda 环境**: `competition`
- **文档目录**: `~/competition/docs/`
- **脚本目录**: `~/competition/scripts/`

---

**最后更新**: 2025-10-23  
**维护者**: Competition Team  
**版本**: 2.0
# competition
