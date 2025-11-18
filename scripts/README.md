# 📜 Scripts 目录

所有可执行脚本的集合，按功能分类组织。

---

## 📁 目录结构

```
scripts/
├── setup/          # 环境安装和配置
├── training/       # 模型训练
├── inference/      # 推理和检测
└── utils/          # 工具和辅助脚本
```

---

## 🔧 setup/ - 环境配置脚本

### 安装脚本

| 文件 | 说明 | 用法 |
|------|------|------|
| `install_dependencies.sh` | 安装基础依赖包 | `bash install_dependencies.sh` |
| `install_anygrasp.sh` | 安装 AnyGrasp 相关库 | `bash install_anygrasp.sh` |
| `setup_anygrasp_env.sh` | 配置 AnyGrasp 环境变量 | `bash setup_anygrasp_env.sh` |
| `compile_pytorch_sm120.sh` | 编译支持 RTX 5090 的 PyTorch | `bash compile_pytorch_sm120.sh` |

### 使用示例

```bash
# 完整环境搭建流程
cd ~/competition/scripts/setup

# 1. 安装基础依赖
bash install_dependencies.sh

# 2. 编译自定义 PyTorch（如需 RTX 5090 支持）
bash compile_pytorch_sm120.sh

# 3. 安装 AnyGrasp
bash install_anygrasp.sh

# 4. 配置环境
bash setup_anygrasp_env.sh
```

---

## 🎓 training/ - 训练脚本

### YOLO 训练

| 文件 | 说明 | 用法 |
|------|------|------|
| `train_yolo_pen.py` | 笔检测模型训练 | `python train_yolo_pen.py` |

### 使用示例

```bash
# 训练 YOLO 模型
cd ~/competition
conda activate competition
python scripts/training/train_yolo_pen.py
```

**参数说明**:
- 数据集: `projects/yolo/pen_detection/data.yaml`
- Epochs: 50
- Batch size: 16
- 模型: YOLOv11n

---

## 🎯 inference/ - 推理脚本

### 推理脚本列表

| 文件 | 类型 | 说明 |
|------|------|------|
| `yolo_inference.py` | 完整版 | 支持图片/视频/摄像头，功能全面 |
| `yolo_realtime_visual.py` | 增强版 | 实时可视化，显示详细置信度 |
| `yolo_quick_test.py` | 快速版 | 简单易用，快速测试 |
| `demo_enhanced_visual.py` | 演示版 | 批量生成可视化结果 |

### 使用示例

#### 1. 完整功能推理
```bash
# 单张图片
python scripts/inference/yolo_inference.py \
    --source test.jpg --save

# 批量处理
python scripts/inference/yolo_inference.py \
    --source images/ --save

# 视频检测
python scripts/inference/yolo_inference.py \
    --source video.mp4 --save

# 摄像头检测
python scripts/inference/yolo_inference.py \
    --camera 0 --save
```

#### 2. 增强可视化
```bash
# 摄像头实时检测（显示详细置信度）
python scripts/inference/yolo_realtime_visual.py \
    --camera 0

# 视频检测并保存
python scripts/inference/yolo_realtime_visual.py \
    --video test.mp4 --save output.mp4

# 调整置信度阈值
python scripts/inference/yolo_realtime_visual.py \
    --camera 0 --conf 0.7
```

#### 3. 快速测试
```bash
# 检测图片
python scripts/inference/yolo_quick_test.py test.jpg

# 启动摄像头
python scripts/inference/yolo_quick_test.py camera
```

---

## 🛠️ utils/ - 工具脚本

### 工具列表

| 文件 | 说明 | 用法 |
|------|------|------|
| `yolo_menu.sh` | YOLO 交互式菜单 | `bash yolo_menu.sh` |
| `start_realtime_visual.sh` | 启动实时可视化 | `bash start_realtime_visual.sh` |
| `start_training.sh` | 启动训练 | `bash start_training.sh` |
| `monitor_training.sh` | 监控训练进度 | `bash monitor_training.sh` |
| `check_status.sh` | 检查系统状态 | `bash check_status.sh` |
| `check_pytorch_progress.sh` | 检查 PyTorch 编译进度 | `bash check_pytorch_progress.sh` |
| `monitor_and_compile.sh` | 监控并编译 | `bash monitor_and_compile.sh` |
| `quick_test.sh` | 快速系统测试 | `bash quick_test.sh` |
| `test_system.sh` | 完整系统测试 | `bash test_system.sh` |

### 使用示例

```bash
cd ~/competition/scripts/utils

# 1. 使用交互式菜单（推荐新手）
bash yolo_menu.sh

# 2. 快速启动实时检测
bash start_realtime_visual.sh

# 3. 检查系统状态
bash check_status.sh

# 4. 监控训练（另开终端）
bash monitor_training.sh

# 5. 快速测试
bash quick_test.sh
```

---

## 📝 注意事项

### 1. 环境要求
所有脚本需要在 `competition` conda 环境下运行：
```bash
conda activate competition
```

### 2. 权限设置
确保脚本有执行权限：
```bash
chmod +x scripts/**/*.sh
chmod +x scripts/**/*.py
```

### 3. 路径说明
- 脚本使用绝对路径，无需在特定目录运行
- 模型路径: `~/competition/projects/yolo/pen_detection/runs/pen_detection6/weights/best.pt`
- 数据路径: `~/competition/data/`

---

## 🎯 快速开始

### 新手推荐流程

1. **检查环境**
```bash
bash ~/competition/scripts/utils/check_status.sh
```

2. **快速测试**
```bash
bash ~/competition/scripts/utils/yolo_menu.sh
# 选择 5 (快速测试)
```

3. **实时检测**
```bash
bash ~/competition/scripts/utils/start_realtime_visual.sh
```

### 进阶使用

1. **批量处理图片**
```bash
python ~/competition/scripts/inference/yolo_inference.py \
    --source ~/Pictures/ \
    --save \
    --save-dir ~/competition/data/results/batch1
```

2. **视频分析**
```bash
python ~/competition/scripts/inference/yolo_realtime_visual.py \
    --video ~/Videos/test.mp4 \
    --save ~/competition/data/results/video_output.mp4
```

3. **自定义训练**
```bash
# 编辑训练参数后执行
python ~/competition/scripts/training/train_yolo_pen.py
```

---

## 📚 相关文档

- **推理详细指南**: `~/competition/docs/YOLO_INFERENCE_GUIDE.md`
- **实时可视化指南**: `~/competition/docs/REALTIME_VISUAL_GUIDE.md`
- **快速入门**: `~/competition/docs/README_INFERENCE.md`

---

**最后更新**: 2025-10-23
