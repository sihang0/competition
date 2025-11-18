# 🎯 Competition 环境 - 快速参考卡片

---

## 📁 目录导航

```bash
cd ~/competition          # 主目录
cd ~/competition/scripts  # 脚本目录
cd ~/competition/projects # 项目目录
cd ~/competition/docs     # 文档目录
```

---

## ⚡ 常用命令

### YOLO 检测

```bash
# 1. 交互式菜单（最简单）
bash ~/competition/scripts/utils/yolo_menu.sh

# 2. 实时可视化检测
bash ~/competition/scripts/utils/start_realtime_visual.sh

# 3. 单张图片检测
python ~/competition/scripts/inference/yolo_inference.py \
    --source image.jpg --save

# 4. 批量处理
python ~/competition/scripts/inference/yolo_inference.py \
    --source images_folder/ --save

# 5. 视频检测
python ~/competition/scripts/inference/yolo_inference.py \
    --source video.mp4 --save
```

### AnyGrasp 抓取

```bash
cd ~/competition/projects/anygrasp
python test_anygrasp.py
```

### 🤖 集成系统 (YOLO + AnyGrasp)

```bash
# 交互式菜单
bash ~/competition/scripts/utils/start_integrated_grasp.sh

# 实时相机模式
python ~/competition/scripts/inference/realtime_integrated_grasp.py --target-class pen

# Python API
python -c "
from integrated_grasp_system import IntegratedGraspSystem
system = IntegratedGraspSystem(...)
results = system.process(rgb, depth, points, colors, intrinsics)
print(results[0]['pose_6dof'])  # 六轴位姿
"
```

---

## 📚 重要路径

### 模型文件
```
~/competition/projects/yolo/pen_detection/runs/pen_detection6/weights/best.pt
~/competition/data/models/yolo11n.pt
```

### 数据集
```
~/competition/projects/yolo/pen_detection/
  ├── train/  (21 images)
  ├── valid/  (6 images)
  └── test/   (3 images)
```

### 脚本
```
~/competition/scripts/
  ├── inference/  (4 个推理脚本)
  ├── training/   (1 个训练脚本)
  ├── setup/      (4 个安装脚本)
  └── utils/      (9 个工具脚本)
```

### 文档
```
~/competition/docs/
  ├── README.md (原文档汇总)
  ├── YOLO_INFERENCE_GUIDE.md
  ├── REALTIME_VISUAL_GUIDE.md
  ├── ANYGRASP_INSTALL.md
  └── REORGANIZATION_SUMMARY.md
```

---

## 🔧 脚本快速索引

### 推理脚本 (scripts/inference/)
| 脚本 | 说明 | 用法 |
|------|------|------|
| `yolo_inference.py` | 完整功能 | 图片/视频/摄像头 |
| `yolo_realtime_visual.py` | 增强可视化 | 显示详细置信度 |
| `yolo_quick_test.py` | 快速测试 | 简单易用 |
| `demo_enhanced_visual.py` | 批量演示 | 生成可视化 |

### 工具脚本 (scripts/utils/)
| 脚本 | 说明 |
|------|------|
| `yolo_menu.sh` | 交互式菜单 |
| `start_realtime_visual.sh` | 启动实时检测 |
| `check_status.sh` | 检查系统状态 |
| `quick_test.sh` | 快速测试 |

---

## 🎨 可视化特性

### 标准检测
- 基本检测框
- 类别标签
- 置信度显示

### 增强可视化
- 🎯 详细置信度（0.XXX + XX.X%）
- 🎨 颜色编码（绿/黄/橙）
- 📊 信息面板（FPS + 统计）
- 🎮 交互控制（q/s/p）

---

## 📊 模型性能

| 指标 | 值 |
|------|-----|
| mAP@0.5 | 99.5% |
| mAP@0.5:0.95 | 91.8% |
| Precision | 99.3% |
| Recall | 100% |
| 速度 | 56 ms/图 |
| 大小 | 5.2 MB |

---

## 🔑 环境

```bash
conda activate competition  # 激活环境
python --version            # Python 3.9.24
nvidia-smi                  # GPU: RTX 5090
```

---

## 📞 帮助

```bash
# 查看主文档
cat ~/competition/README.md

# 查看推理指南
cat ~/competition/docs/YOLO_INFERENCE_GUIDE.md

# 查看重组总结
cat ~/competition/docs/REORGANIZATION_SUMMARY.md
```

---

**版本**: 2.0  
**更新**: 2025-10-23
