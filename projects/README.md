# 🎯 Projects 目录

机器人视觉与抓取项目集合

---

## 📁 目录结构

```
projects/
├── anygrasp/       # AnyGrasp 抓取检测系统
└── yolo/           # YOLO 目标检测系统
```

---

## 🤖 anygrasp/ - 抓取检测

### 目录结构

```
anygrasp/
├── demo/                     # 示例代码
│   └── anygrasp_detector.py # 检测器封装类
├── integration/              # 集成系统
│   ├── integrated_system.py # 完整集成系统
│   └── simple_integrated_system.py  # 简化版
├── test_anygrasp.py         # 基础测试
├── test_anygrasp_full.py    # 完整功能测试
├── test_anygrasp.sh         # 测试脚本
└── config.py                # 配置文件
```

### 功能特性

- ✅ 点云处理和分割
- ✅ 抓取姿态检测
- ✅ 碰撞检测
- ✅ 可视化显示
- ✅ RealSense 相机支持
- ✅ ROS 2 集成准备

### 快速使用

```bash
# 激活环境
conda activate competition
cd ~/competition/projects/anygrasp

# 基础测试
python test_anygrasp.py

# 完整测试
python test_anygrasp_full.py

# 使用示例代码
cd demo
python anygrasp_detector.py

# 集成系统
cd integration
python integrated_system.py
```

### 配置说明

编辑 `config.py` 设置：
- 相机参数
- 抓取参数
- 可视化选项
- 调试模式

---

## 🎯 yolo/ - 目标检测

### 目录结构

```
yolo/
├── demo/                    # 示例代码
│   └── yolo_detector.py    # 检测器封装类
└── pen_detection/          # 笔检测项目
    ├── data.yaml           # 数据集配置
    ├── train/              # 训练集 (21 images)
    ├── valid/              # 验证集 (6 images)
    ├── test/               # 测试集 (3 images)
    └── runs/               # 训练结果
        └── pen_detection6/
            ├── weights/
            │   ├── best.pt   # 最佳模型
            │   └── last.pt   # 最新模型
            ├── results.csv   # 训练指标
            └── *.png         # 可视化图表
```

### 功能特性

- ✅ YOLOv11n 轻量级模型
- ✅ 高精度检测 (mAP@0.5: 99.5%)
- ✅ 实时推理 (56ms/图)
- ✅ 增强可视化
- ✅ 多格式输入（图片/视频/摄像头）

### 快速使用

#### 使用示例代码
```bash
cd ~/competition/projects/yolo/demo
python yolo_detector.py
```

#### 使用训练好的模型
```bash
# 方式 1: 使用推理脚本
python ~/competition/scripts/inference/yolo_inference.py \
    --source test.jpg \
    --model ~/competition/projects/yolo/pen_detection/runs/pen_detection6/weights/best.pt

# 方式 2: 使用 Python API
python -c "
from ultralytics import YOLO
model = YOLO('projects/yolo/pen_detection/runs/pen_detection6/weights/best.pt')
results = model.predict('test.jpg')
"
```

### 模型性能

| 指标 | 数值 |
|------|------|
| mAP@0.5 | 99.5% |
| mAP@0.5:0.95 | 91.8% |
| Precision | 99.3% |
| Recall | 100% |
| 推理速度 | 56 ms/图 |
| 模型大小 | 5.2 MB |

---

## 🔄 集成使用

### YOLO + AnyGrasp 流程

```bash
cd ~/competition/projects/anygrasp/integration
python integrated_system.py
```

**工作流程**:
1. YOLO 检测目标位置
2. 提取目标区域点云
3. AnyGrasp 计算抓取姿态
4. 可视化结果

---

## 📝 开发指南

### 添加新的 YOLO 模型

1. 创建项目目录
```bash
cd ~/competition/projects/yolo
mkdir my_new_project
cd my_new_project
```

2. 准备数据集
```bash
mkdir -p train/images train/labels
mkdir -p valid/images valid/labels
mkdir -p test/images test/labels
```

3. 创建 data.yaml
```yaml
path: /home/luka/competition/projects/yolo/my_new_project
train: train/images
val: valid/images
test: test/images

nc: 1  # 类别数量
names: ['object']  # 类别名称
```

4. 训练模型
```bash
python ~/competition/scripts/training/train_yolo_pen.py
# 修改脚本中的数据集路径
```

### 添加新的 AnyGrasp 功能

1. 修改配置
```bash
cd ~/competition/projects/anygrasp
vim config.py
```

2. 创建测试脚本
```bash
cp test_anygrasp.py test_my_feature.py
# 编辑 test_my_feature.py
```

3. 运行测试
```bash
python test_my_feature.py
```

---

## 🎓 示例代码

### YOLO 检测示例

```python
from pathlib import Path
import sys
sys.path.append(str(Path.home() / 'competition/projects/yolo/demo'))
from yolo_detector import YOLODetector

# 初始化
detector = YOLODetector(
    model_path='projects/yolo/pen_detection/runs/pen_detection6/weights/best.pt'
)

# 检测
results = detector.detect('test.jpg', conf=0.5)

# 获取检测信息
detections = detector.get_detection_info(results)
for det in detections:
    print(f"{det['class_name']}: {det['confidence']:.3f}")
```

### AnyGrasp 检测示例

```python
from pathlib import Path
import sys
sys.path.append(str(Path.home() / 'competition/projects/anygrasp/demo'))
from anygrasp_detector import AnyGraspDetector

# 初始化（需要许可证）
detector = AnyGraspDetector(
    checkpoint_path='~/anygrasp_sdk/grasp_detection/checkpoint_detection.tar',
    license_path='~/anygrasp_sdk/license/license.zip'
)

# 检测（需要点云数据）
# grasps = detector.detect(point_cloud, colors)
```

---

## 📚 相关文档

### YOLO
- **推理指南**: `~/competition/docs/YOLO_INFERENCE_GUIDE.md`
- **实时可视化**: `~/competition/docs/REALTIME_VISUAL_GUIDE.md`
- **训练报告**: `~/competition/projects/yolo/pen_detection/runs/pen_detection6/TRAINING_REPORT.md`

### AnyGrasp
- **安装文档**: `~/competition/docs/ANYGRASP_INSTALL.md`
- **使用说明**: `~/competition/docs/USAGE.md`

---

## 💡 最佳实践

### 1. 模型管理
- 将训练好的模型复制到 `~/competition/data/models/`
- 使用版本控制命名: `pen_v1.pt`, `pen_v2.pt`
- 保留训练日志和配置文件

### 2. 数据组织
- 数据集统一放在对应项目目录下
- 使用清晰的命名规范
- 记录数据来源和处理方式

### 3. 代码复用
- 使用 `demo/` 中的封装类
- 避免重复编写相同功能
- 及时更新文档

---

**最后更新**: 2025-10-23
