# 🚀 YOLO 笔检测推理脚本集合

快速使用训练好的 YOLOv11 模型进行笔检测的完整工具集。

---

## 📦 文件列表

| 文件 | 类型 | 说明 |
|------|------|------|
| `yolo_inference.py` | Python | 完整功能的推理脚本 |
| `yolo_quick_test.py` | Python | 快速测试脚本 |
| `yolo_menu.sh` | Bash | 交互式菜单启动器 |
| `YOLO_INFERENCE_GUIDE.md` | 文档 | 详细使用指南 |

---

## ⚡ 快速开始

### 方式 1: 交互式菜单（推荐新手）

```bash
bash ~/zsh/yolo_menu.sh
```

然后按提示选择：
- 1: 检测单张图片
- 2: 批量检测图片
- 3: 检测视频文件
- 4: 实时摄像头
- 5: 快速测试

### 方式 2: 快速测试脚本

```bash
# 激活环境
conda activate competition

# 检测图片
python ~/zsh/yolo_quick_test.py test.jpg

# 检测视频
python ~/zsh/yolo_quick_test.py video.mp4

# 启动摄像头
python ~/zsh/yolo_quick_test.py camera
```

### 方式 3: 完整功能脚本

```bash
conda activate competition

# 图片检测
python ~/zsh/yolo_inference.py --source image.jpg --save

# 批量检测
python ~/zsh/yolo_inference.py --source images/ --save

# 视频检测
python ~/zsh/yolo_inference.py --source video.mp4 --save

# 摄像头检测
python ~/zsh/yolo_inference.py --camera 0 --save
```

---

## 📊 实际测试结果

✅ **已完成测试**:
- 测试集: 3 张图片
- 检测成功: 3/3 (100%)
- 平均速度: 56.0 ms/图
- 检测准确率: 100%

结果保存在: `~/competition/my_first_project/runs/detect/predict/`

---

## 🎯 使用场景

### 1. 快速演示
```bash
bash ~/zsh/yolo_menu.sh
# 选择 5 (快速测试)
```

### 2. 批量处理图片
```bash
python ~/zsh/yolo_inference.py --source /path/to/images --save
```

### 3. 实时检测
```bash
python ~/zsh/yolo_inference.py --camera 0
```

### 4. 视频分析
```bash
python ~/zsh/yolo_inference.py --source video.mp4 --save
```

---

## 🔧 进阶配置

### 调整检测参数

```bash
# 提高置信度阈值（减少误检）
python ~/zsh/yolo_inference.py --source image.jpg --conf 0.7

# 调整 NMS 阈值
python ~/zsh/yolo_inference.py --source image.jpg --iou 0.5

# 指定输出目录
python ~/zsh/yolo_inference.py --source image.jpg --save-dir results/exp1
```

### Python API 使用

```python
from ultralytics import YOLO

# 加载模型
model = YOLO('/home/luka/competition/my_first_project/runs/pen_detection6/weights/best.pt')

# 推理
results = model.predict('image.jpg', conf=0.5)

# 处理结果
for r in results:
    boxes = r.boxes
    print(f"检测到 {len(boxes)} 个目标")
```

---

## 📈 性能指标

| 指标 | 值 |
|------|-----|
| 模型 | YOLOv11n |
| mAP@0.5 | 99.5% |
| mAP@0.5:0.95 | 91.8% |
| 推理速度 (RTX 5090) | ~56 ms/图 |
| 模型大小 | 5.21 MB |

---

## 💡 提示

1. **首次使用**: 建议先运行 `yolo_menu.sh` 熟悉功能
2. **批量处理**: 使用 `yolo_inference.py` 的批量模式
3. **实时检测**: 摄像头模式下按 's' 可截图
4. **性能优化**: 使用 GPU 推理速度最快

---

## 📚 更多信息

详细使用说明请查看: `YOLO_INFERENCE_GUIDE.md`

模型位置: `~/competition/my_first_project/runs/pen_detection6/weights/best.pt`

---

**创建日期**: 2025-10-23  
**模型版本**: YOLOv11n (最佳模型)
