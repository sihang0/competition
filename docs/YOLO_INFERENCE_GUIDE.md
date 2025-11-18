# 🎯 YOLO 笔检测推理脚本使用指南

本目录包含两个推理脚本，用于使用训练好的 YOLOv11 模型进行笔检测。

---

## 📦 脚本文件

### 1. `yolo_inference.py` - 完整功能版

**功能特点**:
- ✅ 支持单张图片检测
- ✅ 支持批量图片检测
- ✅ 支持视频文件检测
- ✅ 支持实时摄像头检测
- ✅ 详细的检测信息输出
- ✅ 灵活的参数配置

**基本用法**:

```bash
# 激活环境
conda activate competition

# 单张图片检测
python ~/zsh/yolo_inference.py --source image.jpg --save --save-dir results

# 批量图片检测
python ~/zsh/yolo_inference.py --source images_folder/ --save

# 视频检测
python ~/zsh/yolo_inference.py --source video.mp4 --save

# 实时摄像头检测
python ~/zsh/yolo_inference.py --camera 0

# 不显示窗口（服务器模式）
python ~/zsh/yolo_inference.py --source image.jpg --save --no-show
```

**参数说明**:

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--model` | 模型文件路径 | best.pt |
| `--conf` | 置信度阈值 | 0.5 |
| `--iou` | NMS IoU 阈值 | 0.45 |
| `--source` | 输入源（图片/目录/视频） | - |
| `--camera` | 摄像头 ID | - |
| `--save` | 保存检测结果 | False |
| `--save-dir` | 保存目录 | runs/detect |
| `--no-show` | 不显示窗口 | False |
| `--pattern` | 批量处理匹配模式 | *.jpg |

**使用示例**:

```bash
# 示例 1: 检测单张图片并显示
cd ~/competition/my_first_project
python ~/zsh/yolo_inference.py --source test/images/test.jpg

# 示例 2: 批量检测测试集
python ~/zsh/yolo_inference.py --source test/images --save --save-dir runs/test_results

# 示例 3: 检测视频文件
python ~/zsh/yolo_inference.py --source my_video.mp4 --save --save-dir runs/video_results

# 示例 4: 实时摄像头检测并录制
python ~/zsh/yolo_inference.py --camera 0 --save

# 示例 5: 调整置信度阈值
python ~/zsh/yolo_inference.py --source image.jpg --conf 0.7

# 示例 6: 批量处理 PNG 图片
python ~/zsh/yolo_inference.py --source images/ --pattern "*.png" --save
```

---

### 2. `yolo_quick_test.py` - 快速测试版

**功能特点**:
- 🚀 超简单使用
- 📦 预配置最佳模型
- 🎯 自动保存和显示结果

**基本用法**:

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

**特点**:
- 无需配置参数
- 自动使用最佳模型
- 结果自动保存到 `runs/detect/`
- 适合快速测试和演示

---

## 🎨 输出说明

### 终端输出

脚本会在终端显示以下信息：

1. **模型加载信息**
   ```
   📦 加载模型: /path/to/best.pt
   ✓ 模型加载成功
     - 置信度阈值: 0.5
     - IoU 阈值: 0.45
   ```

2. **检测结果**
   ```
   🖼️  处理图片: test.jpg
   ✓ 检测完成: 发现 2 个目标
     [1] pen: 0.952 @ [125, 230, 340, 680]
     [2] pen: 0.876 @ [450, 180, 610, 590]
   ```

3. **性能统计**
   ```
   ✓ 批量检测完成:
     - 处理图片: 30 张
     - 检测目标: 45 个
     - 总耗时: 2.15 秒
     - 平均速度: 71.7 ms/图
   ```

### 保存的文件

检测结果会保存为标注后的图片/视频：
- 图片: `runs/detect/predict/*.jpg`
- 视频: `runs/detect/output_xxx.mp4`
- 截图: `screenshot_xxxx.jpg` (摄像头模式下按 's' 键)

---

## 🎬 实时检测操作

在摄像头或视频模式下：

| 按键 | 功能 |
|------|------|
| `q` | 退出检测 |
| `s` | 保存当前帧截图 (仅摄像头模式) |

屏幕显示信息：
- **FPS**: 实时帧率
- **Detections**: 当前检测到的目标数量
- **Frame**: 当前帧编号

---

## 📊 性能参考

基于 RTX 5090 测试结果：

| 输入类型 | 分辨率 | 推理速度 | 备注 |
|---------|-------|---------|------|
| 图片 | 640×640 | ~56 ms | 包含预处理和后处理 |
| 视频 | 1920×1080 | ~15 FPS | 实时处理 |
| 摄像头 | 1280×720 | ~25 FPS | 实时预览 |

---

## 🔧 高级用法

### 1. Python API 调用

```python
from yolo_inference import YOLODetector

# 初始化检测器
detector = YOLODetector(
    model_path='path/to/best.pt',
    conf_threshold=0.6,
    iou_threshold=0.45
)

# 检测单张图片
results = detector.predict_image('test.jpg', save_dir='output', show=True)

# 批量检测
results = detector.predict_images_batch('images_folder/', save_dir='output')

# 视频检测
detector.predict_video('video.mp4', save_path='output.mp4', show=True)

# 实时摄像头
detector.predict_camera(camera_id=0, save_path='camera_output.mp4')
```

### 2. 与其他代码集成

```python
from ultralytics import YOLO

# 加载模型
model = YOLO('/home/luka/competition/my_first_project/runs/pen_detection6/weights/best.pt')

# 推理
results = model.predict('image.jpg', conf=0.5)

# 处理结果
for r in results:
    boxes = r.boxes
    for box in boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        xyxy = box.xyxy[0].cpu().numpy()
        print(f"检测到 {r.names[cls]}, 置信度: {conf:.3f}")
```

### 3. 导出模型

```bash
# 导出为 ONNX（跨平台）
yolo export model=runs/pen_detection6/weights/best.pt format=onnx

# 导出为 TorchScript（PyTorch 优化）
yolo export model=runs/pen_detection6/weights/best.pt format=torchscript

# 导出为 TensorRT（NVIDIA GPU 加速）
yolo export model=runs/pen_detection6/weights/best.pt format=engine device=0
```

---

## ⚠️ 注意事项

1. **环境要求**
   - 必须激活 `competition` conda 环境
   - 需要安装 ultralytics, opencv-python
   - GPU 推理需要 CUDA 支持

2. **模型路径**
   - 默认使用 `best.pt` (mAP 最高的模型)
   - 可通过 `--model` 参数指定其他模型

3. **置信度阈值**
   - 默认 0.5，可根据需求调整
   - 提高阈值减少误检，降低阈值提高召回

4. **性能优化**
   - 使用 GPU 推理速度最快
   - 视频检测建议降低分辨率以提高速度
   - 实时检测建议使用 TensorRT 导出的模型

---

## 📝 常见问题

**Q: 如何提高检测速度？**
A: 
- 使用 GPU 推理
- 降低输入分辨率
- 导出为 TensorRT 模型
- 使用更小的模型（如 yolo11n）

**Q: 检测结果不准确怎么办？**
A:
- 调整 `--conf` 置信度阈值
- 检查输入图片质量
- 考虑使用更大的模型或增加训练数据

**Q: 摄像头无法打开？**
A:
- 检查摄像头权限
- 尝试不同的摄像头 ID (0, 1, 2...)
- 确认摄像头驱动正常

**Q: 如何在服务器上运行（无显示）？**
A:
- 使用 `--no-show` 参数
- 或设置环境变量: `export DISPLAY=`

---

## 📞 支持

脚本位置: `~/zsh/`
模型位置: `~/competition/my_first_project/runs/pen_detection6/weights/best.pt`
结果目录: `~/competition/my_first_project/runs/detect/`

---

**最后更新**: 2025-10-23
**模型版本**: YOLOv11n (mAP@0.5: 99.5%)
