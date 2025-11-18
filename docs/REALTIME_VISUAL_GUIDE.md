# 🎨 YOLO 实时可视化检测 - 使用指南

专为需要查看每个检测目标详细置信度的场景设计。

---

## ✨ 核心功能

### 1. 增强的检测框显示
- **类别名称**: 清晰显示检测到的物体类别
- **精确置信度**: 显示 3 位小数（如 0.885）
- **百分比置信度**: 显示易读的百分比（如 88.5%）
- **颜色编码**: 根据置信度自动选择颜色
  - 🟢 **绿色**: 高置信度 (≥0.8)
  - 🟡 **黄色**: 中等置信度 (0.5-0.8)
  - 🟠 **橙色**: 低置信度 (<0.5)

### 2. 实时信息面板
左上角显示详细统计信息：
- **FPS**: 实时帧率
- **Frame**: 当前帧编号
- **Detections**: 检测到的目标数量
- **Detection Details**: 每个目标的详细列表（最多5个）

### 3. 交互控制
| 按键 | 功能 | 说明 |
|------|------|------|
| `q` | 退出 | 关闭程序 |
| `s` | 截图 | 保存当前帧为 screenshot_XXXX.jpg |
| `p` | 暂停/继续 | 暂停视频播放，再按继续 |

---

## 🚀 快速开始

### 方式 1: 一键启动（推荐）

```bash
bash ~/zsh/start_realtime_visual.sh
```

### 方式 2: 命令行启动

```bash
# 激活环境
conda activate competition

# 摄像头实时检测
python ~/zsh/yolo_realtime_visual.py --camera 0

# 检测视频文件
python ~/zsh/yolo_realtime_visual.py --video test.mp4

# 检测视频并保存结果
python ~/zsh/yolo_realtime_visual.py --video test.mp4 --save output.mp4

# 调整置信度阈值
python ~/zsh/yolo_realtime_visual.py --camera 0 --conf 0.7
```

---

## 📊 可视化效果对比

### 标准版 vs 增强版

**标准版** (`yolo_inference.py`):
- 基本检测框
- 简单的类别标签
- 置信度显示较小

**增强版** (`yolo_realtime_visual.py`):
- ✅ 大号置信度显示（精确到小数点后3位）
- ✅ 百分比显示（更直观）
- ✅ 颜色编码（快速识别置信度高低）
- ✅ 详细信息面板（实时统计）
- ✅ 半透明背景（更易阅读）
- ✅ 检测框编号（#1, #2...）
- ✅ 进度条（视频模式）

---

## 🎯 使用场景

### 1. 模型评估
查看模型对不同物体的置信度分布，评估模型性能

```bash
python ~/zsh/yolo_realtime_visual.py --video test_video.mp4
```

### 2. 实时演示
展示检测系统的详细工作过程

```bash
bash ~/zsh/start_realtime_visual.sh
```

### 3. 调试模型
观察低置信度检测，找出误检或漏检原因

```bash
# 降低阈值查看所有检测
python ~/zsh/yolo_realtime_visual.py --camera 0 --conf 0.3
```

### 4. 数据收集
在实时检测中截图保存有价值的场景

```bash
# 运行后按 's' 键截图
python ~/zsh/yolo_realtime_visual.py --camera 0
```

---

## ⚙️ 参数说明

```bash
python ~/zsh/yolo_realtime_visual.py [OPTIONS]
```

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--model` | str | best.pt | 模型文件路径 |
| `--conf` | float | 0.5 | 置信度阈值 (0.0-1.0) |
| `--iou` | float | 0.45 | NMS IoU 阈值 |
| `--camera` | int | 0 | 摄像头 ID |
| `--video` | str | - | 视频文件路径 |
| `--save` | str | - | 保存视频的路径 |

---

## 📸 示例结果

### 测试集结果

已生成 3 张增强可视化示例：

```
enhanced_visual_1.jpg - pen: 88.5% (黄色框)
enhanced_visual_2.jpg - pen: 93.0% (绿色框)
enhanced_visual_3.jpg - pen: 79.7% (黄色框)
```

位置: `~/competition/my_first_project/runs/detect/`

### 每张图片显示内容

1. **检测框**: 粗线条，颜色根据置信度变化
2. **类别标签**: 白色大号文字 (pen)
3. **置信度**: 彩色显示
   - 数值: 0.930
   - 百分比: (93.0%)
4. **背景**: 半透明黑色，彩色边框
5. **编号**: 检测框右上角 (#1, #2...)

---

## 💡 使用技巧

### 1. 最佳置信度阈值

```bash
# 严格模式 - 只显示高置信度
python ~/zsh/yolo_realtime_visual.py --camera 0 --conf 0.8

# 宽松模式 - 查看所有可能检测
python ~/zsh/yolo_realtime_visual.py --camera 0 --conf 0.3

# 推荐模式 - 平衡准确率和召回率
python ~/zsh/yolo_realtime_visual.py --camera 0 --conf 0.5
```

### 2. 摄像头选择

```bash
# 默认摄像头
python ~/zsh/yolo_realtime_visual.py --camera 0

# 外接摄像头
python ~/zsh/yolo_realtime_visual.py --camera 1

# USB 摄像头
python ~/zsh/yolo_realtime_visual.py --camera 2
```

### 3. 视频处理

```bash
# 只显示不保存
python ~/zsh/yolo_realtime_visual.py --video input.mp4

# 保存处理结果
python ~/zsh/yolo_realtime_visual.py --video input.mp4 --save output.mp4

# 处理多个视频
for video in *.mp4; do
    python ~/zsh/yolo_realtime_visual.py --video "$video" --save "processed_$video"
done
```

---

## 🎨 颜色方案解读

### 置信度颜色映射

| 置信度范围 | 颜色 | 含义 | 建议 |
|-----------|------|------|------|
| ≥ 0.8 | 🟢 绿色 | 高置信度 | 可靠检测，可直接使用 |
| 0.5 - 0.8 | 🟡 黄色 | 中等置信度 | 较可靠，建议人工确认 |
| < 0.5 | 🟠 橙色 | 低置信度 | 可能误检，需要验证 |

### 界面元素颜色

- **信息面板**: 半透明黑色背景，白色文字
- **检测详情**: 使用对应置信度颜色
- **进度条**: 绿色填充，白色边框
- **操作提示**: 灰色文字

---

## 📈 性能优化

### 提高 FPS

1. **降低分辨率**: 使用 640×480 而非 1920×1080
2. **使用 GPU**: 确保 CUDA 可用
3. **减少显示内容**: 关闭信息面板（需修改代码）
4. **使用 TensorRT**: 导出为 TensorRT 引擎

### 提高准确率

1. **提高置信度阈值**: `--conf 0.7`
2. **使用更大模型**: YOLOv11m 或 YOLOv11l
3. **优化光照**: 确保检测场景光线充足
4. **固定摄像头**: 减少运动模糊

---

## ⚠️ 注意事项

1. **环境要求**
   - 必须激活 `competition` conda 环境
   - 需要 OpenCV 窗口支持（不能在纯终端环境运行）
   - 建议使用 GPU 以获得更高 FPS

2. **摄像头问题**
   - 如果摄像头无法打开，尝试其他 ID (0, 1, 2...)
   - 检查摄像头权限
   - 确认摄像头未被其他程序占用

3. **显示问题**
   - 如果窗口无法显示，检查 DISPLAY 环境变量
   - 远程连接可能需要 X11 转发
   - 使用 `--save` 参数可以只保存不显示

4. **性能问题**
   - 高分辨率视频可能降低 FPS
   - 多个检测目标会增加处理时间
   - 建议使用 GPU 加速

---

## 🔧 故障排除

### 问题 1: 窗口无法显示

```bash
# 检查 DISPLAY
echo $DISPLAY

# 设置 DISPLAY（如果为空）
export DISPLAY=:0
```

### 问题 2: FPS 太低

```bash
# 使用更小的模型
python ~/zsh/yolo_realtime_visual.py --model yolo11n.pt --camera 0

# 降低置信度阈值（减少后处理）
python ~/zsh/yolo_realtime_visual.py --camera 0 --conf 0.7
```

### 问题 3: 截图保存失败

```bash
# 检查当前目录写入权限
cd ~/competition/my_first_project
python ~/zsh/yolo_realtime_visual.py --camera 0
```

---

## 📚 相关文件

- **主脚本**: `~/zsh/yolo_realtime_visual.py`
- **快速启动**: `~/zsh/start_realtime_visual.sh`
- **演示脚本**: `~/zsh/demo_enhanced_visual.py`
- **标准版本**: `~/zsh/yolo_inference.py`
- **模型文件**: `~/competition/my_first_project/runs/pen_detection6/weights/best.pt`

---

## 🎓 进阶使用

### Python API 调用

```python
from yolo_realtime_visual import YOLORealtimeVisualizer

# 初始化
visualizer = YOLORealtimeVisualizer(
    model_path='best.pt',
    conf_threshold=0.5,
    iou_threshold=0.45
)

# 摄像头检测
visualizer.run_camera(camera_id=0, save_video='output.mp4')

# 视频检测
visualizer.run_video('input.mp4', save_path='output.mp4')
```

### 自定义颜色方案

在脚本中修改 `self.colors` 字典：

```python
self.colors = {
    'high_conf': (0, 255, 0),    # 绿色
    'medium_conf': (255, 255, 0), # 蓝色（自定义）
    'low_conf': (0, 0, 255),      # 红色（自定义）
    'text_bg': (50, 50, 50),      # 深灰（自定义）
    'info_text': (255, 255, 0)    # 黄色（自定义）
}
```

---

**创建日期**: 2025-10-23  
**版本**: 1.0  
**模型**: YOLOv11n (mAP@0.5: 99.5%)
