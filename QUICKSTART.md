# 🚀 快速使用指南 - 新训练的合并模型（41类）

> **最新数据集（2025-11-02 对齐）**：`~/competition/data/datasets/merged_new_dataset_aligned/`，已重新合并 detect.v1i、data2.v2i、666.v2i 与 Frenches_Mustard.v2i 的全部样本，并统一类别编号。
> **当前训练运行（2025-11-02 启动）**：`~/competition/data/datasets/merged_new_dataset_aligned/runs/train_41classes_aligned_20251102_082528/`（逐步更新 `weights/best.pt`）

### ♻️ 重新生成对齐后的数据集

```bash
conda activate competition
cd ~/competition/scripts/datasets
python rebuild_merged_dataset.py --out merged_new_dataset_aligned
```

> 若想生成其他版本，可将 `--out` 换成新的目录名。脚本会自动复制图像并重写标签，确保各类别编号与 `data.yaml` 保持一致。

## 📌 一键命令速查

### 1️⃣ 只用 YOLO 识别物体

#### 方法 A：Ultralytics 命令行（最简单）

```bash
# 激活环境
conda activate competition

# 检测单张图片
yolo predict model=~/competition/data/datasets/merged_new_dataset_aligned/runs/train_41classes_aligned_20251102_082528/weights/best.pt source=图片.jpg

# 检测视频
yolo predict model=~/competition/data/datasets/merged_new_dataset_aligned/runs/train_41classes_aligned_20251102_082528/weights/best.pt source=视频.mp4

# 使用摄像头
yolo predict model=~/competition/data/datasets/merged_new_dataset_aligned/runs/train_41classes_aligned_20251102_082528/weights/best.pt source=0

# 批量处理文件夹
yolo predict model=~/competition/data/datasets/merged_new_dataset_aligned/runs/train_41classes_aligned_20251102_082528/weights/best.pt source=~/图片文件夹/
```

#### 方法 B：使用我们的推理脚本（更友好）

```bash
conda activate competition
cd ~/competition/scripts/inference

# 单张图片
python yolo_merged_inference.py test.jpg

# 视频文件
python yolo_merged_inference.py video.mp4

# 摄像头
python yolo_merged_inference.py 0

# RealSense 彩色流（当前设备的 RGB 对应 `/dev/video8`）
python yolo_merged_inference.py 8

# 批量处理
python yolo_merged_inference.py ~/图片文件夹/
```

> 📺 实时预览小贴士：窗口默认大小 960×720，可直接拖拽调整。按 `q` 退出，按 `s` 保存当前帧截图（保存在 `~/competition/logs/`）。若在 SSH/无显示环境运行，请使用 X11 转发或改为录制视频后离线推理。

> 🔎 如何找到 RealSense 摄像头编号？运行 `v4l2-ctl --list-devices`，记录 “Intel RealSense … RGB” 后面的 `/dev/videoX`，再把命令里的 `0` 换成对应的数字。本机已确认彩色流为 `/dev/video8`，所以示例命令使用 `8`；若更换设备，请重新检查。

---

### 2️⃣ YOLO + AnyGrasp 获取抓取位姿

```bash
conda activate competition
cd ~/competition/scripts/inference

# 使用图像文件
python yolo_anygrasp_inference.py --rgb rgb图.jpg --depth 深度图.png

# 只检测特定类别（例如：笔）
python yolo_anygrasp_inference.py --rgb rgb图.jpg --depth 深度图.png --class pen

# 使用 RealSense 相机（实时）
python yolo_anygrasp_inference.py --realsense

# RealSense + 只抓取特定物体
python yolo_anygrasp_inference.py --realsense --class cup

# RealSense + ROS2 发布抓取位姿
python yolo_anygrasp_inference.py --realsense --ros

# RealSense + 自定义 ROS2 话题
python yolo_anygrasp_inference.py --realsense --ros --ros-topic changable_grasppoint

# RealSense 自动持续检测（示例：每 15 帧运行一次）
python yolo_anygrasp_inference.py --realsense --auto --interval 15

# RealSense + 三维夹爪视图（按 's' 触发抓取时打开 Open3D 窗口）
python yolo_anygrasp_inference.py --realsense --view-3d

# 使用离线 RGB-D 文件并查看三维夹爪
python yolo_anygrasp_inference.py --rgb rgb图.jpg --depth 深度图.png --view-3d

# 离线 RGB-D + 发布抓取位姿
python yolo_anygrasp_inference.py --rgb rgb图.jpg --depth 深度图.png --ros

# 分层抓取模式：按 z 轴高度分层（默认 20mm），每层内优先抓取高置信度物体，优先抓取高层物体
python yolo_anygrasp_inference.py --realsense --layer-grasp

# 分层抓取模式（自定义层高 30mm）
python yolo_anygrasp_inference.py --rgb rgb图.jpg --depth 深度图.png --layer-grasp --layer-height 0.03

# 分层抓取 + ROS2 发布
python yolo_anygrasp_inference.py --realsense --layer-grasp --ros

# 分层抓取 + 自动循环模式
python yolo_anygrasp_inference.py --realsense --layer-grasp --auto-loop

# 分层抓取 + ROS2 + 按一次 's' 执行一次任务（推荐用于单次抓取测试）
python yolo_anygrasp_inference.py --realsense --layer-grasp --ros --send-once

# 顺序抓取模式：按照指定顺序（Coffee -> Meat-Can -> Foam_Brick -> Eggs_Plush -> Toothpaste）抓取
python yolo_anygrasp_inference.py --realsense --ordered-sequence --ros

# 顺序抓取 + ROS2 + 按一次 's' 执行一次任务
python yolo_anygrasp_inference.py --realsense --ordered-sequence --ros --send-once

# 自定义抓取顺序
python yolo_anygrasp_inference.py --realsense --ordered-sequence --sequence Coffee Meat-Can Foam_Brick

# 顺序抓取 + UDP + 自动循环（等待完成信号后自动识别并发送）
python yolo_anygrasp_inference.py --realsense --ordered-sequence --udp --auto-loop

# 顺序抓取 + UDP + 自动循环（自定义 UDP 端口和完成信号端口）
python yolo_anygrasp_inference.py --realsense --ordered-sequence --udp --udp-port 5005 --udp-done-port 5006 --auto-loop
```
python ~/competition/scripts/inference/yolo_anygrasp_inference.py \
  --realsense --udp --udp-host 127.0.0.1 --udp-port 5005 --send-once --layer-grasp


> 📊 **分层抓取模式说明**：
> - `--layer-grasp`: 启用分层抓取策略，按 z 轴高度将物体分组到不同层（默认层高 20mm）
> - 每层内按抓取置信度排序，优先抓取最高层（z 值较小/物体较高的层）中置信度最高的物体
> - `--layer-height`: 自定义层高（米），例如 `0.03` 表示 30mm 一层
> - 分层策略有助于在多物体堆叠场景中优先抓取上层物体，避免碰撞
> - 可与 `--ros`、`--udp`、`--auto-loop` 等选项组合使用

> 📋 **顺序抓取模式说明**：
> - `--ordered-sequence`: 启用顺序抓取策略，按照预定义的类别顺序抓取
> - 默认顺序：`Coffee -> Meat-Can -> Foam_Brick -> Eggs_Plush -> Toothpaste`
> - 策略：按顺序查找，找到第一个存在的类别就抓取该类别（选择该类别中置信度最高的物体）
> - `--sequence`: 自定义抓取顺序（类别名称列表），例如 `--sequence Coffee Meat-Can Foam_Brick`
> - 适用于需要按照固定顺序完成抓取任务的场景
> - 可与 `--ros`、`--udp`、`--auto-loop`、`--send-once` 等选项组合使用

> 🔄 **自动循环模式说明**（`--auto-loop`）：
> - 自动循环模式会监听完成信号，收到信号后自动触发下一次识别和抓取
> - 支持两种完成信号来源：
>   - ROS2 话题 `Start_Identify`（如果 ROS2 可用）
>   - UDP 端口（默认 5006），接收 "done" 消息
> - 工作流程：识别 -> 发送抓取位姿 -> 等待完成信号 -> 自动触发下一次识别
> - 适用于自动化抓取任务，直到桌面无物体后自动退出

> 🩺 遇到 “检测到 0 个目标”？脚本默认置信度阈值为 **0.40**，会自动尝试一次降低（最低 0.2）。若仍未检测到，请确保物体在画面中央、光线充足，并可手动加入 `--conf 0.35` 或更低重新运行：

```bash
python yolo_anygrasp_inference.py --realsense --conf 0.35
```

> ⚠️ 如果终端报错 `ValueError: not enough values to unpack (expected 6, got 2)`，说明旧版本脚本给 AnyGrasp 传递了错误的工作空间参数。更新至当前仓库版本或重新拉取 `integrated_grasp_system.py` 后再运行即可（新版会自动根据点云计算 6 维工作空间范围）。

> 🧊 想看三维抓取效果？加入 `--view-3d` 后，脚本会在抓取推理完成时弹出 Open3D 窗口，展示点云与夹爪姿态。自动模式下为避免频繁弹窗，仅在手动按 `s` 触发抓取时显示。

#### 🛠️ 运行前准备：让 AnyGrasp 路径生效

> 如果你在交互式终端里直接 `import gsnet`，请先把 AnyGrasp SDK 的 `grasp_detection` 目录加入 Python 路径。我们的推理脚本已经内置该修复，但手动运行其他脚本时仍建议执行以下命令：

```bash
export PYTHONPATH=$HOME/anygrasp_sdk/grasp_detection:$PYTHONPATH
```

若希望每次开终端都自动生效，可将上面一行追加到 `~/.bashrc` 或 `~/.zshrc` 中：

```bash
echo 'export PYTHONPATH=$HOME/anygrasp_sdk/grasp_detection:$PYTHONPATH' >> ~/.bashrc
source ~/.bashrc
```

> ⚠️ 提示：若终端输出 `找不到 AnyGrasp 模型权重`，说明 `checkpoint_detection.tar` 不在指定位置。请确认文件路径是否正确（可放在 `~/anygrasp_sdk/grasp_detection/` 或运行脚本时传入实际路径），否则会跳过抓取规划功能。

> ✅ 提醒：许可证需要解压后得到 `.lic` 文件（例如 `~/anygrasp_sdk/grasp_detection/license/SihangZhao.lic`）。脚本会自动在该目录中寻找许可，如只有 `license.zip`，请手动解压后再运行。

> 🎥 RealSense 快捷键：实时预览时按 `c` 会将当前 RGB/深度帧保存到 `~/competition/logs/realsense/`，按 `s` 会先保存帧再触发抓取规划；按 `q` 退出预览。
    自动模式下会定期运行检测并打印结果，同时持续在窗口中叠加目标框。

### 🔁 流程联调与验证

1. **准备环境**
    - 在一个终端中 `source /opt/ros/<发行版>/setup.bash`，再 `conda activate competition`。
    - 确认 `rclpy`、`pyrealsense2` 和 YOLO 依赖已安装。

2. **监听抓取话题**
    ```bash
    ros2 topic echo /changable_grasppoint
    ```

3. **（可选）运行 Mock 节点对比**
    ```bash
    ros2 run codroid_nodes anygrasp_mock.py
    ```

4. **执行真实联合推理**
    ```bash
    cd ~/competition/scripts/inference
    python yolo_anygrasp_inference.py --realsense --ros --interval 15 --view-3d
    ```
    - 按 `s` 将当前 RGB-D 帧保存到 `~/competition/logs/realsense/` 并立刻发布抓取结果。
    - 离线文件验证：
      ```bash
      python yolo_anygrasp_inference.py --rgb rgb图.jpg --depth 深度图.png --ros
      ```

5. **调试辅助命令**
    - `ros2 topic list`：查看话题是否存在。
    - `rqt_graph`：检查发布者 / 订阅者拓扑。
    - `ros2 bag record /changable_grasppoint`：需要录制抓取轨迹时使用。
```

---

## 📋 支持的类别（41 类）

- 当前权重覆盖 41 个类别，完整列表保存在 `~/competition/data/datasets/merged_new_dataset_aligned/data.yaml` 的 `names` 字段中。
- 运行 `python yolo_merged_inference.py <输入源>` 时，脚本会自动打印模型包含的全部类别及编号，可随时确认。
- 快速查看方式：
    ```bash
        # 如果已安装 yq
    yq '.names' ~/competition/data/datasets/merged_new_dataset_aligned/data.yaml
    # 或者
    python -c "import yaml, pathlib; data=yaml.safe_load(open(pathlib.Path.home()/'competition/data/datasets/merged_new_dataset_aligned/data.yaml')); print('\n'.join(f'{i}: {name}' for i, name in enumerate(data['names'])))"
    ```

> 💡 如果后续继续扩充数据集，只需更新 `data.yaml` 并重新训练，推理脚本会自动读取新的类别清单，无需修改代码。

---

## 💻 Python 代码示例

### 示例 1: 纯 YOLO 检测

```python
from ultralytics import YOLO
import cv2

# 加载模型
model = YOLO('~/competition/data/datasets/merged_new_dataset_aligned/runs/train_41classes_aligned_20251102_082528/weights/best.pt')

# 检测图片
results = model('test.jpg', conf=0.5)

# 查看结果
for result in results:
    boxes = result.boxes
    for box in boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        cls_name = model.names[cls_id]
        print(f"{cls_name}: {conf:.2%}")

# 显示结果
annotated = results[0].plot()
cv2.imshow('Detection', annotated)
cv2.waitKey(0)
```

### 示例 2: YOLO + AnyGrasp 集成

```python
import sys
from pathlib import Path
import cv2
import numpy as np

sys.path.append(str(Path.home() / 'competition/projects/anygrasp'))
from integrated_grasp_system import IntegratedGraspSystem

# 初始化系统
system = IntegratedGraspSystem(
    yolo_model_path='~/competition/data/datasets/merged_new_dataset_aligned/runs/train_41classes_aligned_20251102_082528/weights/best.pt',
    anygrasp_checkpoint='~/anygrasp_sdk/grasp_detection/checkpoint_detection.tar',
    anygrasp_license='~/anygrasp_sdk/license/license.zip',
    conf_threshold=0.5,
    grasp_top_k=5
)

# 准备数据（从 RealSense 或其他深度相机）
rgb_image = cv2.imread('rgb.jpg')
rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB)
depth_image = cv2.imread('depth.png', cv2.IMREAD_UNCHANGED)  # uint16

# 生成点云（简化版，实际应该从深度相机获取）
# points, colors = generate_pointcloud(depth_image, rgb_image)

# 相机内参
intrinsics = {
    'fx': 616.0,
    'fy': 616.0,
    'cx': 320.0,
    'cy': 240.0
}

# 执行检测和抓取规划
results = system.process(
    rgb_image=rgb_image,
    depth_image=depth_image,
    points=points,
    colors=colors,
    intrinsics=intrinsics,
    target_class=None,  # None = 所有类别，或指定如 'pen'
    visualize=True
)

# 获取结果
for result in results:
    detection = result['detection']
    pose = result['pose_6dof']
    
    print(f"物体: {detection['class_name']}")
    print(f"置信度: {detection['confidence']:.2%}")
    
    if pose:
        print(f"位置: ({pose['position']['x']:.3f}, {pose['position']['y']:.3f}, {pose['position']['z']:.3f}) 米")
        print(f"姿态: roll={pose['euler_angles']['roll']:.1f}°, pitch={pose['euler_angles']['pitch']:.1f}°, yaw={pose['euler_angles']['yaw']:.1f}°")
        print(f"抓取置信度: {pose['confidence']:.2%}")
```

---

## 📂 重要文件路径

### 模型文件
```
YOLO 模型:
~/competition/data/datasets/merged_new_dataset_aligned/runs/train_41classes_aligned_20251102_082528/weights/best.pt

AnyGrasp:
~/anygrasp_sdk/grasp_detection/checkpoint_detection.tar
~/anygrasp_sdk/license/license.zip
```

### 脚本文件
```
YOLO 推理:
~/competition/scripts/inference/yolo_merged_inference.py

YOLO + AnyGrasp:
~/competition/scripts/inference/yolo_anygrasp_inference.py

演示脚本:
~/competition/projects/anygrasp/demo_merged_model.py
~/competition/projects/anygrasp/quick_test_merged.py
~/competition/projects/anygrasp/visualize_merged_model.py
```

### 测试数据
```
测试图片:
~/competition/data/datasets/merged_new_dataset_aligned/test/images/
```

---

## 🎯 输出格式

### YOLO 检测结果
```
物体: pen
置信度: 95.3%
边界框: [100, 150, 200, 250]
中心点: [150, 200]
```

### 六轴抓取位姿
```
物体: pen
检测置信度: 95.3%

六轴抓取位姿:
  位置 (XYZ): (0.123, 0.456, 0.789) 米
  欧拉角 (RPY): (10.5°, 20.3°, 30.1°)
  四元数 (WXYZ): (0.9239, 0.0872, 0.1736, 0.3254)
  抓取宽度: 45.2 mm
  抓取置信度: 92.1%
```

---

## 🔧 常见问题

### Q1: 为什么检测不到物体？
- 确保画面中包含当前模型支持的 41 个类别之一（`data.yaml` 内 `names` 字段可查看）
- 尝试降低置信度阈值: `--conf 0.3`
- 检查图片质量和光照条件

### Q2: AnyGrasp 导入失败
- 如果只需要 YOLO 检测，忽略该警告
- 如果需要抓取功能，检查 AnyGrasp SDK 安装

### Q3: CUDA 不可用
- 检查: `nvidia-smi`
- 测试: `python -c "import torch; print(torch.cuda.is_available())"`
- 如果 GPU 不可用，模型会自动使用 CPU（速度较慢）

---

## 📖 详细文档

- 完整文档: `~/competition/projects/anygrasp/README_MERGED_MODEL.md`
- 集成系统: `~/competition/projects/anygrasp/integrated_grasp_system.py`
- 训练脚本: `~/competition/scripts/training/train_36classes.py`
- 历史版本: `~/competition/scripts/training/train_merged_dataset.py`

---

**最后更新**: 2025年11月2日  
**模型版本**: train_41classes (41 classes)  
**性能**: 详见 `runs/train_41classes_aligned_20251102_082528/results.csv` 与 `results.png`
