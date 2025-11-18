# YOLO + AnyGrasp 集成抓取系统使用指南

## 📋 目录

1. [系统概述](#系统概述)
2. [功能特性](#功能特性)
3. [快速开始](#快速开始)
4. [详细使用](#详细使用)
5. [API 参考](#api-参考)
6. [示例代码](#示例代码)
7. [故障排除](#故障排除)

---

## 🤖 系统概述

**YOLO + AnyGrasp 集成抓取系统**结合了目标检测和抓取位姿估计，能够：

1. **YOLO 目标检测**: 识别图像中的目标物体
2. **AnyGrasp 抓取估计**: 计算每个目标的最佳抓取位姿
3. **智能位姿选择**: 结合检测中心和抓取置信度，输出最优六轴位姿

### 核心优势

- ✅ **精准定位**: YOLO 提供目标位置，减少抓取搜索空间
- ✅ **高质量抓取**: AnyGrasp 在目标区域内计算最佳抓取
- ✅ **六轴输出**: 直接输出机械臂可用的 6-DOF 位姿
- ✅ **实时处理**: 支持相机实时流处理

---

## 🎯 功能特性

### 1. 目标检测
- 使用训练好的 YOLOv11 模型
- 支持单类或多类检测
- 可配置置信度阈值

### 2. 点云提取
- 根据检测框自动裁剪目标点云
- 支持边界扩展（减少边缘裁剪）
- 过滤无效点

### 3. 抓取计算
- 使用 AnyGrasp 计算抓取位姿
- NMS 去重
- 按置信度排序

### 4. 位姿优化
- 综合考虑抓取置信度和距离
- 选择最接近目标中心的高置信度抓取
- 输出标准六轴位姿

### 5. 可视化
- 实时显示检测和抓取结果
- 颜色编码置信度
- 显示位姿信息

---

## 🚀 快速开始

### 方式 1: 使用启动脚本（推荐）

```bash
# 交互式菜单
bash ~/competition/scripts/utils/start_integrated_grasp.sh
```

### 方式 2: 命令行

```bash
# 激活环境
source ~/miniconda3/bin/activate competition

# 实时相机模式
python ~/competition/scripts/inference/realtime_integrated_grasp.py \
    --target-class pen

# Python API
python ~/competition/projects/anygrasp/integrated_grasp_system.py
```

---

## 📚 详细使用

### 1. 实时相机模式

#### 启动

```bash
python ~/competition/scripts/inference/realtime_integrated_grasp.py \
    --yolo-model ~/competition/projects/yolo/pen_detection/runs/pen_detection6/weights/best.pt \
    --anygrasp-checkpoint ~/anygrasp_sdk/grasp_detection/checkpoint_detection.tar \
    --anygrasp-license ~/anygrasp_sdk/license/license.zip \
    --target-class pen \
    --width 640 \
    --height 480 \
    --fps 30
```

#### 控制键

- **空格键**: 处理当前帧，计算抓取位姿
- **Q**: 退出程序
- **S**: 保存当前结果（图像 + 位姿文本）
- **A**: 切换自动处理模式（每 30 帧处理一次）

#### 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--yolo-model` | YOLO 模型路径 | best.pt |
| `--anygrasp-checkpoint` | AnyGrasp 检测点 | checkpoint_detection.tar |
| `--anygrasp-license` | AnyGrasp 许可证 | license.zip |
| `--target-class` | 目标类别（如 pen） | None (所有类别) |
| `--auto` | 启动自动处理 | False |
| `--width` | 图像宽度 | 640 |
| `--height` | 图像高度 | 480 |
| `--fps` | 帧率 | 30 |

### 2. Python API 使用

#### 基础示例

```python
from integrated_grasp_system import IntegratedGraspSystem
import numpy as np

# 1. 初始化系统
system = IntegratedGraspSystem(
    yolo_model_path='path/to/best.pt',
    anygrasp_checkpoint='path/to/checkpoint_detection.tar',
    anygrasp_license='path/to/license.zip',
    conf_threshold=0.5,      # YOLO 置信度阈值
    grasp_top_k=5            # 保留前 5 个最佳抓取
)

# 2. 准备数据
rgb_image = ...      # (H, W, 3) numpy array, BGR 或 RGB
depth_image = ...    # (H, W) numpy array, 单位: mm
points = ...         # (N, 3) numpy array, 单位: 米
colors = ...         # (N, 3) numpy array, 0-1 范围, RGB

# 3. 相机内参
intrinsics = {
    'fx': 616.0,
    'fy': 616.0,
    'cx': 320.0,
    'cy': 240.0
}

# 4. 处理
results = system.process(
    rgb_image=rgb_image,
    depth_image=depth_image,
    points=points,
    colors=colors,
    intrinsics=intrinsics,
    target_class='pen',      # 或 None 检测所有
    visualize=True           # 显示可视化
)

# 5. 获取结果
for result in results:
    detection = result['detection']
    pose_6dof = result['pose_6dof']
    
    # 目标信息
    print(f"目标: {detection['class_name']}")
    print(f"置信度: {detection['confidence']:.3f}")
    
    # 六轴位姿
    pos = pose_6dof['position']
    euler = pose_6dof['euler_angles']
    
    print(f"位置: ({pos['x']:.3f}, {pos['y']:.3f}, {pos['z']:.3f}) m")
    print(f"姿态: ({euler['roll']:.3f}, {euler['pitch']:.3f}, {euler['yaw']:.3f}) rad")
    print(f"抓取置信度: {pose_6dof['confidence']:.3f}")
    print(f"抓取宽度: {pose_6dof['grasp_width']*1000:.1f} mm")
```

#### RealSense 相机示例

```python
import pyrealsense2 as rs
import numpy as np
from integrated_grasp_system import IntegratedGraspSystem

# 初始化系统
system = IntegratedGraspSystem(...)

# 初始化 RealSense
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
profile = pipeline.start(config)

# 获取内参
color_stream = profile.get_stream(rs.stream.color)
intrinsics_rs = color_stream.as_video_stream_profile().get_intrinsics()
intrinsics = {
    'fx': intrinsics_rs.fx,
    'fy': intrinsics_rs.fy,
    'cx': intrinsics_rs.ppx,
    'cy': intrinsics_rs.ppy
}

# 对齐
align = rs.align(rs.stream.color)

try:
    while True:
        # 获取帧
        frames = pipeline.wait_for_frames()
        aligned_frames = align.process(frames)
        
        color_frame = aligned_frames.get_color_frame()
        depth_frame = aligned_frames.get_depth_frame()
        
        # 转换
        rgb_image = np.asanyarray(color_frame.get_data())
        depth_image = np.asanyarray(depth_frame.get_data())
        
        # 生成点云（需要实现）
        points, colors = generate_pointcloud(depth_image, rgb_image, intrinsics)
        
        # 处理
        results = system.process(
            rgb_image, depth_image, points, colors, intrinsics,
            target_class='pen'
        )
        
        # 使用结果...
        
finally:
    pipeline.stop()
```

---

## 📖 API 参考

### IntegratedGraspSystem

#### 初始化

```python
system = IntegratedGraspSystem(
    yolo_model_path: str,           # YOLO 模型路径
    anygrasp_checkpoint: str,       # AnyGrasp checkpoint
    anygrasp_license: str = None,   # AnyGrasp 许可证
    conf_threshold: float = 0.5,    # YOLO 置信度阈值
    grasp_top_k: int = 5            # 保留前 k 个抓取
)
```

#### 主要方法

##### `detect_objects()`

检测目标物体

```python
detections = system.detect_objects(
    rgb_image: np.ndarray,          # RGB 图像 (H, W, 3)
    target_class: str = None        # 目标类别，None 表示所有
) -> List[Dict]
```

**返回**: 检测结果列表
```python
[
    {
        'bbox': [x1, y1, x2, y2],
        'center': [cx, cy],
        'confidence': 0.95,
        'class_name': 'pen',
        'class_id': 0
    },
    ...
]
```

##### `compute_grasps()`

计算抓取位姿

```python
grasps = system.compute_grasps(
    points: np.ndarray,             # 点云 (N, 3)
    colors: np.ndarray              # 颜色 (N, 3)
) -> GraspGroup
```

##### `select_best_grasp()`

选择最佳抓取

```python
best_grasp = system.select_best_grasp(
    grasps: GraspGroup,             # 抓取组
    object_center_2d: np.ndarray,   # 2D 中心 (2,)
    object_center_3d: np.ndarray,   # 3D 中心 (3,)
    intrinsics: Dict                # 相机内参
) -> Dict
```

##### `process()`

完整处理流程（推荐）

```python
results = system.process(
    rgb_image: np.ndarray,          # RGB 图像
    depth_image: np.ndarray,        # 深度图
    points: np.ndarray,             # 点云
    colors: np.ndarray,             # 颜色
    intrinsics: Dict,               # 内参
    target_class: str = None,       # 目标类别
    visualize: bool = True          # 可视化
) -> List[Dict]
```

**返回**: 结果列表
```python
[
    {
        'detection': {...},         # 检测信息
        'grasp': {...},            # 抓取信息
        'pose_6dof': {             # 六轴位姿
            'position': {'x': 0.1, 'y': 0.2, 'z': 0.3},
            'euler_angles': {'roll': 0.1, 'pitch': 0.2, 'yaw': 0.3},
            'euler_degrees': {'roll': 5.7, 'pitch': 11.5, 'yaw': 17.2},
            'rotation_matrix': [[...], [...], [...]],
            'confidence': 0.85,
            'grasp_width': 0.03,
            'grasp_depth': 0.02
        },
        'object_center_3d': [0.1, 0.2, 0.3],
        'object_pointcloud': {...}
    },
    ...
]
```

### 六轴位姿格式

系统输出标准的六轴位姿（6-DOF Pose）：

#### 位置（Position）
- **单位**: 米 (m)
- **坐标系**: 相机坐标系
  - X: 水平方向（右为正）
  - Y: 垂直方向（下为正）
  - Z: 深度方向（前为正）

#### 姿态（Orientation）
- **表示**: 欧拉角 (Euler Angles)
- **顺序**: ZYX (Yaw-Pitch-Roll)
- **单位**: 弧度 (rad) 和 度 (°)
- **范围**: 
  - Roll: [-π, π]
  - Pitch: [-π/2, π/2]
  - Yaw: [-π, π]

#### 旋转矩阵
- **格式**: 3x3 矩阵
- **用途**: 用于精确的姿态计算

---

## 💡 示例代码

### 示例 1: 处理单张图片

```python
import cv2
import numpy as np
from integrated_grasp_system import IntegratedGraspSystem

# 初始化
system = IntegratedGraspSystem(
    yolo_model_path='best.pt',
    anygrasp_checkpoint='checkpoint_detection.tar',
    conf_threshold=0.5
)

# 加载图片
rgb_image = cv2.imread('test.jpg')
depth_image = cv2.imread('test_depth.png', cv2.IMREAD_UNCHANGED)

# 加载或生成点云
points = np.load('test_points.npy')
colors = np.load('test_colors.npy')

# 内参
intrinsics = {
    'fx': 616.0, 'fy': 616.0,
    'cx': 320.0, 'cy': 240.0
}

# 处理
results = system.process(
    rgb_image, depth_image, points, colors,
    intrinsics, target_class='pen'
)

# 输出结果
for i, result in enumerate(results):
    print(f"\n目标 {i+1}:")
    pose = result['pose_6dof']
    print(f"  位置: ({pose['position']['x']:.3f}, "
          f"{pose['position']['y']:.3f}, "
          f"{pose['position']['z']:.3f})")
    print(f"  姿态: ({pose['euler_degrees']['roll']:.1f}°, "
          f"{pose['euler_degrees']['pitch']:.1f}°, "
          f"{pose['euler_degrees']['yaw']:.1f}°)")
```

### 示例 2: 批量处理

```python
import glob
from pathlib import Path

# 初始化
system = IntegratedGraspSystem(...)

# 遍历文件
image_dir = Path('test_images')
for img_path in image_dir.glob('*.jpg'):
    print(f"\n处理: {img_path.name}")
    
    # 加载数据
    rgb = cv2.imread(str(img_path))
    depth_path = img_path.with_suffix('.png')
    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    
    # ... 生成点云 ...
    
    # 处理
    results = system.process(rgb, depth, points, colors, intrinsics)
    
    # 保存结果
    result_path = img_path.with_suffix('.txt')
    with open(result_path, 'w') as f:
        for result in results:
            pose = result['pose_6dof']
            f.write(f"Position: {pose['position']}\n")
            f.write(f"Euler: {pose['euler_degrees']}\n")
```

### 示例 3: 与机械臂集成

```python
# 假设有机械臂控制接口
from robot_control import RobotArm

# 初始化
system = IntegratedGraspSystem(...)
robot = RobotArm()

# 获取抓取位姿
results = system.process(...)

if results:
    # 选择第一个目标
    pose = results[0]['pose_6dof']
    
    # 转换为机械臂坐标系（需要手眼标定）
    robot_pose = camera_to_robot_transform(pose)
    
    # 执行抓取
    robot.move_to_pose(robot_pose)
    robot.close_gripper(width=pose['grasp_width'])
    robot.grasp()
```

---

## 🔧 故障排除

### 问题 1: AnyGrasp 导入失败

**错误**:
```
ImportError: No module named 'gsnet'
```

**解决**:
```bash
# 检查 AnyGrasp SDK
ls ~/anygrasp_sdk/

# 确保路径正确
export PYTHONPATH=$PYTHONPATH:~/anygrasp_sdk
```

### 问题 2: CUDA 内存不足

**错误**:
```
RuntimeError: CUDA out of memory
```

**解决**:
```python
# 减少 top_k
system = IntegratedGraspSystem(..., grasp_top_k=3)

# 或处理小图
rgb_image = cv2.resize(rgb_image, (320, 240))
```

### 问题 3: 点云为空

**错误**:
```
⚠️ 点云太少，跳过
```

**解决**:
- 检查深度图是否有效
- 增加边界扩展: 修改 `margin` 参数
- 检查相机到目标的距离

### 问题 4: 未检测到目标

**错误**:
```
❌ 未检测到目标
```

**解决**:
- 降低置信度阈值: `conf_threshold=0.3`
- 检查目标是否在训练类别中
- 改善光照条件

### 问题 5: RealSense 初始化失败

**错误**:
```
❌ RealSense 初始化失败
```

**解决**:
```bash
# 检查相机连接
rs-enumerate-devices

# 重新插拔相机
# 检查 USB 3.0 连接
```

---

## 📊 性能参考

### 处理时间（RTX 5090）

| 步骤 | 时间 | 备注 |
|------|------|------|
| YOLO 检测 | ~20-50ms | 取决于图像大小 |
| 点云提取 | ~10ms | 单个目标 |
| AnyGrasp 推理 | ~500-1000ms | 主要耗时 |
| 位姿选择 | ~5ms | 轻量级 |
| **总计** | **~0.5-1.1s** | 单个目标 |

### 精度参考

- **YOLO 检测**: mAP@0.5 = 99.5%（笔检测）
- **AnyGrasp**: 根据场景和目标复杂度变化
- **位姿精度**: 依赖相机标定和深度质量

---

## 📞 获取帮助

### 文档
- 主文档: `~/competition/README.md`
- YOLO 指南: `~/competition/docs/YOLO_INFERENCE_GUIDE.md`
- AnyGrasp 安装: `~/competition/docs/ANYGRASP_INSTALL.md`

### 脚本位置
- 核心系统: `~/competition/projects/anygrasp/integrated_grasp_system.py`
- 实时演示: `~/competition/scripts/inference/realtime_integrated_grasp.py`
- 启动脚本: `~/competition/scripts/utils/start_integrated_grasp.sh`

---

**版本**: 1.0  
**更新日期**: 2025-10-23  
**作者**: Competition Team
