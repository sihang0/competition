# 📊 集成系统输出示例

## ✅ 是的！集成代码会输出完整的物体名字和位姿信息

---

## 🎯 实际输出示例

### 示例 1: 检测到笔（pen）

```
============================================================
🚀 开始处理
============================================================

🎯 YOLO 目标检测...
  ✓ 检测到 1 个目标
    [1] pen: 0.956 @ (320, 240)

============================================================
📦 处理目标 1/1: pen
============================================================
  ✓ 提取目标点云
    - 点云数量: 2,847 个点
    - 边界框: [100, 150, 200, 250]
  
  ✓ 目标 3D 中心: (0.123, 0.045, 0.567)

  🔍 计算抓取位姿...
    - 生成候选抓取: 42 个
    - 筛选可行抓取: 15 个
    - 选择最佳抓取...
    [1] Conf: 0.925, Dist3D: 0.035m, Dist2D: 12.3px, Score: 0.891
    [2] Conf: 0.887, Dist3D: 0.048m, Dist2D: 18.7px, Score: 0.856
    [3] Conf: 0.901, Dist3D: 0.042m, Dist2D: 15.2px, Score: 0.873
    ...

  ✓ 最佳抓取: 第 1 个
    - 置信度: 0.925
    - 综合评分: 0.891
    - 3D 距离: 0.035 m
    - 抓取宽度: 0.045 m

  🎯 pen 最佳抓取六轴位姿:
  ────────────────────────────────────────────────────────
  📍 位置 (Position):
     X:   0.1234 m
     Y:   0.0456 m
     Z:   0.5678 m

  🔄 姿态 (Orientation - Euler ZYX):
     Roll:     12.34° ( 0.2154 rad)
     Pitch:    25.67° ( 0.4481 rad)
     Yaw:      89.12° ( 1.5558 rad)

  📊 抓取质量:
     置信度: 0.925
     抓取宽度: 45.0 mm
     抓取深度: 50.0 mm
  ────────────────────────────────────────────────────────

============================================================
✅ 处理完成: 成功处理 1/1 个目标
============================================================
```

---

### 示例 2: 检测到多个物体（杯子和香蕉）

```
============================================================
🚀 开始处理
============================================================

🎯 YOLO 目标检测...
  ✓ 检测到 2 个目标
    [1] cup: 0.923 @ (250, 180)
    [2] ba-na-na: 0.887 @ (450, 220)

============================================================
📦 处理目标 1/2: cup
============================================================
  ✓ 提取目标点云
    - 点云数量: 3,562 个点
  
  ✓ 目标 3D 中心: (0.089, -0.023, 0.512)

  🔍 计算抓取位姿...
  ✓ 最佳抓取: 第 3 个

  🎯 cup 最佳抓取六轴位姿:
  ────────────────────────────────────────────────────────
  📍 位置 (Position):
     X:   0.0891 m
     Y:  -0.0234 m
     Z:   0.5123 m

  🔄 姿态 (Orientation - Euler ZYX):
     Roll:      5.67° ( 0.0990 rad)
     Pitch:    15.23° ( 0.2658 rad)
     Yaw:      45.89° ( 0.8007 rad)

  📊 抓取质量:
     置信度: 0.912
     抓取宽度: 65.3 mm
     抓取深度: 55.0 mm
  ────────────────────────────────────────────────────────

============================================================
📦 处理目标 2/2: ba-na-na
============================================================
  ✓ 提取目标点云
    - 点云数量: 1,983 个点
  
  ✓ 目标 3D 中心: (0.156, 0.012, 0.489)

  🔍 计算抓取位姿...
  ✓ 最佳抓取: 第 1 个

  🎯 ba-na-na 最佳抓取六轴位姿:
  ────────────────────────────────────────────────────────
  📍 位置 (Position):
     X:   0.1567 m
     Y:   0.0123 m
     Z:   0.4890 m

  🔄 姿态 (Orientation - Euler ZYX):
     Roll:      8.45° ( 0.1475 rad)
     Pitch:    20.12° ( 0.3511 rad)
     Yaw:      67.34° ( 1.1752 rad)

  📊 抓取质量:
     置信度: 0.889
     抓取宽度: 35.7 mm
     抓取深度: 45.0 mm
  ────────────────────────────────────────────────────────

============================================================
✅ 处理完成: 成功处理 2/2 个目标
============================================================
```

---

## 📦 输出数据结构

### Python 返回值（可编程使用）

```python
results = system.process(rgb, depth, points, colors, intrinsics)

# results 是一个列表，每个元素包含：
for result in results:
    # 1. 检测信息
    detection = result['detection']
    print(f"物体名称: {detection['class_name']}")      # 例如: "pen"
    print(f"置信度: {detection['confidence']}")         # 例如: 0.956
    print(f"边界框: {detection['bbox']}")              # [x1, y1, x2, y2]
    print(f"中心点: {detection['center']}")            # [cx, cy]
    
    # 2. 六轴位姿
    pose = result['pose_6dof']
    
    # 位置（单位：米）
    print(f"X: {pose['position']['x']} m")
    print(f"Y: {pose['position']['y']} m")
    print(f"Z: {pose['position']['z']} m")
    
    # 姿态（欧拉角）
    print(f"Roll:  {pose['euler_degrees']['roll']}°")
    print(f"Pitch: {pose['euler_degrees']['pitch']}°")
    print(f"Yaw:   {pose['euler_degrees']['yaw']}°")
    
    # 或者使用弧度
    print(f"Roll:  {pose['euler_angles']['roll']} rad")
    print(f"Pitch: {pose['euler_angles']['pitch']} rad")
    print(f"Yaw:   {pose['euler_angles']['yaw']} rad")
    
    # 旋转矩阵（3x3）
    rotation_matrix = pose['rotation_matrix']
    
    # 抓取质量
    print(f"抓取置信度: {pose['confidence']}")
    print(f"抓取宽度: {pose['grasp_width']} m")
    print(f"抓取深度: {pose['grasp_depth']} m")
```

---

## 📋 完整数据字典结构

```python
{
    'detection': {
        'class_name': 'pen',           # ✅ 物体名称
        'class_id': 22,
        'confidence': 0.956,
        'bbox': [100, 150, 200, 250],  # [x1, y1, x2, y2]
        'center': [150, 200]           # [cx, cy]
    },
    
    'pose_6dof': {                     # ✅ 六轴位姿
        'position': {                  # 位置（米）
            'x': 0.1234,
            'y': 0.0456,
            'z': 0.5678
        },
        'euler_angles': {              # 欧拉角（弧度）
            'roll': 0.2154,
            'pitch': 0.4481,
            'yaw': 1.5558
        },
        'euler_degrees': {             # 欧拉角（度）
            'roll': 12.34,
            'pitch': 25.67,
            'yaw': 89.12
        },
        'rotation_matrix': [           # 3x3 旋转矩阵
            [0.xx, 0.xx, 0.xx],
            [0.xx, 0.xx, 0.xx],
            [0.xx, 0.xx, 0.xx]
        ],
        'confidence': 0.925,           # 抓取置信度
        'grasp_width': 0.045,          # 抓取宽度（米）
        'grasp_depth': 0.050           # 抓取深度（米）
    },
    
    'object_center_3d': [0.123, 0.045, 0.567],  # 物体3D中心
    
    'object_pointcloud': {
        'points': [[x, y, z], ...],    # N×3 点云
        'colors': [[r, g, b], ...]     # N×3 颜色
    },
    
    'grasp': {
        'translation': [x, y, z],
        'rotation': [[...], [...], [...]],
        'confidence': 0.925,
        'width': 0.045,
        'depth': 0.050,
        'score': 0.891
    }
}
```

---

## 🎯 关键信息总结

### ✅ 会输出的信息：

1. **物体名称** ✓
   - 中文输出：例如 "pen"
   - 来自 24 个训练类别

2. **物体位置** ✓
   - X, Y, Z 坐标（单位：米）
   - 相对于相机坐标系

3. **物体姿态** ✓
   - 欧拉角（Roll, Pitch, Yaw）
   - 提供度数和弧度两种格式
   - 旋转矩阵 3×3

4. **抓取信息** ✓
   - 抓取置信度
   - 抓取宽度（夹爪开口）
   - 抓取深度
   - 综合评分

5. **检测信息** ✓
   - 检测置信度
   - 边界框坐标
   - 物体中心点（2D 和 3D）

---

## 💻 实际使用示例

```python
from integrated_grasp_system import IntegratedGraspSystem

# 初始化
system = IntegratedGraspSystem(...)

# 处理
results = system.process(rgb, depth, points, colors, intrinsics)

# 遍历每个检测到的物体
for i, result in enumerate(results):
    print(f"\n物体 {i+1}:")
    print(f"  名称: {result['detection']['class_name']}")        # ✅ 物体名字
    print(f"  位置: X={result['pose_6dof']['position']['x']:.3f}m")  # ✅ X 坐标
    print(f"       Y={result['pose_6dof']['position']['y']:.3f}m")  # ✅ Y 坐标
    print(f"       Z={result['pose_6dof']['position']['z']:.3f}m")  # ✅ Z 坐标
    print(f"  姿态: Roll={result['pose_6dof']['euler_degrees']['roll']:.1f}°")   # ✅ Roll
    print(f"       Pitch={result['pose_6dof']['euler_degrees']['pitch']:.1f}°") # ✅ Pitch
    print(f"       Yaw={result['pose_6dof']['euler_degrees']['yaw']:.1f}°")     # ✅ Yaw
```

**输出结果：**
```
物体 1:
  名称: pen
  位置: X=0.123m
       Y=0.045m
       Z=0.567m
  姿态: Roll=12.3°
       Pitch=25.7°
       Yaw=89.1°
```

---

## 📝 总结

✅ **是的，集成代码会完整输出：**

1. ✅ 物体的名字（24个类别之一）
2. ✅ 物体的 3D 位置（X, Y, Z）
3. ✅ 物体的 3D 姿态（Roll, Pitch, Yaw）
4. ✅ 抓取位姿的旋转矩阵
5. ✅ 抓取质量信息（置信度、宽度、深度）
6. ✅ 检测信息（边界框、置信度）

所有信息都以：
- **终端打印** 形式显示（美观易读）
- **Python 字典** 形式返回（便于编程使用）

---

**测试命令：**
```bash
conda activate competition
cd ~/competition/scripts/inference
python yolo_anygrasp_inference.py --rgb test.jpg --depth depth.png
```
