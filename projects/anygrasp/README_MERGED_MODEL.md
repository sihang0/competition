# YOLO + AnyGrasp 集成系统 - 使用新训练的合并模型

## 📋 概述

本系统集成了 YOLOv11 目标检测和 AnyGrasp 抓取位姿估计，使用新训练的合并数据集模型（24个物体类别）。

## 🎯 支持的物体类别（24类）

1. adjustable_wrench - 活动扳手
2. ba-na-na - 香蕉
3. cheez_it - 芝士饼干
4. coca_cola_half - 可口可乐（半瓶）
5. nail - 钉子
6. scissor - 剪刀
7. scotch_tape - 透明胶带
8. basket - 篮子
9. bo-w-l - 碗
10. brick - 砖块
11. candy - 糖果
12. chips - 薯片
13. cola - 可乐
14. cup - 杯子
15. diece - 骰子
16. glue - 胶水
17. goblet - 高脚杯
18. keylock - 锁
19. milk - 牛奶
20. mustard - 芥末酱
21. noname - 无名物体
22. peg - 木钉
23. pen - 笔
24. pen holder - 笔筒

## 📦 模型信息

### YOLO 模型
- **路径**: `~/competition/projects/yolo/merged_dataset/runs/merged_detection/weights/best.pt`
- **架构**: YOLOv11n (nano)
- **训练数据**: 702 张图片（486 训练 / 143 验证 / 73 测试）
- **性能指标**:
  - mAP@0.5: 98.2%
  - mAP@0.5:0.95: 92.0%
  - Precision: 90.6%
  - Recall: 97.6%
- **训练时间**: ~2 分钟（RTX 5090）

### AnyGrasp 模型
- **Checkpoint**: `~/anygrasp_sdk/grasp_detection/checkpoint_detection.tar`
- **License**: `~/anygrasp_sdk/license/license.zip`

## 🚀 快速开始

### 1. 快速测试（只测试 YOLO）

```bash
cd ~/competition/projects/anygrasp
python quick_test_merged.py
```

### 2. 完整演示（YOLO + AnyGrasp）

```bash
cd ~/competition/projects/anygrasp
python demo_merged_model.py
```

### 3. 单元测试

```bash
cd ~/competition/projects/anygrasp
python test_integrated_system.py
```

## 💻 代码示例

### 基础用法

```python
from integrated_grasp_system import IntegratedGraspSystem

# 初始化系统
system = IntegratedGraspSystem(
    yolo_model_path='~/competition/projects/yolo/merged_dataset/runs/merged_detection/weights/best.pt',
    anygrasp_checkpoint='~/anygrasp_sdk/grasp_detection/checkpoint_detection.tar',
    anygrasp_license='~/anygrasp_sdk/license/license.zip',
    conf_threshold=0.5,
    grasp_top_k=5
)

# 准备数据（从 RealSense 相机获取）
rgb_image = ...  # (H, W, 3) BGR numpy array
depth_image = ...  # (H, W) uint16, 单位: 毫米
points = ...  # (N, 3) float32, 单位: 米
colors = ...  # (N, 3) float32, 范围: 0-1

# 相机内参
intrinsics = {
    'fx': 616.0,
    'fy': 616.0,
    'cx': 320.0,
    'cy': 240.0
}

# 处理（检测所有类别）
results = system.process(
    rgb_image=rgb_image,
    depth_image=depth_image,
    points=points,
    colors=colors,
    intrinsics=intrinsics,
    target_class=None,  # None = 检测所有类别
    visualize=True
)

# 获取结果
for result in results:
    detection = result['detection']
    pose = result['pose_6dof']
    
    print(f"物体: {detection['class_name']}")
    print(f"置信度: {detection['confidence']:.2%}")
    print(f"位置: ({pose['position']['x']:.3f}, {pose['position']['y']:.3f}, {pose['position']['z']:.3f})")
```

### 检测特定类别

```python
# 只检测笔
results = system.process(
    rgb_image=rgb_image,
    depth_image=depth_image,
    points=points,
    colors=colors,
    intrinsics=intrinsics,
    target_class='pen',  # 指定类别
    visualize=True
)
```

### 只使用 YOLO 检测（不需要深度数据）

```python
# 只检测物体，不计算抓取位姿
detections = system.detect_objects(
    rgb_image=rgb_image,
    target_class=None  # 或指定类别，如 'cup'
)

for det in detections:
    print(f"{det['class_name']}: {det['confidence']:.2%}")
    print(f"边界框: {det['bbox']}")
```

## 📊 输出格式

### 检测结果

```python
{
    'class_name': 'pen',          # 物体类别
    'class_id': 22,               # 类别 ID
    'confidence': 0.95,           # 置信度
    'bbox': [x1, y1, x2, y2],    # 边界框坐标
    'center': [cx, cy]           # 中心点
}
```

### 六轴位姿

```python
{
    'position': {
        'x': 0.123,  # 单位: 米
        'y': 0.456,
        'z': 0.789
    },
    'rotation_matrix': [[...], [...], [...]],  # 3x3 旋转矩阵
    'euler_angles': {
        'roll': 10.5,   # 单位: 度
        'pitch': 20.3,
        'yaw': 30.1
    },
    'quaternion': {
        'w': 0.9,
        'x': 0.1,
        'y': 0.2,
        'z': 0.3
    },
    'confidence': 0.92,  # 抓取置信度
    'width': 0.05        # 抓取宽度（米）
}
```

## 🔧 配置参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `yolo_model_path` | str | - | YOLO 模型路径 |
| `anygrasp_checkpoint` | str | - | AnyGrasp checkpoint 路径 |
| `anygrasp_license` | str | None | AnyGrasp 许可证路径 |
| `conf_threshold` | float | 0.5 | YOLO 置信度阈值 |
| `grasp_top_k` | int | 5 | 保留前 K 个最佳抓取 |

## 📁 文件结构

```
competition/projects/anygrasp/
├── integrated_grasp_system.py      # 核心集成系统
├── demo_merged_model.py            # 完整演示脚本
├── quick_test_merged.py            # 快速测试脚本
├── test_integrated_system.py       # 单元测试（已更新）
└── README_MERGED_MODEL.md          # 本文档

competition/projects/yolo/merged_dataset/
├── runs/merged_detection/weights/
│   ├── best.pt                     # 最佳模型（新训练）
│   └── last.pt                     # 最后一轮模型
├── data.yaml                       # 数据集配置
└── train/valid/test/               # 数据集
```

## 🎓 训练信息

### 数据集统计
- **总图片数**: 702 张
- **训练集**: 486 张（139 banana + 347 v4）
- **验证集**: 143 张（44 banana + 99 v4）
- **测试集**: 73 张（23 banana + 50 v4）
- **类别数**: 24 个

### 训练参数
- **模型**: YOLOv11n
- **Epochs**: 50
- **Batch size**: 16
- **优化器**: AdamW
- **学习率**: 0.01
- **设备**: CUDA (RTX 5090)
- **训练时长**: 0.036 小时（约 2.16 分钟）

### 最终性能
- **mAP@0.5**: 0.982 ⭐
- **mAP@0.5:0.95**: 0.920
- **Precision**: 0.906
- **Recall**: 0.976

## 🐛 故障排除

### 问题1: YOLO 模型未找到
```bash
# 检查模型是否存在
ls -lh ~/competition/projects/yolo/merged_dataset/runs/merged_detection/weights/best.pt
```

### 问题2: AnyGrasp 导入失败
- 确保 AnyGrasp SDK 已安装
- 系统会自动降级为只使用 YOLO 检测

### 问题3: CUDA 不可用
- 检查 GPU 驱动: `nvidia-smi`
- 检查 PyTorch CUDA: `python -c "import torch; print(torch.cuda.is_available())"`

## 📚 相关文档

- [集成系统设计文档](integrated_grasp_system.py) - 查看代码注释
- [YOLO 训练脚本](../../scripts/training/train_merged_dataset.py)
- [数据集合并脚本](../../projects/yolo/merge_datasets.py)

## 🔄 版本历史

### v2.0 (2025-10-23)
- ✨ 使用新训练的合并数据集模型（24类）
- ✨ 替换旧的单类别笔检测模型
- 📈 性能提升: mAP@0.5 从 ~85% 提升到 98.2%
- 🎯 类别扩展: 从 1 类扩展到 24 类

### v1.0 (之前)
- 🎯 初始版本：单类别笔检测
- 🤖 YOLO + AnyGrasp 集成

## 📧 联系方式

如有问题请查看代码注释或运行演示脚本。

---
**最后更新**: 2025年10月23日
**模型版本**: merged_detection (24 classes)
