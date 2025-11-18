# 3D Gaussian Splatting 模块（从 GaussianGrasper 提取）

本模块从 [GaussianGrasper](https://github.com/mrsecant/GaussianGrasper) 项目中提取了 3D Gaussian Splatting (3DGS) 的核心功能，并简化为推理版本，便于与 YOLO + AnyGrasp 系统集成。

## 文件说明

### `gaussian_splatting_core.py`
3DGS 核心模型类，包含：
- `GaussianSplattingCore`: 主要的 3DGS 模型类
- 渲染功能：RGB、深度、法线、特征渲染
- 特征提取：在 3D 点处提取特征，支持 CLIP 特征提升

### `gaussian_utils.py`
工具函数集合，包含：
- 点云处理：深度图转点云、点云合并
- 法线计算：从深度图计算表面法线
- 点云配准：彩色 ICP 配准
- 投影变换：3D 到 2D 投影、凸包计算
- 特征处理：特征归一化、余弦相似度计算

## 依赖项

```bash
# 必需
pip install torch torchvision
pip install gsplat  # 3D Gaussian Splatting 核心库
pip install numpy opencv-python open3d scikit-learn

# 可选（用于 CLIP 特征）
pip install clip-by-openai
```

## 使用示例

### 1. 加载 3DGS 模型并渲染

```python
from gaussian_splatting_core import GaussianSplattingCore, GaussianSplattingConfig
import torch

# 初始化配置
config = GaussianSplattingConfig(
    sh_degree=4,
    feature_dim=32,
    clip_dim=512
)

# 加载模型
gs_model = GaussianSplattingCore(
    config=config,
    checkpoint_path="path/to/checkpoint.pth",
    device="cuda"
)

# 设置相机参数
camera_intrinsics = {
    'fx': 385.86,
    'fy': 385.38,
    'cx': 325.68,
    'cy': 243.56
}

# 相机外参（世界坐标系到相机坐标系）
camera_extrinsics = torch.eye(4).cuda()
# ... 设置实际的相机位姿 ...

# 渲染
outputs = gs_model.render(
    camera_intrinsics=camera_intrinsics,
    camera_extrinsics=camera_extrinsics,
    image_size=(480, 640)
)

rgb = outputs['rgb']      # (H, W, 3)
depth = outputs['depth']  # (H, W, 1)
normal = outputs['normal']  # (H, W, 3)
feature = outputs['feature']  # (H, W, feature_dim)
```

### 2. 在 3D 点处提取特征

```python
# 定义一些 3D 点
points_3d = torch.tensor([
    [0.1, 0.2, 0.3],
    [0.2, 0.3, 0.4],
], device="cuda")

# 提取特征
features = gs_model.extract_features_at_points(points_3d, k=3)
print(f"特征形状: {features.shape}")  # (2, 32)

# 获取 CLIP 特征
clip_features = gs_model.get_clip_features(points_3d)
print(f"CLIP 特征形状: {clip_features.shape}")  # (2, 512)
```

### 3. 使用工具函数处理点云

```python
from gaussian_utils import (
    depth_image_to_point_cloud,
    calculate_normal_from_depth,
    merge_point_clouds
)
import numpy as np

# 从深度图生成点云
depth = np.load("depth.npy")
rgb = np.load("rgb.npy")
camera2base = np.eye(4)  # 相机到基座的变换

point_cloud = depth_image_to_point_cloud(
    depth, rgb,
    fx=385.86, fy=385.38, cx=325.68, cy=243.56,
    camera2base=camera2base
)

# 计算法线
normal = calculate_normal_from_depth(
    depth,
    fx=385.86, fy=385.38
)
```

## 与 YOLO + AnyGrasp 集成

### 集成思路

1. **场景重建**：使用 3DGS 从多视角 RGBD 图像重建场景
2. **目标定位**：使用 YOLO 检测目标物体，结合 3DGS 渲染的特征进行语义查询
3. **抓取规划**：使用 AnyGrasp 在目标物体上生成抓取候选
4. **法线引导**：使用 3DGS 渲染的法线图过滤不可行的抓取位姿

### 集成示例（伪代码）

```python
# 1. 初始化系统
yolo_model = YOLO("yolo_model.pt")
gs_model = GaussianSplattingCore(checkpoint_path="gs_checkpoint.pth")
anygrasp = AnyGrasp(checkpoint_path="anygrasp_checkpoint.tar")

# 2. 场景重建（离线）
# ... 使用多视角图像训练/加载 3DGS 模型 ...

# 3. 实时推理
# 获取当前视角的 RGBD
rgb, depth = get_current_view()

# YOLO 检测
detections = yolo_model(rgb)

# 渲染当前视角的特征和法线
gs_outputs = gs_model.render(
    camera_intrinsics=intrinsics,
    camera_extrinsics=extrinsics,
    image_size=(H, W)
)

# 语义查询（使用 CLIP 特征）
target_features = gs_outputs['feature']
# ... 与目标类别特征匹配 ...

# AnyGrasp 生成抓取候选
grasp_candidates = anygrasp.detect(rgb, depth)

# 法线引导过滤
normals = gs_outputs['normal']
valid_grasps = filter_grasps_by_normal(grasp_candidates, normals)

# 选择最佳抓取
best_grasp = select_best_grasp(valid_grasps)
```

## 注意事项

1. **模型检查点**：需要从 GaussianGrasper 训练好的模型加载，或使用预训练模型
2. **依赖库**：`gsplat` 库需要 CUDA 支持，确保正确安装
3. **内存占用**：3DGS 模型可能包含大量高斯点，注意 GPU 内存
4. **实时性**：渲染速度取决于高斯点数量和图像分辨率

## 参考

- [GaussianGrasper 原始项目](https://github.com/mrsecant/GaussianGrasper)
- [3D Gaussian Splatting 论文](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)
- [gsplat 库](https://github.com/nerfstudio-project/gsplat)

