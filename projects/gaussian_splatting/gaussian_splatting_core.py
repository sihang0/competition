#!/usr/bin/env python3
"""
3D Gaussian Splatting 核心模块（从 GaussianGrasper 提取）
简化版本，专注于推理和特征提取，便于与 YOLO+AnyGrasp 集成
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Optional, Tuple, Union
from dataclasses import dataclass, field
from sklearn.neighbors import NearestNeighbors

try:
    from gsplat._torch_impl import quat_to_rotmat
    from gsplat.nd_rasterize import NDRasterizeGaussians
    from gsplat.project_gaussians import ProjectGaussians
    from gsplat.rasterize import RasterizeGaussians
    from gsplat.sh import SphericalHarmonics, num_sh_bases
    GSPLAT_AVAILABLE = True
except ImportError:
    print("⚠️ gsplat 库未安装，3DGS 功能将不可用")
    GSPLAT_AVAILABLE = False


def random_quat_tensor(N):
    """生成随机四元数张量"""
    u = torch.rand(N)
    v = torch.rand(N)
    w = torch.rand(N)
    return torch.stack(
        [
            torch.sqrt(1 - u) * torch.sin(2 * math.pi * v),
            torch.sqrt(1 - u) * torch.cos(2 * math.pi * v),
            torch.sqrt(u) * torch.sin(2 * math.pi * w),
            torch.sqrt(u) * torch.sin(2 * math.pi * w),
        ],
        dim=-1,
    )


def RGB2SH(rgb):
    """从 RGB 值 [0,1] 转换为 0 阶球谐系数"""
    C0 = 0.28209479177387814
    return (rgb - 0.5) / C0


def SH2RGB(sh):
    """从 0 阶球谐系数转换为 RGB 值 [0,1]"""
    C0 = 0.28209479177387814
    return sh * C0 + 0.5


def projection_matrix(znear, zfar, fovx, fovy, device="cpu"):
    """构建 OpenGL 风格的透视投影矩阵"""
    t = znear * math.tan(0.5 * fovy)
    b = -t
    r = znear * math.tan(0.5 * fovx)
    l = -r
    n = znear
    f = zfar
    return torch.tensor(
        [
            [2 * n / (r - l), 0.0, (r + l) / (r - l), 0.0],
            [0.0, 2 * n / (t - b), (t + b) / (t - b), 0.0],
            [0.0, 0.0, (f + n) / (f - n), -1.0 * f * n / (f - n)],
            [0.0, 0.0, 1.0, 0.0],
        ],
        device=device,
    )


def norm_normalize(norm_out):
    """归一化法线向量"""
    norm_x, norm_y, norm_z = torch.split(norm_out, 1, dim=-1)
    norm = torch.sqrt(norm_x ** 2.0 + norm_y ** 2.0 + norm_z ** 2.0) + 1e-10
    final_out = torch.cat([norm_x / norm, norm_y / norm, norm_z / norm], dim=-1)
    return final_out


class MLP(nn.Module):
    """简单的 MLP 网络，用于特征提升"""
    def __init__(self, in_dim=8, out_dim=512, hidden_list=[128]):
        super().__init__()
        layers = []
        lastv = in_dim
        if len(hidden_list) > 0:
            for hidden in hidden_list:
                layers.append(nn.Linear(lastv, hidden))
                layers.append(nn.ReLU())
                lastv = hidden
        layers.append(nn.Linear(lastv, out_dim))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


@dataclass
class GaussianSplattingConfig:
    """3DGS 配置类"""
    sh_degree: int = 4
    """球谐函数的最大阶数"""
    feature_dim: int = 32
    """特征维度"""
    clip_dim: int = 512
    """CLIP 特征维度"""
    random_init: bool = False
    """是否随机初始化（而非使用种子点）"""


class GaussianSplattingCore:
    """
    3D Gaussian Splatting 核心类（推理版本）
    从 GaussianGrasper 提取，去除训练相关代码，专注于推理和特征提取
    """
    
    def __init__(
        self,
        config: Optional[GaussianSplattingConfig] = None,
        checkpoint_path: Optional[str] = None,
        device: str = "cuda"
    ):
        """
        初始化 3DGS 模型
        
        Args:
            config: 配置对象
            checkpoint_path: 预训练模型路径（可选）
            device: 设备（'cuda' 或 'cpu'）
        """
        if not GSPLAT_AVAILABLE:
            raise ImportError("gsplat 库未安装，无法使用 3DGS 功能")
        
        self.config = config or GaussianSplattingConfig()
        self.device = device
        
        # 模型参数（将在 load_checkpoint 中初始化）
        self.means = None
        self.scales = None
        self.quats = None
        self.colors_all = None
        self.opacities = None
        self.feature = None
        self.fea_up = None
        
        if checkpoint_path:
            self.load_checkpoint(checkpoint_path)
    
    def load_checkpoint(self, checkpoint_path: str):
        """从检查点加载模型"""
        print(f"📦 加载 3DGS 模型: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # 提取模型状态
        if 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            state_dict = checkpoint
        
        # 加载高斯参数
        self.means = torch.nn.Parameter(state_dict['means'].to(self.device))
        self.scales = torch.nn.Parameter(state_dict['scales'].to(self.device))
        self.quats = torch.nn.Parameter(state_dict['quats'].to(self.device))
        self.colors_all = torch.nn.Parameter(state_dict['colors_all'].to(self.device))
        self.opacities = torch.nn.Parameter(state_dict['opacities'].to(self.device))
        self.feature = torch.nn.Parameter(state_dict['feature'].to(self.device))
        
        # 加载特征提升网络
        if 'fea_up' in state_dict:
            self.fea_up = MLP(
                self.config.feature_dim,
                self.config.clip_dim,
                hidden_list=[128]
            ).to(self.device)
            self.fea_up.load_state_dict(state_dict['fea_up'])
        else:
            self.fea_up = MLP(
                self.config.feature_dim,
                self.config.clip_dim,
                hidden_list=[128]
            ).to(self.device)
        
        print(f"✓ 模型加载成功，包含 {self.num_points} 个高斯点")
    
    @property
    def num_points(self):
        """返回高斯点的数量"""
        if self.means is None:
            return 0
        return self.means.shape[0]
    
    @property
    def colors(self):
        """从球谐函数提取 RGB 颜色"""
        if self.colors_all is None:
            return None
        return SH2RGB(self.colors_all[:, 0, :])
    
    def get_normals(self):
        """获取高斯点的法线向量（最小轴方向）"""
        if self.quats is None:
            return None
        
        rotation_matrices = quat_to_rotmat(self.quats)
        smallest_axis_idx = self.scales.exp().min(dim=-1)[1][..., None, None].expand(-1, 3, -1)
        smallest_axis = rotation_matrices.gather(2, smallest_axis_idx)
        return smallest_axis.squeeze(dim=2)
    
    def render(
        self,
        camera_intrinsics: Dict[str, float],
        camera_extrinsics: torch.Tensor,
        image_size: Tuple[int, int],
        background_color: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        渲染场景
        
        Args:
            camera_intrinsics: 相机内参字典，包含 'fx', 'fy', 'cx', 'cy'
            camera_extrinsics: 相机外参矩阵 (4x4)，世界坐标系到相机坐标系
            image_size: 图像尺寸 (height, width)
            background_color: 背景颜色 (可选)
        
        Returns:
            包含 'rgb', 'depth', 'normal', 'feature' 的字典
        """
        if self.means is None:
            raise RuntimeError("模型未加载，请先调用 load_checkpoint()")
        
        H, W = image_size
        fx = camera_intrinsics['fx']
        fy = camera_intrinsics['fy']
        cx = camera_intrinsics['cx']
        cy = camera_intrinsics['cy']
        
        # 计算投影矩阵
        fovx = 2 * math.atan(W / (2 * fx))
        fovy = 2 * math.atan(H / (2 * fy))
        projmat = projection_matrix(0.001, 1000, fovx, fovy, device=self.device)
        
        # 构建视图矩阵
        R = camera_extrinsics[:3, :3]
        T = camera_extrinsics[:3, 3:4]
        R_inv = R.T
        T_inv = -R_inv @ T
        viewmat = torch.eye(4, device=self.device)
        viewmat[:3, :3] = R_inv
        viewmat[:3, 3:4] = T_inv
        
        # 投影高斯点到图像平面
        BLOCK_X, BLOCK_Y = 16, 16
        tile_bounds = (
            (W + BLOCK_X - 1) // BLOCK_X,
            (H + BLOCK_Y - 1) // BLOCK_Y,
            1,
        )
        
        xys, depths, radii, conics, num_tiles_hit, cov3d = ProjectGaussians.apply(
            self.means,
            torch.exp(self.scales),
            1,
            self.quats / self.quats.norm(dim=-1, keepdim=True),
            viewmat[:3, :],
            projmat @ viewmat,
            fx,
            fy,
            cx,
            cy,
            H,
            W,
            tile_bounds,
        )
        
        if radii.sum() == 0:
            # 没有可见的高斯点
            bg = background_color if background_color is not None else torch.zeros(3, device=self.device)
            return {
                "rgb": bg.repeat(H, W, 1),
                "depth": torch.ones(H, W, 1, device=self.device) * 10,
                "normal": torch.zeros(H, W, 3, device=self.device),
                "feature": torch.zeros(H, W, self.config.feature_dim, device=self.device),
            }
        
        # 渲染 RGB
        viewdirs = self.means.detach() - camera_extrinsics[:3, 3]
        viewdirs = viewdirs / viewdirs.norm(dim=-1, keepdim=True)
        n = min(self.config.sh_degree, 4)  # 使用配置的 sh_degree
        rgbs = SphericalHarmonics.apply(n, viewdirs, self.colors_all)
        rgbs = torch.clamp(rgbs + 0.5, 0.0, 1.0)
        
        bg_rgb = background_color if background_color is not None else torch.zeros(3, device=self.device)
        rgb = RasterizeGaussians.apply(
            xys, depths, radii, conics, num_tiles_hit,
            rgbs, torch.sigmoid(self.opacities),
            H, W, bg_rgb
        )
        
        # 渲染特征
        bg_feature = torch.zeros(self.config.feature_dim, device=self.device)
        feature = NDRasterizeGaussians.apply(
            xys, depths, radii, conics, num_tiles_hit,
            self.feature, torch.sigmoid(self.opacities),
            H, W, bg_feature
        )
        
        # 渲染深度
        bg_depth = torch.ones(3, device=self.device) * 10
        depth_im = RasterizeGaussians.apply(
            xys, depths, radii, conics, num_tiles_hit,
            depths[:, None].repeat(1, 3), torch.sigmoid(self.opacities),
            H, W, bg_depth
        )[..., 0:1]
        
        # 渲染法线
        normals = self.get_normals()
        bg_normal = torch.zeros(3, device=self.device)
        normal_im = RasterizeGaussians.apply(
            xys, depths, radii, conics, num_tiles_hit,
            normals, torch.sigmoid(self.opacities),
            H, W, bg_normal
        )
        
        return {
            "rgb": rgb,
            "depth": depth_im,
            "normal": normal_im,
            "feature": feature,
        }
    
    def extract_features_at_points(
        self,
        points_3d: torch.Tensor,
        k: int = 3
    ) -> torch.Tensor:
        """
        在给定 3D 点处提取特征
        
        Args:
            points_3d: 3D 点坐标 (N, 3)
            k: 最近邻数量
        
        Returns:
            特征向量 (N, feature_dim)
        """
        if self.means is None or self.feature is None:
            raise RuntimeError("模型未加载")
        
        # 使用 KNN 找到最近的高斯点
        points_np = points_3d.cpu().numpy()
        means_np = self.means.detach().cpu().numpy()
        
        nn_model = NearestNeighbors(n_neighbors=k, algorithm="auto", metric="euclidean")
        nn_model.fit(means_np)
        distances, indices = nn_model.kneighbors(points_np)
        
        # 加权平均特征（使用距离的倒数作为权重）
        weights = 1.0 / (distances + 1e-8)
        weights = weights / weights.sum(axis=1, keepdims=True)
        
        features = self.feature[indices].cpu()  # (N, k, feature_dim)
        weighted_features = (features * weights[:, :, None]).sum(dim=1)  # (N, feature_dim)
        
        return weighted_features.to(self.device)
    
    def get_clip_features(self, points_3d: torch.Tensor) -> torch.Tensor:
        """
        获取 CLIP 空间的特征（通过特征提升网络）
        
        Args:
            points_3d: 3D 点坐标 (N, 3)
        
        Returns:
            CLIP 特征 (N, clip_dim)
        """
        features = self.extract_features_at_points(points_3d)
        if self.fea_up is not None:
            clip_features = self.fea_up(features)
            return F.normalize(clip_features, dim=-1)
        return features

