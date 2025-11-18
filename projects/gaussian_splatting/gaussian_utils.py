#!/usr/bin/env python3
"""
3D Gaussian Splatting 工具函数（从 GaussianGrasper 提取）
包含点云处理、法线计算、数据转换等功能
"""

import numpy as np
import cv2
from PIL import Image
import open3d as o3d
from scipy.spatial.transform import Rotation as R
from typing import Tuple, Optional, List
import torch


def depth_image_to_point_cloud(
    depth_image: np.ndarray,
    color_image: np.ndarray,
    fx: float, fy: float, cx: float, cy: float,
    camera2base: np.ndarray,
    mask: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    将深度图像转换为点云
    
    Args:
        depth_image: 深度图像 (H, W)
        color_image: 彩色图像 (H, W, 3)
        fx, fy, cx, cy: 相机内参
        camera2base: 相机到基座的变换矩阵 (4x4)
        mask: 可选的掩码
    
    Returns:
        点云数组 (N, 6) - [x, y, z, r, g, b]
    """
    height, width = depth_image.shape
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    Z = depth_image
    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy
    
    if mask is None:
        mask = np.ones_like(depth_image, dtype=bool)
    else:
        mask = mask.astype(bool)
    
    # 过滤无效深度
    valid_mask = mask & (depth_image > 0.001) & (depth_image < 1.2)
    
    point_cloud = np.dstack((X, Y, Z))
    point_cloud = point_cloud[valid_mask]
    color = color_image[valid_mask]
    
    # 转换到基座坐标系
    points_homogeneous = np.hstack((point_cloud, np.ones((point_cloud.shape[0], 1))))
    points_transformed = (camera2base @ points_homogeneous.T).T[:, :3]
    
    # 合并点和颜色
    merged = np.concatenate((points_transformed, color.astype(np.uint8)), axis=1)
    
    return merged


def calculate_normal_from_depth(
    depth: np.ndarray,
    fx: float, fy: float,
    transform: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    从深度图计算法线向量
    
    Args:
        depth: 深度图像 (H, W)
        fx, fy: 焦距
        transform: 可选的变换矩阵 (3x3 或 4x4)
    
    Returns:
        法线图像 (H, W, 3)
    """
    depth = depth.copy()
    depth[depth < 0.01] = 1e-5
    
    # 计算深度梯度
    dz_dv, dz_du = np.gradient(depth)
    
    # 计算空间梯度
    du_dx = fx / depth
    dv_dy = fy / depth
    
    dz_dx = dz_du * du_dx
    dz_dy = dz_dv * dv_dy
    
    # 叉积计算法线: (1,0,dz_dx) × (0,1,dz_dy) = (-dz_dx, -dz_dy, 1)
    normal_cross = np.dstack((-dz_dx, -dz_dy, np.ones_like(depth)))
    
    # 归一化
    normal_unit = normal_cross / (np.linalg.norm(normal_cross, axis=2, keepdims=True) + 1e-10)
    normal_unit[~np.isfinite(normal_unit).all(2)] = [0, 0, 1]
    
    # 应用变换（如果提供）
    if transform is not None:
        if transform.shape == (4, 4):
            transform = transform[:3, :3]
        normal_unit = normal_unit.reshape(-1, 3).T
        normal_unit = (transform @ normal_unit).T
        normal_unit = normal_unit.reshape(depth.shape + (3,))
    
    return normal_unit


def merge_point_clouds(
    point_clouds: List[np.ndarray],
    z_range: Optional[Tuple[float, float]] = None
) -> np.ndarray:
    """
    合并多个点云
    
    Args:
        point_clouds: 点云列表，每个为 (N, 6) 格式
        z_range: 可选的 z 轴范围过滤 (min_z, max_z)
    
    Returns:
        合并后的点云 (M, 6)
    """
    if not point_clouds:
        return np.empty((0, 6))
    
    merged = np.concatenate(point_clouds, axis=0)
    
    if z_range is not None:
        min_z, max_z = z_range
        z_mask = (merged[:, 2] >= min_z) & (merged[:, 2] <= max_z)
        merged = merged[z_mask]
    
    return merged


def color_icp_registration(
    source_points: np.ndarray,
    target_points: np.ndarray,
    voxel_radius: List[float] = [0.02, 0.01, 0.005],
    max_iter: List[int] = [30, 20, 10]
) -> np.ndarray:
    """
    使用彩色 ICP 进行点云配准
    
    Args:
        source_points: 源点云 (N, 6) - [x, y, z, r, g, b]
        target_points: 目标点云 (M, 6)
        voxel_radius: 体素下采样半径列表
        max_iter: 每个尺度的最大迭代次数
    
    Returns:
        变换矩阵 (4x4)
    """
    # 创建 Open3D 点云
    src = o3d.geometry.PointCloud()
    src.points = o3d.utility.Vector3dVector(source_points[:, :3])
    src.colors = o3d.utility.Vector3dVector(source_points[:, 3:] / 255.0)
    
    tar = o3d.geometry.PointCloud()
    tar.points = o3d.utility.Vector3dVector(target_points[:, :3])
    tar.colors = o3d.utility.Vector3dVector(target_points[:, 3:] / 255.0)
    
    current_transformation = np.eye(4)
    
    for scale in range(len(voxel_radius)):
        radius = voxel_radius[scale]
        iter_count = max_iter[scale]
        
        source_down = src.voxel_down_sample(radius)
        target_down = tar.voxel_down_sample(radius)
        
        source_down.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=radius * 2, max_nn=30)
        )
        target_down.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=radius * 2, max_nn=30)
        )
        
        result_icp = o3d.pipelines.registration.registration_colored_icp(
            source_down, target_down, radius, current_transformation,
            o3d.pipelines.registration.TransformationEstimationForColoredICP(),
            o3d.pipelines.registration.ICPConvergenceCriteria(
                relative_fitness=1e-6,
                relative_rmse=1e-6,
                max_iteration=iter_count
            )
        )
        current_transformation = result_icp.transformation
    
    return current_transformation


def project_points_3d_to_2d(
    points_3d: np.ndarray,
    intrinsic_matrix: np.ndarray,
    extrinsic_matrix: np.ndarray
) -> np.ndarray:
    """
    将 3D 点投影到 2D 图像平面
    
    Args:
        points_3d: 3D 点 (N, 3)
        intrinsic_matrix: 相机内参矩阵 (3x3)
        extrinsic_matrix: 相机外参矩阵 (4x4)
    
    Returns:
        2D 点坐标 (N, 2)
    """
    points_homogeneous = np.hstack([points_3d, np.ones((points_3d.shape[0], 1))])
    points_camera = (extrinsic_matrix @ points_homogeneous.T)[:3]
    points_2d_homogeneous = intrinsic_matrix @ points_camera
    points_2d = points_2d_homogeneous[:2, :] / points_2d_homogeneous[2, :]
    return points_2d.T


def get_convex_hull_mask(
    points_2d: np.ndarray,
    image_shape: Tuple[int, int]
) -> np.ndarray:
    """
    计算 2D 点的凸包并创建掩码
    
    Args:
        points_2d: 2D 点坐标 (N, 2)
        image_shape: 图像尺寸 (height, width)
    
    Returns:
        二值掩码 (H, W)
    """
    hull = cv2.convexHull(points_2d.astype(np.int32))
    mask = np.zeros(image_shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    return mask


def normalize_features(features: np.ndarray) -> np.ndarray:
    """归一化特征向量"""
    norms = np.linalg.norm(features, axis=-1, keepdims=True)
    return features / (norms + 1e-8)


def cosine_similarity(features1: np.ndarray, features2: np.ndarray) -> np.ndarray:
    """计算余弦相似度"""
    features1_norm = normalize_features(features1)
    features2_norm = normalize_features(features2)
    return np.sum(features1_norm * features2_norm, axis=-1)

