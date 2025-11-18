"""
AnyGrasp 示例代码
用于抓取检测
"""

import numpy as np
import open3d as o3d
from PIL import Image
import sys
import os

# 添加 AnyGrasp SDK 路径
sys.path.append('/home/luka/anygrasp_sdk/grasp_detection')

# Fix PyTorch 2.6+ weights_only issue
import torch as _torch
_original_load = _torch.load
def _patched_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)
_torch.load = _patched_load

try:
    from gsnet import AnyGrasp
    from graspnetAPI import GraspGroup
except ImportError as e:
    print(f"请确保 AnyGrasp SDK 已正确安装: {e}")
    print("路径: /home/luka/anygrasp_sdk/grasp_detection")


class AnyGraspDetector:
    def __init__(self, checkpoint_path, max_gripper_width=0.1, gripper_height=0.03):
        """
        初始化 AnyGrasp 检测器
        
        Args:
            checkpoint_path: 模型权重路径
            max_gripper_width: 最大夹爪宽度
            gripper_height: 夹爪高度
        """
        # 创建配置对象
        class Config:
            pass
        
        cfgs = Config()
        cfgs.checkpoint_path = checkpoint_path
        cfgs.max_gripper_width = max(0, min(0.1, max_gripper_width))
        cfgs.gripper_height = gripper_height
        cfgs.top_down_grasp = False
        cfgs.debug = False
        
        self.anygrasp = AnyGrasp(cfgs)
        self.anygrasp.load_net()
        print("AnyGrasp 检测器初始化成功")
    
    def detect_from_point_cloud(self, point_cloud, colors=None, lims=None):
        """
        从点云检测抓取姿态
        
        Args:
            point_cloud: numpy array, shape (N, 3)
            colors: numpy array, shape (N, 3), RGB 颜色 [0-1]
            lims: workspace limits [xmin, xmax, ymin, ymax, zmin, zmax]
        
        Returns:
            gg: GraspGroup 对象，包含检测到的抓取姿态
        """
        if colors is None:
            colors = np.ones_like(point_cloud)
        
        if lims is None:
            # 默认工作空间
            lims = [-1.0, 1.0, -1.0, 1.0, 0.0, 2.0]
        
        # 调用 AnyGrasp 进行检测
        gg = self.anygrasp.get_grasp(
            point_cloud.astype(np.float32),
            colors.astype(np.float32),
            lims=lims
        )
        
        if gg is not None:
            print(f"检测到 {len(gg)} 个抓取姿态")
        else:
            print("未检测到抓取姿态")
            gg = GraspGroup()
        
        return gg
    
    def detect_from_rgbd(self, rgb_image, depth_image, camera_intrinsics):
        """
        从 RGB-D 图像检测抓取姿态
        
        Args:
            rgb_image: numpy array, shape (H, W, 3)
            depth_image: numpy array, shape (H, W)
            camera_intrinsics: 相机内参矩阵
        
        Returns:
            grasps: 检测到的抓取姿态
        """
        # 将 RGBD 转换为点云
        point_cloud, colors = self.rgbd_to_point_cloud(
            rgb_image, depth_image, camera_intrinsics
        )
        
        # 检测抓取姿态
        return self.detect_from_point_cloud(point_cloud, colors)
    
    @staticmethod
    def rgbd_to_point_cloud(rgb_image, depth_image, intrinsics):
        """
        将 RGB-D 图像转换为点云
        
        Args:
            rgb_image: RGB 图像
            depth_image: 深度图像
            intrinsics: 相机内参
        
        Returns:
            points: 点云坐标
            colors: 点云颜色
        """
        h, w = depth_image.shape
        fx, fy, cx, cy = intrinsics['fx'], intrinsics['fy'], intrinsics['cx'], intrinsics['cy']
        
        # 创建像素坐标网格
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        
        # 转换为 3D 坐标
        z = depth_image
        x = (u - cx) * z / fx
        y = (v - cy) * z / fy
        
        # 组合为点云
        points = np.stack([x, y, z], axis=-1).reshape(-1, 3)
        colors = rgb_image.reshape(-1, 3)
        
        # 过滤无效点
        valid = (z.reshape(-1) > 0)
        points = points[valid]
        colors = colors[valid]
        
        return points, colors
    
    def visualize_grasps(self, point_cloud, grasps, num_grasps=10):
        """
        可视化抓取姿态
        
        Args:
            point_cloud: 点云
            grasps: 抓取姿态列表
            num_grasps: 显示的抓取数量
        """
        # 创建点云对象
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(point_cloud)
        
        # 创建可视化器
        vis = o3d.visualization.Visualizer()
        vis.create_window()
        vis.add_geometry(pcd)
        
        # 添加抓取姿态的可视化（简化版本）
        for i, grasp in enumerate(grasps[:num_grasps]):
            # 这里需要根据 AnyGrasp 的输出格式来绘制
            # 示例：绘制抓取中心点
            pass
        
        vis.run()
        vis.destroy_window()


def demo():
    """
    演示程序
    """
    # 配置路径
    checkpoint_path = "/home/luka/anygrasp_sdk/grasp_detection/log/checkpoint_detection.tar"
    
    # 检查文件是否存在
    if not os.path.exists(checkpoint_path):
        print(f"错误：模型文件不存在: {checkpoint_path}")
        checkpoint_path = "/home/luka/Desktop/checkpoint_detection.tar"
        if not os.path.exists(checkpoint_path):
            print(f"错误：备用模型文件也不存在: {checkpoint_path}")
            return
    
    print(f"使用模型: {checkpoint_path}")
    
    # 初始化检测器
    detector = AnyGraspDetector(checkpoint_path)
    
    # 示例：生成随机点云用于测试
    print("生成测试点云...")
    test_points = np.random.rand(1000, 3).astype(np.float32) * 0.2  # 0.2m范围内
    test_colors = np.random.rand(1000, 3).astype(np.float32)  # [0-1]范围
    
    # 检测抓取
    print("开始抓取检测...")
    gg = detector.detect_from_point_cloud(test_points, test_colors)
    
    print(f"完成！检测到 {len(gg)} 个抓取姿态")


if __name__ == "__main__":
    demo()
