#!/usr/bin/env python3
"""
YOLO + 3DGS + AnyGrasp 集成示例
展示如何将 3D Gaussian Splatting 与现有的 YOLO + AnyGrasp 系统结合
"""

import sys
import os
from pathlib import Path
import numpy as np
import torch
import cv2
from typing import Dict, List, Optional, Tuple

# 添加项目路径
sys.path.append(str(Path.home() / 'competition/projects/gaussian_splatting'))
sys.path.append(str(Path.home() / 'competition/projects/anygrasp'))
sys.path.append(str(Path.home() / 'competition/projects/yolo/demo'))

from gaussian_splatting_core import GaussianSplattingCore, GaussianSplattingConfig
from gaussian_utils import calculate_normal_from_depth, depth_image_to_point_cloud
from integrated_grasp_system import IntegratedGraspSystem


class YOLO3DGSAnyGraspSystem:
    """
    YOLO + 3DGS + AnyGrasp 集成系统
    
    工作流程：
    1. 使用 3DGS 重建场景并渲染特征/法线
    2. 使用 YOLO 检测目标物体
    3. 使用 3DGS 特征进行语义查询（可选）
    4. 使用 AnyGrasp 生成抓取候选
    5. 使用 3DGS 法线过滤不可行的抓取
    """
    
    def __init__(
        self,
        yolo_model_path: str,
        anygrasp_checkpoint: str,
        gs_checkpoint_path: Optional[str] = None,
        gs_config: Optional[GaussianSplattingConfig] = None,
        use_3dgs: bool = True,
        device: str = "cuda"
    ):
        """
        初始化集成系统
        
        Args:
            yolo_model_path: YOLO 模型路径
            anygrasp_checkpoint: AnyGrasp 检查点路径
            gs_checkpoint_path: 3DGS 模型检查点路径（可选）
            gs_config: 3DGS 配置（可选）
            use_3dgs: 是否使用 3DGS（如果为 False，则只使用 YOLO + AnyGrasp）
            device: 设备
        """
        self.device = device
        self.use_3dgs = use_3dgs
        
        print("=" * 70)
        print("🤖 初始化 YOLO + 3DGS + AnyGrasp 集成系统")
        print("=" * 70)
        
        # 初始化 YOLO + AnyGrasp 系统
        print("\n📦 加载 YOLO + AnyGrasp 系统...")
        self.grasp_system = IntegratedGraspSystem(
            yolo_model_path=yolo_model_path,
            anygrasp_checkpoint=anygrasp_checkpoint,
            device=device
        )
        
        # 初始化 3DGS（如果启用）
        self.gs_model = None
        if use_3dgs:
            if gs_checkpoint_path is None:
                print("⚠️ 未提供 3DGS 检查点路径，3DGS 功能将被禁用")
                self.use_3dgs = False
            else:
                try:
                    print("\n📦 加载 3DGS 模型...")
                    config = gs_config or GaussianSplattingConfig()
                    self.gs_model = GaussianSplattingCore(
                        config=config,
                        checkpoint_path=gs_checkpoint_path,
                        device=device
                    )
                    print("✓ 3DGS 模型加载成功")
                except Exception as e:
                    print(f"⚠️ 3DGS 模型加载失败: {e}")
                    print("   将仅使用 YOLO + AnyGrasp")
                    self.use_3dgs = False
                    self.gs_model = None
        
        print("\n" + "=" * 70)
        print("✓ 系统初始化完成")
        print(f"  - YOLO + AnyGrasp: ✓")
        print(f"  - 3DGS: {'✓' if self.use_3dgs else '✗'}")
        print("=" * 70)
    
    def process_frame(
        self,
        rgb_image: np.ndarray,
        depth_image: np.ndarray,
        camera_intrinsics: Dict[str, float],
        camera_extrinsics: Optional[np.ndarray] = None,
        target_class: Optional[str] = None
    ) -> Dict:
        """
        处理单帧图像
        
        Args:
            rgb_image: RGB 图像 (H, W, 3)
            depth_image: 深度图像 (H, W)
            camera_intrinsics: 相机内参 {'fx', 'fy', 'cx', 'cy'}
            camera_extrinsics: 相机外参矩阵 (4x4)，可选
            target_class: 目标类别名称（用于语义查询）
        
        Returns:
            包含检测结果、抓取候选、渲染结果等的字典
        """
        results = {
            'detections': None,
            'grasp_candidates': None,
            'gs_outputs': None,
            'filtered_grasps': None,
            'best_grasp': None
        }
        
        # 1. YOLO 检测
        print("\n🔍 步骤 1: YOLO 目标检测...")
        yolo_results = self.grasp_system.yolo(rgb_image, conf=0.4)
        detections = []
        for result in yolo_results:
            boxes = result.boxes
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i])
                conf = float(boxes.conf[i])
                bbox = boxes.xyxy[i].cpu().numpy()
                cls_name = self.grasp_system.yolo.names[cls_id]
                detections.append({
                    'class_id': cls_id,
                    'class_name': cls_name,
                    'confidence': conf,
                    'bbox': bbox
                })
        results['detections'] = detections
        print(f"  检测到 {len(detections)} 个物体")
        
        # 2. 3DGS 渲染（如果启用）
        if self.use_3dgs and self.gs_model is not None and camera_extrinsics is not None:
            print("\n🎨 步骤 2: 3DGS 场景渲染...")
            try:
                extrinsics_tensor = torch.from_numpy(camera_extrinsics).float().to(self.device)
                gs_outputs = self.gs_model.render(
                    camera_intrinsics=camera_intrinsics,
                    camera_extrinsics=extrinsics_tensor,
                    image_size=(rgb_image.shape[0], rgb_image.shape[1])
                )
                results['gs_outputs'] = {
                    'rgb': gs_outputs['rgb'].cpu().numpy(),
                    'depth': gs_outputs['depth'].cpu().numpy(),
                    'normal': gs_outputs['normal'].cpu().numpy(),
                    'feature': gs_outputs['feature'].cpu().numpy()
                }
                print("  ✓ 渲染完成（RGB、深度、法线、特征）")
            except Exception as e:
                print(f"  ⚠️ 渲染失败: {e}")
                results['gs_outputs'] = None
        
        # 3. AnyGrasp 抓取检测
        print("\n🤏 步骤 3: AnyGrasp 抓取检测...")
        try:
            # 使用集成系统进行抓取检测
            grasp_results = self.grasp_system.detect_grasps(
                rgb_image=rgb_image,
                depth_image=depth_image,
                intrinsics=camera_intrinsics
            )
            results['grasp_candidates'] = grasp_results
            print(f"  ✓ 生成 {len(grasp_results) if isinstance(grasp_results, list) else 'N/A'} 个抓取候选")
        except Exception as e:
            print(f"  ⚠️ 抓取检测失败: {e}")
            results['grasp_candidates'] = None
        
        # 4. 法线引导过滤（如果 3DGS 可用）
        if self.use_3dgs and results['gs_outputs'] is not None and results['grasp_candidates'] is not None:
            print("\n🔧 步骤 4: 法线引导过滤...")
            filtered_grasps = self._filter_grasps_by_normal(
                grasp_candidates=results['grasp_candidates'],
                normal_map=results['gs_outputs']['normal'],
                depth_map=results['gs_outputs']['depth']
            )
            results['filtered_grasps'] = filtered_grasps
            print(f"  ✓ 过滤后剩余 {len(filtered_grasps)} 个可行抓取")
        
        # 5. 选择最佳抓取
        if results['filtered_grasps']:
            results['best_grasp'] = results['filtered_grasps'][0]  # 选择第一个（通常按置信度排序）
        elif results['grasp_candidates']:
            results['best_grasp'] = results['grasp_candidates'][0]
        
        return results
    
    def _filter_grasps_by_normal(
        self,
        grasp_candidates: List[Dict],
        normal_map: np.ndarray,
        depth_map: np.ndarray,
        angle_threshold: float = 45.0
    ) -> List[Dict]:
        """
        使用法线图过滤不可行的抓取
        
        Args:
            grasp_candidates: 抓取候选列表
            normal_map: 法线图 (H, W, 3)
            depth_map: 深度图 (H, W, 1)
            angle_threshold: 允许的最大角度（度）
        
        Returns:
            过滤后的抓取列表
        """
        if not grasp_candidates:
            return []
        
        filtered = []
        angle_threshold_rad = np.radians(angle_threshold)
        
        for grasp in grasp_candidates:
            # 获取抓取位置（需要根据实际数据结构调整）
            if 'pose_6dof' in grasp:
                pose = grasp['pose_6dof']
                # 提取抓取位置（假设在图像坐标系中）
                # 这里需要根据实际的抓取位姿格式调整
                x, y = int(pose.get('x', 0)), int(pose.get('y', 0))
                
                if 0 <= y < normal_map.shape[0] and 0 <= x < normal_map.shape[1]:
                    # 获取该位置的法线
                    normal = normal_map[y, x]
                    
                    # 计算抓取方向与法线的夹角
                    # 这里需要根据实际的抓取方向计算
                    # 简化示例：假设抓取方向是 z 轴负方向
                    grasp_dir = np.array([0, 0, -1])
                    normal_norm = normal / (np.linalg.norm(normal) + 1e-8)
                    
                    # 计算角度
                    cos_angle = np.abs(np.dot(grasp_dir, normal_norm))
                    angle = np.arccos(np.clip(cos_angle, -1, 1))
                    
                    # 如果角度小于阈值，保留该抓取
                    if angle < angle_threshold_rad:
                        filtered.append(grasp)
                else:
                    # 位置超出范围，保留（或丢弃，根据需求）
                    filtered.append(grasp)
            else:
                # 没有位姿信息，保留
                filtered.append(grasp)
        
        return filtered
    
    def semantic_query(
        self,
        target_class: str,
        feature_map: np.ndarray,
        detections: List[Dict]
    ) -> Optional[Dict]:
        """
        使用 CLIP 特征进行语义查询（简化版）
        
        Args:
            target_class: 目标类别名称
            feature_map: 特征图 (H, W, feature_dim)
            detections: YOLO 检测结果
        
        Returns:
            匹配的检测结果（如果有）
        """
        # 这里需要实现 CLIP 特征匹配逻辑
        # 简化版：直接返回第一个匹配类别的检测
        for det in detections:
            if det['class_name'].lower() == target_class.lower():
                return det
        return None


def example_usage():
    """使用示例"""
    print("📝 YOLO + 3DGS + AnyGrasp 集成示例\n")
    
    # 配置路径
    yolo_model = Path.home() / "competition/yolo11n.pt"
    anygrasp_checkpoint = Path.home() / "Desktop/checkpoint_detection.tar"
    gs_checkpoint = None  # 需要提供实际的 3DGS 检查点路径
    
    # 初始化系统
    system = YOLO3DGSAnyGraspSystem(
        yolo_model_path=str(yolo_model),
        anygrasp_checkpoint=str(anygrasp_checkpoint),
        gs_checkpoint_path=gs_checkpoint,
        use_3dgs=(gs_checkpoint is not None),
        device="cuda"
    )
    
    # 模拟相机参数
    camera_intrinsics = {
        'fx': 385.86,
        'fy': 385.38,
        'cx': 325.68,
        'cy': 243.56
    }
    
    # 模拟图像（实际使用时从相机获取）
    rgb = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    depth = np.random.rand(480, 640).astype(np.float32) * 0.5 + 0.3
    
    # 相机外参（世界坐标系到相机坐标系）
    camera_extrinsics = np.eye(4)
    
    # 处理帧
    results = system.process_frame(
        rgb_image=rgb,
        depth_image=depth,
        camera_intrinsics=camera_intrinsics,
        camera_extrinsics=camera_extrinsics,
        target_class="Coffee"
    )
    
    # 输出结果
    print("\n" + "=" * 70)
    print("📊 处理结果")
    print("=" * 70)
    print(f"检测数量: {len(results['detections'])}")
    print(f"抓取候选: {len(results['grasp_candidates']) if results['grasp_candidates'] else 0}")
    print(f"过滤后抓取: {len(results['filtered_grasps']) if results['filtered_grasps'] else 0}")
    print(f"最佳抓取: {'✓' if results['best_grasp'] else '✗'}")


if __name__ == "__main__":
    example_usage()

