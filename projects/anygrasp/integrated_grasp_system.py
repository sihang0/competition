#!/usr/bin/env python3
"""
YOLO + AnyGrasp 智能抓取系统
结合目标检测和抓取位姿估计，输出最优六轴抓取位姿
"""

import sys
import os
import cv2
import numpy as np
from pathlib import Path
from types import SimpleNamespace
import open3d as o3d
from typing import List, Tuple, Dict, Optional

# 添加项目路径
sys.path.append(str(Path.home() / 'anygrasp_sdk'))
sys.path.append(str(Path.home() / 'anygrasp_sdk' / 'grasp_detection'))
sys.path.append(str(Path.home() / 'competition/projects/yolo/demo'))
sys.path.append(str(Path.home() / 'competition/projects/anygrasp/demo'))

from ultralytics import YOLO

# AnyGrasp 相关导入
ANYGRASP_AVAILABLE = False
try:
    from gsnet import AnyGrasp
    from graspnetAPI import GraspGroup
    ANYGRASP_AVAILABLE = True
except ImportError as e:
    print(f"⚠️ AnyGrasp 库导入失败: {e}")
    print("请确保 AnyGrasp SDK 已正确安装")
    # 创建虚拟类型以避免 NameError
    class GraspGroup:
        pass


class IntegratedGraspSystem:
    """YOLO + AnyGrasp 集成抓取系统"""
    
    def __init__(
        self,
        yolo_model_path: str,
        anygrasp_checkpoint: str,
        anygrasp_license: str = None,
        conf_threshold: float = 0.4,
        grasp_top_k: int = 5
    ):
        """
        初始化集成系统
        
        Args:
            yolo_model_path: YOLO 模型路径
            anygrasp_checkpoint: AnyGrasp 检测点路径
            anygrasp_license: AnyGrasp 许可证路径
            conf_threshold: YOLO 置信度阈值
            grasp_top_k: 保留的最佳抓取数量
        """
        print("=" * 60)
        print("🤖 初始化 YOLO + AnyGrasp 集成系统")
        print("=" * 60)
        
        # 初始化 YOLO
        print("\n📦 加载 YOLO 模型...")
        self.yolo = YOLO(yolo_model_path)
        self.conf_threshold = conf_threshold
        print(f"✓ YOLO 模型加载成功")
        print(f"  - 模型: {Path(yolo_model_path).name}")
        print(f"  - 置信度阈值: {conf_threshold}")
        
        # 初始化 AnyGrasp
        print("\n📦 加载 AnyGrasp 模型...")
        if ANYGRASP_AVAILABLE:
            def _is_probably_html(path: Path) -> bool:
                try:
                    with path.open('rb') as fh:
                        header = fh.read(256)
                except Exception as exc:  # pragma: no cover - diagnostics only
                    print(f"⚠️ 无法读取权重文件 {path}: {exc}")
                    return False
                header_stripped = header.lstrip().lower()
                return (header_stripped.startswith(b'<!doctype') or
                        header_stripped.startswith(b'<html') or
                        b'<html' in header_stripped)

            checkpoint_path = None
            if anygrasp_checkpoint:
                cp_candidate = Path(anygrasp_checkpoint).expanduser()
                if cp_candidate.is_dir():
                    cp_candidate = cp_candidate / 'checkpoint_detection.tar'
                if cp_candidate.exists() and cp_candidate.is_file():
                    if _is_probably_html(cp_candidate):
                        print(f"⚠️ 发现疑似网页而非权重文件: {cp_candidate}")
                    else:
                        checkpoint_path = cp_candidate
                else:
                    print(f"⚠️ 未在 {cp_candidate} 找到 checkpoint_detection.tar")

            if checkpoint_path is None:
                fallback_candidates = [
                    Path.home() / 'anygrasp_sdk' / 'grasp_detection' / 'log' / 'checkpoint_detection.tar',
                    Path.home() / 'anygrasp_sdk' / 'grasp_detection' / 'checkpoint_detection.tar',
                ]
                for candidate in fallback_candidates:
                    if not candidate.exists():
                        continue
                    if _is_probably_html(candidate):
                        print(f"⚠️ 发现疑似网页而非权重文件: {candidate}")
                        continue
                    checkpoint_path = candidate
                    print(f"✓ 自动匹配 AnyGrasp 权重: {candidate}")
                    break

            license_path = None
            if anygrasp_license:
                lp_candidate = Path(anygrasp_license).expanduser()
                if lp_candidate.is_dir():
                    lp_candidate = next((p for p in lp_candidate.glob('*.lic')), None)
                if lp_candidate and lp_candidate.suffix == '.zip':
                    print(f"⚠️ 检测到压缩许可证 {lp_candidate}，请先解压得到 .lic 文件")
                elif lp_candidate and lp_candidate.exists():
                    license_path = lp_candidate
                else:
                    print(f"⚠️ 未找到许可证文件: {lp_candidate}")

            if license_path is None:
                search_dirs = []
                if checkpoint_path:
                    search_dirs.append(checkpoint_path.parent / 'license')
                search_dirs.extend([
                    Path.home() / 'anygrasp_sdk' / 'grasp_detection' / 'license',
                    Path.home() / 'anygrasp_sdk' / 'license'
                ])

                for directory in search_dirs:
                    if not directory or not directory.exists():
                        continue
                    lic_file = next((p for p in directory.glob('*.lic')), None)
                    if lic_file:
                        license_path = lic_file
                        print(f"✓ 自动找到许可证: {license_path}")
                        break
                    zip_file = next((p for p in directory.glob('*.zip')), None)
                    if zip_file:
                        print(f"⚠️ 检测到压缩许可证 {zip_file}，请先解压得到 .lic 文件")

            if checkpoint_path is None:
                print("❌ 未能定位有效的 AnyGrasp 模型权重，请检查 checkpoint_detection.tar 下载是否完整")
                self.anygrasp = None
            else:
                cfgs = SimpleNamespace(
                    checkpoint_path=str(checkpoint_path),
                    max_gripper_width=0.1,
                    gripper_height=0.03,
                    top_down_grasp=False,
                    debug=False
                )

                if license_path and license_path.exists():
                    cfgs.license_path = str(license_path)
                else:
                    print("⚠️ 未提供 .lic 许可证，将尝试使用默认激活信息")

                try:
                    self.anygrasp = AnyGrasp(cfgs)
                    self.anygrasp.load_net()
                    print(f"✓ AnyGrasp 模型加载成功")
                    print(f"  - Checkpoint: {checkpoint_path.name}")
                except Exception as e:
                    print(f"❌ AnyGrasp 加载失败: {e}")
                    self.anygrasp = None
        else:
            print(f"⚠️ AnyGrasp 不可用，将只运行 YOLO 检测")
            self.anygrasp = None
        
        self.grasp_top_k = grasp_top_k
        print(f"\n✓ 系统初始化完成")
        print(f"  - 保留前 {grasp_top_k} 个最佳抓取")
        print("=" * 60 + "\n")
    
    def detect_objects(
        self,
        rgb_image: np.ndarray,
        target_class: Optional[str] = None
    ) -> List[Dict]:
        """
        使用 YOLO 检测目标
        
        Args:
            rgb_image: RGB 图像 (H, W, 3)
            target_class: 目标类别名称，None 表示所有类别
        
        Returns:
            检测结果列表，每个包含 bbox, center, conf, class_name
        """
        print("🎯 YOLO 目标检测...")

        if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
            raise ValueError(
                f"YOLO 检测输入必须是 3 通道彩色图像，当前形状为 {rgb_image.shape}"
            )

        # Ultralytics YOLO 预期 BGR 排列，这里将 RGB 转回 BGR
        image_bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)

        def _run_inference(conf_threshold: float):
            results_inner = self.yolo.predict(
                image_bgr,
                conf=conf_threshold,
                verbose=False
            )

            detections_inner = []
            for result in results_inner:
                for box in result.boxes:
                    cls_id_inner = int(box.cls[0])
                    cls_name_inner = result.names[cls_id_inner]
                    conf_inner = float(box.conf[0])
                    xyxy_inner = box.xyxy[0].cpu().numpy()

                    if target_class and cls_name_inner != target_class:
                        continue

                    x1_inner, y1_inner, x2_inner, y2_inner = xyxy_inner
                    center_x_inner = (x1_inner + x2_inner) / 2
                    center_y_inner = (y1_inner + y2_inner) / 2

                    detections_inner.append({
                        'bbox': xyxy_inner,
                        'center': np.array([center_x_inner, center_y_inner]),
                        'confidence': conf_inner,
                        'class_name': cls_name_inner,
                        'class_id': cls_id_inner
                    })

            return detections_inner

        detections = _run_inference(self.conf_threshold)

        # 如果第一次未检测到目标，自动尝试降低置信度阈值
        if not detections and self.conf_threshold > 0.25:
            fallback_conf = max(0.2, self.conf_threshold * 0.6)
            print(f"  ⚠️ 未检测到目标，尝试降低阈值至 {fallback_conf:.2f}")
            detections = _run_inference(fallback_conf)
            if detections:
                print(f"  ✓ 降阈后检测到 {len(detections)} 个目标 (阈值 {fallback_conf:.2f})")
            else:
                print("  ⚠️ 降低阈值后仍未检测到目标，建议检查光照或使用 --conf 调整阈值")

        print(f"  ✓ 检测到 {len(detections)} 个目标")
        for i, det in enumerate(detections):
            print(f"    [{i+1}] {det['class_name']}: {det['confidence']:.3f} "
                  f"@ ({det['center'][0]:.0f}, {det['center'][1]:.0f})")
        
        return detections
    
    def extract_object_pointcloud(
        self,
        points: np.ndarray,
        colors: np.ndarray,
        depth_image: np.ndarray,
        bbox: np.ndarray,
        intrinsics: Dict,
        margin: int = 20
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        根据 YOLO 检测框提取目标点云
        
        Args:
            points: 完整点云 (N, 3)
            colors: 点云颜色 (N, 3)
            depth_image: 深度图 (H, W)
            bbox: 检测框 [x1, y1, x2, y2]
            intrinsics: 相机内参
            margin: 边界扩展像素
        
        Returns:
            目标点云和颜色
        """
        x1, y1, x2, y2 = bbox.astype(int)
        
        # 添加边界扩展
        h, w = depth_image.shape
        x1 = max(0, x1 - margin)
        y1 = max(0, y1 - margin)
        x2 = min(w, x2 + margin)
        y2 = min(h, y2 + margin)
        
        # 创建掩码
        mask = np.zeros((h, w), dtype=bool)
        mask[y1:y2, x1:x2] = True
        
        # 提取点云
        if points.shape[0] == h * w:
            # 点云是展平的
            mask_flat = mask.flatten()
            object_points = points[mask_flat]
            object_colors = colors[mask_flat]
        else:
            # 需要根据深度图重新生成
            print("  ⚠️ 需要重新生成点云（待实现）")
            object_points = points
            object_colors = colors
        
        # 过滤无效点
        valid_mask = np.all(np.isfinite(object_points), axis=1)
        object_points = object_points[valid_mask]
        object_colors = object_colors[valid_mask]
        
        print(f"  ✓ 提取目标点云: {len(object_points)} 个点")
        
        return object_points, object_colors
    
    def estimate_workspace_limits(
        self,
        points: np.ndarray,
        padding: float = 0.01,
        min_extent: float = 0.03
    ) -> List[float]:
        """
        根据目标点云估计工作空间范围 (xmin, xmax, ymin, ymax, zmin, zmax)

        Args:
            points: 目标点云 (N, 3)
            padding: 在 min/max 基础上增加的安全余量 (米)
            min_extent: 每个轴的最小跨度，防止上下限相同

        Returns:
            六维工作空间范围列表
        """
        if points.size == 0:
            return [-0.15, 0.15, -0.15, 0.15, 0.05, 0.5]

        bounds_min = points.min(axis=0) - padding
        bounds_max = points.max(axis=0) + padding

        for axis in range(3):
            extent = bounds_max[axis] - bounds_min[axis]
            if extent < min_extent:
                center = (bounds_min[axis] + bounds_max[axis]) / 2.0
                half = min_extent / 2.0
                bounds_min[axis] = center - half
                bounds_max[axis] = center + half

        bounds_min[2] = max(0.0, bounds_min[2])

        workspace_limits = [
            float(bounds_min[0]), float(bounds_max[0]),
            float(bounds_min[1]), float(bounds_max[1]),
            float(bounds_min[2]), float(bounds_max[2])
        ]

        return workspace_limits
    
    def compute_grasps(
        self,
        points: np.ndarray,
        colors: np.ndarray,
        workspace_limits: Optional[List[float]] = None
    ) -> GraspGroup:
        """
        使用 AnyGrasp 计算抓取位姿
        
        Args:
            points: 点云 (N, 3)
            colors: 颜色 (N, 3)
        
        Returns:
            抓取位姿组
        """
        if self.anygrasp is None:
            print("❌ AnyGrasp 未初始化")
            return None
        
        print("🤖 AnyGrasp 计算抓取位姿...")

        if workspace_limits is None:
            workspace_limits = self.estimate_workspace_limits(points)

        if len(workspace_limits) != 6:
            raise ValueError(
                f"workspace_limits 长度必须为 6，但当前为 {len(workspace_limits)}"
            )

        workspace_array = np.array(workspace_limits, dtype=np.float32)
        if not np.all(np.isfinite(workspace_array)):
            raise ValueError(f"workspace_limits 含有无效数值: {workspace_limits}")

        # AnyGrasp 推理
        gg, _ = self.anygrasp.get_grasp(
            points.astype(np.float32),
            colors.astype(np.float32),
            lims=workspace_array.tolist(),
            apply_object_mask=False,
            dense_grasp=False
        )
        
        if gg is None or len(gg) == 0:
            print("  ❌ 未找到有效抓取")
            return None
        
        # NMS 去重
        gg = gg.nms(0.03, 30.0 / 180.0 * np.pi)
        
        # 按置信度排序
        gg = gg.sort_by_score()
        
        # 保留前 k 个
        if len(gg) > self.grasp_top_k:
            gg = gg[0:self.grasp_top_k]
        
        print(f"  ✓ 找到 {len(gg)} 个高质量抓取")
        
        return gg
    
    def select_best_grasp(
        self,
        grasps: GraspGroup,
        object_center_2d: np.ndarray,
        object_center_3d: np.ndarray,
        intrinsics: Dict
    ) -> Dict:
        """
        选择最佳抓取位姿
        结合 YOLO 中心点和 AnyGrasp 置信度
        
        Args:
            grasps: 抓取位姿组
            object_center_2d: 目标在图像中的中心点 (2,)
            object_center_3d: 目标在 3D 空间的中心点 (3,)
            intrinsics: 相机内参
        
        Returns:
            最佳抓取信息字典
        """
        print("🎯 选择最佳抓取位姿...")
        print(f"  📊 候选抓取数量: {len(grasps)}")
        
        # 先打印所有抓取的置信度，用于调试
        print("  📋 所有抓取候选的置信度:")
        for i, grasp in enumerate(grasps):
            print(f"    [{i+1}] Conf: {grasp.score:.4f}")
        
        best_grasp = None
        best_score = -np.inf
        
        for i, grasp in enumerate(grasps):
            # 获取抓取信息
            translation = grasp.translation  # (3,)
            rotation = grasp.rotation_matrix  # (3, 3)
            confidence = grasp.score
            width = grasp.width
            depth = grasp.depth
            
            # 计算抓取点到目标中心的距离（3D）
            distance_3d = np.linalg.norm(translation - object_center_3d)
            
            # 将抓取点投影到图像平面
            grasp_2d = self.project_to_image(translation, intrinsics)
            
            # 计算抓取点到目标中心的距离（2D）
            distance_2d = np.linalg.norm(grasp_2d - object_center_2d)
            
            # 综合评分：置信度高 + 距离近
            # 距离权重：越近越好，使用倒数
            distance_weight = 1.0 / (1.0 + distance_3d)
            
            # 综合评分
            score = confidence * 0.7 + distance_weight * 0.3
            
            print(f"    [{i+1}] Conf: {confidence:.3f}, "
                  f"Dist3D: {distance_3d:.3f}m, "
                  f"Dist2D: {distance_2d:.1f}px, "
                  f"Score: {score:.3f}")
            
            if score > best_score:
                best_score = score
                best_grasp = {
                    'translation': translation,
                    'rotation': rotation,
                    'confidence': confidence,
                    'width': width,
                    'depth': depth,
                    'score': score,
                    'distance_3d': distance_3d,
                    'distance_2d': distance_2d,
                    'index': i
                }
        
        if best_grasp:
            print(f"\n  ✓ 最佳抓取: 第 {best_grasp['index']+1} 个")
            print(f"    - 置信度: {best_grasp['confidence']:.3f}")
            print(f"    - 综合评分: {best_grasp['score']:.3f}")
            print(f"    - 3D 距离: {best_grasp['distance_3d']:.3f} m")
            print(f"    - 抓取宽度: {best_grasp['width']:.3f} m")
        
        return best_grasp
    
    def project_to_image(
        self,
        point_3d: np.ndarray,
        intrinsics: Dict
    ) -> np.ndarray:
        """
        将 3D 点投影到图像平面
        
        Args:
            point_3d: 3D 点 (3,)
            intrinsics: 相机内参
        
        Returns:
            2D 点 (2,)
        """
        fx = intrinsics['fx']
        fy = intrinsics['fy']
        cx = intrinsics['cx']
        cy = intrinsics['cy']
        
        x, y, z = point_3d
        if z < 1e-6:
            z = 1e-6
        
        u = fx * x / z + cx
        v = fy * y / z + cy
        
        return np.array([u, v])
    
    def rotation_matrix_to_euler(
        self,
        R: np.ndarray
    ) -> np.ndarray:
        """
        旋转矩阵转欧拉角 (ZYX 顺序)
        
        Args:
            R: 旋转矩阵 (3, 3)
        
        Returns:
            欧拉角 [roll, pitch, yaw] (弧度)
        """
        sy = np.sqrt(R[0, 0]**2 + R[1, 0]**2)
        
        singular = sy < 1e-6
        
        if not singular:
            roll = np.arctan2(R[2, 1], R[2, 2])
            pitch = np.arctan2(-R[2, 0], sy)
            yaw = np.arctan2(R[1, 0], R[0, 0])
        else:
            roll = np.arctan2(-R[1, 2], R[1, 1])
            pitch = np.arctan2(-R[2, 0], sy)
            yaw = 0
        
        return np.array([roll, pitch, yaw])
    
    def get_6dof_pose(
        self,
        grasp: Dict
    ) -> Dict:
        """
        获取六轴抓取位姿
        
        Args:
            grasp: 抓取信息字典
        
        Returns:
            六轴位姿 {position, euler_angles, rotation_matrix}
        """
        translation = grasp['translation']
        rotation = grasp['rotation']
        
        # 转换为欧拉角
        euler = self.rotation_matrix_to_euler(rotation)
        
        pose_6dof = {
            'position': {
                'x': float(translation[0]),
                'y': float(translation[1]),
                'z': float(translation[2])
            },
            'euler_angles': {
                'roll': float(euler[0]),
                'pitch': float(euler[1]),
                'yaw': float(euler[2])
            },
            'euler_degrees': {
                'roll': float(np.degrees(euler[0])),
                'pitch': float(np.degrees(euler[1])),
                'yaw': float(np.degrees(euler[2]))
            },
            'rotation_matrix': rotation.tolist(),
            'confidence': float(grasp['confidence']),
            'grasp_width': float(grasp['width']),
            'grasp_depth': float(grasp['depth'])
        }
        
        return pose_6dof
    
    def process(
        self,
        rgb_image: np.ndarray,
        depth_image: np.ndarray,
        points: np.ndarray,
        colors: np.ndarray,
        intrinsics: Dict,
        target_class: Optional[str] = None,
        visualize: bool = True,
        visualize_3d: bool = False,
        visualize_3d_top_k: Optional[int] = None
    ) -> List[Dict]:
        """
        完整处理流程
        
        Args:
            rgb_image: RGB 图像 (H, W, 3)
            depth_image: 深度图 (H, W)
            points: 点云 (N, 3)
            colors: 颜色 (N, 3)
            intrinsics: 相机内参 {fx, fy, cx, cy}
            target_class: 目标类别
            visualize: 是否可视化
        
        Returns:
            每个检测目标的最佳抓取位姿列表
        """
        print("\n" + "=" * 60)
        print("🚀 开始处理")
        print("=" * 60 + "\n")
        
        results = []
        
        # 1. YOLO 检测
        detections = self.detect_objects(rgb_image, target_class)
        
        if len(detections) == 0:
            print("\n❌ 未检测到目标")
            return results
        
        # 2. 对每个检测目标处理
        for idx, detection in enumerate(detections):
            print(f"\n{'='*60}")
            print(f"📦 处理目标 {idx+1}/{len(detections)}: {detection['class_name']}")
            print(f"{'='*60}")
            
            # 提取目标点云
            object_points, object_colors = self.extract_object_pointcloud(
                points, colors, depth_image,
                detection['bbox'], intrinsics
            )
            
            if len(object_points) < 100:
                print("  ⚠️ 点云太少，跳过")
                continue
            
            # 计算目标 3D 中心
            object_center_3d = np.mean(object_points, axis=0)
            print(f"  ✓ 目标 3D 中心: "
                  f"({object_center_3d[0]:.3f}, "
                  f"{object_center_3d[1]:.3f}, "
                  f"{object_center_3d[2]:.3f})")
            
            # 计算抓取位姿
            workspace_limits = self.estimate_workspace_limits(object_points)
            print("  ✓ 工作空间范围:")
            print("    x: [{:.3f}, {:.3f}]".format(workspace_limits[0], workspace_limits[1]))
            print("    y: [{:.3f}, {:.3f}]".format(workspace_limits[2], workspace_limits[3]))
            print("    z: [{:.3f}, {:.3f}]".format(workspace_limits[4], workspace_limits[5]))

            grasps = self.compute_grasps(
                object_points,
                object_colors,
                workspace_limits=workspace_limits
            )
            
            if grasps is None or len(grasps) == 0:
                print("  ⚠️ 未找到有效抓取，跳过")
                continue
            
            # 选择最佳抓取
            best_grasp = self.select_best_grasp(
                grasps,
                detection['center'],
                object_center_3d,
                intrinsics
            )
            
            if best_grasp is None:
                print("  ⚠️ 未找到最佳抓取，跳过")
                continue
            
            # 获取六轴位姿
            pose_6dof = self.get_6dof_pose(best_grasp)
            
            # 组合结果
            result = {
                'detection': detection,
                'grasp': best_grasp,
                'pose_6dof': pose_6dof,
                'object_center_3d': object_center_3d,
                'object_pointcloud': {
                    'points': object_points,
                    'colors': object_colors
                },
                'workspace_limits': workspace_limits,
                'grasps_group': grasps
            }
            results.append(result)
            
            # 打印六轴位姿
            self.print_6dof_pose(pose_6dof, detection['class_name'])
        
        print("\n" + "=" * 60)
        print(f"✅ 处理完成: 成功处理 {len(results)}/{len(detections)} 个目标")
        print("=" * 60 + "\n")
        
        # 可视化
        if visualize and len(results) > 0:
            self.visualize_results(rgb_image, results)

        if visualize_3d and len(results) > 0:
            self.visualize_results_3d(
                points,
                colors,
                results,
                top_k=visualize_3d_top_k
            )
        
        return results
    
    def visualize_results_3d(
        self,
        scene_points: np.ndarray,
        scene_colors: np.ndarray,
        results: List[Dict],
        top_k: Optional[int] = None
    ):
        """使用 Open3D 可视化点云及抓取夹爪"""

        if len(results) == 0:
            print("⚠️ 无抓取结果，跳过 3D 可视化")
            return

        if scene_points is None or scene_points.size == 0:
            print("⚠️ 场景点云为空，跳过 3D 可视化")
            return

        colors = scene_colors.astype(np.float32)
        if colors.max() > 1.0:
            colors = np.clip(colors / 255.0, 0.0, 1.0)

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(scene_points)
        pcd.colors = o3d.utility.Vector3dVector(colors)

        geometries = [
            pcd,
            o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=[0, 0, 0])
        ]

        for idx, result in enumerate(results, 1):
            grasps = result.get('grasps_group')
            if grasps is None or len(grasps) == 0:
                continue

            grasp_subset = grasps
            if top_k is not None and len(grasps) > top_k:
                grasp_subset = grasps[:top_k]

            try:
                grippers = grasp_subset.to_open3d_geometry_list()
                geometries.extend(grippers)
                print(f"  ✓ 目标 #{idx} 添加 {len(grippers)} 个夹爪几何体")
            except Exception as exc:
                print(f"⚠️ 目标 #{idx} 生成 3D 夹爪失败: {exc}")

        print("\n🪄 正在打开 AnyGrasp 三维可视化窗口 (关闭窗口以继续)...")
        o3d.visualization.draw_geometries(
            geometries,
            window_name="AnyGrasp 3D Gripper View",
            width=1280,
            height=720,
            left=120,
            top=80
        )

    def print_6dof_pose(self, pose: Dict, object_name: str):
        """打印六轴位姿"""
        print(f"\n  🎯 {object_name} 最佳抓取六轴位姿:")
        print(f"  {'─'*56}")
        print(f"  📍 位置 (Position):")
        print(f"     X: {pose['position']['x']:>8.4f} m")
        print(f"     Y: {pose['position']['y']:>8.4f} m")
        print(f"     Z: {pose['position']['z']:>8.4f} m")
        print(f"\n  🔄 姿态 (Orientation - Euler ZYX):")
        print(f"     Roll:  {pose['euler_degrees']['roll']:>8.2f}° "
              f"({pose['euler_angles']['roll']:>7.4f} rad)")
        print(f"     Pitch: {pose['euler_degrees']['pitch']:>8.2f}° "
              f"({pose['euler_angles']['pitch']:>7.4f} rad)")
        print(f"     Yaw:   {pose['euler_degrees']['yaw']:>8.2f}° "
              f"({pose['euler_angles']['yaw']:>7.4f} rad)")
        print(f"\n  📊 抓取质量:")
        print(f"     置信度: {pose['confidence']:.3f}")
        print(f"     抓取宽度: {pose['grasp_width']*1000:.1f} mm")
        print(f"     抓取深度: {pose['grasp_depth']*1000:.1f} mm")
        print(f"  {'─'*56}")
    
    def visualize_results(self, rgb_image: np.ndarray, results: List[Dict]):
        """可视化检测和抓取结果"""
        vis_image = rgb_image.copy()
        
        for result in results:
            detection = result['detection']
            pose = result['pose_6dof']
            
            # 绘制检测框
            bbox = detection['bbox'].astype(int)
            x1, y1, x2, y2 = bbox
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # 绘制中心点
            center = detection['center'].astype(int)
            cv2.circle(vis_image, tuple(center), 5, (0, 0, 255), -1)
            
            # 绘制标签
            label = f"{detection['class_name']} {detection['confidence']:.2f}"
            cv2.putText(vis_image, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # 绘制抓取信息
            grasp_info = f"Grasp: {pose['confidence']:.2f}"
            cv2.putText(vis_image, grasp_info, (x1, y2 + 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        
        cv2.imshow('YOLO + AnyGrasp Results', vis_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def main():
    """演示程序"""
    print("\n" + "=" * 60)
    print("🤖 YOLO + AnyGrasp 智能抓取系统 - 演示")
    print("=" * 60 + "\n")
    
    # 配置路径
    yolo_model = str(Path.home() / 'competition/projects/yolo/pen_detection/runs/pen_detection6/weights/best.pt')
    anygrasp_checkpoint = str(Path.home() / 'anygrasp_sdk/grasp_detection/checkpoint_detection.tar')
    anygrasp_license = str(Path.home() / 'anygrasp_sdk/license/license.zip')
    
    # 检查文件
    if not Path(yolo_model).exists():
        print(f"❌ YOLO 模型不存在: {yolo_model}")
        return
    
    if not Path(anygrasp_checkpoint).exists():
        print(f"❌ AnyGrasp checkpoint 不存在: {anygrasp_checkpoint}")
        print("⚠️ 将只运行 YOLO 检测部分")
        anygrasp_checkpoint = None
    
    # 初始化系统
    try:
        system = IntegratedGraspSystem(
            yolo_model_path=yolo_model,
            anygrasp_checkpoint=anygrasp_checkpoint,
            anygrasp_license=anygrasp_license,
            conf_threshold=0.5,
            grasp_top_k=5
        )
    except Exception as e:
        print(f"❌ 系统初始化失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n💡 使用说明:")
    print("  1. 准备 RGB 图像、深度图和点云数据")
    print("  2. 调用 system.process() 进行处理")
    print("  3. 获取六轴抓取位姿")
    print("\n示例代码请查看脚本末尾的注释")
    print("\n" + "=" * 60 + "\n")


if __name__ == "__main__":
    main()


"""
使用示例:

# 1. 初始化系统
system = IntegratedGraspSystem(
    yolo_model_path='path/to/best.pt',
    anygrasp_checkpoint='path/to/checkpoint_detection.tar',
    anygrasp_license='path/to/license.zip',
    conf_threshold=0.5,
    grasp_top_k=5
)

# 2. 准备数据（从 RealSense 或其他相机）
rgb_image = ...  # (H, W, 3) numpy array
depth_image = ...  # (H, W) numpy array
points = ...  # (N, 3) numpy array, 单位: 米
colors = ...  # (N, 3) numpy array, 0-1 范围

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
    target_class='pen',  # 或 None 检测所有类别
    visualize=True
)

# 5. 获取结果
for result in results:
    detection = result['detection']
    pose_6dof = result['pose_6dof']
    
    # 六轴位姿
    x = pose_6dof['position']['x']
    y = pose_6dof['position']['y']
    z = pose_6dof['position']['z']
    roll = pose_6dof['euler_angles']['roll']
    pitch = pose_6dof['euler_angles']['pitch']
    yaw = pose_6dof['euler_angles']['yaw']
    
    print(f"目标: {detection['class_name']}")
    print(f"位置: ({x:.3f}, {y:.3f}, {z:.3f})")
    print(f"姿态: ({roll:.3f}, {pitch:.3f}, {yaw:.3f})")
    print(f"置信度: {pose_6dof['confidence']:.3f}")
"""
