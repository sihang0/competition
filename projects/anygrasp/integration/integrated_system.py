"""
集成 YOLOv11 和 AnyGrasp
先用 YOLO 检测目标，再用 AnyGrasp 生成抓取姿态
"""

import numpy as np
import cv2
import open3d as o3d
import sys
sys.path.append('/home/luka/competition/anygrasp_demo')
sys.path.append('/home/luka/competition/yolo_demo')
sys.path.append('/home/luka/anygrasp_sdk/grasp_detection')

from yolo_detector import YOLODetector

# 尝试导入 AnyGrasp，如果失败则设为 None
try:
    from anygrasp_detector import AnyGraspDetector
    ANYGRASP_AVAILABLE = True
except Exception as e:
    print(f"注意: AnyGrasp 不可用: {e}")
    AnyGraspDetector = None
    ANYGRASP_AVAILABLE = False


class IntegratedGraspSystem:
    def __init__(self, 
                 yolo_model_path='yolo11n.pt',
                 anygrasp_checkpoint_path=None,
                 anygrasp_license_path=None):
        """
        初始化集成抓取系统
        
        Args:
            yolo_model_path: YOLO 模型路径
            anygrasp_checkpoint_path: AnyGrasp 模型路径
            anygrasp_license_path: AnyGrasp 许可证路径
        """
        print("=== 初始化集成抓取系统 ===")
        
        # 初始化 YOLO 检测器
        print("1. 初始化 YOLOv11...")
        self.yolo = YOLODetector(yolo_model_path)
        
        # 初始化 AnyGrasp 检测器
        if anygrasp_checkpoint_path and ANYGRASP_AVAILABLE:
            print("2. 初始化 AnyGrasp...")
            try:
                self.anygrasp = AnyGraspDetector(anygrasp_checkpoint_path)
            except Exception as e:
                print(f"   AnyGrasp 初始化失败: {e}")
                self.anygrasp = None
        else:
            if not ANYGRASP_AVAILABLE:
                print("2. AnyGrasp 不可用（MinkowskiEngine未安装）")
            else:
                print("2. AnyGrasp 未初始化（需要提供模型路径）")
            self.anygrasp = None
        
        print("=== 系统初始化完成 ===\n")
    
    def process_rgbd(self, 
                     rgb_image, 
                     depth_image, 
                     camera_intrinsics,
                     target_class=None,
                     yolo_conf=0.25):
        """
        处理 RGB-D 图像，检测目标并生成抓取姿态
        
        Args:
            rgb_image: RGB 图像
            depth_image: 深度图像
            camera_intrinsics: 相机内参
            target_class: 目标类别（None 表示所有类别）
            yolo_conf: YOLO 置信度阈值
        
        Returns:
            results: 包含检测和抓取信息的字典
        """
        print("=== 开始处理 RGB-D 数据 ===")
        
        # Step 1: 使用 YOLO 检测目标
        print("1. YOLO 目标检测...")
        yolo_results = self.yolo.detect(rgb_image, conf=yolo_conf)
        detections = self.yolo.get_detection_info(yolo_results)
        print(f"   检测到 {len(detections)} 个目标")
        
        # Step 2: 为每个检测到的目标生成抓取姿态
        results = []
        
        for i, det in enumerate(detections):
            # 过滤目标类别
            if target_class is not None and det['class'] != target_class:
                continue
            
            print(f"\n2. 处理目标 {i+1}/{len(detections)}: {det['class_name']}")
            
            # 获取目标区域的边界框
            x1, y1, x2, y2 = map(int, det['bbox'])
            
            # 裁剪对应区域的 RGB 和深度图像
            roi_rgb = rgb_image[y1:y2, x1:x2]
            roi_depth = depth_image[y1:y2, x1:x2]
            
            # 如果有 AnyGrasp，生成抓取姿态
            if self.anygrasp:
                print("   生成抓取姿态...")
                
                # 将 ROI 转换为点云
                points, colors = self._rgbd_roi_to_pointcloud(
                    roi_rgb, roi_depth, camera_intrinsics, x1, y1
                )
                
                # 检测抓取姿态
                if len(points) > 0:
                    grasps = self.anygrasp.detect_from_point_cloud(points, colors)
                    print(f"   生成 {len(grasps)} 个抓取姿态")
                else:
                    grasps = []
                    print("   点云为空，跳过")
            else:
                grasps = None
                print("   AnyGrasp 未初始化，跳过抓取生成")
            
            # 保存结果
            result = {
                'detection': det,
                'bbox': [x1, y1, x2, y2],
                'grasps': grasps,
                'point_cloud': points if self.anygrasp else None
            }
            results.append(result)
        
        print("\n=== 处理完成 ===")
        return results
    
    def _rgbd_roi_to_pointcloud(self, roi_rgb, roi_depth, intrinsics, offset_x, offset_y):
        """
        将 ROI 区域的 RGB-D 转换为点云
        
        Args:
            roi_rgb: ROI 的 RGB 图像
            roi_depth: ROI 的深度图像
            intrinsics: 相机内参
            offset_x: ROI 在原图中的 x 偏移
            offset_y: ROI 在原图中的 y 偏移
        
        Returns:
            points: 点云坐标
            colors: 点云颜色
        """
        h, w = roi_depth.shape
        fx = intrinsics['fx']
        fy = intrinsics['fy']
        cx = intrinsics['cx'] - offset_x
        cy = intrinsics['cy'] - offset_y
        
        # 创建像素坐标网格
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        
        # 转换为 3D 坐标
        z = roi_depth.astype(np.float32) / 1000.0  # 假设深度单位是毫米
        x = (u - cx) * z / fx
        y = (v - cy) * z / fy
        
        # 组合为点云
        points = np.stack([x, y, z], axis=-1).reshape(-1, 3)
        colors = roi_rgb.reshape(-1, 3)
        
        # 过滤无效点
        valid = (z.reshape(-1) > 0) & (z.reshape(-1) < 10.0)  # 过滤 0-10m 范围内的点
        points = points[valid]
        colors = colors[valid]
        
        return points, colors
    
    def visualize_results(self, rgb_image, results, save_path=None):
        """
        可视化检测和抓取结果
        
        Args:
            rgb_image: 原始 RGB 图像
            results: 处理结果
            save_path: 保存路径
        """
        vis_image = rgb_image.copy()
        
        for result in results:
            # 绘制边界框
            x1, y1, x2, y2 = result['bbox']
            det = result['detection']
            
            # 绘制矩形
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # 绘制标签
            label = f"{det['class_name']}: {det['confidence']:.2f}"
            if result['grasps']:
                label += f" | {len(result['grasps'])} grasps"
            
            cv2.putText(vis_image, label, (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        if save_path:
            cv2.imwrite(save_path, vis_image)
            print(f"可视化结果已保存到: {save_path}")
        else:
            cv2.imshow('Integrated Results', vis_image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()


def demo():
    """
    演示程序
    """
    # 配置路径
    anygrasp_checkpoint = "/home/luka/Desktop/checkpoint_detection.tar"
    anygrasp_license = "/home/luka/Downloads/license/license.zip"
    
    # 初始化系统
    system = IntegratedGraspSystem(
        yolo_model_path='yolo11n.pt',
        anygrasp_checkpoint_path=anygrasp_checkpoint if Path(anygrasp_checkpoint).exists() else None,
        anygrasp_license_path=anygrasp_license if Path(anygrasp_license).exists() else None
    )
    
    # 加载测试数据
    print("\n=== 加载测试数据 ===")
    test_rgb_path = "/home/luka/competition/data/test_rgb.png"
    test_depth_path = "/home/luka/competition/data/test_depth.png"
    
    # 检查文件是否存在
    if not (Path(test_rgb_path).exists() and Path(test_depth_path).exists()):
        print("测试数据不存在，创建示例数据...")
        
        # 创建示例 RGB 图像
        rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        rgb[:, :] = [100, 100, 100]  # 灰色背景
        cv2.rectangle(rgb, (200, 150), (440, 330), (0, 255, 0), -1)  # 绿色物体
        cv2.imwrite(test_rgb_path, rgb)
        
        # 创建示例深度图像
        depth = np.ones((480, 640), dtype=np.uint16) * 1000  # 1m
        depth[150:330, 200:440] = 500  # 物体深度 0.5m
        cv2.imwrite(test_depth_path, depth)
        
        print(f"示例数据已创建:\n  RGB: {test_rgb_path}\n  Depth: {test_depth_path}")
    
    rgb_image = cv2.imread(test_rgb_path)
    depth_image = cv2.imread(test_depth_path, cv2.IMREAD_ANYDEPTH)
    
    # 相机内参（示例）
    camera_intrinsics = {
        'fx': 525.0,
        'fy': 525.0,
        'cx': 320.0,
        'cy': 240.0
    }
    
    # 处理数据
    results = system.process_rgbd(
        rgb_image,
        depth_image,
        camera_intrinsics,
        target_class=None,  # 检测所有类别
        yolo_conf=0.25
    )
    
    # 可视化结果
    print("\n=== 可视化结果 ===")
    system.visualize_results(
        rgb_image,
        results,
        save_path='/home/luka/competition/data/integrated_result.jpg'
    )
    
    print(f"\n总共处理了 {len(results)} 个目标")


if __name__ == "__main__":
    from pathlib import Path
    demo()
