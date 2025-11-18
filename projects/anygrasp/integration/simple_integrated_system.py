"""
简化版集成系统 - 仅包含 YOLO
等待 MinkowskiEngine 安装完成后可以添加 AnyGrasp
"""

import numpy as np
import cv2
import sys
sys.path.append('/home/luka/competition/yolo_demo')

from yolo_detector import YOLODetector


class SimpleIntegratedSystem:
    def __init__(self, yolo_model_path='yolo11n.pt'):
        """
        初始化简化集成系统（仅 YOLO）
        
        Args:
            yolo_model_path: YOLO 模型路径
        """
        print("=== 初始化集成系统（简化版）===")
        print("1. 初始化 YOLOv11...")
        self.yolo = YOLODetector(yolo_model_path)
        print("=== 系统初始化完成 ===\n")
    
    def process_rgbd(self, rgb_image, depth_image, camera_intrinsics, target_class=None, yolo_conf=0.25):
        """
        处理 RGB-D 图像，检测目标
        
        Args:
            rgb_image: RGB 图像
            depth_image: 深度图像
            camera_intrinsics: 相机内参
            target_class: 目标类别（None 表示所有类别）
            yolo_conf: YOLO 置信度阈值
        
        Returns:
            results: 包含检测信息的列表
        """
        print("=== 开始处理 RGB-D 数据 ===")
        
        # YOLO 目标检测
        print("1. YOLO 目标检测...")
        yolo_results = self.yolo.detect(rgb_image, conf=yolo_conf)
        detections = self.yolo.get_detection_info(yolo_results)
        print(f"   检测到 {len(detections)} 个目标")
        
        # 处理每个检测到的目标
        results = []
        for i, det in enumerate(detections):
            if target_class is not None and det['class'] != target_class:
                continue
            
            print(f"\n2. 处理目标 {i+1}/{len(detections)}: {det['class_name']}")
            
            x1, y1, x2, y2 = map(int, det['bbox'])
            
            # 裁剪对应区域
            roi_rgb = rgb_image[y1:y2, x1:x2]
            roi_depth = depth_image[y1:y2, x1:x2]
            
            # 计算深度统计
            valid_depth = roi_depth[roi_depth > 0]
            if len(valid_depth) > 0:
                avg_depth = np.mean(valid_depth) / 1000.0  # 转换为米
                print(f"   平均深度: {avg_depth:.2f}m")
            else:
                avg_depth = None
            
            result = {
                'detection': det,
                'bbox': [x1, y1, x2, y2],
                'avg_depth': avg_depth,
                'roi_shape': roi_rgb.shape
            }
            results.append(result)
        
        print("\n=== 处理完成 ===")
        return results
    
    def visualize_results(self, rgb_image, results, save_path=None):
        """
        可视化检测结果
        """
        vis_image = rgb_image.copy()
        
        for result in results:
            x1, y1, x2, y2 = result['bbox']
            det = result['detection']
            
            # 绘制矩形
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # 绘制标签
            label = f"{det['class_name']}: {det['confidence']:.2f}"
            if result['avg_depth']:
                label += f" | {result['avg_depth']:.2f}m"
            
            cv2.putText(vis_image, label, (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        if save_path:
            cv2.imwrite(save_path, vis_image)
            print(f"可视化结果已保存到: {save_path}")
        else:
            cv2.imshow('Results', vis_image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()


def demo():
    """
    演示程序
    """
    from pathlib import Path
    
    print("=== 简化版集成系统演示 ===\n")
    
    # 初始化系统
    system = SimpleIntegratedSystem('yolo11n.pt')
    
    # 加载测试数据
    test_rgb_path = "/home/luka/competition/data/bus.jpg"
    
    if not Path(test_rgb_path).exists():
        print(f"测试图像不存在: {test_rgb_path}")
        return
    
    rgb_image = cv2.imread(test_rgb_path)
    h, w = rgb_image.shape[:2]
    
    # 创建模拟深度图
    depth_image = np.ones((h, w), dtype=np.uint16) * 2000  # 背景 2m
    center_h, center_w = h//2, w//2
    depth_image[center_h-100:center_h+100, center_w-150:center_w+150] = 1000  # 中心物体 1m
    
    # 相机内参
    camera_intrinsics = {
        'fx': 525.0,
        'fy': 525.0,
        'cx': w/2,
        'cy': h/2
    }
    
    # 处理数据
    results = system.process_rgbd(rgb_image, depth_image, camera_intrinsics)
    
    # 可视化
    system.visualize_results(rgb_image, results, 
                            save_path='/home/luka/competition/data/simple_integrated_result.jpg')
    
    print(f"\n总共处理了 {len(results)} 个目标")
    print("当 MinkowskiEngine 安装完成后，可以添加 AnyGrasp 功能")


if __name__ == "__main__":
    demo()
