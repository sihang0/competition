#!/usr/bin/env python3
"""
使用新训练的合并模型（24类）进行 YOLO + AnyGrasp 集成演示
支持的物体类别: adjustable_wrench, ba-na-na, cheez_it, coca_cola_half, nail, 
scissor, scotch_tape, basket, bo-w-l, brick, candy, chips, cola, cup, 
diece, glue, goblet, keylock, milk, mustard, noname, peg, pen, pen holder
"""

import sys
import cv2
import numpy as np
from pathlib import Path

# 添加路径
sys.path.append(str(Path.home() / 'competition/projects/anygrasp'))
from integrated_grasp_system import IntegratedGraspSystem


def create_mock_depth_and_points(rgb_image, intrinsics):
    """
    创建模拟的深度图和点云数据（用于测试）
    实际使用时应该从 RealSense 或其他深度相机获取
    """
    h, w = rgb_image.shape[:2]
    
    # 模拟深度图（单位：毫米）
    depth_image = np.ones((h, w), dtype=np.uint16) * 500  # 假设物体在 50cm 处
    
    # 生成点云
    fx, fy = intrinsics['fx'], intrinsics['fy']
    cx, cy = intrinsics['cx'], intrinsics['cy']
    
    points = []
    colors = []
    
    for v in range(0, h, 4):  # 降采样以减少点数
        for u in range(0, w, 4):
            z = depth_image[v, u] / 1000.0  # 转换为米
            if z > 0:
                x = (u - cx) * z / fx
                y = (v - cy) * z / fy
                points.append([x, y, z])
                colors.append(rgb_image[v, u] / 255.0)  # 归一化到 0-1
    
    points = np.array(points, dtype=np.float32)
    colors = np.array(colors, dtype=np.float32)
    
    return depth_image, points, colors


def demo_with_image(system, image_path):
    """使用图片进行演示"""
    print("\n" + "=" * 70)
    print(f"📸 处理图片: {Path(image_path).name}")
    print("=" * 70)
    
    # 读取图像
    rgb_image = cv2.imread(str(image_path))
    if rgb_image is None:
        print(f"❌ 无法读取图片: {image_path}")
        return
    
    rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB)
    h, w = rgb_image.shape[:2]
    
    # 相机内参（示例值，实际使用时应该从相机标定获取）
    intrinsics = {
        'fx': 616.0,
        'fy': 616.0,
        'cx': w / 2.0,
        'cy': h / 2.0
    }
    
    # 创建模拟深度和点云数据
    print("🔧 生成模拟深度和点云数据（实际使用时应从深度相机获取）...")
    depth_image, points, colors = create_mock_depth_and_points(rgb_image, intrinsics)
    
    # 处理 - 检测所有类别
    print("\n🔍 开始处理（检测所有 24 个类别）...")
    results = system.process(
        rgb_image=rgb_image,
        depth_image=depth_image,
        points=points,
        colors=colors,
        intrinsics=intrinsics,
        target_class=None,  # None = 检测所有类别
        visualize=True
    )
    
    # 输出结果
    if results:
        print(f"\n✅ 检测到 {len(results)} 个目标:")
        print("-" * 70)
        
        for i, result in enumerate(results, 1):
            detection = result['detection']
            pose = result['pose_6dof']
            
            print(f"\n目标 #{i}:")
            print(f"  📦 类别: {detection['class_name']}")
            print(f"  📊 置信度: {detection['confidence']:.3f}")
            print(f"  📏 边界框: {detection['bbox']}")
            
            if pose:
                pos = pose['position']
                euler = pose['euler_angles']
                print(f"  📍 位置: ({pos['x']:.3f}, {pos['y']:.3f}, {pos['z']:.3f}) 米")
                print(f"  🔄 姿态: roll={euler['roll']:.1f}°, pitch={euler['pitch']:.1f}°, yaw={euler['yaw']:.1f}°")
                print(f"  ⭐ 抓取置信度: {pose['confidence']:.3f}")
    else:
        print("\n❌ 未检测到任何目标")
    
    print("\n" + "=" * 70)


def demo_specific_class(system, image_path, target_class):
    """演示检测特定类别"""
    print("\n" + "=" * 70)
    print(f"🎯 检测特定类别: {target_class}")
    print("=" * 70)
    
    # 读取图像
    rgb_image = cv2.imread(str(image_path))
    if rgb_image is None:
        print(f"❌ 无法读取图片: {image_path}")
        return
    
    rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB)
    h, w = rgb_image.shape[:2]
    
    # 相机内参
    intrinsics = {
        'fx': 616.0,
        'fy': 616.0,
        'cx': w / 2.0,
        'cy': h / 2.0
    }
    
    # 创建模拟数据
    depth_image, points, colors = create_mock_depth_and_points(rgb_image, intrinsics)
    
    # 处理 - 只检测指定类别
    print(f"\n🔍 只检测 '{target_class}' 类别...")
    results = system.process(
        rgb_image=rgb_image,
        depth_image=depth_image,
        points=points,
        colors=colors,
        intrinsics=intrinsics,
        target_class=target_class,
        visualize=True
    )
    
    # 输出结果
    if results:
        print(f"\n✅ 检测到 {len(results)} 个 '{target_class}':")
        for i, result in enumerate(results, 1):
            detection = result['detection']
            pose = result['pose_6dof']
            print(f"\n  目标 #{i}: 置信度 {detection['confidence']:.3f}")
            if pose:
                pos = pose['position']
                print(f"    位置: ({pos['x']:.3f}, {pos['y']:.3f}, {pos['z']:.3f})")
    else:
        print(f"\n❌ 未检测到 '{target_class}'")


def main():
    """主函数"""
    print("\n" + "=" * 70)
    print("🤖 YOLO + AnyGrasp 集成演示 - 使用新训练的合并模型")
    print("=" * 70)
    print("\n📋 支持的 24 个物体类别:")
    
    classes = [
        'adjustable_wrench', 'ba-na-na', 'cheez_it', 'coca_cola_half',
        'nail', 'scissor', 'scotch_tape', 'basket', 'bo-w-l', 'brick',
        'candy', 'chips', 'cola', 'cup', 'diece', 'glue', 'goblet',
        'keylock', 'milk', 'mustard', 'noname', 'peg', 'pen', 'pen holder'
    ]
    
    for i, cls in enumerate(classes, 1):
        print(f"  {i:2d}. {cls}")
    
    print("\n" + "=" * 70)
    
    # 模型路径
    yolo_model = str(Path.home() / 'competition/projects/yolo/merged_dataset/runs/merged_detection/weights/best.pt')
    anygrasp_checkpoint = str(Path.home() / 'anygrasp_sdk/grasp_detection/checkpoint_detection.tar')
    anygrasp_license = str(Path.home() / 'anygrasp_sdk/license/license.zip')
    
    # 检查模型文件
    if not Path(yolo_model).exists():
        print(f"\n❌ 错误: YOLO 模型不存在")
        print(f"   路径: {yolo_model}")
        return
    
    if not Path(anygrasp_checkpoint).exists():
        print(f"\n⚠️ 警告: AnyGrasp checkpoint 不存在，将只运行 YOLO 检测")
        print(f"   路径: {anygrasp_checkpoint}")
    
    # 初始化系统
    print("\n🚀 初始化集成系统...")
    try:
        system = IntegratedGraspSystem(
            yolo_model_path=yolo_model,
            anygrasp_checkpoint=anygrasp_checkpoint,
            anygrasp_license=anygrasp_license,
            conf_threshold=0.5,
            grasp_top_k=5
        )
    except Exception as e:
        print(f"\n❌ 系统初始化失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 查找测试图片
    test_images_dir = Path.home() / 'competition/projects/yolo/merged_dataset/test/images'
    
    if test_images_dir.exists():
        test_images = list(test_images_dir.glob('*.jpg'))[:3]  # 取前3张
        
        if test_images:
            print(f"\n📂 找到 {len(test_images)} 张测试图片")
            
            # 演示1: 检测所有类别
            for img_path in test_images:
                demo_with_image(system, img_path)
            
            # 演示2: 检测特定类别（如果图片中有的话）
            if test_images:
                print("\n" + "=" * 70)
                print("📌 演示: 检测特定类别")
                print("=" * 70)
                
                # 尝试检测几个常见类别
                target_classes = ['pen', 'cup', 'ba-na-na', 'scissor']
                for target in target_classes:
                    demo_specific_class(system, test_images[0], target)
        else:
            print(f"\n⚠️ 测试图片目录为空: {test_images_dir}")
    else:
        print(f"\n⚠️ 测试图片目录不存在: {test_images_dir}")
        print("💡 请提供测试图片路径，或者使用自己的图片")
    
    print("\n" + "=" * 70)
    print("✅ 演示完成！")
    print("=" * 70)
    
    print("\n💡 使用方法:")
    print("  1. 准备 RGB 图像和深度图（从 RealSense 等相机）")
    print("  2. 调用 system.process() 进行处理")
    print("  3. 获取检测结果和六轴抓取位姿")
    print("\n📖 详细文档请查看: integrated_grasp_system.py")


if __name__ == "__main__":
    main()
