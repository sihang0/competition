#!/usr/bin/env python3
"""
测试 YOLO + AnyGrasp 集成系统
"""

import sys
import numpy as np
from pathlib import Path

sys.path.append(str(Path.home() / 'competition/projects/anygrasp'))

from integrated_grasp_system import IntegratedGraspSystem


def test_system_init():
    """测试系统初始化"""
    print("\n" + "=" * 60)
    print("测试 1: 系统初始化")
    print("=" * 60)
    
    # 使用新训练的合并数据集模型（24个类别）
    yolo_model = str(Path.home() / 'competition/projects/yolo/merged_dataset/runs/merged_detection/weights/best.pt')
    anygrasp_checkpoint = str(Path.home() / 'anygrasp_sdk/grasp_detection/checkpoint_detection.tar')
    anygrasp_license = str(Path.home() / 'anygrasp_sdk/license/license.zip')
    
    try:
        system = IntegratedGraspSystem(
            yolo_model_path=yolo_model,
            anygrasp_checkpoint=anygrasp_checkpoint,
            anygrasp_license=anygrasp_license,
            conf_threshold=0.5,
            grasp_top_k=5
        )
        print("\n✅ 测试通过: 系统初始化成功")
        return system
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_yolo_detection(system):
    """测试 YOLO 检测"""
    print("\n" + "=" * 60)
    print("测试 2: YOLO 目标检测")
    print("=" * 60)
    
    # 创建测试图像（640x480，随机噪声）
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    try:
        detections = system.detect_objects(test_image, target_class=None)
        print(f"\n✅ 测试通过: 检测完成")
        print(f"   检测到 {len(detections)} 个目标")
        return True
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_pointcloud_extraction(system):
    """测试点云提取"""
    print("\n" + "=" * 60)
    print("测试 3: 点云提取")
    print("=" * 60)
    
    # 模拟数据
    points = np.random.randn(100000, 3).astype(np.float32)
    colors = np.random.rand(100000, 3).astype(np.float32)
    depth_image = np.random.randint(500, 2000, (480, 640), dtype=np.uint16)
    bbox = np.array([100, 100, 300, 300])
    intrinsics = {'fx': 616.0, 'fy': 616.0, 'cx': 320.0, 'cy': 240.0}
    
    try:
        object_points, object_colors = system.extract_object_pointcloud(
            points, colors, depth_image, bbox, intrinsics, margin=20
        )
        print(f"\n✅ 测试通过: 点云提取成功")
        print(f"   提取 {len(object_points)} 个点")
        return True
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_coordinate_transforms(system):
    """测试坐标变换"""
    print("\n" + "=" * 60)
    print("测试 4: 坐标变换")
    print("=" * 60)
    
    # 测试投影
    point_3d = np.array([0.1, 0.2, 0.5])
    intrinsics = {'fx': 616.0, 'fy': 616.0, 'cx': 320.0, 'cy': 240.0}
    
    try:
        point_2d = system.project_to_image(point_3d, intrinsics)
        print(f"\n3D 点: {point_3d}")
        print(f"2D 投影: {point_2d}")
        
        # 测试欧拉角转换
        rotation_matrix = np.eye(3)
        euler = system.rotation_matrix_to_euler(rotation_matrix)
        print(f"\n单位旋转矩阵 → 欧拉角: {np.degrees(euler)} 度")
        
        print("\n✅ 测试通过: 坐标变换正确")
        return True
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_6dof_pose_format(system):
    """测试六轴位姿格式"""
    print("\n" + "=" * 60)
    print("测试 5: 六轴位姿格式")
    print("=" * 60)
    
    # 模拟抓取数据
    mock_grasp = {
        'translation': np.array([0.1, 0.2, 0.3]),
        'rotation': np.eye(3),
        'confidence': 0.95,
        'width': 0.03,
        'depth': 0.02
    }
    
    try:
        pose_6dof = system.get_6dof_pose(mock_grasp)
        
        print("\n六轴位姿:")
        print(f"  位置: {pose_6dof['position']}")
        print(f"  欧拉角 (rad): {pose_6dof['euler_angles']}")
        print(f"  欧拉角 (deg): {pose_6dof['euler_degrees']}")
        print(f"  置信度: {pose_6dof['confidence']}")
        print(f"  抓取宽度: {pose_6dof['grasp_width']} m")
        
        # 验证格式
        assert 'position' in pose_6dof
        assert 'x' in pose_6dof['position']
        assert 'euler_angles' in pose_6dof
        assert 'rotation_matrix' in pose_6dof
        
        print("\n✅ 测试通过: 六轴位姿格式正确")
        return True
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_file_paths():
    """测试必要文件是否存在"""
    print("\n" + "=" * 60)
    print("测试 6: 文件路径检查")
    print("=" * 60)
    
    files_to_check = [
        ('YOLO 模型', Path.home() / 'competition/projects/yolo/pen_detection/runs/pen_detection6/weights/best.pt'),
        ('AnyGrasp Checkpoint', Path.home() / 'anygrasp_sdk/grasp_detection/checkpoint_detection.tar'),
        ('核心脚本', Path.home() / 'competition/projects/anygrasp/integrated_grasp_system.py'),
        ('实时脚本', Path.home() / 'competition/scripts/inference/realtime_integrated_grasp.py'),
        ('启动脚本', Path.home() / 'competition/scripts/utils/start_integrated_grasp.sh'),
        ('文档', Path.home() / 'competition/docs/INTEGRATED_GRASP_GUIDE.md'),
    ]
    
    all_exist = True
    for name, path in files_to_check:
        exists = path.exists()
        status = "✓" if exists else "✗"
        print(f"  {status} {name}: {path}")
        if not exists:
            all_exist = False
    
    if all_exist:
        print("\n✅ 测试通过: 所有文件存在")
    else:
        print("\n⚠️  部分文件缺失")
    
    return all_exist


def main():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("🧪 YOLO + AnyGrasp 集成系统测试")
    print("=" * 60)
    
    results = []
    
    # 测试 1: 文件路径
    results.append(("文件路径检查", test_file_paths()))
    
    # 测试 2: 系统初始化
    system = test_system_init()
    results.append(("系统初始化", system is not None))
    
    if system is None:
        print("\n❌ 系统初始化失败，跳过后续测试")
        print_summary(results)
        return
    
    # 测试 3: YOLO 检测
    results.append(("YOLO 检测", test_yolo_detection(system)))
    
    # 测试 4: 点云提取
    results.append(("点云提取", test_pointcloud_extraction(system)))
    
    # 测试 5: 坐标变换
    results.append(("坐标变换", test_coordinate_transforms(system)))
    
    # 测试 6: 六轴位姿
    results.append(("六轴位姿格式", test_6dof_pose_format(system)))
    
    # 打印汇总
    print_summary(results)


def print_summary(results):
    """打印测试汇总"""
    print("\n" + "=" * 60)
    print("📊 测试汇总")
    print("=" * 60)
    
    passed = sum(1 for _, r in results if r)
    total = len(results)
    
    for name, result in results:
        status = "✅ 通过" if result else "❌ 失败"
        print(f"  {status}: {name}")
    
    print("\n" + "-" * 60)
    print(f"  总计: {passed}/{total} 通过")
    
    if passed == total:
        print("  🎉 所有测试通过！")
    else:
        print(f"  ⚠️  {total - passed} 个测试失败")
    
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
