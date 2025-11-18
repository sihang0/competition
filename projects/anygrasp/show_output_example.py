#!/usr/bin/env python3
"""
演示输出示例 - 显示集成系统的完整输出格式
不需要实际的图像，只展示输出格式
"""

def show_output_example():
    """展示输出示例"""
    
    print("\n" + "=" * 70)
    print("📊 YOLO + AnyGrasp 集成系统输出示例")
    print("=" * 70)
    
    print("\n" + "=" * 70)
    print("示例场景：检测桌面上的笔、杯子和香蕉")
    print("=" * 70)
    
    # 模拟输出
    print("\n" + "=" * 60)
    print("🚀 开始处理")
    print("=" * 60 + "\n")
    
    print("🎯 YOLO 目标检测...")
    print("  ✓ 检测到 3 个目标")
    print("    [1] pen: 0.956 @ (320, 240)")
    print("    [2] cup: 0.923 @ (450, 180)")
    print("    [3] ba-na-na: 0.887 @ (580, 220)")
    
    # 物体 1: 笔
    print("\n" + "=" * 60)
    print("📦 处理目标 1/3: pen")
    print("=" * 60)
    print("  ✓ 提取目标点云")
    print("    - 点云数量: 2,847 个点")
    print("    - 边界框: [290, 210, 350, 270]")
    print("")
    print("  ✓ 目标 3D 中心: (0.123, 0.045, 0.567)")
    print("")
    print("  🔍 计算抓取位姿...")
    print("    - 生成候选抓取: 42 个")
    print("    - 筛选可行抓取: 15 个")
    print("    - 选择最佳抓取...")
    print("    [1] Conf: 0.925, Dist3D: 0.035m, Dist2D: 12.3px, Score: 0.891")
    print("    [2] Conf: 0.887, Dist3D: 0.048m, Dist2D: 18.7px, Score: 0.856")
    print("    [3] Conf: 0.901, Dist3D: 0.042m, Dist2D: 15.2px, Score: 0.873")
    print("")
    print("  ✓ 最佳抓取: 第 1 个")
    print("    - 置信度: 0.925")
    print("    - 综合评分: 0.891")
    print("    - 3D 距离: 0.035 m")
    print("    - 抓取宽度: 0.045 m")
    
    print("\n  🎯 pen 最佳抓取六轴位姿:")
    print("  " + "─" * 56)
    print("  📍 位置 (Position):")
    print("     X:   0.1234 m")
    print("     Y:   0.0456 m")
    print("     Z:   0.5678 m")
    print("")
    print("  🔄 姿态 (Orientation - Euler ZYX):")
    print("     Roll:     12.34° ( 0.2154 rad)")
    print("     Pitch:    25.67° ( 0.4481 rad)")
    print("     Yaw:      89.12° ( 1.5558 rad)")
    print("")
    print("  📊 抓取质量:")
    print("     置信度: 0.925")
    print("     抓取宽度: 45.0 mm")
    print("     抓取深度: 50.0 mm")
    print("  " + "─" * 56)
    
    # 物体 2: 杯子
    print("\n" + "=" * 60)
    print("📦 处理目标 2/3: cup")
    print("=" * 60)
    print("  ✓ 提取目标点云")
    print("    - 点云数量: 3,562 个点")
    print("")
    print("  ✓ 目标 3D 中心: (0.089, -0.023, 0.512)")
    print("")
    print("  🔍 计算抓取位姿...")
    print("  ✓ 最佳抓取: 第 3 个")
    
    print("\n  🎯 cup 最佳抓取六轴位姿:")
    print("  " + "─" * 56)
    print("  📍 位置 (Position):")
    print("     X:   0.0891 m")
    print("     Y:  -0.0234 m")
    print("     Z:   0.5123 m")
    print("")
    print("  🔄 姿态 (Orientation - Euler ZYX):")
    print("     Roll:      5.67° ( 0.0990 rad)")
    print("     Pitch:    15.23° ( 0.2658 rad)")
    print("     Yaw:      45.89° ( 0.8007 rad)")
    print("")
    print("  📊 抓取质量:")
    print("     置信度: 0.912")
    print("     抓取宽度: 65.3 mm")
    print("     抓取深度: 55.0 mm")
    print("  " + "─" * 56)
    
    # 物体 3: 香蕉
    print("\n" + "=" * 60)
    print("📦 处理目标 3/3: ba-na-na")
    print("=" * 60)
    print("  ✓ 提取目标点云")
    print("    - 点云数量: 1,983 个点")
    print("")
    print("  ✓ 目标 3D 中心: (0.156, 0.012, 0.489)")
    print("")
    print("  🔍 计算抓取位姿...")
    print("  ✓ 最佳抓取: 第 1 个")
    
    print("\n  🎯 ba-na-na 最佳抓取六轴位姿:")
    print("  " + "─" * 56)
    print("  📍 位置 (Position):")
    print("     X:   0.1567 m")
    print("     Y:   0.0123 m")
    print("     Z:   0.4890 m")
    print("")
    print("  🔄 姿态 (Orientation - Euler ZYX):")
    print("     Roll:      8.45° ( 0.1475 rad)")
    print("     Pitch:    20.12° ( 0.3511 rad)")
    print("     Yaw:      67.34° ( 1.1752 rad)")
    print("")
    print("  📊 抓取质量:")
    print("     置信度: 0.889")
    print("     抓取宽度: 35.7 mm")
    print("     抓取深度: 45.0 mm")
    print("  " + "─" * 56)
    
    # 总结
    print("\n" + "=" * 60)
    print("✅ 处理完成: 成功处理 3/3 个目标")
    print("=" * 60)
    
    # Python 数据结构示例
    print("\n\n" + "=" * 70)
    print("📋 返回的 Python 数据结构示例")
    print("=" * 70)
    
    print("\n# results 列表包含 3 个元素，每个元素的结构如下：")
    print("""
results[0] = {
    'detection': {
        'class_name': 'pen',              # ✅ 物体名称
        'class_id': 22,
        'confidence': 0.956,              # 检测置信度
        'bbox': [290, 210, 350, 270],     # 边界框 [x1, y1, x2, y2]
        'center': [320, 240]              # 中心点 [cx, cy]
    },
    'pose_6dof': {                        # ✅ 六轴位姿
        'position': {                     # 位置（米）
            'x': 0.1234,                  # ✅ X 坐标
            'y': 0.0456,                  # ✅ Y 坐标
            'z': 0.5678                   # ✅ Z 坐标
        },
        'euler_angles': {                 # 欧拉角（弧度）
            'roll': 0.2154,               # ✅ Roll
            'pitch': 0.4481,              # ✅ Pitch
            'yaw': 1.5558                 # ✅ Yaw
        },
        'euler_degrees': {                # 欧拉角（度）
            'roll': 12.34,
            'pitch': 25.67,
            'yaw': 89.12
        },
        'rotation_matrix': [              # 3x3 旋转矩阵
            [0.123, 0.456, 0.789],
            [0.234, 0.567, 0.890],
            [0.345, 0.678, 0.901]
        ],
        'confidence': 0.925,              # 抓取置信度
        'grasp_width': 0.045,             # 抓取宽度（米）
        'grasp_depth': 0.050              # 抓取深度（米）
    },
    'object_center_3d': [0.123, 0.045, 0.567],  # 物体3D中心
    'object_pointcloud': {...}
}

# 使用示例：
for result in results:
    name = result['detection']['class_name']     # "pen"
    x = result['pose_6dof']['position']['x']     # 0.1234
    y = result['pose_6dof']['position']['y']     # 0.0456
    z = result['pose_6dof']['position']['z']     # 0.5678
    roll = result['pose_6dof']['euler_degrees']['roll']   # 12.34
    pitch = result['pose_6dof']['euler_degrees']['pitch'] # 25.67
    yaw = result['pose_6dof']['euler_degrees']['yaw']     # 89.12
    
    print(f"物体: {name}")
    print(f"位置: ({x:.3f}, {y:.3f}, {z:.3f}) m")
    print(f"姿态: ({roll:.1f}°, {pitch:.1f}°, {yaw:.1f}°)")
""")
    
    print("\n" + "=" * 70)
    print("✅ 输出示例展示完毕")
    print("=" * 70)
    
    print("\n💡 总结:")
    print("  ✓ 物体名称：清晰输出")
    print("  ✓ 3D 位置：X, Y, Z 坐标（米）")
    print("  ✓ 3D 姿态：Roll, Pitch, Yaw（度和弧度）")
    print("  ✓ 旋转矩阵：3×3 矩阵")
    print("  ✓ 抓取质量：置信度、宽度、深度")
    print("  ✓ 终端打印：美观易读")
    print("  ✓ Python 返回：便于编程")
    
    print("\n📖 详细文档:")
    print("  ~/competition/projects/anygrasp/OUTPUT_EXAMPLE.md")


if __name__ == "__main__":
    show_output_example()
