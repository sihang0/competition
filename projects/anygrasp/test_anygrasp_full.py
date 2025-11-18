"""
AnyGrasp 完整测试程序
使用官方示例数据进行测试
"""

import os
import sys
import numpy as np
from PIL import Image
import open3d as o3d

# 添加路径
sys.path.append('/home/luka/anygrasp_sdk/grasp_detection')

# Fix PyTorch 2.6+ weights_only issue
import torch as _torch
_original_load = _torch.load
def _patched_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)
_torch.load = _patched_load
torch = _torch

print("=" * 70)
print("  AnyGrasp 完整测试程序")
print("=" * 70)
print()

# ═══════════════════════════════════════════════════════════════
# 1. 检查依赖
# ═══════════════════════════════════════════════════════════════

print("1. 检查依赖...")
try:
    import MinkowskiEngine as ME
    print(f"   ✅ MinkowskiEngine: {ME.__version__}")
except ImportError as e:
    print(f"   ❌ MinkowskiEngine: 未安装")
    print(f"   错误: {e}")
    print("\n请先运行: ./install_anygrasp.sh")
    exit(1)

try:
    from gsnet import AnyGrasp
    from graspnetAPI import GraspGroup
    print("   ✅ AnyGrasp 模块导入成功")
except ImportError as e:
    print(f"   ❌ AnyGrasp 导入失败: {e}")
    exit(1)

print()

# ═══════════════════════════════════════════════════════════════
# 2. 配置参数
# ═══════════════════════════════════════════════════════════════

print("2. 配置参数...")

class Config:
    pass

cfgs = Config()
cfgs.checkpoint_path = '/home/luka/anygrasp_sdk/grasp_detection/log/checkpoint_detection.tar'
cfgs.max_gripper_width = 0.1  # 最大夹爪宽度 (<=0.1m)
cfgs.gripper_height = 0.03    # 夹爪高度
cfgs.top_down_grasp = False   # 是否只输出从上往下的抓取
cfgs.debug = False            # 是否显示可视化

# 检查模型文件
if not os.path.exists(cfgs.checkpoint_path):
    print(f"   ❌ 模型文件不存在: {cfgs.checkpoint_path}")
    exit(1)

print(f"   ✅ 模型路径: {cfgs.checkpoint_path}")
print(f"   ✅ 最大夹爪宽度: {cfgs.max_gripper_width}m")
print(f"   ✅ 夹爪高度: {cfgs.gripper_height}m")
print()

# ═══════════════════════════════════════════════════════════════
# 3. 初始化 AnyGrasp
# ═══════════════════════════════════════════════════════════════

print("3. 初始化 AnyGrasp...")
try:
    anygrasp = AnyGrasp(cfgs)
    anygrasp.load_net()
    print("   ✅ AnyGrasp 初始化成功")
except Exception as e:
    print(f"   ❌ 初始化失败: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

print()

# ═══════════════════════════════════════════════════════════════
# 4. 加载示例数据
# ═══════════════════════════════════════════════════════════════

print("4. 加载示例数据...")

data_dir = '/home/luka/anygrasp_sdk/grasp_detection/example_data/'

# 加载 RGB 和深度图像
colors = np.array(Image.open(os.path.join(data_dir, 'color.png')), dtype=np.float32) / 255.0
depths = np.array(Image.open(os.path.join(data_dir, 'depth.png')))

print(f"   ✅ RGB 图像: {colors.shape}")
print(f"   ✅ 深度图像: {depths.shape}")

# 相机内参 (来自官方示例)
fx, fy = 927.17, 927.37
cx, cy = 651.32, 349.62
scale = 1000.0

print(f"   ✅ 相机内参: fx={fx}, fy={fy}, cx={cx}, cy={cy}")

# 工作空间限制
xmin, xmax = -0.19, 0.12
ymin, ymax = 0.02, 0.15
zmin, zmax = 0.0, 1.0
lims = [xmin, xmax, ymin, ymax, zmin, zmax]

print(f"   ✅ 工作空间: x[{xmin},{xmax}], y[{ymin},{ymax}], z[{zmin},{zmax}]")
print()

# ═══════════════════════════════════════════════════════════════
# 5. 转换为点云
# ═══════════════════════════════════════════════════════════════

print("5. 转换为点云...")

# 创建像素坐标网格
xmap, ymap = np.arange(depths.shape[1]), np.arange(depths.shape[0])
xmap, ymap = np.meshgrid(xmap, ymap)

# 计算 3D 坐标
points_z = depths / scale
points_x = (xmap - cx) / fx * points_z
points_y = (ymap - cy) / fy * points_z

# 过滤有效点
mask = (points_z > 0) & (points_z < 1)
points = np.stack([points_x, points_y, points_z], axis=-1)
points = points[mask].astype(np.float32)
colors_pc = colors[mask].astype(np.float32)

print(f"   ✅ 点云点数: {len(points)}")
print(f"   ✅ 点云范围: min={points.min(axis=0)}, max={points.max(axis=0)}")
print()

# ═══════════════════════════════════════════════════════════════
# 6. 抓取检测
# ═══════════════════════════════════════════════════════════════

print("6. 运行抓取检测...")
print("   这可能需要几秒钟...")

try:
    gg, cloud = anygrasp.get_grasp(
        points, 
        colors_pc, 
        lims=lims, 
        apply_object_mask=True, 
        dense_grasp=False, 
        collision_detection=True
    )
    
    if len(gg) == 0:
        print("   ⚠️  碰撞检测后没有检测到抓取!")
    else:
        print(f"   ✅ 检测到 {len(gg)} 个抓取姿态")
        
        # NMS 和排序
        gg = gg.nms().sort_by_score()
        gg_pick = gg[0:min(20, len(gg))]
        
        print(f"   ✅ NMS 后保留: {len(gg_pick)} 个抓取")
        print(f"   ✅ 抓取分数: {gg_pick.scores[:5]}")  # 显示前5个
        print(f"   ✅ 最佳抓取分数: {gg_pick[0].score:.4f}")
        
except Exception as e:
    print(f"   ❌ 检测失败: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

print()

# ═══════════════════════════════════════════════════════════════
# 7. 保存结果
# ═══════════════════════════════════════════════════════════════

print("7. 保存结果...")

output_dir = '/home/luka/competition/data/anygrasp_results'
os.makedirs(output_dir, exist_ok=True)

# 保存抓取信息到文本文件
output_file = os.path.join(output_dir, 'grasp_results.txt')
with open(output_file, 'w') as f:
    f.write("AnyGrasp 检测结果\n")
    f.write("=" * 50 + "\n\n")
    f.write(f"总抓取数: {len(gg)}\n")
    f.write(f"NMS后抓取数: {len(gg_pick)}\n")
    f.write(f"最佳抓取分数: {gg_pick[0].score:.4f}\n\n")
    f.write("前10个抓取分数:\n")
    for i, score in enumerate(gg_pick.scores[:10]):
        f.write(f"  {i+1}. {score:.4f}\n")

print(f"   ✅ 结果已保存: {output_file}")

# 保存点云
pcd_file = os.path.join(output_dir, 'point_cloud.pcd')
o3d.io.write_point_cloud(pcd_file, cloud)
print(f"   ✅ 点云已保存: {pcd_file}")

print()

# ═══════════════════════════════════════════════════════════════
# 8. 可视化 (可选)
# ═══════════════════════════════════════════════════════════════

print("8. 可视化...")
print("   (跳过可视化，结果已保存)")
print("   如需可视化，设置 cfgs.debug=True 并重新运行")

# if cfgs.debug:
#     trans_mat = np.array([[1,0,0,0],[0,1,0,0],[0,0,-1,0],[0,0,0,1]])
#     cloud.transform(trans_mat)
#     grippers = gg.to_open3d_geometry_list()
#     for gripper in grippers:
#         gripper.transform(trans_mat)
#     o3d.visualization.draw_geometries([*grippers[:10], cloud])

print()
print("=" * 70)
print("  ✅ AnyGrasp 测试完成!")
print("=" * 70)
print()
print(f"结果目录: {output_dir}")
print("文件:")
print(f"  - grasp_results.txt  (抓取结果)")
print(f"  - point_cloud.pcd    (点云文件)")
print()
