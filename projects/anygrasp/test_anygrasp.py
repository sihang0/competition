"""
AnyGrasp 安装和测试指南
"""

# ═══════════════════════════════════════════════════════════════
# 1. 安装 MinkowskiEngine
# ═══════════════════════════════════════════════════════════════

"""
conda activate competition
export MAX_JOBS=2
export BLAS_INCLUDE_DIRS=${CONDA_PREFIX}/include
export BLAS=openblas
pip install -U git+https://github.com/NVIDIA/MinkowskiEngine -v --no-deps
"""

# 安装时间: 约 10-30 分钟（取决于系统）

# ═══════════════════════════════════════════════════════════════
# 2. 验证安装
# ═══════════════════════════════════════════════════════════════

def check_installation():
    """检查 MinkowskiEngine 是否安装成功"""
    try:
        import MinkowskiEngine as ME
        print(f"✅ MinkowskiEngine 版本: {ME.__version__}")
        return True
    except ImportError as e:
        print(f"❌ MinkowskiEngine 未安装: {e}")
        return False

# ═══════════════════════════════════════════════════════════════
# 3. 测试 AnyGrasp
# ═══════════════════════════════════════════════════════════════

def test_anygrasp():
    """测试 AnyGrasp 是否可用"""
    import sys
    sys.path.append('/home/luka/anygrasp_sdk/grasp_detection')
    
    # Fix PyTorch weights_only issue
    import torch as _torch
    _original_load = _torch.load
    def _patched_load(*args, **kwargs):
        if 'weights_only' not in kwargs:
            kwargs['weights_only'] = False
        return _original_load(*args, **kwargs)
    _torch.load = _patched_load
    
    try:
        from gsnet import AnyGrasp
        print("✅ AnyGrasp 导入成功")
        return True
    except Exception as e:
        print(f"❌ AnyGrasp 导入失败: {e}")
        return False

# ═══════════════════════════════════════════════════════════════
# 4. 运行 AnyGrasp Demo
# ═══════════════════════════════════════════════════════════════

def run_anygrasp_demo():
    """运行 AnyGrasp 官方示例"""
    import os
    os.chdir('/home/luka/anygrasp_sdk/grasp_detection')
    
    cmd = """
    python demo.py \
        --checkpoint_path log/checkpoint_detection.tar \
        --max_gripper_width 0.1 \
        --gripper_height 0.03
    """
    
    print("运行命令:")
    print(cmd)
    
    import subprocess
    result = subprocess.run(cmd, shell=True)
    return result.returncode == 0

# ═══════════════════════════════════════════════════════════════
# 5. 自定义 AnyGrasp 测试
# ═══════════════════════════════════════════════════════════════

def custom_anygrasp_test():
    """自定义 AnyGrasp 测试"""
    import numpy as np
    import sys
    sys.path.append('/home/luka/competition/anygrasp_demo')
    
    from anygrasp_detector import AnyGraspDetector
    
    # 初始化
    checkpoint_path = "/home/luka/anygrasp_sdk/grasp_detection/log/checkpoint_detection.tar"
    detector = AnyGraspDetector(checkpoint_path)
    
    # 生成测试点云
    points = np.random.rand(1000, 3).astype(np.float32) * 0.2
    colors = np.random.rand(1000, 3).astype(np.float32)
    
    # 检测抓取
    print("开始抓取检测...")
    grasps = detector.detect_from_point_cloud(points, colors)
    
    print(f"检测到 {len(grasps)} 个抓取姿态")
    return grasps

# ═══════════════════════════════════════════════════════════════
# 主测试流程
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("═" * 60)
    print("  AnyGrasp 测试流程")
    print("═" * 60)
    print()
    
    # 步骤 1: 检查 MinkowskiEngine
    print("1. 检查 MinkowskiEngine...")
    if not check_installation():
        print("\n❌ 请先安装 MinkowskiEngine!")
        print("运行: ./install_minkowski.sh")
        exit(1)
    
    print()
    
    # 步骤 2: 测试 AnyGrasp 导入
    print("2. 测试 AnyGrasp 导入...")
    if not test_anygrasp():
        print("\n❌ AnyGrasp 导入失败!")
        exit(1)
    
    print()
    
    # 步骤 3: 运行自定义测试
    print("3. 运行 AnyGrasp 检测测试...")
    try:
        grasps = custom_anygrasp_test()
        print(f"\n✅ 测试成功! 检测到 {len(grasps)} 个抓取姿态")
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
    
    print()
    print("═" * 60)
    print("  测试完成")
    print("═" * 60)
