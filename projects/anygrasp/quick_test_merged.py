#!/usr/bin/env python3
"""
快速测试脚本 - YOLO + AnyGrasp（使用新的24类模型）
"""

import sys
import cv2
import numpy as np
from pathlib import Path

sys.path.append(str(Path.home() / 'competition/projects/anygrasp'))
from integrated_grasp_system import IntegratedGraspSystem


def quick_test():
    """快速测试集成系统"""
    
    print("\n🚀 快速测试 YOLO + AnyGrasp 集成系统")
    print("=" * 60)
    
    # 模型路径
    yolo_model = str(Path.home() / 'competition/projects/yolo/merged_dataset/runs/merged_detection/weights/best.pt')
    anygrasp_checkpoint = str(Path.home() / 'anygrasp_sdk/grasp_detection/checkpoint_detection.tar')
    anygrasp_license = str(Path.home() / 'anygrasp_sdk/license/license.zip')
    
    print(f"\n📦 模型信息:")
    print(f"  YOLO: {Path(yolo_model).name}")
    print(f"  支持 24 个类别")
    
    # 初始化
    print("\n⏳ 初始化系统...")
    try:
        system = IntegratedGraspSystem(
            yolo_model_path=yolo_model,
            anygrasp_checkpoint=anygrasp_checkpoint,
            anygrasp_license=anygrasp_license,
            conf_threshold=0.5,
            grasp_top_k=3
        )
        print("✅ 系统初始化成功！")
    except Exception as e:
        print(f"❌ 初始化失败: {e}")
        return
    
    # 查找测试图片
    test_dir = Path.home() / 'competition/projects/yolo/merged_dataset/test/images'
    
    if test_dir.exists():
        test_images = list(test_dir.glob('*.jpg'))
        
        if test_images:
            test_img = test_images[0]
            print(f"\n📸 测试图片: {test_img.name}")
            
            # 读取图像
            rgb = cv2.imread(str(test_img))
            rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
            
            # 只做 YOLO 检测
            print("\n🔍 运行 YOLO 检测...")
            detections = system.detect_objects(rgb, target_class=None)
            
            if detections:
                print(f"\n✅ 检测到 {len(detections)} 个目标:")
                for i, det in enumerate(detections, 1):
                    print(f"  {i}. {det['class_name']}: {det['confidence']:.2%}")
            else:
                print("\n❌ 未检测到目标")
        else:
            print(f"\n⚠️ 目录为空: {test_dir}")
    else:
        print(f"\n⚠️ 测试目录不存在: {test_dir}")
    
    print("\n" + "=" * 60)
    print("✅ 测试完成！")
    print("\n💡 完整演示请运行:")
    print("   python demo_merged_model.py")


if __name__ == "__main__":
    quick_test()
