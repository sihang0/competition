#!/usr/bin/env python3
"""
可视化测试 - 新模型在测试集上的表现
"""

import sys
import cv2
from pathlib import Path

sys.path.append(str(Path.home() / 'competition'))
from ultralytics import YOLO


def visualize_detections(model_path, test_images_dir, max_images=5):
    """可视化检测结果"""
    
    print("\n" + "=" * 70)
    print("🎨 YOLO 新模型可视化测试（24个类别）")
    print("=" * 70)
    
    # 加载模型
    print(f"\n📦 加载模型: {Path(model_path).name}")
    model = YOLO(model_path)
    
    # 获取类别名称
    class_names = model.names
    print(f"\n📋 支持 {len(class_names)} 个类别:")
    for i, name in class_names.items():
        print(f"  {i:2d}. {name}")
    
    # 获取测试图片
    test_dir = Path(test_images_dir)
    if not test_dir.exists():
        print(f"\n❌ 测试目录不存在: {test_dir}")
        return
    
    test_images = list(test_dir.glob('*.jpg'))[:max_images]
    
    if not test_images:
        print(f"\n❌ 没有找到测试图片")
        return
    
    print(f"\n📸 找到 {len(test_images)} 张测试图片")
    print("=" * 70)
    
    # 对每张图片进行检测
    for i, img_path in enumerate(test_images, 1):
        print(f"\n[{i}/{len(test_images)}] 处理: {img_path.name}")
        
        # 读取图像
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"  ❌ 无法读取图片")
            continue
        
        # 检测
        results = model(image, conf=0.3, verbose=False)
        
        # 统计检测结果
        detections = results[0].boxes
        num_detections = len(detections)
        
        if num_detections > 0:
            print(f"  ✅ 检测到 {num_detections} 个目标:")
            
            # 显示每个检测结果
            for j, box in enumerate(detections):
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                cls_name = class_names[cls_id]
                print(f"    {j+1}. {cls_name}: {conf:.2%}")
            
            # 绘制检测结果
            annotated = results[0].plot()
            
            # 显示图像
            display_img = cv2.resize(annotated, (800, 600))
            cv2.imshow(f'Detection - {img_path.name}', display_img)
            
            print(f"  💡 按任意键查看下一张图片...")
            cv2.waitKey(0)
        else:
            print(f"  ⚠️ 未检测到任何目标（可能图片中没有训练的24类物体）")
    
    cv2.destroyAllWindows()
    
    print("\n" + "=" * 70)
    print("✅ 可视化测试完成！")
    print("=" * 70)
    
    print("\n💡 如果很多图片都没有检测到目标，可能是因为:")
    print("  1. 测试图片中的物体不在训练的24个类别中")
    print("  2. 可以降低置信度阈值（conf 参数）")
    print("  3. 使用包含训练类别的图片进行测试")


def main():
    """主函数"""
    
    # 模型路径
    model_path = str(Path.home() / 'competition/projects/yolo/merged_dataset/runs/merged_detection/weights/best.pt')
    
    # 测试图片目录
    test_images_dir = str(Path.home() / 'competition/projects/yolo/merged_dataset/test/images')
    
    # 检查模型是否存在
    if not Path(model_path).exists():
        print(f"\n❌ 模型不存在: {model_path}")
        return
    
    # 运行可视化测试
    visualize_detections(model_path, test_images_dir, max_images=10)


if __name__ == "__main__":
    main()
