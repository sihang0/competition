#!/usr/bin/env python3
"""
YOLO 合并模型推理脚本 - 支持 36 个类别（根据模型自动判断）
使用方法:
  python yolo_merged_inference.py 图片路径.jpg
  python yolo_merged_inference.py 视频路径.mp4
  python yolo_merged_inference.py 0  # 摄像头
  python yolo_merged_inference.py 文件夹路径/  # 批量处理
"""

import sys
import cv2
from pathlib import Path
from ultralytics import YOLO


def detect_image(model, image_path, conf=0.5, show=True, save=True):
    """检测单张图片"""
    print(f"\n📸 处理图片: {Path(image_path).name}")
    
    # 读取图像
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"❌ 无法读取图片: {image_path}")
        return
    
    # 检测
    results = model(image, conf=conf, verbose=False)
    
    # 统计结果
    detections = results[0].boxes
    num_detections = len(detections)
    
    print(f"✅ 检测到 {num_detections} 个目标:")
    
    if num_detections > 0:
        # 显示每个检测结果
        for i, box in enumerate(detections):
            cls_id = int(box.cls[0])
            confidence = float(box.conf[0])
            cls_name = model.names[cls_id]
            bbox = box.xyxy[0].cpu().numpy()
            
            print(f"  {i+1}. {cls_name}: {confidence:.2%} @ [{int(bbox[0])}, {int(bbox[1])}, {int(bbox[2])}, {int(bbox[3])}]")
        
        # 绘制结果
        annotated = results[0].plot()
        
        # 显示
        if show:
            display_img = cv2.resize(annotated, (1024, 768))
            cv2.imshow('YOLO Detection (按 q 退出)', display_img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        
        # 保存
        if save:
            output_path = Path(image_path).parent / f"{Path(image_path).stem}_detected.jpg"
            cv2.imwrite(str(output_path), annotated)
            print(f"💾 结果已保存: {output_path}")
    else:
        print("  (未检测到任何目标)")


def detect_video(model, video_source, conf=0.5, window_name='YOLO Detection (按 q 退出)'):
    """检测视频或摄像头"""
    # 打开视频源
    if str(video_source).isdigit():
        cap = cv2.VideoCapture(int(video_source), cv2.CAP_ANY)
        print(f"\n📹 使用摄像头: {video_source}")
    else:
        cap = cv2.VideoCapture(str(video_source))
        print(f"\n🎬 处理视频: {Path(video_source).name}")

    if not cap.isOpened():
        print(f"❌ 无法打开视频源: {video_source}")
        return

    # 预配置窗口，避免有些平台无法自动创建
    try:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 960, 720)
    except cv2.error as err:
        print(f"⚠️ OpenCV 无法创建窗口: {err}")
        print("   如果在无显示环境（如 SSH）运行，请改用录制模式或开启 X11 转发")
        return

    print("💡 按 'q' 退出、's' 截图")

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("⚠️ 未读取到新的帧，已停止")
            break

        frame_count += 1

        # YOLO 推理
        results = model.predict(frame, conf=conf, verbose=False)
        annotated = results[0].plot() if results else frame

        # 显示检测数量
        num_detections = len(results[0].boxes) if results else 0
        cv2.putText(annotated, f"Detections: {num_detections}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow(window_name, annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('s'):
            save_path = Path.home() / 'competition' / 'logs' / 'yolo_camera_snapshot.jpg'
            save_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(save_path), annotated)
            print(f"💾 截图已保存: {save_path}")

        # 如果用户手动关闭窗口，也退出
        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n✅ 处理完成，共 {frame_count} 帧")


def detect_folder(model, folder_path, conf=0.5):
    """批量检测文件夹中的图片"""
    folder = Path(folder_path)
    image_files = list(folder.glob('*.jpg')) + list(folder.glob('*.png'))
    
    print(f"\n📁 批量处理文件夹: {folder}")
    print(f"📸 找到 {len(image_files)} 张图片")
    
    for i, img_path in enumerate(image_files, 1):
        print(f"\n[{i}/{len(image_files)}]", end=" ")
        detect_image(model, img_path, conf=conf, show=False, save=True)
    
    print(f"\n✅ 批量处理完成！")


def main():
    """主函数"""
    print("\n" + "=" * 70)
    print("🤖 YOLO 合并模型推理 - 自动读取类别数量")
    print("=" * 70)
    
    # 模型路径
    model_path = str(
        Path.home()
        / 'competition/data/datasets/merged_new_dataset_aligned/runs'
        / 'train_41classes_aligned_20251102_120304'
        / 'weights'
        / 'best.pt'
    )
    
    if not Path(model_path).exists():
        print(f"\n❌ 模型不存在: {model_path}")
        return
    
    # 加载模型
    print(f"\n📦 加载模型...")
    model = YOLO(model_path)
    print(f"✓ 模型加载成功")
    
    # 显示支持的类别（按照模型内的标签顺序，即类别索引顺序）
    class_count = len(model.names)
    print(f"\n📋 支持的 {class_count} 个类别:")
    # 确保按照索引顺序（0, 1, 2, ...）显示，与模型内的标签顺序一致
    for cls_id in sorted(model.names.keys()):
        cls_name = model.names[cls_id]
        print(f"  {cls_id:2d}. {cls_name}")
    
    print("\n" + "=" * 70)
    
    # 获取输入源
    if len(sys.argv) < 2:
        print("\n💡 使用方法:")
        print("  python yolo_merged_inference.py <图片/视频/摄像头/文件夹>")
        print("\n示例:")
        print("  python yolo_merged_inference.py test.jpg          # 单张图片")
        print("  python yolo_merged_inference.py test_video.mp4    # 视频文件")
        print("  python yolo_merged_inference.py 0                 # 摄像头")
        print("  python yolo_merged_inference.py ~/images/         # 批量处理")
        return
    
    source = sys.argv[1]
    conf_threshold = 0.5  # 置信度阈值
    
    # 判断输入类型
    source_path = Path(source) if not source.isdigit() else None
    
    if source.isdigit():
        # 摄像头
        detect_video(model, source, conf=conf_threshold)
    elif source_path and source_path.is_file():
        # 单个文件
        if source_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
            # 图片
            detect_image(model, source, conf=conf_threshold, show=True, save=True)
        elif source_path.suffix.lower() in ['.mp4', '.avi', '.mov']:
            # 视频
            detect_video(model, source, conf=conf_threshold)
        else:
            print(f"❌ 不支持的文件格式: {source_path.suffix}")
    elif source_path and source_path.is_dir():
        # 文件夹
        detect_folder(model, source, conf=conf_threshold)
    else:
        print(f"❌ 无效的输入源: {source}")


if __name__ == "__main__":
    main()
