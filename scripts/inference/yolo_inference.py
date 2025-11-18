#!/usr/bin/env python3
"""
YOLO 笔检测推理脚本
支持图片、视频和实时摄像头检测
"""

import os
import sys
import cv2
import argparse
from pathlib import Path
from ultralytics import YOLO
import time


class YOLODetector:
    def __init__(self, model_path, conf_threshold=0.5, iou_threshold=0.45):
        """
        初始化 YOLO 检测器
        
        Args:
            model_path: 模型文件路径
            conf_threshold: 置信度阈值
            iou_threshold: NMS IoU 阈值
        """
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        
        print(f"📦 加载模型: {self.model_path}")
        self.model = YOLO(str(self.model_path))
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        
        print(f"✓ 模型加载成功")
        print(f"  - 置信度阈值: {conf_threshold}")
        print(f"  - IoU 阈值: {iou_threshold}")
        
    def predict_image(self, image_path, save_dir=None, show=False):
        """
        单张图片检测
        
        Args:
            image_path: 图片路径
            save_dir: 保存目录
            show: 是否显示结果
        """
        print(f"\n🖼️  处理图片: {image_path}")
        
        # 推理
        results = self.model.predict(
            source=image_path,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            save=save_dir is not None,
            save_dir=save_dir,
            show=show
        )
        
        # 解析结果
        result = results[0]
        boxes = result.boxes
        
        print(f"✓ 检测完成: 发现 {len(boxes)} 个目标")
        
        # 打印每个检测框的信息
        for i, box in enumerate(boxes):
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            cls_name = result.names[cls]
            xyxy = box.xyxy[0].cpu().numpy()
            
            print(f"  [{i+1}] {cls_name}: {conf:.3f} @ [{xyxy[0]:.0f}, {xyxy[1]:.0f}, {xyxy[2]:.0f}, {xyxy[3]:.0f}]")
        
        return results
    
    def predict_images_batch(self, image_dir, save_dir=None, pattern="*.jpg"):
        """
        批量图片检测
        
        Args:
            image_dir: 图片目录
            save_dir: 保存目录
            pattern: 文件匹配模式
        """
        image_dir = Path(image_dir)
        image_files = list(image_dir.glob(pattern))
        
        if not image_files:
            print(f"❌ 在 {image_dir} 中没有找到匹配 {pattern} 的图片")
            return
        
        print(f"\n📁 批量处理: {len(image_files)} 张图片")
        
        start_time = time.time()
        
        # 批量推理
        results = self.model.predict(
            source=str(image_dir),
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            save=save_dir is not None,
            save_dir=save_dir
        )
        
        elapsed = time.time() - start_time
        
        # 统计结果
        total_detections = sum(len(r.boxes) for r in results)
        avg_time = elapsed / len(image_files)
        
        print(f"\n✓ 批量检测完成:")
        print(f"  - 处理图片: {len(image_files)} 张")
        print(f"  - 检测目标: {total_detections} 个")
        print(f"  - 总耗时: {elapsed:.2f} 秒")
        print(f"  - 平均速度: {avg_time*1000:.1f} ms/图")
        
        return results
    
    def predict_video(self, video_path, save_path=None, show=True):
        """
        视频检测
        
        Args:
            video_path: 视频文件路径
            save_path: 保存路径
            show: 是否显示结果
        """
        print(f"\n🎬 处理视频: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"❌ 无法打开视频: {video_path}")
            return
        
        # 获取视频信息
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"  - 分辨率: {width}x{height}")
        print(f"  - 帧率: {fps} FPS")
        print(f"  - 总帧数: {total_frames}")
        
        # 创建视频写入器
        writer = None
        if save_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(save_path, fourcc, fps, (width, height))
            print(f"  - 保存到: {save_path}")
        
        frame_count = 0
        detection_count = 0
        start_time = time.time()
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # YOLO 推理
                results = self.model.predict(
                    source=frame,
                    conf=self.conf_threshold,
                    iou=self.iou_threshold,
                    verbose=False
                )
                
                # 获取标注后的帧
                annotated_frame = results[0].plot()
                
                # 手动绘制详细信息（置信度）
                boxes = results[0].boxes
                for i, box in enumerate(boxes):
                    # 获取坐标和信息
                    xyxy = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0])
                    cls = int(box.cls[0])
                    cls_name = results[0].names[cls]
                    
                    # 在检测框上方显示详细信息
                    x1, y1, x2, y2 = map(int, xyxy)
                    
                    # 绘制置信度文本（大号、加粗）
                    conf_text = f"{cls_name} {conf:.3f}"
                    # 计算文本大小
                    (text_width, text_height), baseline = cv2.getTextSize(
                        conf_text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2
                    )
                    
                    # 绘制文本背景
                    cv2.rectangle(
                        annotated_frame,
                        (x1, y1 - text_height - baseline - 10),
                        (x1 + text_width + 10, y1),
                        (0, 0, 0), -1
                    )
                    
                    # 绘制置信度文本
                    cv2.putText(
                        annotated_frame, conf_text,
                        (x1 + 5, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2
                    )
                
                # 统计检测数量
                detection_count += len(results[0].boxes)
                
                # 添加信息文本
                info_text = f"Frame: {frame_count}/{total_frames} | Detections: {len(results[0].boxes)}"
                cv2.putText(annotated_frame, info_text, (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                
                # 保存帧
                if writer:
                    writer.write(annotated_frame)
                
                # 显示
                if show:
                    cv2.imshow('YOLO Detection', annotated_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        print("\n⏸️  用户中断")
                        break
                
                # 进度显示
                if frame_count % 30 == 0:
                    progress = frame_count / total_frames * 100
                    print(f"  处理进度: {frame_count}/{total_frames} ({progress:.1f}%)", end='\r')
        
        finally:
            cap.release()
            if writer:
                writer.release()
            if show:
                cv2.destroyAllWindows()
        
        elapsed = time.time() - start_time
        avg_fps = frame_count / elapsed if elapsed > 0 else 0
        
        print(f"\n✓ 视频处理完成:")
        print(f"  - 处理帧数: {frame_count}")
        print(f"  - 检测目标: {detection_count} 个")
        print(f"  - 总耗时: {elapsed:.2f} 秒")
        print(f"  - 处理速度: {avg_fps:.1f} FPS")
    
    def predict_camera(self, camera_id=0, save_path=None):
        """
        实时摄像头检测
        
        Args:
            camera_id: 摄像头 ID (默认 0)
            save_path: 保存路径 (可选)
        """
        print(f"\n📹 启动摄像头检测 (ID: {camera_id})")
        print("  按 'q' 退出, 按 's' 截图")
        
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            print(f"❌ 无法打开摄像头: {camera_id}")
            return
        
        # 设置分辨率
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"  - 分辨率: {width}x{height}")
        
        # 创建视频写入器
        writer = None
        if save_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(save_path, fourcc, 30, (width, height))
            print(f"  - 录制到: {save_path}")
        
        frame_count = 0
        fps_history = []
        screenshot_count = 0
        
        try:
            while True:
                start_time = time.time()
                
                ret, frame = cap.read()
                if not ret:
                    print("❌ 无法读取摄像头帧")
                    break
                
                frame_count += 1
                
                # YOLO 推理
                results = self.model.predict(
                    source=frame,
                    conf=self.conf_threshold,
                    iou=self.iou_threshold,
                    verbose=False
                )
                
                # 获取标注后的帧
                annotated_frame = results[0].plot()
                
                # 手动绘制详细置信度信息
                boxes = results[0].boxes
                for i, box in enumerate(boxes):
                    # 获取坐标和信息
                    xyxy = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0])
                    cls = int(box.cls[0])
                    cls_name = results[0].names[cls]
                    
                    # 在检测框上方显示详细信息
                    x1, y1, x2, y2 = map(int, xyxy)
                    
                    # 绘制置信度文本（大号、醒目）
                    conf_text = f"{cls_name} {conf:.3f}"
                    
                    # 计算文本大小
                    (text_width, text_height), baseline = cv2.getTextSize(
                        conf_text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2
                    )
                    
                    # 绘制黑色背景
                    cv2.rectangle(
                        annotated_frame,
                        (x1, y1 - text_height - baseline - 10),
                        (x1 + text_width + 10, y1),
                        (0, 0, 0), -1
                    )
                    
                    # 绘制绿色置信度文本
                    cv2.putText(
                        annotated_frame, conf_text,
                        (x1 + 5, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2
                    )
                
                # 计算 FPS
                inference_time = time.time() - start_time
                fps = 1 / inference_time if inference_time > 0 else 0
                fps_history.append(fps)
                if len(fps_history) > 30:
                    fps_history.pop(0)
                avg_fps = sum(fps_history) / len(fps_history)
                
                # 添加信息文本
                info_lines = [
                    f"FPS: {avg_fps:.1f}",
                    f"Detections: {len(results[0].boxes)}",
                    f"Frame: {frame_count}"
                ]
                
                y_offset = 30
                for line in info_lines:
                    cv2.putText(annotated_frame, line, (10, y_offset),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    y_offset += 35
                
                # 添加操作提示
                cv2.putText(annotated_frame, "Press 'q' to quit, 's' to screenshot",
                           (10, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                
                # 保存帧
                if writer:
                    writer.write(annotated_frame)
                
                # 显示
                cv2.imshow('YOLO Real-time Detection', annotated_frame)
                
                # 按键处理
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\n⏸️  用户退出")
                    break
                elif key == ord('s'):
                    screenshot_count += 1
                    screenshot_path = f"screenshot_{screenshot_count:04d}.jpg"
                    cv2.imwrite(screenshot_path, annotated_frame)
                    print(f"\n📸 截图保存: {screenshot_path}")
        
        finally:
            cap.release()
            if writer:
                writer.release()
            cv2.destroyAllWindows()
        
        avg_fps = sum(fps_history) / len(fps_history) if fps_history else 0
        
        print(f"\n✓ 摄像头检测结束:")
        print(f"  - 处理帧数: {frame_count}")
        print(f"  - 平均 FPS: {avg_fps:.1f}")
        print(f"  - 截图数量: {screenshot_count}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='YOLO 笔检测推理脚本')
    
    # 基本参数
    parser.add_argument('--model', type=str,
                       default='/home/luka/competition/projects/yolo/pen_detection/runs/pen_detection6/weights/best.pt',
                       help='模型文件路径')
    parser.add_argument('--conf', type=float, default=0.5,
                       help='置信度阈值 (default: 0.5)')
    parser.add_argument('--iou', type=float, default=0.45,
                       help='NMS IoU 阈值 (default: 0.45)')
    
    # 输入源
    parser.add_argument('--source', type=str,
                       help='输入源: 图片路径/目录/视频文件/摄像头ID')
    parser.add_argument('--camera', type=int,
                       help='摄像头 ID (例如: 0)')
    
    # 输出参数
    parser.add_argument('--save', action='store_true',
                       help='保存检测结果')
    parser.add_argument('--save-dir', type=str, default='runs/detect',
                       help='保存目录 (default: runs/detect)')
    parser.add_argument('--no-show', action='store_true',
                       help='不显示结果窗口')
    
    # 批量处理
    parser.add_argument('--pattern', type=str, default='*.jpg',
                       help='批量处理文件匹配模式 (default: *.jpg)')
    
    args = parser.parse_args()
    
    try:
        # 初始化检测器
        detector = YOLODetector(
            model_path=args.model,
            conf_threshold=args.conf,
            iou_threshold=args.iou
        )
        
        save_dir = args.save_dir if args.save else None
        show = not args.no_show
        
        # 摄像头检测
        if args.camera is not None:
            save_path = os.path.join(save_dir, 'camera_output.mp4') if save_dir else None
            detector.predict_camera(camera_id=args.camera, save_path=save_path)
        
        # 处理输入源
        elif args.source:
            source_path = Path(args.source)
            
            # 检查是否为目录
            if source_path.is_dir():
                detector.predict_images_batch(
                    image_dir=args.source,
                    save_dir=save_dir,
                    pattern=args.pattern
                )
            
            # 检查是否为视频
            elif source_path.suffix.lower() in ['.mp4', '.avi', '.mov', '.mkv']:
                save_path = os.path.join(save_dir, f'output_{source_path.name}') if save_dir else None
                detector.predict_video(
                    video_path=args.source,
                    save_path=save_path,
                    show=show
                )
            
            # 单张图片
            elif source_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                detector.predict_image(
                    image_path=args.source,
                    save_dir=save_dir,
                    show=show
                )
            
            else:
                print(f"❌ 不支持的文件格式: {source_path.suffix}")
        
        else:
            print("❌ 请指定输入源 (--source 或 --camera)")
            parser.print_help()
    
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
