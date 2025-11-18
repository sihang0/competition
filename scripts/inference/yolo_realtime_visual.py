#!/usr/bin/env python3
"""
YOLO 实时检测 - 增强可视化版本
显示每个检测框的详细置信度和类别信息
"""

import cv2
import time
import argparse
from pathlib import Path
from ultralytics import YOLO
import numpy as np


class YOLORealtimeVisualizer:
    def __init__(self, model_path, conf_threshold=0.5, iou_threshold=0.45):
        """
        初始化实时可视化检测器
        
        Args:
            model_path: 模型文件路径
            conf_threshold: 置信度阈值
            iou_threshold: NMS IoU 阈值
        """
        print(f"📦 加载模型: {model_path}")
        self.model = YOLO(str(model_path))
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        
        # 颜色方案
        self.colors = {
            'high_conf': (0, 255, 0),    # 绿色 (>0.8)
            'medium_conf': (0, 255, 255), # 黄色 (0.5-0.8)
            'low_conf': (0, 165, 255),    # 橙色 (<0.5)
            'text_bg': (0, 0, 0),         # 黑色背景
            'info_text': (255, 255, 255)  # 白色文字
        }
        
        print(f"✓ 模型加载成功")
        print(f"  - 置信度阈值: {conf_threshold}")
        print(f"  - IoU 阈值: {iou_threshold}")
    
    def get_confidence_color(self, conf):
        """根据置信度返回颜色"""
        if conf >= 0.8:
            return self.colors['high_conf']
        elif conf >= 0.5:
            return self.colors['medium_conf']
        else:
            return self.colors['low_conf']
    
    def draw_enhanced_bbox(self, frame, box, result):
        """
        绘制增强的检测框，显示详细信息
        
        Args:
            frame: 视频帧
            box: 检测框
            result: YOLO 结果对象
        """
        # 获取信息
        xyxy = box.xyxy[0].cpu().numpy()
        conf = float(box.conf[0])
        cls = int(box.cls[0])
        cls_name = result.names[cls]
        
        x1, y1, x2, y2 = map(int, xyxy)
        
        # 根据置信度选择颜色
        color = self.get_confidence_color(conf)
        
        # 绘制检测框（加粗）
        thickness = 3 if conf >= 0.8 else 2
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
        
        # 准备标签文本
        label = f"{cls_name}"
        conf_text = f"{conf:.3f} ({conf*100:.1f}%)"
        
        # 计算文本大小
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        font_thickness = 2
        
        (label_w, label_h), _ = cv2.getTextSize(label, font, font_scale, font_thickness)
        (conf_w, conf_h), _ = cv2.getTextSize(conf_text, font, font_scale-0.1, font_thickness-1)
        
        # 绘制标签背景（深色）
        bg_height = label_h + conf_h + 20
        bg_width = max(label_w, conf_w) + 20
        
        cv2.rectangle(
            frame,
            (x1, y1 - bg_height - 5),
            (x1 + bg_width, y1),
            self.colors['text_bg'],
            -1
        )
        
        # 添加半透明效果
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (x1, y1 - bg_height - 5),
            (x1 + bg_width, y1),
            color,
            -1
        )
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        
        # 绘制类别名称（大号）
        cv2.putText(
            frame, label,
            (x1 + 10, y1 - bg_height + label_h + 5),
            font, font_scale, (255, 255, 255), font_thickness
        )
        
        # 绘制置信度（带颜色）
        cv2.putText(
            frame, conf_text,
            (x1 + 10, y1 - 10),
            font, font_scale-0.1, color, font_thickness-1
        )
        
        # 在框的右上角显示编号
        box_id = f"#{len([b for b in result.boxes if float(b.conf[0]) >= conf])}"
        cv2.putText(
            frame, box_id,
            (x2 - 40, y1 + 25),
            font, 0.6, color, 2
        )
    
    def draw_info_panel(self, frame, fps, frame_count, detections, detection_details):
        """
        绘制信息面板
        
        Args:
            frame: 视频帧
            fps: 当前 FPS
            frame_count: 帧计数
            detections: 检测数量
            detection_details: 检测详情列表
        """
        height, width = frame.shape[:2]
        
        # 信息面板位置和大小
        panel_width = 300
        panel_height = min(200 + len(detection_details) * 30, height - 100)
        panel_x = 10
        panel_y = 10
        
        # 绘制半透明背景
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (panel_x, panel_y),
            (panel_x + panel_width, panel_y + panel_height),
            (0, 0, 0),
            -1
        )
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # 绘制边框
        cv2.rectangle(
            frame,
            (panel_x, panel_y),
            (panel_x + panel_width, panel_y + panel_height),
            (255, 255, 255),
            2
        )
        
        # 绘制标题
        cv2.putText(
            frame, "YOLO Real-time Detection",
            (panel_x + 10, panel_y + 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
        )
        
        # 绘制分隔线
        cv2.line(
            frame,
            (panel_x + 10, panel_y + 40),
            (panel_x + panel_width - 10, panel_y + 40),
            (255, 255, 255),
            1
        )
        
        # 绘制统计信息
        y_offset = panel_y + 65
        stats = [
            f"FPS: {fps:.1f}",
            f"Frame: {frame_count}",
            f"Detections: {detections}",
        ]
        
        for stat in stats:
            cv2.putText(
                frame, stat,
                (panel_x + 15, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1
            )
            y_offset += 25
        
        # 绘制检测详情
        if detection_details:
            y_offset += 10
            cv2.putText(
                frame, "Detection Details:",
                (panel_x + 15, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1
            )
            y_offset += 20
            
            for i, detail in enumerate(detection_details[:5]):  # 最多显示5个
                color = self.get_confidence_color(detail['conf'])
                text = f"#{i+1}: {detail['name']} {detail['conf']:.3f}"
                cv2.putText(
                    frame, text,
                    (panel_x + 20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1
                )
                y_offset += 20
        
        # 绘制操作提示
        help_y = height - 60
        help_texts = [
            "Press 'q' to quit",
            "Press 's' to screenshot",
            "Press 'p' to pause"
        ]
        
        for i, text in enumerate(help_texts):
            cv2.putText(
                frame, text,
                (10, help_y + i * 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1
            )
    
    def run_camera(self, camera_id=0, save_video=None):
        """
        实时摄像头检测（增强可视化）
        
        Args:
            camera_id: 摄像头 ID
            save_video: 保存视频路径
        """
        print(f"\n📹 启动摄像头检测 (ID: {camera_id})")
        
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            print(f"❌ 无法打开摄像头: {camera_id}")
            return
        
        # 设置分辨率
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"✓ 摄像头已打开")
        print(f"  - 分辨率: {width}x{height}")
        
        # 视频写入器
        writer = None
        if save_video:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(save_video, fourcc, 30, (width, height))
            print(f"  - 录制到: {save_video}")
        
        frame_count = 0
        fps_history = []
        screenshot_count = 0
        paused = False
        
        print(f"\n🎬 开始检测...")
        print(f"{'='*60}")
        
        try:
            while True:
                if not paused:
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
                    
                    result = results[0]
                    boxes = result.boxes
                    
                    # 收集检测详情
                    detection_details = []
                    for box in boxes:
                        conf = float(box.conf[0])
                        cls = int(box.cls[0])
                        cls_name = result.names[cls]
                        detection_details.append({
                            'name': cls_name,
                            'conf': conf,
                            'cls': cls
                        })
                    
                    # 按置信度排序
                    detection_details.sort(key=lambda x: x['conf'], reverse=True)
                    
                    # 绘制增强检测框
                    for box in boxes:
                        self.draw_enhanced_bbox(frame, box, result)
                    
                    # 计算 FPS
                    inference_time = time.time() - start_time
                    fps = 1 / inference_time if inference_time > 0 else 0
                    fps_history.append(fps)
                    if len(fps_history) > 30:
                        fps_history.pop(0)
                    avg_fps = sum(fps_history) / len(fps_history)
                    
                    # 绘制信息面板
                    self.draw_info_panel(
                        frame, avg_fps, frame_count,
                        len(boxes), detection_details
                    )
                    
                    # 保存帧
                    if writer:
                        writer.write(frame)
                    
                    # 显示
                    cv2.imshow('YOLO Enhanced Real-time Detection', frame)
                else:
                    # 暂停状态
                    paused_frame = frame.copy()
                    cv2.putText(
                        paused_frame, "PAUSED - Press 'p' to resume",
                        (width // 2 - 200, height // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2
                    )
                    cv2.imshow('YOLO Enhanced Real-time Detection', paused_frame)
                
                # 按键处理
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    print("\n⏸️  用户退出")
                    break
                elif key == ord('s'):
                    screenshot_count += 1
                    screenshot_path = f"screenshot_{screenshot_count:04d}.jpg"
                    cv2.imwrite(screenshot_path, frame)
                    print(f"📸 截图保存: {screenshot_path}")
                elif key == ord('p'):
                    paused = not paused
                    status = "暂停" if paused else "继续"
                    print(f"⏸️  {status}")
        
        finally:
            cap.release()
            if writer:
                writer.release()
            cv2.destroyAllWindows()
        
        avg_fps = sum(fps_history) / len(fps_history) if fps_history else 0
        
        print(f"\n{'='*60}")
        print(f"✓ 检测结束")
        print(f"  - 处理帧数: {frame_count}")
        print(f"  - 平均 FPS: {avg_fps:.1f}")
        print(f"  - 截图数量: {screenshot_count}")
    
    def run_video(self, video_path, save_path=None):
        """
        视频文件检测（增强可视化）
        
        Args:
            video_path: 视频文件路径
            save_path: 保存路径
        """
        print(f"\n🎬 处理视频: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"❌ 无法打开视频: {video_path}")
            return
        
        # 获取视频信息
        fps_video = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"✓ 视频信息:")
        print(f"  - 分辨率: {width}x{height}")
        print(f"  - 帧率: {fps_video} FPS")
        print(f"  - 总帧数: {total_frames}")
        
        # 创建视频写入器
        writer = None
        if save_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(save_path, fourcc, fps_video, (width, height))
            print(f"  - 保存到: {save_path}")
        
        frame_count = 0
        fps_history = []
        
        print(f"\n🎬 开始处理...")
        print(f"{'='*60}")
        
        try:
            while True:
                start_time = time.time()
                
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
                
                result = results[0]
                boxes = result.boxes
                
                # 收集检测详情
                detection_details = []
                for box in boxes:
                    conf = float(box.conf[0])
                    cls = int(box.cls[0])
                    cls_name = result.names[cls]
                    detection_details.append({
                        'name': cls_name,
                        'conf': conf,
                        'cls': cls
                    })
                
                detection_details.sort(key=lambda x: x['conf'], reverse=True)
                
                # 绘制增强检测框
                for box in boxes:
                    self.draw_enhanced_bbox(frame, box, result)
                
                # 计算 FPS
                inference_time = time.time() - start_time
                fps = 1 / inference_time if inference_time > 0 else 0
                fps_history.append(fps)
                if len(fps_history) > 30:
                    fps_history.pop(0)
                avg_fps = sum(fps_history) / len(fps_history)
                
                # 绘制信息面板
                self.draw_info_panel(
                    frame, avg_fps, frame_count,
                    len(boxes), detection_details
                )
                
                # 添加进度条
                progress = frame_count / total_frames
                bar_width = width - 40
                bar_height = 20
                bar_x = 20
                bar_y = height - 40
                
                # 绘制进度条背景
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (50, 50, 50), -1)
                # 绘制进度
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + int(bar_width * progress), bar_y + bar_height), (0, 255, 0), -1)
                # 绘制边框
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (255, 255, 255), 2)
                
                # 显示进度百分比
                progress_text = f"{progress*100:.1f}%"
                cv2.putText(frame, progress_text, (bar_x + bar_width // 2 - 30, bar_y + 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # 保存帧
                if writer:
                    writer.write(frame)
                
                # 显示
                cv2.imshow('YOLO Enhanced Video Detection', frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\n⏸️  用户中断")
                    break
                
                # 进度显示
                if frame_count % 30 == 0:
                    print(f"  处理进度: {frame_count}/{total_frames} ({progress*100:.1f}%)", end='\r')
        
        finally:
            cap.release()
            if writer:
                writer.release()
            cv2.destroyAllWindows()
        
        avg_fps = sum(fps_history) / len(fps_history) if fps_history else 0
        
        print(f"\n{'='*60}")
        print(f"✓ 视频处理完成")
        print(f"  - 处理帧数: {frame_count}/{total_frames}")
        print(f"  - 平均 FPS: {avg_fps:.1f}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='YOLO 实时检测 - 增强可视化版本')
    
    parser.add_argument('--model', type=str,
                       default='/home/luka/competition/projects/yolo/pen_detection/runs/pen_detection6/weights/best.pt',
                       help='模型文件路径')
    parser.add_argument('--conf', type=float, default=0.5,
                       help='置信度阈值 (default: 0.5)')
    parser.add_argument('--iou', type=float, default=0.45,
                       help='NMS IoU 阈值 (default: 0.45)')
    
    parser.add_argument('--camera', type=int, default=0,
                       help='摄像头 ID (default: 0)')
    parser.add_argument('--video', type=str,
                       help='视频文件路径')
    parser.add_argument('--save', type=str,
                       help='保存视频路径')
    
    args = parser.parse_args()
    
    try:
        # 初始化可视化器
        visualizer = YOLORealtimeVisualizer(
            model_path=args.model,
            conf_threshold=args.conf,
            iou_threshold=args.iou
        )
        
        # 视频或摄像头
        if args.video:
            visualizer.run_video(args.video, args.save)
        else:
            visualizer.run_camera(args.camera, args.save)
    
    except KeyboardInterrupt:
        print("\n\n⏸️  程序被用户中断")
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
