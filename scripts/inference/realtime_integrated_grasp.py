#!/usr/bin/env python3
"""
实时 YOLO + AnyGrasp 抓取系统
使用 RealSense 相机实时检测和计算抓取位姿
"""

import sys
import os
import cv2
import numpy as np
from pathlib import Path
import time

# 添加项目路径
sys.path.append(str(Path.home() / 'competition/projects/anygrasp'))

try:
    import pyrealsense2 as rs
    REALSENSE_AVAILABLE = True
except ImportError:
    print("⚠️ pyrealsense2 未安装，将使用模拟模式")
    REALSENSE_AVAILABLE = False

from integrated_grasp_system import IntegratedGraspSystem


class RealtimeGraspDemo:
    """实时抓取演示"""
    
    def __init__(
        self,
        yolo_model_path: str,
        anygrasp_checkpoint: str,
        anygrasp_license: str = None,
        width: int = 640,
        height: int = 480,
        fps: int = 30
    ):
        """
        初始化
        
        Args:
            yolo_model_path: YOLO 模型路径
            anygrasp_checkpoint: AnyGrasp 检测点
            anygrasp_license: AnyGrasp 许可证
            width: 图像宽度
            height: 图像高度
            fps: 帧率
        """
        print("=" * 70)
        print("🎥 初始化实时抓取系统")
        print("=" * 70)
        
        self.width = width
        self.height = height
        self.fps = fps
        
        # 初始化集成系统
        self.grasp_system = IntegratedGraspSystem(
            yolo_model_path=yolo_model_path,
            anygrasp_checkpoint=anygrasp_checkpoint,
            anygrasp_license=anygrasp_license,
            conf_threshold=0.5,
            grasp_top_k=3
        )
        
        # 初始化相机
        if REALSENSE_AVAILABLE:
            self.init_realsense()
        else:
            print("\n⚠️ RealSense 不可用，使用模拟模式")
            self.pipeline = None
        
        # 统计信息
        self.frame_count = 0
        self.process_time = 0
        self.last_results = []
        
        print("\n✓ 系统初始化完成")
        print("=" * 70 + "\n")
    
    def init_realsense(self):
        """初始化 RealSense 相机"""
        print("\n📷 初始化 RealSense 相机...")
        
        try:
            self.pipeline = rs.pipeline()
            config = rs.config()
            
            # 配置流
            config.enable_stream(rs.stream.color, self.width, self.height,
                               rs.format.bgr8, self.fps)
            config.enable_stream(rs.stream.depth, self.width, self.height,
                               rs.format.z16, self.fps)
            
            # 启动
            profile = self.pipeline.start(config)
            
            # 获取内参
            color_stream = profile.get_stream(rs.stream.color)
            color_intrinsics = color_stream.as_video_stream_profile().get_intrinsics()
            
            self.intrinsics = {
                'fx': color_intrinsics.fx,
                'fy': color_intrinsics.fy,
                'cx': color_intrinsics.ppx,
                'cy': color_intrinsics.ppy,
                'width': color_intrinsics.width,
                'height': color_intrinsics.height
            }
            
            # 对齐
            self.align = rs.align(rs.stream.color)
            
            print(f"  ✓ RealSense 启动成功")
            print(f"    - 分辨率: {self.width}x{self.height}")
            print(f"    - 帧率: {self.fps} FPS")
            print(f"    - 焦距: fx={self.intrinsics['fx']:.1f}, "
                  f"fy={self.intrinsics['fy']:.1f}")
            
        except Exception as e:
            print(f"  ❌ RealSense 初始化失败: {e}")
            self.pipeline = None
    
    def get_frame(self):
        """获取一帧数据"""
        if not REALSENSE_AVAILABLE or self.pipeline is None:
            return None, None, None, None
        
        try:
            # 等待帧
            frames = self.pipeline.wait_for_frames(timeout_ms=5000)
            aligned_frames = self.align.process(frames)
            
            # 获取对齐的帧
            color_frame = aligned_frames.get_color_frame()
            depth_frame = aligned_frames.get_depth_frame()
            
            if not color_frame or not depth_frame:
                return None, None, None, None
            
            # 转换为 numpy
            color_image = np.asanyarray(color_frame.get_data())
            depth_image = np.asanyarray(depth_frame.get_data())
            
            # 生成点云
            points, colors = self.generate_pointcloud(
                depth_image, color_image
            )
            
            return color_image, depth_image, points, colors
            
        except Exception as e:
            print(f"⚠️ 获取帧失败: {e}")
            return None, None, None, None
    
    def generate_pointcloud(
        self,
        depth_image: np.ndarray,
        color_image: np.ndarray
    ):
        """从深度图生成点云"""
        h, w = depth_image.shape
        fx = self.intrinsics['fx']
        fy = self.intrinsics['fy']
        cx = self.intrinsics['cx']
        cy = self.intrinsics['cy']
        
        # 生成像素坐标网格
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        u = u.flatten()
        v = v.flatten()
        
        # 深度值（米）
        z = depth_image.flatten() * 0.001  # mm to m
        
        # 3D 坐标
        x = (u - cx) * z / fx
        y = (v - cy) * z / fy
        
        points = np.stack([x, y, z], axis=1)
        
        # 颜色 (BGR to RGB, 0-1 范围)
        colors = color_image.reshape(-1, 3)[:, ::-1] / 255.0
        
        # 过滤无效点
        valid_mask = z > 0.01  # 最小深度 10mm
        points = points[valid_mask]
        colors = colors[valid_mask]
        
        return points, colors
    
    def draw_results(
        self,
        image: np.ndarray,
        results: list,
        fps: float
    ) -> np.ndarray:
        """绘制结果"""
        vis_image = image.copy()
        h, w = vis_image.shape[:2]
        
        # 绘制信息面板
        panel_height = 150
        panel = np.zeros((panel_height, w, 3), dtype=np.uint8)
        panel[:] = (40, 40, 40)
        
        # FPS
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(panel, fps_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # 检测数量
        det_text = f"Detections: {len(results)}"
        cv2.putText(panel, det_text, (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # 控制提示
        controls = "Space: Process | Q: Quit | S: Save"
        cv2.putText(panel, controls, (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # 绘制每个检测结果
        for idx, result in enumerate(results):
            detection = result['detection']
            pose = result['pose_6dof']
            
            # 检测框
            bbox = detection['bbox'].astype(int)
            x1, y1, x2, y2 = bbox
            
            # 颜色：根据置信度
            conf = pose['confidence']
            if conf >= 0.8:
                color = (0, 255, 0)  # 绿色
            elif conf >= 0.5:
                color = (0, 255, 255)  # 黄色
            else:
                color = (0, 165, 255)  # 橙色
            
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)
            
            # 中心点
            center = detection['center'].astype(int)
            cv2.circle(vis_image, tuple(center), 5, (0, 0, 255), -1)
            
            # 标签
            label = f"{detection['class_name']} {detection['confidence']:.2f}"
            cv2.putText(vis_image, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # 抓取信息
            grasp_text = f"Grasp: {conf:.2f}"
            cv2.putText(vis_image, grasp_text, (x1, y2 + 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            
            # 在面板上显示位姿
            y_offset = 120 + idx * 25
            if y_offset < panel_height - 5:
                pos = pose['position']
                pose_text = f"[{idx+1}] Pos: ({pos['x']:.3f}, {pos['y']:.3f}, {pos['z']:.3f})"
                cv2.putText(panel, pose_text, (10, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 255, 150), 1)
        
        # 合并图像和面板
        combined = np.vstack([vis_image, panel])
        
        return combined
    
    def run(self, target_class: str = None, auto_process: bool = False):
        """
        运行实时演示
        
        Args:
            target_class: 目标类别
            auto_process: 是否自动处理每帧
        """
        print("\n" + "=" * 70)
        print("🚀 开始实时演示")
        print("=" * 70)
        print("\n💡 控制:")
        print("  - 空格键: 处理当前帧（计算抓取位姿）")
        print("  - Q: 退出")
        print("  - S: 保存当前结果")
        print("  - A: 切换自动处理模式")
        print("\n" + "=" * 70 + "\n")
        
        if self.pipeline is None:
            print("❌ 相机未初始化")
            return
        
        cv2.namedWindow('YOLO + AnyGrasp Realtime', cv2.WINDOW_NORMAL)
        
        fps = 0
        last_time = time.time()
        frame_times = []
        
        auto_mode = auto_process
        
        try:
            while True:
                # 获取帧
                color_image, depth_image, points, colors = self.get_frame()
                
                if color_image is None:
                    continue
                
                # 计算 FPS
                current_time = time.time()
                frame_times.append(current_time - last_time)
                if len(frame_times) > 30:
                    frame_times.pop(0)
                fps = 1.0 / np.mean(frame_times) if frame_times else 0
                last_time = current_time
                
                # 检测按键
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    print("\n👋 退出...")
                    break
                elif key == ord(' ') or (auto_mode and self.frame_count % 30 == 0):
                    # 处理当前帧
                    print(f"\n{'='*70}")
                    print(f"🔄 处理第 {self.frame_count} 帧")
                    print(f"{'='*70}")
                    
                    start = time.time()
                    self.last_results = self.grasp_system.process(
                        rgb_image=color_image,
                        depth_image=depth_image,
                        points=points,
                        colors=colors,
                        intrinsics=self.intrinsics,
                        target_class=target_class,
                        visualize=False
                    )
                    process_time = time.time() - start
                    
                    print(f"\n⏱️  处理时间: {process_time:.2f} 秒")
                    print(f"{'='*70}\n")
                    
                elif key == ord('s'):
                    # 保存结果
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    save_dir = Path.home() / 'competition/data/results/integrated_grasp'
                    save_dir.mkdir(parents=True, exist_ok=True)
                    
                    # 保存图像
                    img_path = save_dir / f'grasp_{timestamp}.jpg'
                    cv2.imwrite(str(img_path), color_image)
                    
                    # 保存结果
                    if self.last_results:
                        result_path = save_dir / f'grasp_{timestamp}.txt'
                        with open(result_path, 'w') as f:
                            for idx, result in enumerate(self.last_results):
                                f.write(f"Object {idx+1}: {result['detection']['class_name']}\n")
                                pose = result['pose_6dof']
                                f.write(f"Position: {pose['position']}\n")
                                f.write(f"Euler: {pose['euler_degrees']}\n")
                                f.write(f"Confidence: {pose['confidence']:.3f}\n")
                                f.write("\n")
                        print(f"💾 结果已保存: {result_path}")
                    
                    print(f"💾 图像已保存: {img_path}")
                    
                elif key == ord('a'):
                    # 切换自动模式
                    auto_mode = not auto_mode
                    mode_str = "开启" if auto_mode else "关闭"
                    print(f"\n🔄 自动处理模式: {mode_str}")
                
                # 绘制结果
                display_image = self.draw_results(
                    color_image,
                    self.last_results,
                    fps
                )
                
                cv2.imshow('YOLO + AnyGrasp Realtime', display_image)
                
                self.frame_count += 1
                
        except KeyboardInterrupt:
            print("\n\n⚠️ 用户中断")
        
        finally:
            self.cleanup()
    
    def cleanup(self):
        """清理资源"""
        print("\n🧹 清理资源...")
        
        if self.pipeline:
            self.pipeline.stop()
        
        cv2.destroyAllWindows()
        
        print("✓ 清理完成")


def main():
    """主程序"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='YOLO + AnyGrasp 实时抓取演示'
    )
    parser.add_argument(
        '--yolo-model',
        default=str(Path.home() / 'competition/projects/yolo/pen_detection/runs/pen_detection6/weights/best.pt'),
        help='YOLO 模型路径'
    )
    parser.add_argument(
        '--anygrasp-checkpoint',
        default=str(Path.home() / 'anygrasp_sdk/grasp_detection/checkpoint_detection.tar'),
        help='AnyGrasp checkpoint 路径'
    )
    parser.add_argument(
        '--anygrasp-license',
        default=str(Path.home() / 'anygrasp_sdk/license/license.zip'),
        help='AnyGrasp 许可证路径'
    )
    parser.add_argument(
        '--target-class',
        default=None,
        help='目标类别（如 pen），默认检测所有'
    )
    parser.add_argument(
        '--auto',
        action='store_true',
        help='自动处理模式'
    )
    parser.add_argument(
        '--width',
        type=int,
        default=640,
        help='图像宽度'
    )
    parser.add_argument(
        '--height',
        type=int,
        default=480,
        help='图像高度'
    )
    parser.add_argument(
        '--fps',
        type=int,
        default=30,
        help='帧率'
    )
    
    args = parser.parse_args()
    
    # 检查文件
    if not Path(args.yolo_model).exists():
        print(f"❌ YOLO 模型不存在: {args.yolo_model}")
        return
    
    if not Path(args.anygrasp_checkpoint).exists():
        print(f"⚠️ AnyGrasp checkpoint 不存在: {args.anygrasp_checkpoint}")
        print("将只运行 YOLO 检测")
    
    # 运行
    try:
        demo = RealtimeGraspDemo(
            yolo_model_path=args.yolo_model,
            anygrasp_checkpoint=args.anygrasp_checkpoint,
            anygrasp_license=args.anygrasp_license,
            width=args.width,
            height=args.height,
            fps=args.fps
        )
        
        demo.run(
            target_class=args.target_class,
            auto_process=args.auto
        )
        
    except Exception as e:
        print(f"\n❌ 运行失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
