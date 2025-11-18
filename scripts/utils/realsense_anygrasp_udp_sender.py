#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RealSense → AnyGrasp 抓取推理并通过 UDP 推送位姿。

在 conda 环境中运行 YOLO + AnyGrasp 流程，并将首个抓取位姿发送到 UDP，
由 `ros_udp_bridge.py` 在系统 ROS2 环境中接收后转发到话题。

示例：
    conda activate competition
    python scripts/utils/realsense_anygrasp_udp_sender.py --udp-host 127.0.0.1 --udp-port 5005
"""

import argparse
import json
import socket
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

# local imports
import sys
sys.path.append(str(Path.home() / 'competition/projects/anygrasp'))
from integrated_grasp_system import IntegratedGraspSystem  # noqa: E402


# ================================ 工具函数 ================================== #
def depth_to_pointcloud(depth_image, rgb_image, intrinsics):
    """根据深度图生成降采样点云。"""
    h, w = depth_image.shape
    fx, fy = intrinsics['fx'], intrinsics['fy']
    cx, cy = intrinsics['cx'], intrinsics['cy']

    points = []
    colors = []

    for v in range(0, h, 2):  # 2x2 down-sampling
        for u in range(0, w, 2):
            z = depth_image[v, u] / 1000.0  # mm → m
            if 0.0 < z < 2.0:
                x = (u - cx) * z / fx
                y = (v - cy) * z / fy
                points.append([x, y, z])
                colors.append(rgb_image[v, u] / 255.0)

    return np.array(points, dtype=np.float32), np.array(colors, dtype=np.float32)


def save_snapshot(rgb_image, depth_image, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    rgb_path = out_dir / f"{ts}_rgb.png"
    depth_path = out_dir / f"{ts}_depth.png"
    # rgb_image 是 RGB，需要转成 BGR 才能正确用 imwrite
    cv2.imwrite(str(rgb_path), cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(depth_path), depth_image)
    print(f"💾 已保存快照 → {rgb_path}")
    print(f"              → {depth_path}")


def send_pose(sock: socket.socket, host: str, port: int, pose: dict) -> Optional[List[float]]:
    """将位姿打包为 [x, y, z, roll, pitch, yaw] (弧度) 并通过 UDP 发送。"""
    if not pose:
        return None

    pos = pose.get('position') or {}
    euler = pose.get('euler_angles') or {}
    if not {'x', 'y', 'z'}.issubset(pos) or not {'roll', 'pitch', 'yaw'}.issubset(euler):
        return None

    payload = [
        float(pos['x']),
        float(pos['y']),
        float(pos['z']),
        float(np.deg2rad(euler['roll'])),
        float(np.deg2rad(euler['pitch'])),
        float(np.deg2rad(euler['yaw'])),
    ]

    message = json.dumps(payload).encode('utf-8')
    sock.sendto(message, (host, port))
    return payload


def display_preview(frame_bgr, pose_payload: Optional[List[float]]) -> None:
    overlay = frame_bgr.copy()
    if pose_payload:
        cv2.putText(
            overlay,
            f"已发送位姿: x={pose_payload[0]:.3f} y={pose_payload[1]:.3f} z={pose_payload[2]:.3f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )
    cv2.putText(
        overlay,
        "快捷键: s=抓取并发送  c=仅保存  q=退出",
        (10, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1,
    )
    cv2.imshow('AnyGrasp UDP 发送器', overlay)


def build_integrated_system(args) -> IntegratedGraspSystem:
    """
    不依赖签名探测；用 try/except 方式逐个尝试不同关键字组合，直到实例化成功。
    兼容以下可能的构造参数：
      - yolo_weights（可选）
      - confidence_threshold（可选）
      - 根目录关键字候选：None、'model_root'、'anygrasp_root'、'model_dir'、'sdk_root'、'root'、'repo_root'
    """
    sdk_path = str(Path(args.sdk_root) if getattr(args, 'sdk_root', None) else (Path.home() / 'anygrasp_sdk' / 'grasp_detection'))

    # 允许的根目录关键字依次尝试（None 表示不传根目录）
    root_keys = [None, 'model_root', 'anygrasp_root', 'model_dir', 'sdk_root', 'root', 'repo_root']

    # 我们还要考虑部分实现不接受 yolo_weights / confidence_threshold
    include_flags = [
        (True,  True),
        (True,  False),
        (False, True),
        (False, False),
    ]

    last_error = None
    for include_yolo, include_conf in include_flags:
        for root_key in root_keys:
            kwargs = {}
            if include_yolo:
                kwargs['yolo_weights'] = str(args.yolo_weights)
            if include_conf:
                kwargs['confidence_threshold'] = float(args.confidence)
            if root_key is not None:
                kwargs[root_key] = sdk_path

            try:
                sys.stdout.flush()
                inst = IntegratedGraspSystem(**kwargs)
                # 打印成功的关键字组合，便于日后固定
                used = ", ".join([f"{k}={v}" for k, v in kwargs.items()]) or "（无关键字参数）"
                print(f"✓ IntegratedGraspSystem 初始化成功，使用参数：{used}")
                return inst
            except TypeError as e:
                # 典型报错：unexpected keyword argument 'xxx'
                last_error = e
            except Exception as e:  # 其他初始化错误也继续尝试
                last_error = e

    # 如果所有组合都失败，抛出最后一个错误并给出提示
    raise TypeError(
        "无法实例化 IntegratedGraspSystem：多种参数组合均失败。\n"
        f"最后错误：{last_error}\n"
        "建议：查看 integrated_grasp_system.py 中 IntegratedGraspSystem.__init__ 的真实入参，"
        "然后在本脚本的 build_integrated_system 中固定对应关键字。"
    )


# ================================ 主逻辑 ================================== #
def run(args):
    # 依赖硬件的库：未安装直接给出友好提示
    try:
        import pyrealsense2 as rs
    except ImportError as exc:  # pragma: no cover - hardware dependency
        raise SystemExit("pyrealsense2 未安装，请运行: pip install pyrealsense2") from exc

    # 构建抓取系统（多方案自动尝试）
    system = build_integrated_system(args)

    # UDP 套接字
    socket.setdefaulttimeout(None)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    # RealSense 管线配置
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

    print("📡 正在启动 RealSense 管线…")
    profile = pipeline.start(config)

    color_intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    intrinsics = {
        'fx': color_intr.fx,
        'fy': color_intr.fy,
        'cx': color_intr.ppx,
        'cy': color_intr.ppy,
    }
    print(f"✓ 彩色分辨率: {color_intr.width}x{color_intr.height}")
    print(f"✓ 相机内参: fx={intrinsics['fx']:.1f} fy={intrinsics['fy']:.1f}")

    try:
        frame_count = 0
        last_payload = None
        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            # RealSense color_frame 默认是 BGR8；先转成 numpy，再转 RGB 给你的 pipeline
            bgr = np.asanyarray(color_frame.get_data())
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            depth = np.asanyarray(depth_frame.get_data())
            preview = bgr.copy()  # 显示窗口用 BGR

            frame_count += 1
            should_infer = args.auto and frame_count % args.interval == 0

            if should_infer:
                print("\n🔄 自动模式推理…")
                last_payload = infer_and_send(
                    system,
                    rgb,
                    depth,
                    intrinsics,
                    sock,
                    args.udp_host,
                    args.udp_port,
                    args.target_class,
                    args.top_k,
                )

            display_preview(preview, last_payload)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            if key == ord('c'):
                save_snapshot(rgb, depth, Path(args.snapshot_dir))
            if key == ord('s'):
                print("\n🔍 手动推理…")
                last_payload = infer_and_send(
                    system,
                    rgb,
                    depth,
                    intrinsics,
                    sock,
                    args.udp_host,
                    args.udp_port,
                    args.target_class,
                    args.top_k,
                )

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        sock.close()
    print("🛑 发送器已停止")


def infer_and_send(system: IntegratedGraspSystem, rgb, depth, intrinsics, sock, host, port, target_class, top_k):
    points, colors = depth_to_pointcloud(depth, rgb, intrinsics)
    results = system.process(
        rgb_image=rgb,
        depth_image=depth,
        points=points,
        colors=colors,
        intrinsics=intrinsics,
        target_class=target_class,
        visualize=True,
        visualize_3d=False,
        visualize_3d_top_k=top_k,
    )

    if not results:
        print("❌ 未找到可抓取目标")
        return None

    payload = None
    for idx, result in enumerate(results, start=1):
        detection = result.get('detection') or {}
        pose = result.get('pose_6dof')
        print(f"结果 #{idx}: 类别={detection.get('class_name')} 置信度={detection.get('confidence', 0):.2f}")
        if not payload:
            payload = send_pose(sock, host, port, pose)
            if payload:
                print(
                    f"✅ 已发送位姿到 {host}:{port} → "
                    f"[{payload[0]:.3f}, {payload[1]:.3f}, {payload[2]:.3f}, {payload[3]:.3f}, {payload[4]:.3f}, {payload[5]:.3f}]"
                )
    return payload


def parse_args():
    parser = argparse.ArgumentParser(description="RealSense AnyGrasp UDP 发送器")
    parser.add_argument('--udp-host', default='127.0.0.1', help='UDP 接收端主机（桥接程序主机）')
    parser.add_argument('--udp-port', type=int, default=5005, help='UDP 接收端口')
    parser.add_argument('--target-class', help='仅处理指定的 YOLO 类别名称')

    parser.add_argument(
        '--yolo-weights',
        type=Path,
        default=Path.home() / 'competition/data/datasets/merged_new_dataset/runs/train_36classes/weights/best.pt',
        help='YOLO 权重文件路径'
    )
    parser.add_argument('--confidence', type=float, default=0.45, help='YOLO 置信度阈值')
    parser.add_argument('--auto', action='store_true', help='启用自动模式（每隔 --interval 帧运行一次）')
    parser.add_argument('--interval', type=int, default=10, help='自动模式下的帧间隔')
    parser.add_argument('--top-k', type=int, default=5, help='可视化保留的抓取候选数量')
    parser.add_argument('--snapshot-dir', default=str(Path.home() / 'competition/logs/realsense'), help='保存快照的目录')

    # AnyGrasp/模型根目录（我们会尝试以不同关键字名传入）
    parser.add_argument(
        '--sdk-root',
        type=str,
        default=str(Path.home() / 'anygrasp_sdk' / 'grasp_detection'),
        help='AnyGrasp/模型根目录（可能对应 model_root/anygrasp_root/model_dir/sdk_root/root/repo_root）'
    )

    return parser.parse_args()


if __name__ == '__main__':
    run(parse_args())
