#!/usr/bin/env python3
"""
YOLO + AnyGrasp 联合推理脚本
输入: RGB图像 + 深度图 + 相机内参
输出: 物体检测 + 六轴抓取位姿

使用方法:
  python yolo_anygrasp_inference.py --rgb rgb.jpg --depth depth.png
  python yolo_anygrasp_inference.py --realsense  # 使用 RealSense 相机
  python yolo_anygrasp_inference.py --realsense --ros  # 同步发布抓取位姿到 ROS2
"""

import sys
import json
import socket
import cv2
import numpy as np
import argparse
from datetime import datetime
from pathlib import Path

try:
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from std_msgs.msg import Float64MultiArray
except ImportError:  # pragma: no cover - ROS2 可选依赖
    rclpy = None
    QoSProfile = ReliabilityPolicy = Float64MultiArray = None

# 添加路径
sys.path.append(str(Path.home() / 'competition/projects/anygrasp'))
from integrated_grasp_system import IntegratedGraspSystem


class RosGraspPublisher:
    """将抓取位姿发布到 ROS2 主题."""

    def __init__(self, topic: str = "changable_grasppoint", node_name: str = "yolo_anygrasp_bridge"):
        if rclpy is None:
            raise ImportError("未找到 ROS2 依赖 rclpy，请安装 ROS2 Python 包或取消 --ros 选项")

        self.topic = topic
        self.node_name = node_name
        self.node = None
        self.publisher = None
        self._ros_initialized = False

    def start(self):
        if not self._ros_initialized:
            rclpy.init(args=None)
            self._ros_initialized = True

        self.node = rclpy.create_node(self.node_name)
        qos = QoSProfile(depth=10)
        qos.reliability = ReliabilityPolicy.RELIABLE
        self.publisher = self.node.create_publisher(Float64MultiArray, self.topic, qos)
        self.node.get_logger().info(f"已连接 ROS2 主题: {self.topic}")

    def publish_pose(self, pose: dict):
        if not self.publisher or not pose:
            return

        position = pose.get('position') or {}
        euler = pose.get('euler_angles') or {}

        required_keys = {'x', 'y', 'z'}
        if not required_keys.issubset(position.keys()):
            return
        if not {'roll', 'pitch', 'yaw'}.issubset(euler.keys()):
            return

        data = [
            float(position['x']),
            float(position['y']),
            float(position['z']),
            float(np.deg2rad(euler['roll'])),
            float(np.deg2rad(euler['pitch'])),
            float(np.deg2rad(euler['yaw'])),
        ]

        msg = Float64MultiArray()
        msg.data = data
        self.publisher.publish(msg)
        if self.node:
            self.node.get_logger().info(f"发布抓取位姿: {data}")

    def shutdown(self):
        if self.publisher and self.node:
            self.node.get_logger().info("关闭 ROS2 发布器")
        if self.node:
            self.node.destroy_node()
            self.node = None
        if self._ros_initialized and rclpy is not None:
            rclpy.shutdown()
            self._ros_initialized = False


class UdpPoseSender:
    """将抓取位姿通过 UDP 发送给桥接程序."""

    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send_pose(self, pose: dict):
        if not pose:
            return

        position = pose.get('position') or {}
        euler = pose.get('euler_angles') or {}

        if not {'x', 'y', 'z'}.issubset(position.keys()):
            return
        if not {'roll', 'pitch', 'yaw'}.issubset(euler.keys()):
            return

        data = [
            float(position['x']),
            float(position['y']),
            float(position['z']),
            float(np.deg2rad(euler['roll'])),
            float(np.deg2rad(euler['pitch'])),
            float(np.deg2rad(euler['yaw'])),
        ]

        payload = json.dumps(data).encode('utf-8')
        self._sock.sendto(payload, (self.host, self.port))
        print(f"📡 已通过 UDP 发送抓取位姿到 {self.host}:{self.port} → {data}")

    def close(self):
        self._sock.close()


def publish_first_pose(results, ros_publisher=None, udp_sender=None):
    """发布结果中抓取置信度最高的六轴抓取位姿."""
    if not results:
        return

    # 找出抓取置信度最高的结果
    best_result = None
    best_confidence = -1.0
    
    for result in results:
        pose = result.get('pose_6dof') if isinstance(result, dict) else None
        if pose and 'confidence' in pose:
            grasp_confidence = float(pose.get('confidence', 0.0))
            if grasp_confidence > best_confidence:
                best_confidence = grasp_confidence
                best_result = result
    
    # 如果没找到带置信度的，回退到第一个有效结果
    if best_result is None:
        for result in results:
            pose = result.get('pose_6dof') if isinstance(result, dict) else None
            if pose:
                best_result = result
                break
    
    # 发布最佳结果
    if best_result:
        pose = best_result.get('pose_6dof')
        detection = best_result.get('detection', {})
        class_name = detection.get('class_name', 'object')
        grasp_conf = pose.get('confidence', 0.0) if pose else 0.0
        
        print(f"\n📌 选择抓取目标: {class_name}，抓取置信度: {grasp_conf:.2%}")
        
        if ros_publisher:
            ros_publisher.publish_pose(pose)
        if udp_sender:
            udp_sender.send_pose(pose)


def publish_ordered_sequence_pose(results, ros_publisher=None, udp_sender=None, sequence=None):
    """按照指定的类别顺序抓取物体.
    
    策略：
    1. 按照预定义的类别顺序查找物体
    2. 找到第一个存在的类别就抓取该物体（使用该类别置信度最高的结果）
    3. 如果当前顺序的类别不存在，则查找下一个顺序的类别
    
    Args:
        results: 检测结果列表
        ros_publisher: ROS2 发布器
        udp_sender: UDP 发送器
        sequence: 类别顺序列表，默认为 [Coffee, Meat-Can, Foam_Brick, Eggs_Plush, Toothpaste]
    """
    if not results:
        return
    
    # 默认抓取顺序
    if sequence is None:
        sequence = ['Coffee', 'Meat-Can', 'Foam_Brick', 'Eggs_Plush', 'Toothpaste']
    
    # 提取所有有效结果（包含 pose_6dof）
    valid_results = []
    for result in results:
        pose = result.get('pose_6dof') if isinstance(result, dict) else None
        detection = result.get('detection', {}) if isinstance(result, dict) else {}
        if pose and detection and 'class_name' in detection:
            valid_results.append(result)
    
    if not valid_results:
        print("\n⚠️ 未找到有效的抓取位姿")
        return
    
    # 按类别分组
    results_by_class = {}
    for result in valid_results:
        class_name = result.get('detection', {}).get('class_name', '')
        if class_name not in results_by_class:
            results_by_class[class_name] = []
        results_by_class[class_name].append(result)
    
    # 对每个类别的结果按置信度排序
    for class_name in results_by_class:
        results_by_class[class_name].sort(
            key=lambda r: float(r.get('pose_6dof', {}).get('confidence', 0.0)),
            reverse=True
        )
    
    # 按照指定顺序查找
    print(f"\n📋 按顺序抓取策略（优先级顺序）:")
    for i, target_class in enumerate(sequence, 1):
        if target_class in results_by_class:
            class_results = results_by_class[target_class]
            best_result = class_results[0]  # 该类别中置信度最高的
            
            pose = best_result.get('pose_6dof')
            detection = best_result.get('detection', {})
            grasp_conf = pose.get('confidence', 0.0) if pose else 0.0
            detection_conf = detection.get('confidence', 0.0)
            
            print(f"\n✅ 找到优先级 {i} 的目标: {target_class}")
            print(f"   检测置信度: {detection_conf:.2%}")
            print(f"   抓取置信度: {grasp_conf:.2%}")
            if len(class_results) > 1:
                print(f"   该类别共 {len(class_results)} 个候选，选择置信度最高的")
            
            print(f"\n📌 选择抓取目标: {target_class}")
            print(f"   优先级: {i}/{len(sequence)}")
            print(f"   抓取置信度: {grasp_conf:.2%}")
            
            if ros_publisher:
                ros_publisher.publish_pose(pose)
            if udp_sender:
                udp_sender.send_pose(pose)
            
            return  # 找到第一个就返回
    
    # 如果所有顺序的类别都不存在，显示所有检测到的类别
    print("\n⚠️ 未找到顺序列表中的任何类别")
    print(f"   顺序列表: {sequence}")
    print(f"   实际检测到的类别: {list(results_by_class.keys())}")
    print("\n💡 使用默认策略：选择置信度最高的物体")
    publish_first_pose(results, ros_publisher, udp_sender)


def publish_layer_based_pose(results, ros_publisher=None, udp_sender=None, layer_height=0.02, confidence_threshold_ratio=0.85):
    """按 z 轴高度分层抓取：以指定高度（默认20mm）分层，每层内优先抓取置信度最高的物体.
    
    改进策略：
    1. 将所有物体按 z 轴高度分层（每层 layer_height 米）
    2. 计算全局最高置信度作为参考
    3. 从高层（z值较小）开始，每层内按抓取置信度降序排序
    4. 优先抓取最高层中置信度最高的物体
    5. 但如果最高层的最高置信度明显低于全局最高（低于全局最高*confidence_threshold_ratio），
       则降层选择，或直接使用全局最高置信度的物体
    
    Args:
        confidence_threshold_ratio: 如果最高层的置信度低于全局最高的此比例，则降层或使用全局最高
    """
    if not results:
        return
    
    # 提取所有有效结果（包含 pose_6dof）
    valid_results = []
    for result in results:
        pose = result.get('pose_6dof') if isinstance(result, dict) else None
        if pose and 'position' in pose and 'z' in pose['position']:
            valid_results.append(result)
    
    if not valid_results:
        print("\n⚠️ 未找到有效的抓取位姿，无法进行分层抓取")
        return
    
    # 按 z 轴高度分层（z 值越小越高层，因为通常在桌面上方）
    layers = {}  # {layer_index: [results]}
    
    for result in valid_results:
        pose = result.get('pose_6dof')
        z = float(pose['position']['z'])
        
        # 计算层索引（向下取整，z值越小层号越大表示越上层）
        # 为了直观，我们让层号越大表示越高层（z值越小）
        # 使用 -z 来反转，使得值越大表示越高层
        layer_index = int(-z / layer_height)  # z越小，layer_index越大（越高层）
        
        if layer_index not in layers:
            layers[layer_index] = []
        layers[layer_index].append(result)
    
    # 计算全局最高置信度作为参考
    global_max_confidence = max(
        float(r.get('pose_6dof', {}).get('confidence', 0.0)) 
        for r in valid_results
    ) if valid_results else 0.0
    
    # 对每层内的物体按抓取置信度降序排序
    for layer_index in layers:
        layers[layer_index].sort(
            key=lambda r: float(r.get('pose_6dof', {}).get('confidence', 0.0)),
            reverse=True
        )
    
    # 从最高层开始（layer_index 最大的），选择该层内置信度最高的物体
    if not layers:
        print("\n⚠️ 无法分层，使用默认策略")
        publish_first_pose(results, ros_publisher, udp_sender)
        return
    
    # 找到最高层（最大的 layer_index）
    max_layer = max(layers.keys())
    best_layer_results = layers[max_layer]
    best_result_in_layer = best_layer_results[0]  # 该层内置信度最高的
    layer_best_conf = float(best_result_in_layer.get('pose_6dof', {}).get('confidence', 0.0))
    
    # 改进策略：如果最高层的置信度明显低于全局最高，则考虑降层或使用全局最优
    if global_max_confidence > 0 and layer_best_conf < global_max_confidence * confidence_threshold_ratio:
        # 找到全局最高置信度的物体及其所在层
        global_best_result = max(
            valid_results,
            key=lambda r: float(r.get('pose_6dof', {}).get('confidence', 0.0))
        )
        global_best_conf = float(global_best_result.get('pose_6dof', {}).get('confidence', 0.0))
        
        # 计算全局最优物体所在的层
        global_best_z = float(global_best_result.get('pose_6dof', {}).get('position', {}).get('z', 0.0))
        global_best_layer = int(-global_best_z / layer_height)
        
        # 判断：如果全局最优在较低层但置信度显著更高，则选择全局最优
        if global_best_layer < max_layer and global_best_conf > layer_best_conf * 1.1:  # 至少高10%
            print(f"\n⚠️ 最高层({max_layer})的最佳置信度({layer_best_conf:.4f})明显低于全局最优({global_best_conf:.4f})")
            print(f"   降层选择：使用全局最优（层{global_best_layer}，置信度提升{(global_best_conf/layer_best_conf-1)*100:.1f}%）")
            best_result = global_best_result
            max_layer = global_best_layer
            best_layer_results = layers.get(global_best_layer, [global_best_result])
        else:
            # 即使置信度稍低，仍优先高层策略（避免碰撞）
            print(f"\n💡 最高层置信度({layer_best_conf:.4f})略低于全局最优({global_best_conf:.4f})，但优先保证高层抓取策略")
            best_result = best_result_in_layer
    else:
        # 最高层的置信度足够高，直接使用
        best_result = best_result_in_layer
    
    pose = best_result.get('pose_6dof')
    detection = best_result.get('detection', {})
    class_name = detection.get('class_name', 'object')
    grasp_conf = pose.get('confidence', 0.0)
    z_pos = pose['position']['z']
    
    # 显示分层信息
    print(f"\n📊 分层抓取分析（层高: {layer_height*1000:.0f}mm）:")
    print(f"   检测到 {len(valid_results)} 个有效物体，分布在 {len(layers)} 层")
    
    # 先显示所有物体的置信度（用于调试）
    print(f"\n  📋 所有物体的抓取置信度:")
    for i, result in enumerate(valid_results, 1):
        pose = result.get('pose_6dof', {})
        detection = result.get('detection', {})
        conf = float(pose.get('confidence', 0.0))
        class_name = detection.get('class_name', 'object')
        z_pos = float(pose.get('position', {}).get('z', 0.0))
        print(f"    [{i}] {class_name}: {conf:.4f} ({conf:.2%}), z={z_pos:.4f}m")
    
    for layer_idx in sorted(layers.keys(), reverse=True):  # 从高到低显示
        # z值范围：layer_idx 越大表示越高层（z值越小/负值越大）
        # z_max 是这层的上边界（z值较大的边界，更接近0）
        # z_min 是这层的下边界（z值较小的边界，更负）
        layer_z_max = -layer_idx * layer_height
        layer_z_min = -(layer_idx + 1) * layer_height
        layer_results = layers[layer_idx]
        
        print(f"\n   层 {layer_idx}: z∈[{layer_z_min:.3f}, {layer_z_max:.3f}]m, {len(layer_results)} 个物体")
        for j, result in enumerate(layer_results):
            pose = result.get('pose_6dof', {})
            detection = result.get('detection', {})
            conf = float(pose.get('confidence', 0.0))
            class_name = detection.get('class_name', 'object')
            print(f"      [{j+1}] {class_name}: {conf:.4f} ({conf:.2%})")
        
        top_conf = float(layer_results[0].get('pose_6dof', {}).get('confidence', 0.0))
        top_class = layer_results[0].get('detection', {}).get('class_name', 'object')
    
    print(f"\n📌 选择抓取目标: {class_name}")
    print(f"   所在层: {max_layer} (z = {z_pos:.4f}m)")
    print(f"   抓取置信度: {grasp_conf:.2%}")
    print(f"   层内排名: 1/{len(best_layer_results)}")
    
    if ros_publisher:
        ros_publisher.publish_pose(pose)
    if udp_sender:
        udp_sender.send_pose(pose)


def load_images(rgb_path, depth_path):
    """加载 RGB 和深度图"""
    # 读取 RGB
    rgb = cv2.imread(str(rgb_path))
    if rgb is None:
        raise ValueError(f"无法读取 RGB 图像: {rgb_path}")
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    
    # 读取深度图
    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise ValueError(f"无法读取深度图: {depth_path}")
    
    return rgb, depth


def depth_to_pointcloud(depth_image, rgb_image, intrinsics):
    """从深度图生成点云"""
    h, w = depth_image.shape
    fx, fy = intrinsics['fx'], intrinsics['fy']
    cx, cy = intrinsics['cx'], intrinsics['cy']
    
    points = []
    colors = []
    
    for v in range(0, h, 2):  # 降采样
        for u in range(0, w, 2):
            z = depth_image[v, u] / 1000.0  # 毫米转米
            if z > 0 and z < 2.0:  # 过滤无效深度
                x = (u - cx) * z / fx
                y = (v - cy) * z / fy
                points.append([x, y, z])
                colors.append(rgb_image[v, u] / 255.0)
    
    return np.array(points, dtype=np.float32), np.array(colors, dtype=np.float32)


def save_realsense_snapshot(rgb_image, depth_image, output_dir: Path):
    """保存当前 RealSense 帧的 RGB 与深度图像"""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')

    rgb_path = output_dir / f"{timestamp}_rgb.png"
    depth_path = output_dir / f"{timestamp}_depth.png"

    # RGB 已经是 RGB 顺序，保存前转换回 BGR
    cv2.imwrite(str(rgb_path), cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(depth_path), depth_image)

    print("\n💾 已保存当前 RealSense 帧:")
    print(f"   RGB  : {rgb_path}")
    print(f"   Depth: {depth_path}")

    return rgb_path, depth_path


def draw_detections_bgr(image_bgr, results):
    """在 BGR 图像上绘制检测框"""
    overlay = image_bgr.copy()
    if not results:
        return overlay

    for result in results:
        detection = result.get('detection') or {}
        bbox = detection.get('bbox')
        if bbox is None:
            continue
        x1, y1, x2, y2 = map(int, bbox)
        cls_name = detection.get('class_name', 'object')
        conf = detection.get('confidence', 0.0)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{cls_name} {conf:.2f}"
        cv2.putText(overlay, label,
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2)
    return overlay


def process_with_realsense(system, target_class=None, auto_mode=False, detection_interval=10, view_3d=False, ros_publisher=None, udp_sender=None, send_once: bool = False, auto_loop: bool = False, udp_done_port: int = 5006, layer_grasp: bool = False, layer_height: float = 0.02, ordered_sequence: bool = False, sequence=None):
    """使用 RealSense 相机进行实时处理"""
    try:
        import pyrealsense2 as rs
    except ImportError:
        print("❌ pyrealsense2 未安装，请运行: pip install pyrealsense2")
        return
    
    # 自动循环模式：订阅 Start_Identify 话题或 UDP 完成信号
    ros_subscriber = None
    loop_node = None
    udp_done_socket = None
    trigger_next_detection = False
    if auto_loop:
        # 优先尝试 ROS2 订阅
        if rclpy is not None:
            try:
                from std_msgs.msg import String
                from rclpy.qos import QoSProfile, ReliabilityPolicy
                
                # 如果 rclpy 未初始化，先初始化
                try:
                    rclpy.get_default_context()
                except RuntimeError:
                    rclpy.init(args=None)
                
                # 创建临时节点用于订阅
                loop_node = rclpy.create_node('yolo_anygrasp_auto_loop')
                qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, depth=10)
                
                def start_identify_callback(msg):
                    nonlocal trigger_next_detection
                    if msg.data == "done":
                        print("\n📢 收到抓取完成信号（ROS2），自动触发下一次识别...")
                        trigger_next_detection = True
                
                ros_subscriber = loop_node.create_subscription(String, 'Start_Identify', start_identify_callback, qos)
                print("✓ 已订阅 ROS2 话题 Start_Identify，等待抓取完成信号...")
            except Exception as e:
                print(f"⚠️ 无法创建 ROS2 订阅器: {e}，尝试 UDP 模式...")
                ros_subscriber = None
                loop_node = None
        
        # 如果 ROS2 不可用或失败，使用 UDP 监听
        if ros_subscriber is None:
            try:
                udp_done_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                udp_done_socket.bind(('127.0.0.1', udp_done_port))
                udp_done_socket.settimeout(0.01)  # 非阻塞
                print(f"✓ 已启动 UDP 完成信号监听（端口 {udp_done_port}），等待抓取完成信号...")
                print("💡 提示：请在系统 ROS2 环境运行 start_identify_udp_bridge.py 转发完成信号")
            except Exception as e:
                print(f"⚠️ 无法创建 UDP 监听: {e}")
                udp_done_socket = None
    
    print("\n📹 初始化 RealSense 相机...")
    
    # 配置相机
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    
    # 启动相机
    profile = pipeline.start(config)
    
    # 获取内参
    color_stream = profile.get_stream(rs.stream.color)
    color_intrinsics = color_stream.as_video_stream_profile().get_intrinsics()
    
    intrinsics = {
        'fx': color_intrinsics.fx,
        'fy': color_intrinsics.fy,
        'cx': color_intrinsics.ppx,
        'cy': color_intrinsics.ppy
    }
    
    print(f"✓ 相机已启动")
    print(f"  分辨率: {color_intrinsics.width}x{color_intrinsics.height}")
    print(f"  内参: fx={intrinsics['fx']:.1f}, fy={intrinsics['fy']:.1f}")
    if auto_mode:
        print(f"\n💡 自动模式开启：每 {detection_interval} 帧执行一次抓取推理")
        if view_3d:
            print("   ⚠️ 为避免频繁弹窗，自动模式下 3D 视图仅在手动按 's' 触发时显示")
    print("   热键: 's'=抓取并保存, 'c'=仅保存帧, 'q'=退出\n")
    
    try:
        frame_idx = 0
        last_results = []
        initial_trigger = auto_loop  # 自动循环模式下初始触发一次识别
        
        while True:
            # 处理 ROS2 回调或 UDP 完成信号（自动循环模式）
            if auto_loop:
                # ROS2 订阅模式
                if ros_subscriber is not None:
                    try:
                        rclpy.spin_once(loop_node, timeout_sec=0.01)
                    except Exception:
                        pass
                # UDP 监听模式
                elif udp_done_socket is not None:
                    try:
                        data, addr = udp_done_socket.recvfrom(1024)
                        if data.decode('utf-8').strip() == "done":
                            print("\n📢 收到抓取完成信号（UDP），自动触发下一次识别...")
                            trigger_next_detection = True
                    except socket.timeout:
                        pass  # 正常情况，继续循环
                    except Exception as e:
                        print(f"⚠️ UDP 接收异常: {e}")
            
            # 自动循环模式：收到完成信号后触发检测
            if auto_loop and trigger_next_detection:
                trigger_next_detection = False
                initial_trigger = True  # 触发初始识别
            
            # 自动循环模式：初始触发或收到信号后执行一次检测
            if auto_loop and initial_trigger:
                initial_trigger = False
                # 获取当前帧
                frames = pipeline.wait_for_frames()
                color_frame = frames.get_color_frame()
                depth_frame = frames.get_depth_frame()
                
                if not color_frame or not depth_frame:
                    continue
                
                rgb_image = np.asanyarray(color_frame.get_data())
                rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB)
                depth_image = np.asanyarray(depth_frame.get_data())
                points, colors = depth_to_pointcloud(depth_image, rgb_image, intrinsics)
                
                print("\n🔄 自动循环模式：执行检测...")
                results = system.process(
                    rgb_image=rgb_image,
                    depth_image=depth_image,
                    points=points,
                    colors=colors,
                    intrinsics=intrinsics,
                    target_class=target_class,
                    visualize=False,
                    visualize_3d=False,
                    visualize_3d_top_k=5
                )
                
                if results:
                    print(f"\n✅ 检测到 {len(results)} 个可抓取目标，自动发送抓取位姿")
                    for i, result in enumerate(results, 1):
                        print_result(result, i)
                    if ordered_sequence:
                        publish_ordered_sequence_pose(results, ros_publisher, udp_sender, sequence)
                    elif layer_grasp:
                        publish_layer_based_pose(results, ros_publisher, udp_sender, layer_height)
                    else:
                        publish_first_pose(results, ros_publisher, udp_sender)
                    print("📤 已发送抓取位姿，等待机械臂完成...")
                    last_results = results
                else:
                    print("\n❌ 未检测到物体，桌面抓取任务完成，退出程序")
                    break
                continue  # 跳过主循环，等待下一个完成信号
            
            # 获取帧
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            
            if not color_frame or not depth_frame:
                continue
            
            # 转换为 numpy
            rgb_image = np.asanyarray(color_frame.get_data())
            rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB)
            depth_image = np.asanyarray(depth_frame.get_data())
            
            # 生成点云
            points, colors = depth_to_pointcloud(depth_image, rgb_image, intrinsics)
            
            # 显示预览（自动循环模式也显示预览）
            preview = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)

            # 自动模式：周期性执行检测
            frame_idx += 1
            if auto_mode and detection_interval > 0 and frame_idx % detection_interval == 0:
                print("\n🔄 自动模式：执行检测...")
                results = system.process(
                    rgb_image=rgb_image,
                    depth_image=depth_image,
                    points=points,
                    colors=colors,
                    intrinsics=intrinsics,
                    target_class=target_class,
                    visualize=False,
                    visualize_3d=view_3d and not auto_mode,
                    visualize_3d_top_k=5
                )
                last_results = results or []
                if last_results:
                    print(f"✅ 自动检测发现 {len(last_results)} 个候选目标")
                    for i, result in enumerate(last_results, 1):
                        print_result(result, i)
                    if ordered_sequence:
                        publish_ordered_sequence_pose(last_results, ros_publisher, udp_sender, sequence)
                    elif layer_grasp:
                        publish_layer_based_pose(last_results, ros_publisher, udp_sender, layer_height)
                    else:
                        publish_first_pose(last_results, ros_publisher, udp_sender)
                else:
                    print("❌ 自动检测未找到可抓取目标")

            preview = draw_detections_bgr(preview, last_results)
            
            # 自动循环模式下显示状态
            if auto_loop:
                status_text = "自动循环模式：等待完成信号..." if not trigger_next_detection else "收到完成信号，准备识别..."
                cv2.putText(preview, status_text, (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            else:
                cv2.putText(preview,
                            "Hotkeys: s=grasp c=capture q=quit",
                            (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 0),
                            2)
            cv2.imshow('RealSense Preview', preview)
            
            key = cv2.waitKey(1) & 0xFF

            if key == ord('c'):
                save_realsense_snapshot(
                    rgb_image,
                    depth_image,
                    Path.home() / 'competition' / 'logs' / 'realsense'
                )
                continue
            
            if key == ord('s'):
                save_realsense_snapshot(
                    rgb_image,
                    depth_image,
                    Path.home() / 'competition' / 'logs' / 'realsense'
                )
                # 执行检测和抓取规划
                print("\n🔍 执行检测和抓取规划...")
                results = system.process(
                    rgb_image=rgb_image,
                    depth_image=depth_image,
                    points=points,
                    colors=colors,
                    intrinsics=intrinsics,
                    target_class=target_class,
                    visualize=False,
                    visualize_3d=view_3d,
                    visualize_3d_top_k=5
                )
                
                if results:
                    print(f"\n✅ 找到 {len(results)} 个可抓取目标")
                    for i, result in enumerate(results, 1):
                        print_result(result, i)
                    if ordered_sequence:
                        publish_ordered_sequence_pose(results, ros_publisher, udp_sender, sequence)
                    elif layer_grasp:
                        publish_layer_based_pose(results, ros_publisher, udp_sender, layer_height)
                    else:
                        publish_first_pose(results, ros_publisher, udp_sender)
                    last_results = results
                    if send_once:
                        print("\n✅ 已按 s 发送一次抓取位姿，按配置 --send-once 自动退出。")
                        break
                else:
                    print("\n❌ 未找到可抓取目标")
                    last_results = []
            
            elif key == ord('q'):
                break
    
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        if auto_loop:
            if ros_subscriber is not None and loop_node is not None:
                try:
                    loop_node.destroy_node()
                except Exception:
                    pass
            if udp_done_socket is not None:
                try:
                    udp_done_socket.close()
                except Exception:
                    pass


def process_images(system, rgb_path, depth_path, target_class=None, view_3d=False, ros_publisher=None, udp_sender=None, visualize: bool = True, layer_grasp: bool = False, layer_height: float = 0.02, ordered_sequence: bool = False, sequence=None):
    """处理图像文件"""
    print("\n📸 加载图像...")
    
    # 加载图像
    rgb_image, depth_image = load_images(rgb_path, depth_path)
    h, w = rgb_image.shape[:2]
    
    print(f"✓ RGB: {w}x{h}")
    print(f"✓ Depth: {depth_image.shape}")
    
    # 相机内参（默认值，应该根据实际相机调整）
    intrinsics = {
        'fx': 616.0,
        'fy': 616.0,
        'cx': w / 2.0,
        'cy': h / 2.0
    }
    
    # 生成点云
    print("\n🔧 生成点云...")
    points, colors = depth_to_pointcloud(depth_image, rgb_image, intrinsics)
    print(f"✓ 点云: {len(points)} 个点")
    
    # 处理
    print("\n🔍 执行检测和抓取规划...")
    results = system.process(
        rgb_image=rgb_image,
        depth_image=depth_image,
        points=points,
        colors=colors,
        intrinsics=intrinsics,
        target_class=target_class,
        visualize=visualize,
        visualize_3d=view_3d,
        visualize_3d_top_k=5
    )
    
    # 输出结果
    if results:
        print(f"\n✅ 找到 {len(results)} 个可抓取目标:")
        print("=" * 70)
        
        for i, result in enumerate(results, 1):
            print_result(result, i)
        if ordered_sequence:
            publish_ordered_sequence_pose(results, ros_publisher, udp_sender, sequence)
        elif layer_grasp:
            publish_layer_based_pose(results, ros_publisher, udp_sender, layer_height)
        else:
            publish_first_pose(results, ros_publisher, udp_sender)
    else:
        print("\n❌ 未找到可抓取目标")


def print_result(result, index):
    """打印单个结果"""
    detection = result['detection']
    pose = result['pose_6dof']
    
    print(f"\n目标 #{index}:")
    print(f"  📦 类别: {detection['class_name']}")
    print(f"  📊 检测置信度: {detection['confidence']:.2%}")
    print(f"  📏 边界框: {detection['bbox']}")
    
    if pose:
        pos = pose['position']
        euler = pose['euler_angles']
        quat = pose.get('quaternion')
        
        print(f"\n  🎯 六轴抓取位姿:")
        print(f"     位置 (XYZ): ({pos['x']:.4f}, {pos['y']:.4f}, {pos['z']:.4f}) 米")
        print(f"     欧拉角 (RPY): ({euler['roll']:.1f}°, {euler['pitch']:.1f}°, {euler['yaw']:.1f}°)")
        if quat is not None:
            print(f"     四元数 (WXYZ): ({quat['w']:.4f}, {quat['x']:.4f}, {quat['y']:.4f}, {quat['z']:.4f})")
        if 'grasp_width' in pose:
            print(f"     抓取宽度: {pose['grasp_width']*1000:.1f} mm")
        print(f"     抓取置信度: {pose['confidence']:.2%}")
    else:
        print(f"  ⚠️ 未找到有效抓取位姿")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='YOLO + AnyGrasp 联合推理',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 使用图像文件
  python yolo_anygrasp_inference.py --rgb rgb.jpg --depth depth.png
  
  # 只检测特定类别
  python yolo_anygrasp_inference.py --rgb rgb.jpg --depth depth.png --class pen
  
  # 使用 RealSense 相机
  python yolo_anygrasp_inference.py --realsense
  
  # RealSense + 只检测特定类别
  python yolo_anygrasp_inference.py --realsense --class cup

    # RealSense 自动持续检测（每 15 帧触发一次）
    python yolo_anygrasp_inference.py --realsense --auto --interval 15
    
    # 分层抓取模式（按 z 轴高度分层，每层内优先高置信度）
    python yolo_anygrasp_inference.py --realsense --layer-grasp
    
    # 分层抓取模式（自定义层高 30mm）
    python yolo_anygrasp_inference.py --rgb rgb.jpg --depth depth.png --layer-grasp --layer-height 0.03
    
    # 顺序抓取模式（按照 Coffee -> Meat-Can -> Foam_Brick -> Eggs_Plush -> Toothpaste 顺序）
    python yolo_anygrasp_inference.py --realsense --ordered-sequence
    
    # 顺序抓取 + ROS2 发布
    python yolo_anygrasp_inference.py --realsense --ordered-sequence --ros
    
    # 自定义抓取顺序
    python yolo_anygrasp_inference.py --realsense --ordered-sequence --sequence MoWan Meat-Can Foam_Brick
        """
    )
    
    parser.add_argument('--rgb', type=str, help='RGB 图像路径')
    parser.add_argument('--depth', type=str, help='深度图路径')
    parser.add_argument('--realsense', action='store_true', help='使用 RealSense 相机')
    parser.add_argument('--class', dest='target_class', type=str, help='目标类别（可选）')
    parser.add_argument('--conf', type=float, default=0.4, help='YOLO 置信度阈值')
    parser.add_argument('--auto', action='store_true', help='RealSense 模式下自动持续检测')
    parser.add_argument('--interval', type=int, default=10, help='自动模式下每隔多少帧运行一次检测')
    parser.add_argument('--view-3d', action='store_true', help='在检测后显示 AnyGrasp 三维夹爪视图')
    parser.add_argument('--no-view', action='store_true', help='禁用所有图像窗口显示（无图形界面/SSH 推荐）')
    parser.add_argument('--ros', action='store_true', help='将检测到的抓取位姿发布到 ROS2')
    parser.add_argument('--ros-topic', type=str, default='changable_grasppoint', help='ROS2 主题名称')
    parser.add_argument('--udp', action='store_true', help='通过 UDP 将抓取位姿发送到桥接程序')
    parser.add_argument('--udp-host', type=str, default='127.0.0.1', help='UDP 目标主机 (默认: 127.0.0.1)')
    parser.add_argument('--udp-port', type=int, default=5005, help='UDP 目标端口 (默认: 5005)')
    parser.add_argument('--udp-done-port', type=int, default=5006, help='UDP 完成信号监听端口（用于自动循环，默认 5006）')
    parser.add_argument('--send-once', action='store_true', help='实时相机模式下按一次 s 发送后自动退出')
    parser.add_argument('--auto-loop', action='store_true', help='自动循环模式：订阅 Start_Identify（ROS2）或 UDP（--udp-done-port），收到完成信号后自动识别并发送，直到桌面无物体')
    parser.add_argument('--layer-grasp', action='store_true', help='启用分层抓取模式：按 z 轴高度分层（默认 20mm），每层内优先抓取置信度最高的物体，优先抓取高层物体')
    parser.add_argument('--layer-height', type=float, default=0.02, help='分层抓取模式的层高（米），默认 0.02m (20mm)')
    parser.add_argument('--ordered-sequence', action='store_true', help='启用顺序抓取模式：按照预定义的类别顺序（Coffee -> Meat-Can -> Foam_Brick -> Eggs_Plush -> Toothpaste）抓取，找到第一个存在的类别就抓取')
    parser.add_argument('--sequence', type=str, nargs='+', default=None, help='自定义抓取顺序（类别名称列表），例如: --sequence Coffee Meat-Can Foam_Brick')
    
    args = parser.parse_args()
    
    print("\n" + "=" * 70)
    print("🤖 YOLO + AnyGrasp 联合推理系统")
    print("=" * 70)
    
    ros_publisher = None
    udp_sender = None

    try:
        # 模型路径
        yolo_model = str(
            Path.home()
            / 'competition/data/datasets/merged_new_dataset_aligned/runs'
            / 'train_41classes_aligned_20251102_120304'
            / 'weights'
            / 'best.pt'
        )
        anygrasp_checkpoint = str(Path.home() / 'anygrasp_sdk/grasp_detection/checkpoint_detection.tar')
        anygrasp_license = str(Path.home() / 'anygrasp_sdk/license/license.zip')

        # 检查模型
        if not Path(yolo_model).exists():
            print(f"\n❌ YOLO 模型不存在: {yolo_model}")
            return

        if args.ros:
            try:
                ros_publisher = RosGraspPublisher(topic=args.ros_topic)
                ros_publisher.start()
                print(f"\n📡 ROS2 发布开启 -> {args.ros_topic}")
            except Exception as e:
                print(f"\n❌ 初始化 ROS2 发布失败: {e}")
                ros_publisher = None

        if args.udp:
            try:
                udp_sender = UdpPoseSender(args.udp_host, args.udp_port)
                print(f"\n📡 UDP 发送开启 -> {args.udp_host}:{args.udp_port}")
            except Exception as e:
                print(f"\n❌ 初始化 UDP 发送失败: {e}")
                udp_sender = None

        # 初始化系统
        print("\n🚀 初始化系统...")
        try:
            system = IntegratedGraspSystem(
                yolo_model_path=yolo_model,
                anygrasp_checkpoint=anygrasp_checkpoint,
                anygrasp_license=anygrasp_license,
                conf_threshold=args.conf,
                grasp_top_k=5
            )
        except Exception as e:
            print(f"\n❌ 系统初始化失败: {e}")
            import traceback
            traceback.print_exc()
            return

        # 显示抓取模式状态
        if args.ordered_sequence:
            sequence_list = args.sequence if args.sequence else ['Coffee', 'Meat-Can', 'Foam_Brick', 'Eggs_Plush', 'Toothpaste']
            print(f"\n📋 顺序抓取模式已启用")
            print(f"   抓取顺序: {' -> '.join(sequence_list)}")
        elif args.layer_grasp:
            print(f"\n📊 分层抓取模式已启用 (层高: {args.layer_height*1000:.0f}mm)")
        
        # 选择模式
        if args.realsense:
            # RealSense 模式
            process_with_realsense(
                system,
                target_class=args.target_class,
                auto_mode=args.auto,
                detection_interval=max(1, args.interval),
                view_3d=args.view_3d,
                ros_publisher=ros_publisher,
                udp_sender=udp_sender,
                send_once=args.send_once,
                auto_loop=args.auto_loop,
                udp_done_port=args.udp_done_port,
                layer_grasp=args.layer_grasp,
                layer_height=args.layer_height,
                ordered_sequence=args.ordered_sequence,
                sequence=args.sequence if args.sequence else None
            )
        elif args.rgb and args.depth:
            # 图像文件模式
            process_images(
                system,
                args.rgb,
                args.depth,
                args.target_class,
                view_3d=args.view_3d,
                ros_publisher=ros_publisher,
                udp_sender=udp_sender,
                visualize=not args.no_view,
                layer_grasp=args.layer_grasp,
                layer_height=args.layer_height,
                ordered_sequence=args.ordered_sequence,
                sequence=args.sequence if args.sequence else None
            )
        else:
            print("\n❌ 请指定输入源:")
            print("  --realsense  或")
            print("  --rgb <路径> --depth <路径>")
            parser.print_help()
    finally:
        if ros_publisher:
            ros_publisher.shutdown()
        if udp_sender:
            udp_sender.close()


if __name__ == "__main__":
    main()
