#!/usr/bin/env python3
"""
Start_Identify ROS2 → UDP 桥接脚本
监听 ROS2 的 Start_Identify 话题，收到 "done" 后通过 UDP 转发

使用方法（必须在系统 ROS2 环境中运行）:
    source /opt/ros/humble/setup.bash
    python3 start_identify_udp_bridge.py --udp-host 127.0.0.1 --udp-port 5006
"""

import argparse
import socket
import sys
from typing import Tuple

REQUIRED_PY_VERSION = (3, 10)


def _ensure_ros_python() -> None:
    version = sys.version_info[:2]
    if version != REQUIRED_PY_VERSION:
        sys.stderr.write(
            "\n[start_identify_udp_bridge] 检测到当前 Python 版本为 "
            f"{sys.version.split()[0]}，而 ROS2 Humble 需要 Python {REQUIRED_PY_VERSION[0]}.{REQUIRED_PY_VERSION[1]}。\n"
            "请使用 `/usr/bin/python3`（系统 Python 3.10），或先执行 `conda deactivate` 再运行脚本。\n\n"
        )
        sys.exit(1)

    try:
        import rclpy  # noqa: F401
        from rclpy.node import Node  # noqa: F401
        from std_msgs.msg import String  # noqa: F401
    except ModuleNotFoundError as exc:
        missing = getattr(exc, 'name', str(exc))
        if missing.startswith('rclpy') or missing == 'std_msgs':
            sys.stderr.write(
                "\n[start_identify_udp_bridge] 无法导入 ROS2 Python 扩展 (rclpy)。\n"
                "确认已运行 `source /opt/ros/humble/setup.bash`，并使用系统自带的 Python 3.10。\n\n"
            )
            sys.exit(1)
        raise


_ensure_ros_python()
import rclpy  # noqa: E402
from rclpy.node import Node  # noqa: E402
from std_msgs.msg import String  # noqa: E402


class StartIdentifyUdpBridge(Node):
    """监听 Start_Identify 话题，收到 done 后通过 UDP 转发"""

    def __init__(self, udp_host: str, udp_port: int):
        super().__init__('start_identify_udp_bridge')
        self._udp_host = udp_host
        self._udp_port = udp_port
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        qos = rclpy.qos.QoSProfile(depth=10)
        qos.reliability = rclpy.qos.ReliabilityPolicy.RELIABLE

        self._subscriber = self.create_subscription(
            String,
            'Start_Identify',
            self.start_identify_callback,
            qos
        )

        self.get_logger().info(
            f"Start_Identify UDP 桥接已启动，监听 ROS2 话题 /Start_Identify，"
            f"转发至 UDP {udp_host}:{udp_port}"
        )

    def start_identify_callback(self, msg: String):
        """收到 Start_Identify 消息时的回调"""
        if msg.data == "done":
            try:
                payload = b"done"
                self._sock.sendto(payload, (self._udp_host, self._udp_port))
                self.get_logger().info(
                    f"收到 Start_Identify: done，已转发至 UDP {self._udp_host}:{self._udp_port}"
                )
            except Exception as e:
                self.get_logger().error(f"UDP 发送失败: {e}")

    def destroy_node(self):
        try:
            self._sock.close()
        except Exception:
            pass
        return super().destroy_node()


def main() -> None:
    parser = argparse.ArgumentParser(description="将 ROS2 Start_Identify 话题桥接到 UDP")
    parser.add_argument('--udp-host', default='127.0.0.1', help='UDP 目标主机（默认 127.0.0.1）')
    parser.add_argument('--udp-port', type=int, default=5006, help='UDP 目标端口（默认 5006）')
    args = parser.parse_args()

    rclpy.init()
    node = StartIdentifyUdpBridge(args.udp_host, args.udp_port)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('收到 Ctrl+C，准备关闭桥接节点')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()









