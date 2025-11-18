#!/usr/bin/env python3
"""抓取位姿的 UDP → ROS2 桥接脚本。

使用方法（必须在安装了 ROS2 的 **系统 Python 3.10** 环境中运行，例如 `/usr/bin/python3`）：
    source /opt/ros/humble/setup.bash
    /usr/bin/python3 ros_udp_bridge.py --topic /changable_grasppoint

⚠️ 如果你正在使用 Conda / Pyenv 等环境，请先 `conda deactivate`，再执行以上命令。
"""

import argparse
import json
import socket
import sys
from typing import Tuple


REQUIRED_PY_VERSION = (3, 10)


def _ensure_ros_python() -> None:
    version = sys.version_info[:2]
    if version != REQUIRED_PY_VERSION:
        sys.stderr.write(
            "\n[ros_udp_bridge] 检测到当前 Python 版本为 "
            f"{sys.version.split()[0]}，而 ROS2 Humble 需要 Python {REQUIRED_PY_VERSION[0]}.{REQUIRED_PY_VERSION[1]}。\n"
            "请使用 `/usr/bin/python3`（系统 Python 3.10），或先执行 `conda deactivate` 再运行脚本。\n\n"
        )
        sys.exit(1)

    try:
        import rclpy  # noqa: F401
        from rclpy.node import Node  # noqa: F401
        from std_msgs.msg import Float64MultiArray  # noqa: F401
    except ModuleNotFoundError as exc:
        missing = getattr(exc, 'name', str(exc))
        if missing.startswith('rclpy') or missing == 'std_msgs':
            sys.stderr.write(
                "\n[ros_udp_bridge] 无法导入 ROS2 Python 扩展 (rclpy)。\n"
                "确认已运行 `source /opt/ros/humble/setup.bash`，并使用系统自带的 Python 3.10。\n"
                "若仍失败，请按照 https://docs.ros.org/en/humble/Guides/Installation-Troubleshooting.html 进行排查。\n\n"
            )
            sys.exit(1)
        raise


# 在模块导入阶段执行环境检查，并在通过后重新导入依赖
_ensure_ros_python()
import rclpy  # noqa: E402  pylint: disable=wrong-import-position
from rclpy.node import Node  # noqa: E402  pylint: disable=wrong-import-position
from std_msgs.msg import Float64MultiArray  # noqa: E402  pylint: disable=wrong-import-position


class UDPToRosBridge(Node):
    """通过 UDP 接收 Float64 数组并发布到 ROS2 话题。"""

    def __init__(self, bind_host: str, bind_port: int, topic: str):
        super().__init__('udp_to_ros_bridge')
        self._topic = topic
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind((bind_host, bind_port))

        self._publisher = self.create_publisher(Float64MultiArray, topic, 10)
        self.get_logger().info(
            f"UDP 桥接已启动，监听 {bind_host}:{bind_port}，转发至 {topic}"
        )

    def spin_forever(self) -> None:
        while rclpy.ok():
            try:
                data, addr = self._sock.recvfrom(4096)
            except OSError as exc:  # socket closed
                self.get_logger().error(f"套接字异常: {exc}")
                break

            try:
                payload = json.loads(data.decode('utf-8'))
                arr = self._validate_payload(payload)
            except (ValueError, TypeError) as exc:
                self.get_logger().warn(f"收到非法数据 {addr}: {exc}")
                continue

            msg = Float64MultiArray(data=arr)
            self._publisher.publish(msg)
            self.get_logger().debug(f"已发布来自 {addr} 的抓取位姿: {arr}")

    @staticmethod
    def _validate_payload(payload) -> Tuple[float, ...]:
        if not isinstance(payload, (list, tuple)):
            raise TypeError("payload 必须是浮点数组或列表")
        if len(payload) < 6:
            raise ValueError("期望至少 6 个数值: [x,y,z,roll,pitch,yaw,...]")

        try:
            arr = tuple(float(x) for x in payload[:6])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"无法将数据转换为浮点数: {exc}")
        return arr


def main() -> None:
    parser = argparse.ArgumentParser(description="将 UDP 抓取位姿消息桥接到 ROS2 话题")
    parser.add_argument('--host', default='127.0.0.1', help='UDP 监听地址（默认 127.0.0.1）')
    parser.add_argument('--port', type=int, default=5005, help='UDP 监听端口（默认 5005）')
    parser.add_argument('--topic', default='/changable_grasppoint', help='目标 ROS2 话题名称')
    args = parser.parse_args()

    rclpy.init()
    node = UDPToRosBridge(args.host, args.port, args.topic)

    try:
        node.spin_forever()
    except KeyboardInterrupt:
        node.get_logger().info('收到 Ctrl+C，准备关闭桥接节点')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
