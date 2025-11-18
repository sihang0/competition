#!/usr/bin/env bash
set -euo pipefail

# 配置（可通过环境变量覆盖）
TOPIC="${TOPIC:-/changable_grasppoint}"
PORT="${PORT:-5005}"
UDP_HOST="${UDP_HOST:-127.0.0.1}"
RGB="${RGB:-/home/luka/competition/logs/realsense/20251029_195924_407985_rgb.png}"
DEPTH="${DEPTH:-/home/luka/competition/logs/realsense/20251029_195924_407985_depth.png}"

BRIDGE_SCRIPT="/home/luka/competition/scripts/utils/ros_udp_bridge.py"
INFER_SCRIPT="/home/luka/competition/scripts/inference/yolo_anygrasp_inference.py"
LOG_DIR="/home/luka/competition/logs/validation"

mkdir -p "$LOG_DIR"
BRIDGE_LOG="$LOG_DIR/bridge.log"
ECHO_LOG="$LOG_DIR/echo.log"
INFER_LOG="$LOG_DIR/infer.log"
USER_ROS_LOG="$LOG_DIR/user_ros.log"
USER_CONDA_LOG="$LOG_DIR/user_conda.log"

# 清理可能占用端口的残留进程
if command -v lsof >/dev/null 2>&1; then
  EXISTING_PIDS="$(lsof -ti udp:"$PORT" || true)"
  if [[ -n "$EXISTING_PIDS" ]]; then
    echo "发现占用 UDP 端口 $PORT 的进程，正在结束..."
    kill $EXISTING_PIDS 2>/dev/null || true
    sleep 1
  fi
fi

# 兜底：使用 fuser 强制释放端口
if command -v fuser >/dev/null 2>&1; then
  fuser -k -n udp "$PORT" 2>/dev/null || true
  sleep 1
fi

cleanup() {
  set +e
  [[ -n "${ECHO_PID:-}" ]] && kill "$ECHO_PID" 2>/dev/null || true
  [[ -n "${BRIDGE_PID:-}" ]] && kill "$BRIDGE_PID" 2>/dev/null || true
  [[ -n "${USER_ROS_PID:-}" ]] && kill "$USER_ROS_PID" 2>/dev/null || true
  [[ -n "${USER_CONDA_PID:-}" ]] && kill "$USER_CONDA_PID" 2>/dev/null || true
}
trap cleanup EXIT

echo "[1/4] 启动 UDP→ROS 桥接..."
( set +u; source /opt/ros/humble/setup.bash; set -u; /usr/bin/python3 "$BRIDGE_SCRIPT" --topic "$TOPIC" --port "$PORT" ) >"$BRIDGE_LOG" 2>&1 &
BRIDGE_PID=$!

# 等待桥接就绪
if ! timeout 15 bash -lc "grep -m1 'UDP 桥接已启动' <(tail -n +1 -F '$BRIDGE_LOG')"; then
  echo "桥接启动失败，请查看日志: $BRIDGE_LOG"
  exit 1
fi

echo "[2/4] 启动话题监听: $TOPIC ..."
( set +u; source /opt/ros/humble/setup.bash; set -u; ros2 topic echo "$TOPIC" ) >"$ECHO_LOG" 2>&1 &
ECHO_PID=$!

# 可选：用户自定义脚本（系统 ROS2 环境）
if [[ -n "${USER_ROS_CMD:-}" ]]; then
  echo "[可选] 启动用户 ROS2 脚本: $USER_ROS_CMD"
  ( set +u; source /opt/ros/humble/setup.bash; set -u; eval "$USER_ROS_CMD" ) >"$USER_ROS_LOG" 2>&1 &
  USER_ROS_PID=$!
fi

# 可选：用户自定义脚本（conda competition 环境）
if [[ -n "${USER_CONDA_CMD:-}" ]]; then
  echo "[可选] 启动用户 Conda 脚本: $USER_CONDA_CMD"
  ( conda run -n competition bash -lc "$USER_CONDA_CMD" ) >"$USER_CONDA_LOG" 2>&1 &
  USER_CONDA_PID=$!
fi

echo "[3/4] 运行推理并通过 UDP 发送..."
conda run -n competition python "$INFER_SCRIPT" \
  --rgb "$RGB" \
  --depth "$DEPTH" \
  --udp --udp-host "$UDP_HOST" --udp-port "$PORT" \
  --no-view >"$INFER_LOG" 2>&1 || true

echo "[4/4] 等待 ROS2 收到首条数据..."
if timeout 30 bash -lc "grep -m1 'data:' <(tail -n +1 -F '$ECHO_LOG')"; then
  echo "验证成功：已在 $TOPIC 收到数据。"
  grep -m1 'data:' "$ECHO_LOG" || true
  exit 0
else
  echo "验证失败：未在超时内收到数据。"
  echo "查看日志："
  echo " - 桥接: $BRIDGE_LOG"
  echo " - 推理: $INFER_LOG"
  echo " - 监听: $ECHO_LOG"
  exit 1
fi


