#!/bin/bash
# YOLOv11 训练监控脚本

echo "=== YOLOv11 训练监控 ==="
echo "按 Ctrl+C 退出监控"
echo ""

# 监控日志文件
LOG_FILE=~/zsh/yolo_pen_training.log

if [ ! -f "$LOG_FILE" ]; then
    echo "❌ 日志文件不存在: $LOG_FILE"
    exit 1
fi

# 实时显示训练进度
tail -f "$LOG_FILE" | grep --line-buffered -E "(Epoch|mAP|loss|完成|Downloading)"
