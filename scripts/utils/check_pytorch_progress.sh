#!/bin/bash
# PyTorch 编译进度检查脚本

LOG_FILE="/home/luka/pytorch_anygrasp_compile.log"

echo "=========================================="
echo "  PyTorch 编译进度检查"
echo "=========================================="
echo "时间: $(date)"
echo ""

# 检查进程
if ps aux | grep -E "pip install.*pytorch_source" | grep -v grep > /dev/null; then
    echo "✅ 编译进程正在运行"
else
    echo "❌ 编译进程未运行"
fi

echo ""
echo "📊 当前进度:"
tail -30 "$LOG_FILE" | grep -oE "\[[0-9]+/[0-9]+\]" | tail -1

echo ""
echo "📝 最近的编译步骤:"
tail -10 "$LOG_FILE" | grep -E "Building|Generating|Linking"

echo ""
echo "=========================================="
echo "实时查看: tail -f $LOG_FILE"
echo "=========================================="
