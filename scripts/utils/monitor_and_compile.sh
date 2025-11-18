#!/bin/bash
# 监控 git 克隆进度，完成后自动编译

echo "=========================================="
echo "  监控 PyTorch 源码克隆进度"
echo "=========================================="

PYTORCH_DIR="/home/luka/pytorch_source"

# 等待 git 克隆完成
while true; do
    # 检查 git 进程是否还在运行
    if ps aux | grep -E "git clone.*pytorch" | grep -v grep > /dev/null; then
        SIZE=$(du -sh $PYTORCH_DIR 2>/dev/null | awk '{print $1}')
        echo "[$(date '+%H:%M:%S')] Git 克隆进行中... 当前大小: $SIZE"
        sleep 30
    else
        echo "[$(date '+%H:%M:%S')] Git 克隆已完成！"
        break
    fi
done

# 验证源码完整性
if [ -f "$PYTORCH_DIR/setup.py" ]; then
    echo "✅ setup.py 存在，源码完整"
else
    echo "❌ setup.py 不存在，克隆可能失败"
    exit 1
fi

echo ""
echo "=========================================="
echo "  开始编译 PyTorch"
echo "=========================================="
echo ""

# 运行编译脚本
/home/luka/competition/compile_pytorch_sm120.sh
