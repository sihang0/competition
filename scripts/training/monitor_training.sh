#!/bin/bash
# 训练监控脚本 - 实时显示关键信息

LOG_FILE="$HOME/competition/training_output.log"
UPDATE_INTERVAL=5  # 每5秒更新一次

echo "🔍 YOLO 训练监控 - 按 Ctrl+C 退出"
echo "=" | head -c 70; echo ""
echo ""

# 检查训练是否在运行
check_training() {
    if ps aux | grep -v grep | grep -q "train_36classes.py"; then
        return 0
    else
        return 1
    fi
}

# 提取关键信息
extract_info() {
    local log="$1"
    
    # 当前epoch
    local current_epoch=$(tail -100 "$log" | grep -oP "^\s+\K\d+(?=/100)" | tail -1)
    
    # 最新验证结果
    local map50=$(tail -100 "$log" | grep -A 2 "all.*mAP50" | tail -1 | grep -oP "mAP50[^0-9]*\K[0-9.]+" | head -1)
    local map50_95=$(tail -100 "$log" | grep -A 2 "all.*mAP50" | tail -1 | grep -oP "mAP50-95.*?\K[0-9.]+" | head -1)
    
    # GPU使用情况
    local gpu_mem=$(tail -100 "$log" | grep -oP "^\s+\d+/100\s+\K[0-9.]+G" | tail -1)
    
    # 损失值
    local box_loss=$(tail -100 "$log" | grep -oP "^\s+\d+/100.*?\K[0-9.]+(?=\s+[0-9.]+G)" | tail -1)
    local cls_loss=$(tail -100 "$log" | grep -oP "^\s+\d+/100\s+[0-9.]+G\s+\K[0-9.]+(?=\s+)" | tail -1)
    
    echo "$current_epoch|$map50|$map50_95|$gpu_mem|$box_loss|$cls_loss"
}

# 主循环
while true; do
    clear
    echo "🔍 YOLO 训练监控 - $(date '+%Y-%m-%d %H:%M:%S')"
    echo "=" | head -c 70; echo ""
    echo ""
    
    if ! check_training; then
        echo "⚠️  训练进程未运行"
        echo ""
        echo "检查日志最后几行:"
        tail -10 "$LOG_FILE"
        echo ""
        read -t 2 -p "等待训练启动..." || true
        continue
    fi
    
    echo "✅ 训练运行中"
    echo ""
    
    # 显示最新信息
    local info=$(extract_info "$LOG_FILE")
    IFS='|' read -r epoch map50 map50_95 gpu_mem box_loss cls_loss <<< "$info"
    
    if [ -n "$epoch" ]; then
        echo "📊 训练进度:"
        echo "   Epoch: $epoch / 100"
        echo "   GPU内存: ${gpu_mem:-N/A}"
        echo ""
        
        if [ -n "$map50" ] || [ -n "$map50_95" ]; then
            echo "📈 最新验证指标:"
            [ -n "$map50" ] && echo "   mAP@0.5: $map50"
            [ -n "$map50_95" ] && echo "   mAP@0.5:0.95: $map50_95"
            echo ""
        fi
        
        if [ -n "$box_loss" ] || [ -n "$cls_loss" ]; then
            echo "📉 损失值:"
            [ -n "$box_loss" ] && echo "   Box Loss: $box_loss"
            [ -n "$cls_loss" ] && echo "   Cls Loss: $cls_loss"
            echo ""
        fi
    fi
    
    echo "📝 最新日志（最后5行）:"
    echo "─" | head -c 70; echo ""
    tail -5 "$LOG_FILE" | sed 's/^/   /'
    
    echo ""
    echo "💡 提示: 按 Ctrl+C 退出监控"
    sleep "$UPDATE_INTERVAL"
done





