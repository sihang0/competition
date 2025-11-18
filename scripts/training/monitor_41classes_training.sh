#!/bin/bash
# 监控41类模型训练进度

LOG_FILE="$HOME/competition/training_41classes.log"
RUN_DIR="$HOME/competition/data/datasets/merged_new_dataset_aligned/runs/train_41classes_aligned_20251102_002338"

echo "🔍 41类模型训练监控"
echo "=" | head -c 70; echo ""
echo ""

while true; do
    clear
    echo "🔍 41类模型训练监控 - $(date '+%Y-%m-%d %H:%M:%S')"
    echo "=" | head -c 70; echo ""
    echo ""
    
    # 检查进程
    if ! ps aux | grep -v grep | grep -q "train.*classes.*\.py"; then
        echo "⚠️  训练进程未运行"
        if [ -f "$LOG_FILE" ]; then
            echo ""
            echo "最后日志："
            tail -10 "$LOG_FILE"
        fi
    else
        echo "✅ 训练运行中"
        echo ""
        
        # 显示最新进度
        if [ -f "$LOG_FILE" ]; then
            echo "📊 最新训练进度:"
            tail -50 "$LOG_FILE" | grep -E "^\s+[0-9]+/100" | tail -1 | awk '{print "   Epoch:", $1, "| GPU内存:", $2, "| Box Loss:", $3, "| Cls Loss:", $4}'
            
            echo ""
            echo "📈 最新验证指标:"
            tail -20 "$LOG_FILE" | grep -A 1 "all.*mAP" | tail -1 | awk '{if(NF>=6) print "   Precision:", $3, "| Recall:", $4, "| mAP50:", $5, "| mAP50-95:", $6}'
        fi
        
        # 检查模型文件
        if [ -d "$RUN_DIR" ]; then
            echo ""
            echo "📦 已保存的模型:"
            ls -lh "$RUN_DIR/weights/"*.pt 2>/dev/null | tail -3 | awk '{print "   " $9, "(" $5 ")"}'
        fi
    fi
    
    echo ""
    echo "📝 最新日志（最后5行）:"
    echo "─" | head -c 70; echo ""
    tail -5 "$LOG_FILE" 2>/dev/null | sed 's/^/   /'
    
    echo ""
    echo "💡 按 Ctrl+C 退出监控"
    sleep 10
done





