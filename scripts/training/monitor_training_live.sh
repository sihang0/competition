#!/bin/bash
# 实时监控训练进度

PROJECT_DIR="$HOME/competition/data/datasets/merged_new_dataset_aligned/runs"
LATEST_RUN=$(find "$PROJECT_DIR" -maxdepth 1 -type d -name "train_*" | sort | tail -1)

echo "🔍 YOLO 训练实时监控"
echo "=" | head -c 70; echo ""
echo "📁 训练目录: $LATEST_RUN"
echo ""

while true; do
    clear
    echo "🔍 YOLO 训练实时监控 - $(date '+%Y-%m-%d %H:%M:%S')"
    echo "=" | head -c 70; echo ""
    echo ""
    
    # 检查进程
    if ! ps aux | grep -v grep | grep -q "train_36classes.py\|train_41classes\|ultralytics"; then
        echo "⚠️  训练进程未运行"
    else
        echo "✅ 训练运行中"
        PID=$(ps aux | grep -v grep | grep "train_36classes.py\|train_41classes\|ultralytics" | awk '{print $2}' | head -1)
        echo "   进程ID: $PID"
    fi
    
    # 显示训练目录信息
    if [ -d "$LATEST_RUN" ]; then
        echo ""
        echo "📊 训练目录: $(basename $LATEST_RUN)"
        
        # 显示 results.csv 的最新行
        if [ -f "$LATEST_RUN/results.csv" ]; then
            echo ""
            echo "📈 最新训练指标:"
            echo "─" | head -c 70; echo ""
            # 读取CSV文件的最后一行（排除表头）
            tail -1 "$LATEST_RUN/results.csv" | awk -F',' '{
                printf "   Epoch: %s\n", $1
                if (NF >= 7) {
                    printf "   Train/Box Loss: %.4f\n", $2
                    printf "   Train/Cls Loss: %.4f\n", $3
                    printf "   Train/Dfl Loss: %.4f\n", $4
                    printf "   Val/Box Loss: %.4f\n", $5
                    printf "   Val/Cls Loss: %.4f\n", $6
                    printf "   Val/Dfl Loss: %.4f\n", $7
                }
                if (NF >= 12) {
                    printf "\n   📊 性能指标:\n"
                    printf "   Precision (all): %.4f\n", $8
                    printf "   Recall (all): %.4f\n", $9
                    printf "   mAP50 (all): %.4f\n", $10
                    printf "   mAP50-95 (all): %.4f\n", $11
                }
            }'
            
            # 显示总行数（epoch数）
            TOTAL_EPOCHS=$(tail -n +2 "$LATEST_RUN/results.csv" | wc -l)
            echo ""
            echo "   进度: $TOTAL_EPOCHS / 100 epochs"
        fi
        
        # 显示已保存的模型
        if [ -d "$LATEST_RUN/weights" ]; then
            echo ""
            echo "📦 已保存的模型文件:"
            ls -lht "$LATEST_RUN/weights/"*.pt 2>/dev/null | head -5 | awk '{printf "   %s (%s %s %s)\n", $9, $5, $6, $7}'
            
            # 检查best.pt是否存在
            if [ -f "$LATEST_RUN/weights/best.pt" ]; then
                BEST_SIZE=$(du -h "$LATEST_RUN/weights/best.pt" | awk '{print $1}')
                echo ""
                echo "   ✅ best.pt 已生成 ($BEST_SIZE)"
            fi
        fi
    fi
    
    # 显示GPU使用情况
    if command -v nvidia-smi &> /dev/null; then
        echo ""
        echo "🎮 GPU 使用情况:"
        echo "─" | head -c 70; echo ""
        nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | awk -F',' '{
            printf "   GPU %s (%s): %.1f%% 使用 | 内存: %s/%s MB\n", $1, $2, $3, $4, $5
        }'
    fi
    
    echo ""
    echo "─" | head -c 70; echo ""
    echo "💡 按 Ctrl+C 退出监控"
    echo "   每 5 秒自动刷新..."
    
    sleep 5
done


