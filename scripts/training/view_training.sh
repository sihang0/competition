#!/bin/bash
# 快速查看训练进度

LATEST_RUN=$(find ~/competition/data/datasets/merged_new_dataset_aligned/runs -maxdepth 1 -type d -name "train_*" | sort | tail -1)

echo "🔍 YOLO 训练进度查看"
echo "=" | head -c 70; echo ""
echo "📁 训练目录: $(basename $LATEST_RUN)"
echo ""

if [ -f "$LATEST_RUN/results.csv" ]; then
    echo "📊 最新训练指标:"
    echo "─" | head -c 70; echo ""
    tail -1 "$LATEST_RUN/results.csv" | awk -F',' '{
        printf "   Epoch: %s\n", $1
        if (NF >= 12) {
            printf "\n   📈 性能指标:\n"
            printf "   Precision: %.4f\n", $8
            printf "   Recall: %.4f\n", $9
            printf "   mAP50: %.4f\n", $10
            printf "   mAP50-95: %.4f\n", $11
        }
    }'
    
    TOTAL_EPOCHS=$(tail -n +2 "$LATEST_RUN/results.csv" | wc -l)
    echo ""
    echo "   进度: $TOTAL_EPOCHS / 100 epochs"
fi

echo ""
echo "📝 实时日志 (最后10行):"
echo "─" | head -c 70; echo ""
tail -10 ~/competition/training.log 2>/dev/null | grep -E "Epoch|all.*mAP" | tail -3
