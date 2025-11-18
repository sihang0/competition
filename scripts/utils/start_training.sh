#!/bin/bash
# YOLOv11 训练启动脚本
# 使用 Ultralytics CLI 训练 Pen 检测模型

# 激活环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate competition

# 设置数据集路径
DATA_YAML="/home/luka/competition/my_first_project/data.yaml"
PROJECT_DIR="/home/luka/competition/my_first_project/runs"

echo "=== YOLOv11 训练 - Pen 检测 ==="
echo "数据集: $DATA_YAML"
echo "输出目录: $PROJECT_DIR"
echo ""

# 使用 Python 训练
cd /home/luka/competition/my_first_project

python << EOF
from ultralytics import YOLO

# 加载模型
model = YOLO('yolo11n.pt')

# 训练
results = model.train(
    data='$DATA_YAML',
    epochs=50,
    imgsz=640,
    batch=8,
    patience=10,
    name='pen_detection',
    project='$PROJECT_DIR',
    device=0,
    workers=2,
    verbose=True,
    plots=True
)

print("\\n训练完成！模型保存在:", results.save_dir)
EOF

echo ""
echo "✓ 训练完成!"
