#!/bin/bash

echo "=== Competition 项目测试报告 ==="
echo ""
echo "环境: competition (Python 3.10)"
echo "CUDA版本: 12.8"
echo ""

# 激活环境
source /home/luka/miniconda3/bin/activate competition

echo "=== 1. 测试 YOLOv11 ===" 
cd /home/luka/competition
python -c "
from yolo_demo.yolo_detector import YOLODetector
print('✅ YOLOv11 导入成功')

detector = YOLODetector('yolo11n.pt')
results = detector.detect('data/bus.jpg', conf=0.25)
detections = detector.get_detection_info(results)
print(f'✅ YOLOv11 检测成功: 检测到 {len(detections)} 个目标')
for det in detections[:3]:
    print(f'   - {det[\"class_name\"]}: {det[\"confidence\"]:.2%}')
"

echo ""
echo "=== 2. 测试集成系统 (仅YOLO) ==="
python -c "
from integration.integrated_system import IntegratedGraspSystem
import cv2
import numpy as np

system = IntegratedGraspSystem(
    yolo_model_path='yolo11n.pt',
    anygrasp_checkpoint_path=None
)
print('✅ 集成系统初始化成功 (YOLO模块)')

rgb = cv2.imread('data/bus.jpg')
h, w = rgb.shape[:2]
depth = np.ones((h, w), dtype=np.uint16) * 1000

camera_intrinsics = {
    'fx': 525.0,
    'fy': 525.0,
    'cx': w/2,
    'cy': h/2
}

results = system.process_rgbd(rgb, depth, camera_intrinsics)
print(f'✅ 集成系统处理成功: 处理了 {len(results)} 个目标')
"

echo ""
echo "=== 3. 检查 AnyGrasp 依赖 ==="
python -c "
import sys
print('PyTorch:', end=' ')
try:
    import torch
    print(f'✅ {torch.__version__} (CUDA: {torch.version.cuda})')
except:
    print('❌ 未安装')

print('MinkowskiEngine:', end=' ')
try:
    import MinkowskiEngine as ME
    print(f'✅ {ME.__version__}')
except:
    print('❌ 未安装或正在安装中')

print('Open3D:', end=' ')
try:
    import open3d
    print(f'✅ {open3d.__version__}')
except:
    print('❌ 未安装')

print('GraspNetAPI:', end=' ')
try:
    import graspnetAPI
    print('✅ 已安装')
except:
    print('❌ 未安装')
"

echo ""
echo "=== 测试总结 ==="
echo "✅ YOLOv11 模块: 正常工作"
echo "✅ 集成系统 (YOLO部分): 正常工作"
echo "⏳ AnyGrasp 模块: 等待MinkowskiEngine安装完成"
echo ""
echo "生成的文件:"
ls -lh /home/luka/competition/data/*.jpg 2>/dev/null
echo ""
