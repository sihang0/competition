#!/usr/bin/env python3
"""
简单的 YOLO 笔检测脚本 - 快速测试用
"""

from ultralytics import YOLO
import sys

# 模型路径
MODEL_PATH = "/home/luka/competition/projects/yolo/pen_detection/runs/pen_detection6/weights/best.pt"

def main():
    if len(sys.argv) < 2:
        print("用法:")
        print("  python yolo_quick_test.py <图片/视频路径>")
        print("  python yolo_quick_test.py camera  # 使用摄像头")
        print("\n示例:")
        print("  python yolo_quick_test.py test.jpg")
        print("  python yolo_quick_test.py test_video.mp4")
        print("  python yolo_quick_test.py camera")
        sys.exit(1)
    
    source = sys.argv[1]
    
    print(f"📦 加载模型: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    
    # 处理摄像头
    if source.lower() == 'camera':
        source = 0
        print("📹 启动摄像头检测 (按 'q' 退出)")
    else:
        print(f"🎯 处理: {source}")
    
    # 运行推理
    results = model.predict(
        source=source,
        conf=0.5,
        save=True,
        show=True
    )
    
    print("\n✅ 检测完成！")
    print(f"📁 结果保存在: runs/detect/")

if __name__ == "__main__":
    main()
