#!/usr/bin/env python3
"""
演示增强可视化效果 - 使用测试集图片
"""

import cv2
from ultralytics import YOLO
import time

# 加载模型
model_path = "/home/luka/competition/projects/yolo/pen_detection/runs/pen_detection6/weights/best.pt"
print(f"📦 加载模型: {model_path}")
model = YOLO(model_path)

# 测试图片
test_images = [
    "/home/luka/competition/projects/yolo/pen_detection/test/images/rgb_1759998376_png.rf.d4acca78ba65b73fceb4d28008ade020.jpg",
    "/home/luka/competition/projects/yolo/pen_detection/test/images/rgb_1759998404_png.rf.5ed0df2b8d3b2283d9edcab926958357.jpg",
    "/home/luka/competition/projects/yolo/pen_detection/test/images/rgb_1759998433_png.rf.eb23e8259825e0e805a4570ce85cf098.jpg",
]

print("\n🎨 生成增强可视化结果...\n")

for i, img_path in enumerate(test_images, 1):
    print(f"处理图片 {i}/3...")
    
    # 读取图片
    img = cv2.imread(img_path)
    if img is None:
        print(f"  ❌ 无法读取图片")
        continue
    
    # 推理
    results = model.predict(img_path, conf=0.5, verbose=False)
    result = results[0]
    boxes = result.boxes
    
    # 手动绘制增强效果
    for box in boxes:
        # 获取信息
        xyxy = box.xyxy[0].cpu().numpy()
        conf = float(box.conf[0])
        cls = int(box.cls[0])
        cls_name = result.names[cls]
        
        x1, y1, x2, y2 = map(int, xyxy)
        
        # 根据置信度选择颜色
        if conf >= 0.8:
            color = (0, 255, 0)  # 绿色
        elif conf >= 0.5:
            color = (0, 255, 255)  # 黄色
        else:
            color = (0, 165, 255)  # 橙色
        
        # 绘制检测框（加粗）
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
        
        # 准备标签
        label = f"{cls_name}"
        conf_text = f"{conf:.3f} ({conf*100:.1f}%)"
        
        # 计算文本大小
        font = cv2.FONT_HERSHEY_SIMPLEX
        (label_w, label_h), _ = cv2.getTextSize(label, font, 0.8, 2)
        (conf_w, conf_h), _ = cv2.getTextSize(conf_text, font, 0.7, 2)
        
        # 绘制黑色背景
        bg_height = label_h + conf_h + 20
        bg_width = max(label_w, conf_w) + 20
        cv2.rectangle(img, (x1, y1 - bg_height - 5), (x1 + bg_width, y1), (0, 0, 0), -1)
        
        # 添加半透明彩色边框
        overlay = img.copy()
        cv2.rectangle(overlay, (x1, y1 - bg_height - 5), (x1 + bg_width, y1), color, -1)
        cv2.addWeighted(overlay, 0.3, img, 0.7, 0, img)
        
        # 绘制类别名称
        cv2.putText(img, label, (x1 + 10, y1 - bg_height + label_h + 5),
                   font, 0.8, (255, 255, 255), 2)
        
        # 绘制置信度（带颜色）
        cv2.putText(img, conf_text, (x1 + 10, y1 - 10),
                   font, 0.7, color, 2)
    
    # 添加标题
    cv2.putText(img, f"Enhanced Detection - Image {i}",
               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    # 保存结果
    output_path = f"/home/luka/competition/data/results/enhanced_visual_{i}.jpg"
    cv2.imwrite(output_path, img)
    
    print(f"  ✓ 检测到 {len(boxes)} 个目标")
    for box in boxes:
        conf = float(box.conf[0])
        cls_name = result.names[int(box.cls[0])]
        print(f"    - {cls_name}: {conf:.3f} ({conf*100:.1f}%)")
    print(f"  💾 保存到: {output_path}")
    print()

print("✅ 所有图片处理完成！")
print(f"📁 结果保存在: /home/luka/competition/data/results/")
