"""
YOLOv11 示例代码
用于目标检测
"""

from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path


class YOLODetector:
    def __init__(self, model_path='yolo11n.pt'):
        """
        初始化 YOLO 检测器
        
        Args:
            model_path: YOLO 模型路径，默认使用 YOLOv11n
        """
        self.model = YOLO(model_path)
        print(f"YOLOv11 检测器初始化成功，模型: {model_path}")
    
    def detect(self, image, conf=0.25, iou=0.7):
        """
        检测图像中的目标
        
        Args:
            image: 输入图像 (numpy array 或 文件路径)
            conf: 置信度阈值
            iou: NMS IOU 阈值
        
        Returns:
            results: YOLO 检测结果
        """
        results = self.model(image, conf=conf, iou=iou)
        return results
    
    def detect_and_crop(self, image, conf=0.25, iou=0.7, target_class=None):
        """
        检测目标并裁剪出感兴趣区域
        
        Args:
            image: 输入图像
            conf: 置信度阈值
            iou: NMS IOU 阈值
            target_class: 目标类别，None 表示所有类别
        
        Returns:
            crops: 裁剪的图像列表
            boxes: 边界框列表
            classes: 类别列表
        """
        results = self.detect(image, conf, iou)
        
        crops = []
        boxes = []
        classes = []
        
        if isinstance(image, str):
            image = cv2.imread(image)
        
        for result in results:
            for box in result.boxes:
                # 获取边界框坐标
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                cls = int(box.cls[0])
                
                # 如果指定了目标类别，只处理该类别
                if target_class is not None and cls != target_class:
                    continue
                
                # 裁剪图像
                crop = image[y1:y2, x1:x2]
                
                crops.append(crop)
                boxes.append([x1, y1, x2, y2])
                classes.append(cls)
        
        return crops, boxes, classes
    
    def visualize(self, image, results, save_path=None):
        """
        可视化检测结果
        
        Args:
            image: 原始图像
            results: YOLO 检测结果
            save_path: 保存路径，None 则显示
        """
        for result in results:
            # 绘制检测结果
            annotated = result.plot()
            
            if save_path:
                cv2.imwrite(save_path, annotated)
                print(f"结果已保存到: {save_path}")
            else:
                cv2.imshow('YOLO Detection', annotated)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
    
    def get_detection_info(self, results):
        """
        获取检测信息
        
        Args:
            results: YOLO 检测结果
        
        Returns:
            detections: 检测信息列表
        """
        detections = []
        
        for result in results:
            for box in result.boxes:
                detection = {
                    'bbox': box.xyxy[0].cpu().numpy().tolist(),
                    'confidence': float(box.conf[0]),
                    'class': int(box.cls[0]),
                    'class_name': self.model.names[int(box.cls[0])]
                }
                detections.append(detection)
        
        return detections


def demo():
    """
    演示程序
    """
    # 初始化检测器（首次运行会自动下载模型）
    print("初始化 YOLOv11 检测器...")
    detector = YOLODetector('yolo11n.pt')
    
    # 测试图像路径
    test_image = "/home/luka/competition/data/test_image.jpg"
    
    # 检查测试图像是否存在
    if not Path(test_image).exists():
        print(f"测试图像不存在: {test_image}")
        print("请将测试图像放到 /home/luka/competition/data/ 目录")
        
        # 创建一个示例图像
        print("创建示例图像...")
        img = np.zeros((640, 640, 3), dtype=np.uint8)
        cv2.putText(img, 'Place your test image here', (50, 320),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.imwrite(test_image, img)
        print(f"示例图像已创建: {test_image}")
        return
    
    # 运行检测
    print("运行检测...")
    results = detector.detect(test_image)
    
    # 获取检测信息
    detections = detector.get_detection_info(results)
    print(f"\n检测到 {len(detections)} 个目标:")
    for i, det in enumerate(detections):
        print(f"  {i+1}. {det['class_name']}: {det['confidence']:.2f}")
    
    # 可视化结果
    print("\n保存可视化结果...")
    detector.visualize(test_image, results, 
                      save_path='/home/luka/competition/data/yolo_result.jpg')


if __name__ == "__main__":
    demo()
