# Competition 项目配置文件

# AnyGrasp 配置
ANYGRASP_CHECKPOINT = "/home/luka/Desktop/checkpoint_detection.tar"
ANYGRASP_LICENSE = "/home/luka/Downloads/license/license.zip"
ANYGRASP_SDK_PATH = "/home/luka/anygrasp_sdk"

# YOLO 配置
YOLO_MODEL = "yolo11n.pt"  # 可选: yolo11s.pt, yolo11m.pt, yolo11l.pt, yolo11x.pt
YOLO_CONF = 0.25  # 置信度阈值
YOLO_IOU = 0.7    # NMS IOU 阈值

# 相机内参（根据实际相机调整）
CAMERA_INTRINSICS = {
    'fx': 525.0,
    'fy': 525.0,
    'cx': 320.0,
    'cy': 240.0
}

# 数据路径
DATA_DIR = "/home/luka/competition/data"
RESULTS_DIR = "/home/luka/competition/results"

# 目标类别（COCO dataset）
TARGET_CLASSES = {
    0: 'person',
    39: 'bottle',
    41: 'cup',
    42: 'fork',
    43: 'knife',
    44: 'spoon',
    45: 'bowl',
    46: 'banana',  # 香蕉检测
    # 添加更多类别...
}

# 可视化配置
VIS_NUM_GRASPS = 10  # 可视化的抓取数量
VIS_SAVE_RESULTS = True  # 是否保存可视化结果
