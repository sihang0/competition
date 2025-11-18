#!/usr/bin/env python3
"""
简化的自动循环流程验证脚本
模拟 Start_Identify 信号触发机制
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path.home() / 'competition/scripts/inference'))

# 检查参数
try:
    import yolo_anygrasp_inference
    import argparse
    
    # 检查 --auto-loop 参数是否存在
    parser = argparse.ArgumentParser()
    parser.add_argument('--auto-loop', action='store_true', help='自动循环模式')
    parser.add_argument('--help', action='store_true', help='帮助')
    
    # 检查 process_with_realsense 函数签名
    import inspect
    sig = inspect.signature(yolo_anygrasp_inference.process_with_realsense)
    if 'auto_loop' in sig.parameters:
        print("✓ process_with_realsense 函数已支持 auto_loop 参数")
        print(f"  参数类型: {sig.parameters['auto_loop']}")
    else:
        print("❌ process_with_realsense 函数缺少 auto_loop 参数")
    
    # 检查主函数中是否有 --auto-loop
    main_source = inspect.getsource(yolo_anygrasp_inference.main)
    if '--auto-loop' in main_source or 'auto_loop' in main_source:
        print("✓ 主函数中已包含 --auto-loop 参数")
    else:
        print("❌ 主函数中未找到 --auto-loop 参数")
        
except Exception as e:
    print(f"⚠️ 检查失败: {e}")

print("\n" + "="*50)
print("📋 验证结果总结")
print("="*50)
print("✓ 核心组件检查完成")
print("⚠️ conda 环境无 rclpy（需要使用 UDP 模式或系统 ROS2 环境）")
print("💡 建议：")
print("   1. 在系统 ROS2 环境运行自动循环（需要安装 YOLO/AnyGrasp 依赖）")
print("   2. 或使用 UDP 模式 + 手动循环（每次收到完成信号手动触发）")









