# AnyGrasp 安装指南

## 方法 1: 使用预编译库 (Python 3.9) - 推荐✅

anygrasp_sdk 自带预编译的 .so 库，可以直接使用，无需编译 MinkowskiEngine。

### 步骤

#### 1. 创建 Python 3.9 环境
```bash
conda create -n anygrasp python=3.9 -y
conda activate anygrasp
```

#### 2. 安装依赖
```bash
# PyTorch (CUDA 12.8)
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 其他依赖
pip install numpy Pillow scipy tqdm graspnetAPI open3d opencv-python
```

#### 3. 测试 AnyGrasp
```bash
cd /home/luka/anygrasp_sdk/grasp_detection
python demo.py --checkpoint_path log/checkpoint_detection.tar
```

#### 4. 在 competition 项目中使用
修改 competition 项目，使用 anygrasp 环境：
```bash
# 更新集成系统以使用 anygrasp 环境
cd /home/luka/competition
# 编辑脚本指定 anygrasp 环境
```

---

## 方法 2: 从源码编译 (Python 3.10)

如果需要在 Python 3.10 的 competition 环境中使用，需要编译 MinkowskiEngine。

### 步骤

#### 1. 安装依赖
```bash
conda activate competition
conda install openblas-devel -c anaconda -y
pip install "setuptools<60.0"
```

#### 2. 编译安装 MinkowskiEngine
```bash
export MAX_JOBS=2
export BLAS_INCLUDE_DIRS=${CONDA_PREFIX}/include
export BLAS=openblas
pip install -U git+https://github.com/NVIDIA/MinkowskiEngine --no-deps
```

> ⚠️ 注意: 编译可能需要 20-40 分钟，请耐心等待

#### 3. 验证安装
```bash
python -c "import MinkowskiEngine as ME; print(ME.__version__)"
```

---

## 当前状态

### anygrasp 环境 (Python 3.9)
- ✅ 正在创建中
- ⏳ 待安装: PyTorch, 其他依赖
- ✅ 可用: 预编译的 gsnet.so

### competition 环境 (Python 3.10)
- ✅ YOLOv11: 完全可用
- ✅ PyTorch 2.7.1+cu128: 已安装
- ⏳ MinkowskiEngine: 编译中
- ⏳ AnyGrasp: 等待 MinkowskiEngine

---

## 推荐方案

### 方案 A: 双环境 (推荐)
- **anygrasp** 环境: 专门用于 AnyGrasp (Python 3.9 + 预编译库)
- **competition** 环境: 用于 YOLO 和其他功能 (Python 3.10)

优点:
- ✅ 快速: 无需编译，立即可用
- ✅ 稳定: 使用官方预编译库
- ✅ 独立: 两个环境互不影响

缺点:
- ❌ 需要切换环境
- ❌ 无法在单个脚本中同时使用 YOLO 和 AnyGrasp

### 方案 B: 单环境 (等待编译)
- **competition** 环境: 所有功能 (Python 3.10 + 编译 MinkowskiEngine)

优点:
- ✅ 统一环境，代码简洁
- ✅ 可以在同一脚本中使用 YOLO + AnyGrasp

缺点:
- ❌ 编译耗时 (20-40分钟)
- ❌ 可能遇到编译问题

---

## 快速测试命令

### 使用 anygrasp 环境 (Python 3.9)
```bash
# 安装完成后
conda activate anygrasp
cd /home/luka/anygrasp_sdk/grasp_detection
python demo.py --checkpoint_path log/checkpoint_detection.tar
```

### 使用 competition 环境 (Python 3.10)
```bash
# MinkowskiEngine 编译完成后
conda activate competition
cd /home/luka/competition
python test_anygrasp_full.py
```

---

## 文件位置

- **模型文件**: `/home/luka/anygrasp_sdk/grasp_detection/log/checkpoint_detection.tar`
- **许可证**: `/home/luka/anygrasp_sdk/grasp_detection/license/`
- **预编译库**: `/home/luka/anygrasp_sdk/grasp_detection/gsnet.so` (Python 3.9)
- **示例数据**: `/home/luka/anygrasp_sdk/grasp_detection/example_data/`

---

## 下一步

1. **等待 anygrasp 环境创建完成** (正在进行)
2. **安装 PyTorch 和依赖到 anygrasp 环境**
3. **测试 AnyGrasp**
4. **决定使用双环境还是单环境方案**
