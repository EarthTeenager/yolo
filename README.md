# YOLO 抽烟检测（Smoke Detection）

基于 Ultralytics YOLO 的抽烟行为检测项目：微调单类 `smoke` 检测模型，支持图片检测与视频逐帧跟踪（ByteTrack），并提供数据集整理、标注和云端（Colab / Kaggle / ModelScope）训练脚本。

## 项目结构

| 文件 | 说明 |
| --- | --- |
| `train_smoke.py` | 一站式微调脚本：整理 Roboflow 数据集（可合并自标注数据）并训练 |
| `prepare_smoke_dataset.py` | 整理自标注数据集：补空标签、按帧序分层划分 train/val、生成 `data.yaml` |
| `image_detect.py` | 图片检测：加载 `best.pt`，输出 smoke 目标的置信度与坐标 |
| `video_detect.py` | 视频检测：逐帧推理 + ByteTrack 跟踪，保存标注帧与 AI 视频，逐帧输出 JSON 结果 |
| `smoke_data.yaml` | 训练数据配置（1 类 smoke，由 `train_smoke.py` 自动生成） |
| `kaggle_smoke_train.ipynb` | Kaggle T4 GPU 训练 notebook |
| `modelscope_smoke_train.ipynb` | ModelScope 训练 notebook |
| `start_labelimg.bat` | 启动本地 labelImg 标注工具（使用 `.venv` 中的 labelImg，标注 `smoke/` 目录） |

> 数据集、模型权重、视频等大文件不入库（见 `.gitignore`）。

## 环境依赖

- Python 3.10+
- [Ultralytics YOLO](https://docs.ultralytics.com/)（含 YOLO26 / YOLOv11 支持）
- OpenCV、PyYAML（`video_detect.py` / `prepare_smoke_dataset.py` 使用）

```bash
pip install ultralytics opencv-python pyyaml
```

训练建议使用 GPU；CPU 训练极慢，脚本会自动提示并建议改用 Colab / Kaggle。

## 快速开始

### 1. 准备数据集

方式一：下载 Roboflow 公开数据集并微调

1. 从 [smoking-detection-dsg67](https://universe.roboflow.com/smokingcigarettecctv/smoking-detection-dsg67/dataset/3) 下载 YOLO 格式数据集并解压
2. （可选）用同摄像头截图按 YOLO 格式补充自己的数据：`my_smoke_frames/images/*.jpg` + `my_smoke_frames/labels/*.txt`（类别 0 = smoke）
3. 运行训练（自动完成类别映射：cigarette / smoke / smoking / cigar → 0:smoke，face 类默认忽略）：

```bash
python train_smoke.py --source <解压目录> --my-data my_smoke_frames
# 可选参数：--epochs 80 --imgsz 1280 --batch 8 --device 0 --keep-face
```

方式二：只用自己标注的数据

```bash
python prepare_smoke_dataset.py --source smoke --out-dir smoke_dataset
python train_smoke.py --epochs 50 --imgsz 1280
```

`prepare_smoke_dataset.py` 会补空标签（负样本）、按帧序号分层划分 train/val（边界跳帧防泄漏），可用 `--merge` 合并其他 YOLO 数据集。

训练完成后最佳权重位于 `runs/detect/smoke_finetune/weights/best.pt`，替换根目录的 `best.pt` 即可用于推理。

### 2. 图片检测

```bash
python image_detect.py test.jpeg
```

结果图保存到 `runs/detect/predict/`，控制台打印每个 smoke 目标的置信度与坐标。

### 3. 视频检测与跟踪

编辑 `video_detect.py` 顶部配置区（`VIDEO_PATH`、`CONF_THRESH`、`FRAME_SKIP` 等），然后运行：

```bash
python video_detect.py
```

- 使用 `model.track`（ByteTrack）持续跟踪目标 ID
- 带框画面逐帧存入 `output_frames/`，合成视频 `output_ai_video.mp4`
- 每帧以 JSON 打印检测结果（`track_id` / `class` / `conf` / `xyxy`）
- 按 `q` 退出预览窗口

### 4. 云端训练

本地无 GPU 时，可直接在 Kaggle / ModelScope 上运行对应 notebook（`kaggle_smoke_train.ipynb`、`modelscope_smoke_train.ipynb`），使用 T4 GPU 训练。

### 5. 本地标注

双击 `start_labelimg.bat`，用 labelImg 标注 `smoke/` 目录下的图片（YOLO 格式，类别 0 = smoke）。
