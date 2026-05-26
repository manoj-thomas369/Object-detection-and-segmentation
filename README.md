# DriveSense — Autonomous Perception Pipeline

> Semantic Segmentation + Object Detection on Cityscapes  
> DeepLabV3+ · SSD · PyTorch · ONNX Runtime

---

## Overview

End-to-end autonomous perception pipeline with two complementary tasks:

| Task | Model | Dataset | Best Score |
|------|-------|---------|------------|
| Semantic Segmentation | DeepLabV3+ (ResNet-50) | Cityscapes 248 images | mIoU = 0.2571 |
| Object Detection | SSD (ResNet-50 + MobileNetV2) | Cityscapes 2975 images | mAP = 0.1260 |

Both models exported to ONNX and benchmarked for edge deployment.

---

## Results

### Segmentation — 8 Experiments

| Exp | Backbone | Loss | mIoU |
|-----|----------|------|------|
| exp08 ⭐ | ResNet-50 | CE+Dice+LabelSmooth | **0.2571** |
| exp07 | ResNet-34 | CE+Dice+LabelSmooth | 0.2480 |
| exp03 | MobileNetV2 | CE | 0.2345 |
| exp01 | ResNet-18 | CE (baseline) | 0.2186 |
| exp06 | ResNet-18 | CE+ClassWeights | 0.1869 |

**Key finding:** Backbone capacity > loss function tuning on small datasets.

### Detection — 7 Experiments

| Exp | Backbone | Loss | Optimizer | mAP | FPS |
|-----|----------|------|-----------|-----|-----|
| exp02 ⭐ | ResNet-50 | CIoU | AdamW | **0.1260** | 47.2 |
| exp06 | ResNet-50 | DIoU | AdamW | 0.1079 | 45.4 |
| exp07 | ResNet-50 | SIoU | AdamW | 0.1074 | 44.8 |
| exp05 🔷 | MobileNetV2 | CIoU | AdamW | 0.0715 | **68.0** |
| exp01 | ResNet-50 | Smooth L1 | SGD | 0.0814 | 45.3 |

**Key finding:** CIoU + AdamW gives +54.8% mAP over Smooth L1 + SGD baseline.  
🔷 = best edge deployment model

### ONNX Benchmark

| Model | Backend | Latency | FPS | Speedup |
|-------|---------|---------|-----|---------|
| Seg exp08 | PyTorch GPU | 16.09ms | 62.1 | 18.43× |
| Seg exp08 | ONNX CPU | 108.97ms | 9.2 | 2.72× |
| Seg exp08 | ONNX GPU | 16.91ms | 59.1 | 17.54× |
| Det exp02 | PyTorch GPU | 24.69ms | 40.5 | 4.90× |
| Det exp02 | ONNX GPU | 23.87ms | 41.9 | 5.07× |
| Det exp05 | ONNX CPU | 26.46ms | 37.8 | 2.66× |
| Det exp05 | ONNX GPU | 12.18ms | **82.1** | **5.78×** |

### Cross-Dataset Evaluation

**ACDC Adverse Conditions (Segmentation):**
| Condition | mIoU | vs Cityscapes |
|-----------|------|---------------|
| Fog | 0.1483 | -42.3% |
| Rain | 0.1372 | -46.6% |
| Snow | 0.1086 | -57.8% |
| Night | 0.0827 | -67.8% |

**ACDC Adverse Conditions (Detection — exp02):**
| Condition | mAP | vs Cityscapes |
|-----------|-----|---------------|
| Fog | 0.1025 | -18.7% |
| Snow | 0.0393 | -68.8% |
| Rain | 0.0376 | -70.2% |
| Night | 0.0173 | -86.3% |

**BDD100K US Roads (Detection):**
| Model | Cityscapes mAP | BDD100K mAP | Drop |
|-------|---------------|-------------|------|
| exp02 ResNet-50 | 0.1260 | 0.0534 | -57.6% |
| exp05 MobileNetV2 | 0.0715 | 0.0244 | -65.9% |

---

## Project Structure

```
autonomous-perception/
├── src/
│   ├── datasets/
│   │   ├── cityscapes_dataset.py      # Segmentation dataset
│   │   └── detection_dataset.py       # Detection COCO loader
│   ├── models/
│   │   ├── backbone.py                # ResNet-18/34/50, MobileNetV2
│   │   ├── segmentation_head.py       # DeepLabV3+ ASPP + decoder
│   │   └── detection_model.py         # SSD with 6 feature maps
│   ├── losses/
│   │   ├── losses.py                  # CE, Dice, Focal, ClassWeights
│   │   └── detection_losses.py        # GIoU, DIoU, CIoU, SIoU
│   ├── training/
│   │   ├── trainer.py                 # Segmentation trainer
│   │   └── detection_trainer.py       # SSD trainer + mAP
│   └── inference/
│       ├── infer_seg.py               # Segmentation inference
│       ├── infer_seg_onnx.py          # Segmentation ONNX inference
│       ├── infer_detection.py         # Detection inference
│       ├── infer_det_onnx.py          # Detection ONNX inference
│       ├── infer_compare_gt.py        # GT vs exp02 vs exp05
│       └── infer_compare.py           # Unseen image comparison
├── scripts/
│   ├── train.py                       # Segmentation training
│   ├── evaluate.py                    # Segmentation evaluation
│   ├── train_detection.py             # Detection training
│   ├── evaluate_detection.py          # Detection evaluation
│   ├── create_detection_dataset.py    # Cityscapes → COCO format
│   ├── eval_acdc.py                   # ACDC segmentation eval
│   ├── eval_acdc_detection.py         # ACDC detection eval
│   └── eval_bdd100k.py                # BDD100K detection eval
├── onnx/
│   ├── export_segmentation.py         # Seg ONNX export
│   ├── export_detection.py            # Det ONNX export + benchmark
│   └── benchmark.py                   # Seg benchmark
├── configs/
│   ├── segmentation.yaml              # Base seg config
│   ├── exp01.yaml ... exp08.yaml      # 8 seg experiments
│   ├── detection_exp01.yaml           # ResNet-50 + SmoothL1 + SGD
│   ├── detection_exp02.yaml           # ResNet-50 + CIoU + AdamW (BEST)
│   ├── detection_exp03.yaml           # Ablation: CIoU + SGD
│   ├── detection_exp04.yaml           # Ablation: SmoothL1 + AdamW
│   ├── detection_exp05.yaml           # MobileNetV2 + CIoU + AdamW (EDGE)
│   ├── detection_exp06.yaml           # ResNet-50 + DIoU + AdamW
│   └── detection_exp07.yaml           # ResNet-50 + SIoU + AdamW
├── plot_per_class_ap.py               # Per-class AP charts
├── requirements.txt
└── README.md
```

---

## Setup

### Requirements
```bash
pip install -r requirements.txt
```

### Dataset

**Segmentation (Cityscapes subset):**
```bash
# Download via kagglehub
python -c "import kagglehub; kagglehub.dataset_download('dansbecker/cityscapes-image-pairs')"
```

**Detection (Full Cityscapes):**
```bash
python -c "import kagglehub; kagglehub.dataset_download('hidemysecret/cityscape-semantic-dataset')"
python scripts/create_detection_dataset.py
```

---

## Training

### Segmentation
```bash
# Train all 8 experiments
python scripts/train.py --config configs/exp01.yaml
python scripts/train.py --config configs/exp08.yaml  # best

# Evaluate
python scripts/evaluate.py --config configs/exp08.yaml
```

### Detection
```bash
# Train all 7 experiments
python scripts/train_detection.py --config configs/detection_exp01.yaml
python scripts/train_detection.py --config configs/detection_exp02.yaml  # best
python scripts/train_detection.py --config configs/detection_exp05.yaml  # edge

# Evaluate
python scripts/evaluate_detection.py --config configs/detection_exp02.yaml
```

---

## Inference

### Segmentation
```bash
# PyTorch inference
python -m src.inference.infer_seg --image path/to/image.jpg

# ONNX inference
python -m src.inference.infer_seg_onnx --image path/to/image.jpg
```

### Detection
```bash
# Val set with ground truth
python -m src.inference.infer_detection --config configs/detection_exp02.yaml

# ONNX inference
python -m src.inference.infer_det_onnx

# Compare exp02 vs exp05 on unseen images
python -m src.inference.infer_compare --folder path/to/images/
```

---

## ONNX Export

```bash
# Segmentation
python onnx/export_segmentation.py

# Detection (best model)
python onnx/export_detection.py --config configs/detection_exp02.yaml

# Detection (edge model)
python onnx/export_detection.py --config configs/detection_exp05.yaml
```

---

## Cross-Dataset Evaluation

```bash
# ACDC adverse conditions (segmentation)
python scripts/eval_acdc.py

# ACDC adverse conditions (detection)
python scripts/eval_acdc_detection.py

# BDD100K US roads (detection)
python scripts/eval_bdd100k.py --split val --max 1000
```

---

## Monitoring

```bash
# TensorBoard
tensorboard --logdir experiments/logs --port 6006   # segmentation
tensorboard --logdir experiments/logs --port 6007   # detection

# MLflow
mlflow ui --port 5000 --backend-store-uri experiments/mlruns
```

---

## Environment

```
Python      : 3.12
PyTorch     : 2.6 + CUDA 12.4
Hardware    : NVIDIA RTX 500 Ada (4GB VRAM)
OS          : Windows 11
```

---

## Team

**Team Drive Sense** · 2025  
Presented by: MANOJ
