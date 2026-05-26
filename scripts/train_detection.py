"""
train_detection.py
────────────────────────────────────────────────────────────────────────────────
Detection Training Script — SSD (Single Shot Detector)
Project: Autonomous Perception — Object Detection & Semantic Segmentation

Usage:
    python scripts/train_detection.py --config configs/detection_exp01.yaml
    python scripts/train_detection.py --config configs/detection_exp02.yaml
    python scripts/train_detection.py --config configs/detection_exp03.yaml
    python scripts/train_detection.py --config configs/detection_exp04.yaml

Experiments:
    det_exp01  ResNet-50   + SSD + Smooth L1   baseline loss
    det_exp02  ResNet-50   + SSD + CIoU        best loss
    det_exp03  MobileNetV2 + SSD + Smooth L1   lightweight baseline
    det_exp04  MobileNetV2 + SSD + CIoU        lightweight + best loss

Comparisons:
    exp01 vs exp02  does CIoU help ResNet-50?
    exp03 vs exp04  does CIoU help MobileNetV2?
    exp01 vs exp03  ResNet-50 vs MobileNetV2 (same loss)
    exp02 vs exp04  ResNet-50 vs MobileNetV2 (best loss)

MLflow experiment: autonomous-perception-detection
TensorBoard      : experiments/logs/
Checkpoints      : experiments/checkpoints/{run_name}/
────────────────────────────────────────────────────────────────────────────────
"""

import os
import sys
import argparse
import random
import numpy as np
import torch
import yaml
import mlflow
import mlflow.pytorch
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.datasets.detection_dataset import get_detection_dataloaders
from src.models.detection_model     import get_detection_model
from src.training.detection_trainer import DetectionTrainer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(description="Train SSD detection model")
    parser.add_argument("--config", type=str, required=True,
                        help="Path to config YAML file")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    return parser.parse_args()


def main():
    args   = parse_args()
    config = yaml.safe_load(open(args.config))

    set_seed(config.get("seed", 42))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_name        = config["run_name"]
    backbone_name   = config["model"]["backbone"]
    num_classes     = config["model"]["num_classes"]
    pretrained      = config["model"]["pretrained"]
    img_size_model  = config["model"].get("img_size", 512)
    score_thresh    = config["model"].get("score_thresh", 0.05)
    nms_thresh      = config["model"].get("nms_thresh", 0.45)
    max_det         = config["model"].get("max_detections", 200)

    img_size        = tuple(config["training"]["img_size"])
    batch_size      = config["training"]["batch_size"]
    num_workers     = config["training"]["num_workers"]
    epochs          = config["training"]["epochs"]
    val_every       = config["training"]["val_every"]
    early_stop      = config["training"]["early_stop"]
    use_amp         = config["training"]["use_amp"]
    grad_clip       = config["training"]["grad_clip"]

    lr              = config["optimizer"]["lr"]
    weight_decay    = config["optimizer"]["weight_decay"]
    opt_name        = config["optimizer"]["name"].lower()
    sched_name      = config["scheduler"]["name"]

    box_loss_type   = config.get("loss", {}).get("box_loss_type",   "smooth_l1")
    box_loss_weight = config.get("loss", {}).get("box_loss_weight", 1.0)

    print(f"\n{'=' * 55}")
    print(f"  SSD Detection — Training")
    print(f"{'=' * 55}")
    print(f"  Config     : {args.config}")
    print(f"  Run name   : {run_name}")
    print(f"  Device     : {device}")
    print(f"  Backbone   : {backbone_name}")
    print(f"  Loss       : {box_loss_type.upper()}")
    print(f"  Epochs     : {epochs}")
    print(f"  Batch size : {batch_size}")
    print(f"  Image size : {img_size}")
    print(f"  Optimizer  : {opt_name.upper()}  lr={lr}")
    print(f"{'=' * 55}\n")

    # ── DataLoaders ───────────────────────────────────────────────────────────
    print("Building dataloaders...")
    train_loader, val_loader, test_loader = get_detection_dataloaders(
        project_root = PROJECT_ROOT,
        batch_size   = batch_size,
        img_size     = img_size,
        num_workers  = num_workers,
    )
    print(f"  train : {len(train_loader)} batches  ({len(train_loader.dataset)} images)")
    print(f"  val   : {len(val_loader)} batches  ({len(val_loader.dataset)} images)")
    print(f"  test  : {len(test_loader)} batches  ({len(test_loader.dataset)} images)\n")

    # ── Model ─────────────────────────────────────────────────────────────────
    print("Building SSD model...")
    model = get_detection_model(
        backbone_name  = backbone_name,
        num_classes    = num_classes,
        pretrained     = pretrained,
        img_size       = img_size_model,
        score_thresh   = score_thresh,
        nms_thresh     = nms_thresh,
        max_detections = max_det,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    train_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"  Total parameters  : {total_params:.1f}M")
    print(f"  Trainable params  : {train_params:.1f}M\n")

    # ── Optimizer ─────────────────────────────────────────────────────────────
    backbone_params = []
    head_params     = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(k in name for k in ["backbone_stem", "backbone_layer", "extras"]):
            backbone_params.append(param)
        else:
            head_params.append(param)

    param_groups = [
        {"params": head_params,     "lr": lr},
        {"params": backbone_params, "lr": lr * 0.1},
    ]

    if opt_name == "sgd":
        optimizer = torch.optim.SGD(
            param_groups,
            momentum     = config["optimizer"].get("momentum", 0.9),
            weight_decay = weight_decay,
        )
    elif opt_name == "adamw":
        optimizer = torch.optim.AdamW(
            param_groups,
            weight_decay = weight_decay,
        )
    else:
        raise ValueError(f"Unknown optimizer: {opt_name}. Use SGD or AdamW")

    print(f"  Optimizer : {opt_name.upper()}  lr={lr}  backbone_lr={lr*0.1}  wd={weight_decay}")

    # ── Scheduler ─────────────────────────────────────────────────────────────
    if sched_name == "OneCycleLR":
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr          = [lr, lr * 0.1],
            steps_per_epoch = len(train_loader),
            epochs          = epochs,
            pct_start       = config["scheduler"].get("pct_start", 0.1),
        )
    elif sched_name == "CosineAnnealingLR":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max   = config["scheduler"].get("T_max", epochs),
            eta_min = 1e-6,
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=1e-6
        )

    print(f"  Scheduler : {sched_name}\n")

    # ── Resume ────────────────────────────────────────────────────────────────
    ckpt_dir = PROJECT_ROOT / "experiments" / "checkpoints" / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if args.resume:
        print(f"Resuming from: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        print(f"  Resumed from epoch {ckpt['epoch']}  best_map={ckpt.get('best_map', 0):.4f}\n")

    # ── MLflow ────────────────────────────────────────────────────────────────
    mlruns_uri = (PROJECT_ROOT / "experiments" / "mlruns").as_uri()
    mlflow.set_tracking_uri(mlruns_uri)
    mlflow.set_experiment("autonomous-perception-detection")

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({
            "backbone"       : backbone_name,
            "model"          : "SSD",
            "num_classes"    : num_classes,
            "img_size"       : str(img_size),
            "batch_size"     : batch_size,
            "epochs"         : epochs,
            "lr"             : lr,
            "weight_decay"   : weight_decay,
            "optimizer"      : opt_name,
            "scheduler"      : sched_name,
            "pretrained"     : pretrained,
            "box_loss_type"  : box_loss_type,
            "box_loss_weight": box_loss_weight,
            "dataset"        : "cityscapes_full_2975",
        })

        log_dir = PROJECT_ROOT / "experiments" / "logs" / run_name

        trainer = DetectionTrainer(
            model     = model,
            optimizer = optimizer,
            scheduler = scheduler,
            device    = device,
            log_dir   = str(log_dir),
            ckpt_dir  = str(ckpt_dir),
            grad_clip = grad_clip,
            use_amp   = use_amp,
        )

        trainer.set_loss(
            box_loss_type   = box_loss_type,
            box_loss_weight = box_loss_weight,
        )

        trainer.train(
            train_loader = train_loader,
            val_loader   = val_loader,
            num_epochs   = epochs,
            val_every    = val_every,
            early_stop   = early_stop,
            mlflow_run   = run,
        )

        mlflow.log_metric("best_map", trainer.best_map)

    print(f"\n{'=' * 55}")
    print(f"  Training complete")
    print(f"  Run name  : {run_name}")
    print(f"  Best mAP  : {trainer.best_map:.4f}")
    print(f"  Checkpoint: experiments/checkpoints/{run_name}/detection_best.pth")
    print(f"\n  Monitoring:")
    print(f"  TensorBoard : tensorboard --logdir experiments/logs")
    print(f"  MLflow UI   : mlflow ui --port 5000 --backend-store-uri experiments/mlruns")
    print(f"{'=' * 55}\n")


if __name__ == "__main__":
    main()