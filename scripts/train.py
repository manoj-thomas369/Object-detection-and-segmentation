"""
train.py
────────────────────────────────────────────────────────────────────────────────
Main Training Entry Point — DeepLabV3+ Segmentation
Project: Autonomous Perception — Object Detection & Semantic Segmentation

What this file does:
  Wires together all components and starts training:
    1. Loads config from configs/segmentation.yaml
    2. Builds dataset and dataloaders
    3. Builds model (backbone + DeepLabV3+ head)
    4. Builds optimizer, scheduler, loss function
    5. Creates Trainer and starts training loop

  Tracking (both run simultaneously):
    TensorBoard — live loss curves, LR, gradients, per-class IoU per step
    MLflow      — experiment comparison table, hyperparameters, best mIoU

Usage:
  python scripts/train.py
  python scripts/train.py --config configs/exp02_dice.yaml
  python scripts/train.py --resume experiments/checkpoints/exp01/latest.pth

View results:
  tensorboard --logdir experiments/logs
  mlflow ui --port 5000
────────────────────────────────────────────────────────────────────────────────
"""

import os
import sys
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
import yaml
import mlflow
import mlflow.pytorch
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.datasets.cityscapes_dataset import get_dataloaders
from src.models.backbone             import get_backbone
from src.models.segmentation_head    import DeepLabV3PlusHead
from src.losses.losses               import SegmentationLoss, compute_class_weights
from src.training.trainer            import Trainer


# ─────────────────────────────────────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────────────────────────────────────
class DeepLabV3Plus(nn.Module):
    """
    Full segmentation model — backbone + DeepLabV3+ head.

    Backbone selected from config:
        resnet18     → 11M params, BasicBlock [2,2,2,2]
        resnet34     → 21M params, BasicBlock [3,4,6,3]
        mobilenet_v2 → 3.4M params, InvertedResidual

    All backbones expose .low_level_channels and .high_level_channels
    so the head auto-adapts — no hardcoded channel counts.
    """

    def __init__(
        self,
        backbone_name : str  = "resnet18",
        num_classes   : int  = 19,
        pretrained    : bool = True,
        output_stride : int  = 16,
        frozen_stages : int  = 1,
    ):
        super().__init__()
        self.backbone = get_backbone(
            name          = backbone_name,
            pretrained    = pretrained,
            frozen_stages = frozen_stages,
            output_stride = output_stride,
        )
        self.head = DeepLabV3PlusHead(
            high_level_channels = self.backbone.high_level_channels,
            low_level_channels  = self.backbone.low_level_channels,
            num_classes         = num_classes,
        )

    def forward(self, x: torch.Tensor, target_size: tuple) -> tuple:
        features = self.backbone(x)
        main_out = self.head(features, input_size=target_size)
        return main_out, None   # None = no auxiliary head in DeepLabV3+


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark     = False


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def build_optimizer(model: nn.Module, config: dict) -> torch.optim.Optimizer:
    """
    Separate LR groups:
        head     : full lr      (randomly initialised — needs to learn fast)
        backbone : lr × 0.1    (pretrained — preserve ImageNet features)
    """
    param_groups = [
        {
            "params" : [p for p in model.head.parameters()     if p.requires_grad],
            "lr"     : config["optimizer"]["lr"],
            "name"   : "head",
        },
        {
            "params" : [p for p in model.backbone.parameters() if p.requires_grad],
            "lr"     : config["optimizer"]["lr"] * 0.1,
            "name"   : "backbone",
        },
    ]
    name = config["optimizer"]["name"]
    if name == "AdamW":
        return torch.optim.AdamW(
            param_groups, weight_decay=config["optimizer"]["weight_decay"]
        )
    elif name == "SGD":
        return torch.optim.SGD(
            param_groups,
            momentum     = config["optimizer"].get("momentum", 0.9),
            weight_decay = config["optimizer"]["weight_decay"],
        )
    else:
        raise ValueError(f"Unknown optimizer: {name}")


def build_scheduler(optimizer: torch.optim.Optimizer, config: dict):
    name = config["scheduler"]["name"]
    if name == "PolynomialLR":
        return torch.optim.lr_scheduler.PolynomialLR(
            optimizer,
            total_iters = config["training"]["epochs"],
            power       = config["scheduler"].get("power", 0.9),
        )
    elif name == "StepLR":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size = config["scheduler"]["step_size"],
            gamma     = config["scheduler"].get("gamma", 0.1),
        )
    elif name == "CosineAnnealingLR":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config["training"]["epochs"]
        )
    else:
        raise ValueError(f"Unknown scheduler: {name}")


def build_loss_description(loss_cfg: dict) -> str:
    parts = []
    if loss_cfg.get("use_focal", False):
        parts.append(f"Focal(gamma={loss_cfg.get('focal_gamma', 2.0)})")
    else:
        parts.append("CE")
    if loss_cfg.get("use_dice", False):
        parts.append(f"Dice(w={loss_cfg.get('dice_weight', 0.5)})")
    if loss_cfg.get("label_smoothing", 0.0) > 0:
        parts.append(f"LabelSmooth({loss_cfg.get('label_smoothing')})")
    if loss_cfg.get("use_class_weights", False):
        parts.append("ClassWeights")
    return " + ".join(parts)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train DeepLabV3+ segmentation on Cityscapes"
    )
    parser.add_argument(
        "--config",
        type    = str,
        default = str(PROJECT_ROOT / "configs" / "segmentation.yaml"),
        help    = "Path to config YAML",
    )
    parser.add_argument(
        "--resume",
        type    = str,
        default = None,
        help    = "Path to checkpoint to resume from",
    )
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    args      = parse_args()
    config    = load_config(args.config)
    loss_cfg  = config.get("loss", {})
    loss_desc = build_loss_description(loss_cfg)

    set_seed(config.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Print summary ─────────────────────────────────────────────────────────
    print(f"\n{'═' * 55}")
    print(f"  DeepLabV3+ Segmentation — Training")
    print(f"{'═' * 55}")
    print(f"  Config        : {args.config}")
    print(f"  Run name      : {config['run_name']}")
    print(f"  Device        : {device}")
    print(f"  Backbone      : {config['model']['backbone']}")
    print(f"  Epochs        : {config['training']['epochs']}")
    print(f"  Batch size    : {config['training']['batch_size']}")
    print(f"  Image size    : {config['training']['img_size']}")
    print(f"  Optimizer     : {config['optimizer']['name']}")
    print(f"  LR (head)     : {config['optimizer']['lr']}")
    print(f"  LR (backbone) : {config['optimizer']['lr'] * 0.1}")
    print(f"  Scheduler     : {config['scheduler']['name']}")
    print(f"  Loss          : {loss_desc}")
    print(f"{'═' * 55}\n")

    # ── DataLoaders ───────────────────────────────────────────────────────────
    print("Building dataloaders...")
    train_loader, val_loader, test_loader = get_dataloaders(
        project_root = PROJECT_ROOT,
        batch_size   = config["training"]["batch_size"],
        img_size     = tuple(config["training"]["img_size"]),
        num_workers  = config["training"].get("num_workers", 0),
    )
    print(f"  train : {len(train_loader)} batches  ({len(train_loader.dataset)} images)")
    print(f"  val   : {len(val_loader)} batches  ({len(val_loader.dataset)} images)")
    print(f"  test  : {len(test_loader)} batches  ({len(test_loader.dataset)} images)\n")

    # ── Model ─────────────────────────────────────────────────────────────────
    backbone_name = config["model"].get("backbone", "resnet18")
    print(f"Building model ({backbone_name} + DeepLabV3+)...")
    model = DeepLabV3Plus(
        backbone_name = backbone_name,
        num_classes   = config["model"]["num_classes"],
        pretrained    = config["model"]["pretrained"],
        output_stride = config["model"].get("output_stride", 16),
    ).to(device)

    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total params     : {total_params:,}")
    print(f"  Trainable params : {trainable_params:,}\n")

    # ── Loss ──────────────────────────────────────────────────────────────────
    print("Building optimizer, scheduler, loss...")

    # Class weights — requires running EDA Cell 16 first, then:
    # python scripts/compute_class_weights.py
    class_weights = None
    if loss_cfg.get("use_class_weights", False):
        weights_path = PROJECT_ROOT / "experiments" / "class_weights.pt"
        if weights_path.exists():
            class_weights = torch.load(weights_path, map_location=device)
            print(f"  Class weights loaded — "
                  f"min={class_weights.min():.3f}  max={class_weights.max():.3f}")
        else:
            print(f"  [WARNING] use_class_weights=true but {weights_path} not found.")
            print(f"  Run EDA Cell 16 then scripts/compute_class_weights.py first.")

    criterion = SegmentationLoss(
        num_classes     = config["model"]["num_classes"],
        ignore_index    = 255,
        aux_weight      = 0.0,
        use_dice        = loss_cfg.get("use_dice",         False),
        dice_weight     = loss_cfg.get("dice_weight",      0.5),
        use_focal       = loss_cfg.get("use_focal",        False),
        focal_gamma     = loss_cfg.get("focal_gamma",      2.0),
        label_smoothing = loss_cfg.get("label_smoothing",  0.0),
        class_weights   = class_weights,
    )
    print(f"  Loss      : {loss_desc}")

    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    print("  Done\n")

    # ── Trainer ───────────────────────────────────────────────────────────────
    use_amp = config["training"].get("use_amp", True) and torch.cuda.is_available()

    trainer = Trainer(
        model     = model,
        optimizer = optimizer,
        criterion = criterion,
        scheduler = scheduler,
        device    = device,
        log_dir   = str(PROJECT_ROOT / "experiments" / "logs"        / config["run_name"]),
        ckpt_dir  = str(PROJECT_ROOT / "experiments" / "checkpoints" / config["run_name"]),
        grad_clip = config["training"].get("grad_clip", 35.0),
        use_amp   = use_amp,
    )

    # ── Resume ────────────────────────────────────────────────────────────────
    if args.resume:
        print(f"Resuming from: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        trainer.scaler.load_state_dict(ckpt["scaler"])
        trainer.best_miou   = ckpt.get("best_miou",   0.0)
        trainer.global_step = ckpt.get("global_step", 0)
        print(f"  Resumed at epoch {ckpt['epoch']}  "
              f"best_mIoU={ckpt['best_miou']:.4f}\n")

    # ── MLflow + Training ─────────────────────────────────────────────────────
    # MLflow tracks hyperparameters and final metrics — experiment comparison.
    # TensorBoard (inside Trainer) tracks live curves — training diagnostics.
    # Both run simultaneously, serving different purposes.

    mlflow.set_tracking_uri((PROJECT_ROOT / "experiments" / "mlruns").as_uri())
    mlflow.set_experiment("autonomous-perception-segmentation")

    with mlflow.start_run(run_name=config["run_name"]):

        # Log full config as params — every hyperparameter tracked
        mlflow.log_params({
            "backbone"       : config["model"]["backbone"],
            "num_classes"    : config["model"]["num_classes"],
            "pretrained"     : config["model"]["pretrained"],
            "output_stride"  : config["model"].get("output_stride", 16),
            "epochs"         : config["training"]["epochs"],
            "batch_size"     : config["training"]["batch_size"],
            "img_size"       : str(config["training"]["img_size"]),
            "use_amp"        : use_amp,
            "grad_clip"      : config["training"].get("grad_clip", 35.0),
            "optimizer"      : config["optimizer"]["name"],
            "lr"             : config["optimizer"]["lr"],
            "lr_backbone"    : config["optimizer"]["lr"] * 0.1,
            "weight_decay"   : config["optimizer"]["weight_decay"],
            "scheduler"      : config["scheduler"]["name"],
            "sched_power"    : config["scheduler"].get("power", 0.9),
            "loss"           : loss_desc,
            "use_focal"      : loss_cfg.get("use_focal",         False),
            "focal_gamma"    : loss_cfg.get("focal_gamma",       2.0),
            "use_dice"       : loss_cfg.get("use_dice",          False),
            "dice_weight"    : loss_cfg.get("dice_weight",       0.5),
            "label_smooth"   : loss_cfg.get("label_smoothing",   0.0),
            "class_weights"  : loss_cfg.get("use_class_weights", False),
            "total_params"   : total_params,
            "trainable_params": trainable_params,
        })

        # Log config YAML as artifact — full reproducibility
        mlflow.log_artifact(args.config, artifact_path="config")

        # Train — TensorBoard logging happens inside trainer each step/epoch
        #         MLflow metrics logged inside trainer via mlflow_run reference
        trainer.train(
            train_loader = train_loader,
            val_loader   = val_loader,
            num_epochs   = config["training"]["epochs"],
            val_every    = config["training"].get("val_every",  1),
            early_stop   = config["training"].get("early_stop", 15),
            mlflow_run   = mlflow.active_run(),
        )

        # Final summary metrics — visible in MLflow comparison table
        mlflow.log_metric("best_miou",    trainer.best_miou)
        mlflow.log_metric("total_epochs", trainer.current_epoch)

        # Log best checkpoint as artifact
        best_ckpt = (PROJECT_ROOT / "experiments" / "checkpoints"
                     / config["run_name"] / "best.pth")
        if best_ckpt.exists():
            mlflow.log_artifact(str(best_ckpt), artifact_path="checkpoints")

        print(f"\n{'═' * 55}")
        print(f"  Training complete")
        print(f"  Best val mIoU : {trainer.best_miou:.4f}")
        print(f"  Run name      : {config['run_name']}")
        print(f"  TensorBoard   : tensorboard --logdir experiments/logs")
        print(f"  MLflow UI     : mlflow ui --port 5000")
        print(f"{'═' * 55}\n")


if __name__ == "__main__":
    main()