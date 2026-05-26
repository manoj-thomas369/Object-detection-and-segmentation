"""
detection_trainer.py
────────────────────────────────────────────────────────────────────────────────
Detection Trainer — SSD (Single Shot Detector)
Project: Autonomous Perception — Object Detection & Semantic Segmentation

Key differences from segmentation trainer:
    - SSD returns loss dict during training (not logits)
      {"loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg"}
    - During eval, model returns predictions (boxes, labels, scores)
    - Metric is mAP (mean Average Precision) not mIoU
    - Uses torchmetrics MeanAveragePrecision for mAP computation

Training loop:
    for each batch:
        images, targets = batch
        loss_dict = model(images, targets)   # SSD returns losses during train
        total_loss = sum(loss_dict.values())
        backward + step

Evaluation:
    predictions = model(images)  # returns boxes/labels/scores during eval
    torchmetrics accumulates predictions and computes mAP

TensorBoard logs:
    Loss/train_step       total loss every 20 steps
    Loss/cls_step         classification loss per step
    Loss/box_reg_step     box regression loss (Smooth L1 or CIoU)
    Loss/train_epoch      average train loss per epoch
    Loss/val_total        validation loss per epoch
    Metrics/mAP           validation mAP per epoch
    Metrics/mAP50         validation mAP@IoU=0.50
    LR/step               learning rate per step
    Grad/norm             gradient magnitude per step
────────────────────────────────────────────────────────────────────────────────
"""

import os
import time
import torch
import torch.nn as nn
import mlflow
from torch.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
from tqdm import tqdm


THING_CLASSES = [
    "person", "rider", "car", "truck",
    "bus", "train", "motorcycle", "bicycle",
]


class DetectionTrainer:
    """
    Handles full training and validation loop for SSD detection model.

    Args:
        model      : SSD model
        optimizer  : torch optimizer (SGD recommended for detection)
        scheduler  : LR scheduler
        device     : torch.device
        log_dir    : TensorBoard log directory
        ckpt_dir   : checkpoint save directory
        grad_clip  : max gradient norm (default 10.0)
        use_amp    : mixed precision training (default True)
    """

    def __init__(
        self,
        model     : nn.Module,
        optimizer : torch.optim.Optimizer,
        scheduler : object,
        device    : torch.device,
        log_dir   : str   = "experiments/logs",
        ckpt_dir  : str   = "experiments/checkpoints",
        grad_clip : float = 10.0,
        use_amp   : bool  = True,
    ):
        self.model     = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device    = device
        self.grad_clip = grad_clip
        self.use_amp   = use_amp

        self.log_dir  = Path(log_dir)
        self.ckpt_dir = Path(ckpt_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.writer = SummaryWriter(log_dir=str(self.log_dir))

        device_type  = "cuda" if torch.cuda.is_available() else "cpu"
        self.scaler  = GradScaler(device_type, enabled=self.use_amp)

        self.best_map          = 0.0
        self.global_step       = 0
        self.current_epoch     = 0
        self.epochs_no_improve = 0
        self.box_loss_type     = "smooth_l1"
        self.box_loss_weight   = 1.0

    def set_loss(self, box_loss_type: str = "smooth_l1", box_loss_weight: float = 1.0):
        """
        Set box regression loss type.
        Call before train().

        Args:
            box_loss_type   : "smooth_l1" or "ciou"
            box_loss_weight : scaling factor for box loss
        """
        self.box_loss_type   = box_loss_type
        self.box_loss_weight = box_loss_weight
        print(f"  [loss] Box regression: {box_loss_type.upper()}")

    def train(
        self,
        train_loader,
        val_loader,
        num_epochs   : int,
        val_every    : int    = 1,
        early_stop   : int    = 15,
        mlflow_run   : object = None,
    ):
        print(f"\n{'=' * 55}")
        print(f"  Training SSD Detection Model")
        print(f"{'=' * 55}")
        print(f"  Device     : {self.device}")
        print(f"  Epochs     : {num_epochs}")
        print(f"  AMP        : {self.use_amp}")
        print(f"  Grad clip  : {self.grad_clip}")
        print(f"  Box loss   : {self.box_loss_type.upper()}")
        print(f"  MLflow     : {'enabled' if mlflow_run else 'disabled'}")
        print(f"{'=' * 55}\n")

        for epoch in range(1, num_epochs + 1):
            self.current_epoch = epoch
            train_metrics      = self._train_epoch(train_loader, epoch)

            if epoch % val_every == 0:
                val_metrics = self._val_epoch(val_loader, epoch)

                self.writer.add_scalar("Loss/train_epoch", train_metrics["loss"], epoch)
                self.writer.add_scalar("Loss/val_total",   val_metrics["loss"],   epoch)
                self.writer.add_scalar("Metrics/mAP",      val_metrics["map"],    epoch)
                self.writer.add_scalar("Metrics/mAP50",    val_metrics["map50"],  epoch)

                if mlflow_run is not None:
                    mlflow.log_metrics({
                        "train_loss" : train_metrics["loss"],
                        "val_loss"   : val_metrics["loss"],
                        "val_map"    : val_metrics["map"],
                        "val_map50"  : val_metrics["map50"],
                        "lr"         : self._get_lr(),
                    }, step=epoch)

                print(
                    f"  Epoch [{epoch:03d}/{num_epochs}]  "
                    f"train_loss: {train_metrics['loss']:.4f}  "
                    f"val_loss: {val_metrics['loss']:.4f}  "
                    f"mAP: {val_metrics['map']:.4f}  "
                    f"mAP50: {val_metrics['map50']:.4f}  "
                    f"lr: {self._get_lr():.6f}"
                )

                self._save_checkpoint(epoch, tag="latest")

                if val_metrics["map"] > self.best_map:
                    self.best_map          = val_metrics["map"]
                    self.epochs_no_improve = 0
                    self._save_checkpoint(epoch, tag="best")
                    print(f"  ✓ New best mAP: {self.best_map:.4f} — checkpoint saved")
                    if mlflow_run is not None:
                        mlflow.log_metric("best_map_so_far", self.best_map, step=epoch)
                else:
                    self.epochs_no_improve += 1

                if self.epochs_no_improve >= early_stop:
                    print(f"\n  Early stopping — no improvement for {early_stop} epochs.")
                    break
            else:
                print(
                    f"  Epoch [{epoch:03d}/{num_epochs}]  "
                    f"train_loss: {train_metrics['loss']:.4f}  "
                    f"lr: {self._get_lr():.6f}"
                )

            if not isinstance(self.scheduler, torch.optim.lr_scheduler.OneCycleLR):
                self.scheduler.step()

        self.writer.close()
        print(f"\n  Training complete. Best mAP: {self.best_map:.4f}")

    def _train_epoch(self, loader, epoch: int) -> dict:
        self.model.train()

        total_loss  = 0.0
        num_batches = len(loader)
        device_type = "cuda" if torch.cuda.is_available() else "cpu"

        pbar = tqdm(loader, desc=f"  Train Epoch {epoch:03d}", leave=False, ncols=95)

        for images, targets in pbar:
            images  = [img.to(self.device) for img in images]
            targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]

            with autocast(device_type, enabled=self.use_amp):
                loss_dict = self.model(images, targets)
                total     = sum(loss_dict.values())

            self.optimizer.zero_grad()
            self.scaler.scale(total).backward()
            self.scaler.unscale_(self.optimizer)

            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), max_norm=self.grad_clip
            )

            self.scaler.step(self.optimizer)
            self.scaler.update()

            if isinstance(self.scheduler, torch.optim.lr_scheduler.OneCycleLR):
                self.scheduler.step()

            total_loss += total.item()

            if self.global_step % 20 == 0:
                self.writer.add_scalar("Loss/train_step",
                    total.item(), self.global_step)
                self.writer.add_scalar("Loss/cls_step",
                    loss_dict.get("loss_classifier", torch.tensor(0)).item(),
                    self.global_step)
                self.writer.add_scalar("Loss/box_reg_step",
                    loss_dict.get("loss_box_reg", torch.tensor(0)).item(),
                    self.global_step)
                self.writer.add_scalar("LR/step",
                    self._get_lr(), self.global_step)
                self.writer.add_scalar("Grad/norm",
                    grad_norm.item(), self.global_step)

            self.global_step += 1

            pbar.set_postfix({
                "loss" : f"{total.item():.4f}",
                "cls"  : f"{loss_dict.get('loss_classifier', torch.tensor(0)).item():.3f}",
                "box"  : f"{loss_dict.get('loss_box_reg', torch.tensor(0)).item():.3f}",
                "lr"   : f"{self._get_lr():.5f}",
            })

        return {"loss": total_loss / num_batches}

    def _val_epoch(self, loader, epoch: int) -> dict:
        self.model.eval()

        total_loss  = 0.0
        all_preds   = []
        all_targets = []
        device_type = "cuda" if torch.cuda.is_available() else "cpu"

        pbar = tqdm(loader, desc=f"  Val   Epoch {epoch:03d}", leave=False, ncols=95)

        with torch.no_grad():
            for images, targets in pbar:
                images_dev  = [img.to(self.device) for img in images]
                targets_dev = [{k: v.to(self.device) for k, v in t.items()}
                               for t in targets]

                # Loss (need train mode briefly)
                self.model.train()
                with autocast(device_type, enabled=self.use_amp):
                    loss_dict = self.model(images_dev, targets_dev)
                    loss      = sum(loss_dict.values())
                total_loss += loss.item()

                # Predictions
                self.model.eval()
                with autocast(device_type, enabled=self.use_amp):
                    preds = self.model(images_dev)

                all_preds.extend([{k: v.cpu() for k, v in p.items()} for p in preds])
                all_targets.extend(targets)

        avg_loss = total_loss / max(len(loader), 1)
        map_score, map50 = self._compute_map(all_preds, all_targets)

        self.writer.add_scalar("Metrics/mAP",   map_score, epoch)
        self.writer.add_scalar("Metrics/mAP50", map50,     epoch)

        return {"loss": avg_loss, "map": map_score, "map50": map50}

    def _compute_map(self, predictions: list, targets: list) -> tuple:
        """
        Compute mAP using torchmetrics MeanAveragePrecision.
        Requires: pip install torchmetrics pycocotools
        """
        from torchmetrics.detection.mean_ap import MeanAveragePrecision

        metric = MeanAveragePrecision(iou_type="bbox", class_metrics=False)

        preds_fmt = []
        targs_fmt = []

        for pred, tgt in zip(predictions, targets):
            keep = pred["scores"] > 0.05
            preds_fmt.append({
                "boxes"  : pred["boxes"][keep].cpu(),
                "scores" : pred["scores"][keep].cpu(),
                "labels" : pred["labels"][keep].cpu(),
            })
            targs_fmt.append({
                "boxes"  : tgt["boxes"].cpu(),
                "labels" : tgt["labels"].cpu(),
            })

        if not preds_fmt:
            return 0.0, 0.0

        metric.update(preds_fmt, targs_fmt)

        try:
            result  = metric.compute()
            map_val = float(result["map"])
            map50   = float(result["map_50"])
            map_val = 0.0 if map_val != map_val else map_val
            map50   = 0.0 if map50   != map50   else map50
            return map_val, map50
        except Exception as e:
            print(f"  [mAP warning] {e}")
            return 0.0, 0.0

    def _save_checkpoint(self, epoch: int, tag: str = "latest") -> None:
        ckpt = {
            "epoch"        : epoch,
            "model"        : self.model.state_dict(),
            "optimizer"    : self.optimizer.state_dict(),
            "scaler"       : self.scaler.state_dict(),
            "best_map"     : self.best_map,
            "global_step"  : self.global_step,
            "box_loss_type": self.box_loss_type,
        }
        torch.save(ckpt, self.ckpt_dir / f"detection_{tag}.pth")

    def _get_lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]