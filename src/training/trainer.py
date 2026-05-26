"""
trainer.py
────────────────────────────────────────────────────────────────────────────────
Segmentation Trainer
Project: Autonomous Perception — Object Detection & Semantic Segmentation

Key features:
    - Mixed Precision Training (AMP / FP16)
    - Gradient Clipping (max_norm=35)
    - TensorBoard — live loss curves, LR, gradients, per-class IoU per step
    - MLflow — epoch-level metrics for experiment comparison table
    - Checkpointing — best + latest saved per run
    - Early Stopping

TensorBoard vs MLflow:
    TensorBoard : every 20 steps — all loss components, LR, grad norm, IoU
                  Use for: watching training live, spotting overfitting early
    MLflow      : every epoch — val_miou, val_loss, train_loss, per-class IoU
                  Use for: comparing all 7 experiments side by side

Training loop per epoch:
    for each batch:
        1. Move to device
        2. Forward pass with autocast
        3. criterion → (total, primary, dice, aux)
        4. Scale + backward
        5. Unscale, clip grad norm
        6. Optimizer step
        7. Log step metrics to TensorBoard
    After epoch:
        8. Validate
        9. Log epoch metrics to TensorBoard + MLflow
        10. Step LR scheduler
        11. Save checkpoint
────────────────────────────────────────────────────────────────────────────────
"""

import os
import torch
import torch.nn as nn
import mlflow
from torch.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
from tqdm import tqdm


CLASS_NAMES = [
    "road", "sidewalk", "building", "wall", "fence", "pole",
    "traffic_light", "traffic_sign", "vegetation", "terrain",
    "sky", "person", "rider", "car", "truck", "bus",
    "train", "motorcycle", "bicycle",
]


class Trainer:
    """
    Handles the full training and validation loop for segmentation.

    Args:
        model      : DeepLabV3+ model (backbone + head)
        optimizer  : torch optimizer
        criterion  : SegmentationLoss — returns (total, primary, dice, aux)
        scheduler  : LR scheduler
        device     : torch.device
        log_dir    : TensorBoard log directory
        ckpt_dir   : checkpoint save directory
        grad_clip  : max gradient norm (default 35.0)
        use_amp    : mixed precision training (default True)
    """

    def __init__(
        self,
        model     : nn.Module,
        optimizer : torch.optim.Optimizer,
        criterion : nn.Module,
        scheduler : object,
        device    : torch.device,
        log_dir   : str   = "experiments/logs",
        ckpt_dir  : str   = "experiments/checkpoints",
        grad_clip : float = 35.0,
        use_amp   : bool  = True,
    ):
        self.model     = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.scheduler = scheduler
        self.device    = device
        self.grad_clip = grad_clip
        self.use_amp   = use_amp

        self.log_dir  = Path(log_dir)
        self.ckpt_dir = Path(ckpt_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.writer = SummaryWriter(log_dir=str(self.log_dir))

        self.scaler = GradScaler(
            "cpu" if not torch.cuda.is_available() else "cuda",
            enabled = self.use_amp,
        )

        self.best_miou         = 0.0
        self.global_step       = 0
        self.current_epoch     = 0
        self.epochs_no_improve = 0

    def train(
        self,
        train_loader : torch.utils.data.DataLoader,
        val_loader   : torch.utils.data.DataLoader,
        num_epochs   : int,
        val_every    : int    = 1,
        early_stop   : int    = 15,
        mlflow_run   : object = None,
    ) -> None:
        """
        Full training loop.

        Args:
            train_loader : training DataLoader
            val_loader   : validation DataLoader
            num_epochs   : total epochs
            val_every    : validate every N epochs
            early_stop   : stop after N epochs with no mIoU improvement
            mlflow_run   : mlflow.active_run() — None disables MLflow logging
        """
        print(f"\n{'═' * 55}")
        print(f"  Training DeepLabV3+ Segmentation Model")
        print(f"{'═' * 55}")
        print(f"  Device    : {self.device}")
        print(f"  Epochs    : {num_epochs}")
        print(f"  AMP       : {self.use_amp}")
        print(f"  Grad clip : {self.grad_clip}")
        print(f"  Log dir   : {self.log_dir}")
        print(f"  Ckpt dir  : {self.ckpt_dir}")
        print(f"  MLflow    : {'enabled' if mlflow_run else 'disabled'}")
        print(f"{'═' * 55}\n")

        for epoch in range(1, num_epochs + 1):
            self.current_epoch = epoch

            train_metrics = self._train_epoch(train_loader, epoch)

            if epoch % val_every == 0:
                val_metrics = self._val_epoch(val_loader, epoch)

                # TensorBoard — epoch level
                self.writer.add_scalar("Loss/val",         val_metrics["loss"], epoch)
                self.writer.add_scalar("Loss/train_epoch", train_metrics["loss"], epoch)
                self.writer.add_scalar("Metrics/mIoU",     val_metrics["miou"], epoch)

                # MLflow — epoch level (for comparison table across experiments)
                if mlflow_run is not None:
                    mlflow.log_metrics({
                        "train_loss" : train_metrics["loss"],
                        "val_loss"   : val_metrics["loss"],
                        "val_miou"   : val_metrics["miou"],
                        "lr"         : self._get_lr(),
                    }, step=epoch)

                    # Per-class IoU in MLflow — visible in comparison table
                    iou_dict = {
                        f"iou_{CLASS_NAMES[i]}": val_metrics["iou_per_class"][i].item()
                        for i in range(19)
                    }
                    mlflow.log_metrics(iou_dict, step=epoch)

                print(
                    f"  Epoch [{epoch:03d}/{num_epochs}] "
                    f"train_loss: {train_metrics['loss']:.4f}  "
                    f"val_loss: {val_metrics['loss']:.4f}  "
                    f"val_mIoU: {val_metrics['miou']:.4f}  "
                    f"lr: {self._get_lr():.6f}"
                )

                self._save_checkpoint(epoch, tag="latest")

                if val_metrics["miou"] > self.best_miou:
                    self.best_miou         = val_metrics["miou"]
                    self.epochs_no_improve = 0
                    self._save_checkpoint(epoch, tag="best")
                    print(f"  ✓ New best mIoU: {self.best_miou:.4f} — checkpoint saved")
                    if mlflow_run is not None:
                        mlflow.log_metric("best_miou_so_far",
                                          self.best_miou, step=epoch)
                else:
                    self.epochs_no_improve += 1

                if self.epochs_no_improve >= early_stop:
                    print(f"\n  Early stopping — no improvement for {early_stop} epochs.")
                    break

            else:
                print(
                    f"  Epoch [{epoch:03d}/{num_epochs}] "
                    f"train_loss: {train_metrics['loss']:.4f}  "
                    f"lr: {self._get_lr():.6f}"
                )

            self.scheduler.step()

        self.writer.close()
        print(f"\n  Training complete. Best mIoU: {self.best_miou:.4f}")

    def _train_epoch(
        self,
        loader : torch.utils.data.DataLoader,
        epoch  : int,
    ) -> dict:
        """Train for one epoch. Returns dict with average loss."""
        self.model.train()

        total_loss  = 0.0
        num_batches = len(loader)
        pbar        = tqdm(loader, desc=f"  Train Epoch {epoch}", leave=False, ncols=90)

        for batch_idx, (images, masks) in enumerate(pbar):
            images = images.to(self.device, non_blocking=True)
            masks  = masks.to(self.device,  non_blocking=True)
            H, W   = images.shape[-2:]

            # Forward — criterion returns 4 values now
            with autocast("cpu" if not torch.cuda.is_available() else "cuda",
                          enabled=self.use_amp):
                main_out, aux_out         = self.model(images, target_size=(H, W))
                total, primary, dice, aux = self.criterion(main_out, aux_out, masks)

            self.optimizer.zero_grad()
            self.scaler.scale(total).backward()
            self.scaler.unscale_(self.optimizer)

            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), max_norm=self.grad_clip
            )

            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += total.item()

            # TensorBoard — step level (every 20 steps)
            # All 4 loss components logged separately — see which drives total
            if self.global_step % 20 == 0:
                self.writer.add_scalar("Loss/train_step",   total.item(),     self.global_step)
                self.writer.add_scalar("Loss/primary_step", primary.item(),   self.global_step)
                self.writer.add_scalar("Loss/dice_step",    dice.item(),      self.global_step)
                self.writer.add_scalar("Loss/aux_step",     aux.item(),       self.global_step)
                self.writer.add_scalar("LR/step",           self._get_lr(),   self.global_step)
                self.writer.add_scalar("Grad/norm",         grad_norm.item(), self.global_step)

            self.global_step += 1

            pbar.set_postfix({
                "loss"    : f"{total.item():.4f}",
                "primary" : f"{primary.item():.4f}",
                "lr"      : f"{self._get_lr():.6f}",
            })

        avg_loss = total_loss / num_batches
        self.writer.add_scalar("Loss/train_epoch", avg_loss, epoch)
        return {"loss": avg_loss}

    def _val_epoch(
        self,
        loader : torch.utils.data.DataLoader,
        epoch  : int,
    ) -> dict:
        """
        Validate for one epoch.
        Accumulates intersection and union across full val set for mIoU.
        Returns dict with loss, miou, iou_per_class.
        """
        self.model.eval()

        total_loss   = 0.0
        num_classes  = 19
        ignore_index = 255
        intersection = torch.zeros(num_classes)
        union        = torch.zeros(num_classes)

        pbar = tqdm(loader, desc=f"  Val   Epoch {epoch}", leave=False, ncols=90)

        with torch.no_grad():
            for images, masks in pbar:
                images = images.to(self.device, non_blocking=True)
                masks  = masks.to(self.device,  non_blocking=True)
                H, W   = images.shape[-2:]

                with autocast("cpu" if not torch.cuda.is_available() else "cuda",
                              enabled=self.use_amp):
                    main_out, aux_out      = self.model(images, target_size=(H, W))
                    total, _, _, _         = self.criterion(main_out, aux_out, masks)

                total_loss += total.item()
                preds = main_out.argmax(dim=1)

                for c in range(num_classes):
                    valid = masks != ignore_index
                    intersection[c] += ((preds == c) & (masks == c) & valid).sum().cpu()
                    union[c]        += (((preds == c) | (masks == c)) & valid).sum().cpu()

        iou_per_class = intersection / (union + 1e-6)
        miou          = iou_per_class.mean().item()
        avg_loss      = total_loss / len(loader)

        # TensorBoard — per-class IoU
        for i, name in enumerate(CLASS_NAMES):
            self.writer.add_scalar(f"IoU/{name}", iou_per_class[i].item(), epoch)

        return {"loss": avg_loss, "miou": miou, "iou_per_class": iou_per_class}

    def _save_checkpoint(self, epoch: int, tag: str = "latest") -> None:
        ckpt = {
            "epoch"       : epoch,
            "model"       : self.model.state_dict(),
            "optimizer"   : self.optimizer.state_dict(),
            "scaler"      : self.scaler.state_dict(),
            "best_miou"   : self.best_miou,
            "global_step" : self.global_step,
        }
        torch.save(ckpt, self.ckpt_dir / f"segmentation_{tag}.pth")

    def _get_lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]


# ─────────────────────────────────────────────────────────────────────────────
# Verification — python src/training/trainer.py
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))

    from src.models.backbone          import ResNet18Backbone
    from src.models.segmentation_head import DeepLabV3PlusHead
    from src.losses.losses            import SegmentationLoss

    print("\nVerifying Trainer (1 batch)...\n")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}\n")

    class SegModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = ResNet18Backbone(pretrained=False, output_stride=16)
            self.head     = DeepLabV3PlusHead(
                high_level_channels=512, low_level_channels=64, num_classes=19
            )
        def forward(self, x, target_size):
            return self.head(self.backbone(x), input_size=target_size), None

    model     = SegModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    criterion = SegmentationLoss(num_classes=19, use_dice=False)
    scheduler = torch.optim.lr_scheduler.PolynomialLR(optimizer, total_iters=10, power=0.9)

    trainer = Trainer(
        model=model, optimizer=optimizer, criterion=criterion,
        scheduler=scheduler, device=device,
        log_dir="experiments/logs/verify",
        ckpt_dir="experiments/checkpoints/verify",
        use_amp=False,
    )

    images  = torch.randn(2, 3, 256, 256).to(device)
    masks   = torch.randint(0, 19, (2, 256, 256)).to(device)
    metrics = trainer._train_epoch([(images, masks)], epoch=1)
    print(f"\n  train loss : {metrics['loss']:.4f}")
    print(f"  global step: {trainer.global_step}")
    print("\n  Trainer verification complete.")