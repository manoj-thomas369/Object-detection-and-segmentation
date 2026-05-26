"""
evaluate.py
────────────────────────────────────────────────────────────────────────────────
Evaluation Entry Point — Segmentation on Test Set
Project: Autonomous Perception — Object Detection & Semantic Segmentation

What this does:
    Loads a trained checkpoint and evaluates it on the held-out test set.
    Computes and reports:
        - mIoU (mean across all 19 classes)
        - Per-class IoU for all 19 classes
        - Pixel accuracy
        - Per-class pixel accuracy
        - Confusion matrix
        - Saves a visual prediction grid (16 samples: image | gt | pred)

    Results are saved to:
        experiments/results/{run_name}/
            metrics.json          — full metrics dict
            per_class_iou.csv     — per-class IoU table
            confusion_matrix.png  — normalised confusion matrix
            predictions.png       — visual grid of predictions

Usage:
    # Evaluate best checkpoint from exp01
    python scripts/evaluate.py --config configs/segmentation.yaml

    # Evaluate a specific checkpoint
    python scripts/evaluate.py --config configs/segmentation.yaml \
        --checkpoint experiments/checkpoints/exp01/segmentation_best.pth

    # Evaluate all experiments and compare
    python scripts/evaluate.py --config configs/exp02_dice.yaml
────────────────────────────────────────────────────────────────────────────────
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import yaml
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.datasets.cityscapes_dataset import get_dataloaders
from src.models.backbone             import get_backbone
from src.models.segmentation_head    import DeepLabV3PlusHead


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
CLASS_NAMES = [
    "road", "sidewalk", "building", "wall", "fence", "pole",
    "traffic_light", "traffic_sign", "vegetation", "terrain",
    "sky", "person", "rider", "car", "truck", "bus",
    "train", "motorcycle", "bicycle",
]

CITYSCAPES_COLORS = [
    (128, 64,  128), (244, 35,  232), (70,  70,  70),  (102, 102, 156),
    (190, 153, 153), (153, 153, 153), (250, 170, 30),   (220, 220, 0),
    (107, 142, 35),  (152, 251, 152), (70,  130, 180),  (220, 20,  60),
    (255, 0,   0),   (0,   0,   142), (0,   0,   70),   (0,   60,  100),
    (0,   80,  100), (0,   0,   230), (119, 11,  32),
]

NUM_CLASSES  = 19
IGNORE_INDEX = 255


# ─────────────────────────────────────────────────────────────────────────────
# Model (same as train.py)
# ─────────────────────────────────────────────────────────────────────────────
class DeepLabV3Plus(nn.Module):
    def __init__(self, backbone_name="resnet18", num_classes=19,
                 pretrained=False, output_stride=16):
        super().__init__()
        self.backbone = get_backbone(
            name          = backbone_name,
            pretrained    = pretrained,
            output_stride = output_stride,
        )
        self.head = DeepLabV3PlusHead(
            high_level_channels = self.backbone.high_level_channels,
            low_level_channels  = self.backbone.low_level_channels,
            num_classes         = num_classes,
        )

    def forward(self, x, target_size):
        features = self.backbone(x)
        return self.head(features, input_size=target_size), None


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────
class SegmentationMetrics:
    """
    Accumulates predictions and computes segmentation metrics.

    Accumulated across the full dataset (not per-batch) for accurate IoU.
    Per-batch IoU is biased — small batches with no pixels of a class
    would give IoU=0 which pulls down the average incorrectly.
    """

    def __init__(self, num_classes: int = 19, ignore_index: int = 255):
        self.num_classes  = num_classes
        self.ignore_index = ignore_index
        self.reset()

    def reset(self):
        self.intersection   = torch.zeros(self.num_classes)
        self.union          = torch.zeros(self.num_classes)
        self.tp             = torch.zeros(self.num_classes)
        self.gt_count       = torch.zeros(self.num_classes)
        self.pred_count     = torch.zeros(self.num_classes)
        self.confusion      = torch.zeros(self.num_classes, self.num_classes)
        self.total_pixels   = 0
        self.correct_pixels = 0

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        """
        Args:
            preds   : (B, H, W) int64 — predicted class indices
            targets : (B, H, W) int64 — ground-truth class indices
        """
        valid = targets != self.ignore_index
        preds_valid   = preds[valid]
        targets_valid = targets[valid]

        # Pixel accuracy
        self.total_pixels   += valid.sum().item()
        self.correct_pixels += (preds_valid == targets_valid).sum().item()

        # Per-class IoU
        for c in range(self.num_classes):
            pred_c   = preds_valid   == c
            target_c = targets_valid == c
            self.intersection[c] += (pred_c & target_c).sum().item()
            self.union[c]        += (pred_c | target_c).sum().item()
            self.gt_count[c]     += target_c.sum().item()
            self.pred_count[c]   += pred_c.sum().item()

        # Confusion matrix -- vectorised (np.add.at instead of pixel loop)
        gt_np   = targets_valid.cpu().numpy().astype(np.int64)
        pred_np = preds_valid.cpu().numpy().astype(np.int64)
        conf_np = self.confusion.numpy()
        np.add.at(conf_np, (gt_np, pred_np), 1)

    def compute(self) -> dict:
        """Compute all metrics and return as dict."""
        iou_per_class = self.intersection / (self.union + 1e-6)
        miou          = iou_per_class.mean().item()
        pixel_acc     = self.correct_pixels / (self.total_pixels + 1e-6)

        # Per-class pixel accuracy (recall per class)
        per_class_acc = self.intersection / (self.gt_count + 1e-6)

        # Mean pixel accuracy (average of per-class recall)
        mean_acc = per_class_acc.mean().item()

        return {
            "miou"            : round(miou, 4),
            "pixel_accuracy"  : round(pixel_acc, 4),
            "mean_class_acc"  : round(mean_acc, 4),
            "iou_per_class"   : {CLASS_NAMES[i]: round(iou_per_class[i].item(), 4)
                                 for i in range(self.num_classes)},
            "acc_per_class"   : {CLASS_NAMES[i]: round(per_class_acc[i].item(), 4)
                                 for i in range(self.num_classes)},
        }


# ─────────────────────────────────────────────────────────────────────────────
# Visualization helpers
# ─────────────────────────────────────────────────────────────────────────────
def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    """Convert class index mask to RGB color image."""
    h, w     = mask.shape
    rgb      = np.zeros((h, w, 3), dtype=np.uint8)
    for i, color in enumerate(CITYSCAPES_COLORS):
        rgb[mask == i] = color
    return rgb


def denormalize(img_tensor: torch.Tensor) -> np.ndarray:
    """
    Reverse ImageNet / dataset normalization for visualization.
    Uses dataset-specific stats from EDA.
    """
    mean = torch.tensor([0.3325, 0.3618, 0.3187]).view(3, 1, 1)
    std  = torch.tensor([0.1875, 0.1907, 0.1892]).view(3, 1, 1)
    img  = img_tensor.cpu() * std + mean
    img  = img.permute(1, 2, 0).numpy()
    return np.clip(img, 0, 1)


def save_prediction_grid(
    images    : list,
    gt_masks  : list,
    pred_masks: list,
    save_path : Path,
    n_samples : int = 8,
):
    """
    Save a grid of: original image | ground truth | prediction

    Shows n_samples rows, 3 columns each.
    """
    n = min(n_samples, len(images))
    fig, axes = plt.subplots(n, 3, figsize=(15, n * 3))
    if n == 1:
        axes = axes[np.newaxis, :]

    col_titles = ["Original Image", "Ground Truth", "Prediction"]
    for j, title in enumerate(col_titles):
        axes[0][j].set_title(title, fontsize=11, fontweight="bold")

    for i in range(n):
        axes[i][0].imshow(denormalize(images[i]))
        axes[i][1].imshow(mask_to_rgb(gt_masks[i].cpu().numpy()))
        axes[i][2].imshow(mask_to_rgb(pred_masks[i].cpu().numpy()))
        for j in range(3):
            axes[i][j].axis("off")

    # Color legend
    legend_patches = [
        mpatches.Patch(color=[c/255 for c in CITYSCAPES_COLORS[i]],
                       label=CLASS_NAMES[i])
        for i in range(NUM_CLASSES)
    ]
    fig.legend(handles=legend_patches, loc="lower center", ncol=10,
               fontsize=7, bbox_to_anchor=(0.5, -0.02))

    plt.suptitle("Segmentation Predictions — Test Set", fontsize=13,
                 fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=120)
    plt.close()
    print(f"  Saved prediction grid → {save_path}")


def save_confusion_matrix(
    confusion : torch.Tensor,
    save_path : Path,
):
    """Save normalised confusion matrix heatmap."""
    # Normalise by ground-truth count per class
    cm = confusion.numpy()
    cm_norm = cm / (cm.sum(axis=1, keepdims=True) + 1e-6)

    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(CLASS_NAMES, fontsize=8)
    ax.set_xlabel("Predicted Class", fontsize=10)
    ax.set_ylabel("Ground Truth Class", fontsize=10)
    ax.set_title("Normalised Confusion Matrix — Test Set", fontsize=12,
                 fontweight="bold")

    # Annotate cells with values (only if > 0.1 to keep readable)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if cm_norm[i, j] > 0.1:
                ax.text(j, i, f"{cm_norm[i,j]:.2f}", ha="center",
                        va="center", fontsize=6,
                        color="white" if cm_norm[i, j] > 0.5 else "black")

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=120)
    plt.close()
    print(f"  Saved confusion matrix → {save_path}")


def save_iou_bar_chart(
    iou_per_class : dict,
    run_name      : str,
    save_path     : Path,
):
    """Bar chart of per-class IoU sorted by value."""
    names  = list(iou_per_class.keys())
    values = list(iou_per_class.values())
    colors = [[c/255 for c in CITYSCAPES_COLORS[i]] for i in range(len(names))]

    # Sort by IoU descending
    sorted_idx = sorted(range(len(values)), key=lambda i: -values[i])
    names_s    = [names[i] for i in sorted_idx]
    values_s   = [values[i] for i in sorted_idx]
    colors_s   = [colors[i] for i in sorted_idx]

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.barh(names_s, values_s, color=colors_s, edgecolor="black",
                   linewidth=0.4)
    ax.axvline(x=sum(values)/len(values), color="red", linestyle="--",
               label=f"mIoU = {sum(values)/len(values):.3f}")
    ax.set_xlabel("IoU")
    ax.set_title(f"Per-Class IoU — {run_name}", fontsize=11, fontweight="bold")
    ax.set_xlim(0, 1)
    ax.legend()

    for bar, val in zip(bars, values_s):
        ax.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=120)
    plt.close()
    print(f"  Saved IoU bar chart → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate segmentation model on test set"
    )
    parser.add_argument(
        "--config",
        type    = str,
        default = str(PROJECT_ROOT / "configs" / "segmentation.yaml"),
        help    = "Path to config YAML",
    )
    parser.add_argument(
        "--checkpoint",
        type    = str,
        default = None,
        help    = "Path to checkpoint .pth — defaults to best.pth for the run",
    )
    parser.add_argument(
        "--split",
        type    = str,
        default = "test",
        choices = ["test", "val"],
        help    = "Which split to evaluate on (default: test)",
    )
    parser.add_argument(
        "--save_predictions",
        action  = "store_true",
        default = True,
        help    = "Save prediction visualization grid",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    run_name = config["run_name"]
    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Results directory ─────────────────────────────────────────────────────
    results_dir = PROJECT_ROOT / "experiments" / "results" / run_name
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'═' * 55}")
    print(f"  Segmentation Evaluation")
    print(f"{'═' * 55}")
    print(f"  Config   : {args.config}")
    print(f"  Run name : {run_name}")
    print(f"  Split    : {args.split}")
    print(f"  Device   : {device}")

    # ── Checkpoint ────────────────────────────────────────────────────────────
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
    else:
        ckpt_path = (PROJECT_ROOT / "experiments" / "checkpoints"
                     / run_name / "segmentation_best.pth")

    if not ckpt_path.exists():
        # Fall back to latest if best doesn't exist
        ckpt_path = (PROJECT_ROOT / "experiments" / "checkpoints"
                     / run_name / "segmentation_latest.pth")

    if not ckpt_path.exists():
        print(f"\n  [ERROR] No checkpoint found at {ckpt_path}")
        print(f"  Run training first: python scripts/train.py --config {args.config}")
        sys.exit(1)

    print(f"  Checkpoint: {ckpt_path.name}")

    # ── Model ─────────────────────────────────────────────────────────────────
    print("\nLoading model...")
    backbone_name = config["model"].get("backbone", "resnet18")
    model = DeepLabV3Plus(
        backbone_name = backbone_name,
        num_classes   = config["model"]["num_classes"],
        pretrained    = False,   # loading from checkpoint — no need for ImageNet
        output_stride = config["model"].get("output_stride", 16),
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    best_miou_train = ckpt.get("best_miou", "unknown")
    print(f"  Backbone       : {backbone_name}")
    print(f"  Best train mIoU: {best_miou_train}")

    # ── DataLoader ────────────────────────────────────────────────────────────
    print("\nBuilding dataloader...")
    train_loader, val_loader, test_loader = get_dataloaders(
        project_root = PROJECT_ROOT,
        batch_size   = config["training"]["batch_size"],
        img_size     = tuple(config["training"]["img_size"]),
        num_workers  = config["training"].get("num_workers", 0),
    )
    loader = test_loader if args.split == "test" else val_loader
    print(f"  {args.split} loader: {len(loader)} batches "
          f"({len(loader.dataset)} images)")

    # ── Evaluate ──────────────────────────────────────────────────────────────
    print(f"\nEvaluating on {args.split} set...")
    metrics     = SegmentationMetrics(NUM_CLASSES, IGNORE_INDEX)
    saved_imgs  = []
    saved_gt    = []
    saved_preds = []

    with torch.no_grad():
        pbar = tqdm(loader, desc=f"  Evaluating", ncols=90)
        for images, masks in pbar:
            images = images.to(device)
            masks  = masks.to(device)
            H, W   = images.shape[-2:]

            main_out, _ = model(images, target_size=(H, W))
            preds       = main_out.argmax(dim=1)   # (B, H, W)

            metrics.update(preds, masks)

            # Collect samples for visualization (first 8 batches only)
            if len(saved_imgs) < 8:
                saved_imgs.extend(list(images.cpu()))
                saved_gt.extend(list(masks.cpu()))
                saved_preds.extend(list(preds.cpu()))

    results = metrics.compute()

    # ── Print results ─────────────────────────────────────────────────────────
    print(f"\n{'═' * 55}")
    print(f"  Test Set Results — {run_name}")
    print(f"{'═' * 55}")
    print(f"  mIoU            : {results['miou']:.4f}")
    print(f"  Pixel Accuracy  : {results['pixel_accuracy']:.4f}")
    print(f"  Mean Class Acc  : {results['mean_class_acc']:.4f}")

    print(f"\n  Per-Class IoU:")
    print(f"  {'Class':<18} {'IoU':>8}  {'Acc':>8}")
    print(f"  {'─'*36}")

    for name in CLASS_NAMES:
        iou = results["iou_per_class"][name]
        acc = results["acc_per_class"][name]
        flag = " ← rare" if iou < 0.1 else ""
        print(f"  {name:<18} {iou:>8.4f}  {acc:>8.4f}{flag}")

    print(f"\n  Best train mIoU  : {best_miou_train}")
    print(f"  Test mIoU        : {results['miou']:.4f}")
    if isinstance(best_miou_train, float):
        gap = best_miou_train - results["miou"]
        print(f"  Val→Test gap     : {gap:+.4f}"
              f"{'  (expected — different city)' if abs(gap) < 0.1 else '  ← large gap'}")

    # ── Save results ──────────────────────────────────────────────────────────
    print(f"\nSaving results to {results_dir}...")

    # metrics.json
    results_with_meta = {
        "run_name"     : run_name,
        "split"        : args.split,
        "checkpoint"   : str(ckpt_path),
        "backbone"     : backbone_name,
        "best_train_miou": best_miou_train,
        **results,
    }
    with open(results_dir / "metrics.json", "w") as f:
        json.dump(results_with_meta, f, indent=2)
    print(f"  Saved → {results_dir / 'metrics.json'}")

    # per_class_iou.csv
    with open(results_dir / "per_class_iou.csv", "w") as f:
        f.write("class,iou,acc\n")
        for name in CLASS_NAMES:
            f.write(f"{name},{results['iou_per_class'][name]},"
                    f"{results['acc_per_class'][name]}\n")
    print(f"  Saved → {results_dir / 'per_class_iou.csv'}")

    # Confusion matrix
    save_confusion_matrix(
        metrics.confusion,
        results_dir / "confusion_matrix.png",
    )

    # IoU bar chart
    save_iou_bar_chart(
        results["iou_per_class"],
        run_name,
        results_dir / "iou_per_class.png",
    )

    # Prediction grid
    if args.save_predictions:
        save_prediction_grid(
            saved_imgs[:8],
            saved_gt[:8],
            saved_preds[:8],
            results_dir / "predictions.png",
            n_samples = 8,
        )

    print(f"\n{'═' * 55}")
    print(f"  Evaluation complete")
    print(f"  mIoU : {results['miou']:.4f}")
    print(f"  Results saved to: experiments/results/{run_name}/")
    print(f"{'═' * 55}\n")


if __name__ == "__main__":
    main()