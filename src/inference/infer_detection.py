"""
infer_detection.py
────────────────────────────────────────────────────────────────────────────────
Detection Inference Script — SSD
Project: Autonomous Perception — Object Detection & Semantic Segmentation

What this does:
    Runs SSD inference on images
    Draws predicted bounding boxes with class labels and confidence scores
    Saves visualizations to experiments/inference_detection/

Output per image:
    3-panel: Original | Predictions | Ground Truth (if available)
    Each box drawn with:
        - Class color (different color per class)
        - Class name label
        - Confidence score

Usage:
    # All val images
    python scripts/infer_detection.py --config configs/detection_exp01.yaml

    # Single image
    python scripts/infer_detection.py --config configs/detection_exp01.yaml \
        --image data/raw/cityscapes_full/leftImg8bit/val/frankfurt/frankfurt_000000_000294_leftImg8bit.png

    # Custom folder
    python scripts/infer_detection.py --config configs/detection_exp01.yaml \
        --folder data/raw/cityscapes_full/leftImg8bit/val/lindau/
────────────────────────────────────────────────────────────────────────────────
"""

import os
import sys
import json
import argparse
import time
import numpy as np
import cv2
import torch
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.datasets.detection_dataset import get_detection_dataloaders
from src.models.detection_model     import get_detection_model

THING_CLASSES = [
    "person", "rider", "car", "truck",
    "bus", "train", "motorcycle", "bicycle",
]

# Distinct color per class (RGB 0-1)
CLASS_COLORS = [
    (0.98, 0.40, 0.35),   # person     — red
    (0.99, 0.65, 0.10),   # rider      — orange
    (0.20, 0.63, 0.92),   # car        — blue
    (0.18, 0.80, 0.44),   # truck      — green
    (0.61, 0.35, 0.71),   # bus        — purple
    (0.99, 0.84, 0.10),   # train      — yellow
    (0.18, 0.80, 0.80),   # motorcycle — cyan
    (0.95, 0.46, 0.71),   # bicycle    — pink
]

CITYSCAPES_MEAN = np.array([0.3325, 0.3618, 0.3187])
CITYSCAPES_STD  = np.array([0.1875, 0.1907, 0.1892])


def parse_args():
    parser = argparse.ArgumentParser(description="SSD detection inference")
    parser.add_argument("--config",   type=str, required=True)
    parser.add_argument("--image",    type=str, default=None,
                        help="Path to single image")
    parser.add_argument("--folder",   type=str, default=None,
                        help="Path to folder of images")
    parser.add_argument("--output",   type=str, default=None,
                        help="Output directory")
    parser.add_argument("--score",    type=float, default=0.3,
                        help="Score threshold for visualization (default 0.3)")
    parser.add_argument("--max",      type=int, default=20,
                        help="Max images to process (default 20)")
    return parser.parse_args()


def denormalize(tensor: torch.Tensor) -> np.ndarray:
    """Convert normalized tensor back to displayable image."""
    img = tensor.permute(1, 2, 0).cpu().numpy()
    img = img * CITYSCAPES_STD + CITYSCAPES_MEAN
    return np.clip(img, 0, 1)


def draw_boxes(
    ax,
    boxes       : torch.Tensor,
    labels      : torch.Tensor,
    scores      : torch.Tensor,
    score_thresh: float = 0.3,
    title       : str   = "Predictions",
    img_size    : int   = 512,
):
    """Draw bounding boxes on a matplotlib axis."""
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.axis("off")

    count = 0
    for box, label, score in zip(boxes, labels, scores):
        if score < score_thresh:
            continue

        cls_idx = label.item() - 1   # 1-indexed → 0-indexed
        if cls_idx < 0 or cls_idx >= len(THING_CLASSES):
            continue

        x1, y1, x2, y2 = box.tolist()
        w = x2 - x1
        h = y2 - y1

        color    = CLASS_COLORS[cls_idx]
        cls_name = THING_CLASSES[cls_idx]

        # Draw box
        rect = patches.Rectangle(
            (x1, y1), w, h,
            linewidth = 1.5,
            edgecolor = color,
            facecolor = (*color, 0.05),
        )
        ax.add_patch(rect)

        # Draw label
        label_text = f"{cls_name} {score:.2f}"
        ax.text(
            x1, max(y1 - 3, 8),
            label_text,
            fontsize   = 6,
            color      = "white",
            fontweight = "bold",
            bbox       = dict(boxstyle="round,pad=0.1", facecolor=color, alpha=0.8),
        )
        count += 1

    return count


def draw_gt_boxes(ax, boxes, labels, title="Ground Truth"):
    """Draw ground truth boxes on a matplotlib axis."""
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.axis("off")

    for box, label in zip(boxes, labels):
        cls_idx = label.item() - 1
        if cls_idx < 0 or cls_idx >= len(THING_CLASSES):
            continue

        x1, y1, x2, y2 = box.tolist()
        w = x2 - x1
        h = y2 - y1
        color    = CLASS_COLORS[cls_idx]
        cls_name = THING_CLASSES[cls_idx]

        rect = patches.Rectangle(
            (x1, y1), w, h,
            linewidth = 1.5,
            edgecolor = color,
            facecolor = (*color, 0.05),
            linestyle = "--",
        )
        ax.add_patch(rect)
        ax.text(
            x1, max(y1 - 3, 8),
            cls_name,
            fontsize   = 6,
            color      = "white",
            fontweight = "bold",
            bbox       = dict(boxstyle="round,pad=0.1", facecolor=color, alpha=0.6),
        )


def run_on_dataloader(
    model       : torch.nn.Module,
    loader,
    output_dir  : Path,
    score_thresh: float,
    max_images  : int,
    device      : torch.device,
    img_size    : int,
):
    """Run inference on dataloader and save visualizations."""
    model.eval()
    saved = 0

    with torch.no_grad():
        for images, targets in tqdm(loader, desc="  Inferring", ncols=80):
            if saved >= max_images:
                break

            images_dev = [img.to(device) for img in images]

            t0    = time.perf_counter()
            preds = model(images_dev)
            t1    = time.perf_counter()
            ms    = (t1 - t0) * 1000

            for i, (img_tensor, pred, tgt) in enumerate(zip(images, preds, targets)):
                if saved >= max_images:
                    break

                img_np  = denormalize(img_tensor)
                img_id  = tgt["image_id"].item()

                # 3-panel figure
                fig, axes = plt.subplots(1, 3, figsize=(18, 5))
                fig.suptitle(
                    f"SSD Detection  |  image_id={img_id}  |  "
                    f"inference: {ms:.1f}ms",
                    fontsize=10, fontweight="bold"
                )

                # Panel 1: Original
                axes[0].imshow(img_np)
                axes[0].set_title("Original", fontsize=9, fontweight="bold")
                axes[0].axis("off")

                # Panel 2: Predictions
                axes[1].imshow(img_np)
                n_pred = draw_boxes(
                    axes[1],
                    pred["boxes"], pred["labels"], pred["scores"],
                    score_thresh = score_thresh,
                    title        = f"Predictions (score>{score_thresh})",
                    img_size     = img_size,
                )

                # Panel 3: Ground truth
                axes[2].imshow(img_np)
                draw_gt_boxes(
                    axes[2],
                    tgt["boxes"], tgt["labels"],
                    title = f"Ground Truth ({len(tgt['boxes'])} boxes)",
                )

                # Legend
                legend_patches = [
                    patches.Patch(color=CLASS_COLORS[i], label=THING_CLASSES[i])
                    for i in range(len(THING_CLASSES))
                ]
                fig.legend(
                    handles     = legend_patches,
                    loc         = "lower center",
                    ncol        = 8,
                    fontsize    = 7,
                    bbox_to_anchor = (0.5, -0.04),
                )

                plt.tight_layout()
                out_path = output_dir / f"detection_{img_id:06d}.png"
                plt.savefig(out_path, bbox_inches="tight", dpi=100)
                plt.close()

                # Print stats
                print(f"  [{saved+1}] image_id={img_id}  "
                      f"pred={n_pred}  gt={len(tgt['boxes'])}  "
                      f"time={ms:.1f}ms")

                saved += 1

    return saved


def run_on_image(
    model       : torch.nn.Module,
    image_path  : Path,
    output_dir  : Path,
    score_thresh: float,
    device      : torch.device,
    img_size    : int,
):
    """Run inference on a single image file."""
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    transform = A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=[0.3325, 0.3618, 0.3187],
                    std =[0.1875, 0.1907, 0.1892]),
        ToTensorV2(),
    ])

    img_bgr = cv2.imread(str(image_path))
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    aug     = transform(image=img_rgb)
    tensor  = aug["image"].unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        t0    = time.perf_counter()
        preds = model([tensor[0]])
        t1    = time.perf_counter()
        ms    = (t1 - t0) * 1000

    pred    = preds[0]
    img_np  = denormalize(tensor[0])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        f"SSD Detection  |  {image_path.name}  |  {ms:.1f}ms",
        fontsize=10, fontweight="bold"
    )

    axes[0].imshow(img_np)
    axes[0].set_title("Original", fontsize=9)
    axes[0].axis("off")

    axes[1].imshow(img_np)
    n_pred = draw_boxes(
        axes[1],
        pred["boxes"], pred["labels"], pred["scores"],
        score_thresh = score_thresh,
        title        = f"Predictions (score>{score_thresh})",
        img_size     = img_size,
    )

    legend_patches = [
        patches.Patch(color=CLASS_COLORS[i], label=THING_CLASSES[i])
        for i in range(len(THING_CLASSES))
    ]
    fig.legend(handles=legend_patches, loc="lower center",
               ncol=8, fontsize=7, bbox_to_anchor=(0.5, -0.04))

    plt.tight_layout()
    out_path = output_dir / f"{image_path.stem}_detection.png"
    plt.savefig(out_path, bbox_inches="tight", dpi=120)
    plt.close()

    print(f"  Detected {n_pred} objects  ({ms:.1f}ms)")
    print(f"  Saved → {out_path}")

    # Print detections
    for box, label, score in zip(pred["boxes"], pred["labels"], pred["scores"]):
        if score >= score_thresh:
            cls_idx = label.item() - 1
            if 0 <= cls_idx < len(THING_CLASSES):
                print(f"    {THING_CLASSES[cls_idx]:<14} {score:.3f}  "
                      f"box={[round(v,1) for v in box.tolist()]}")


def main():
    args   = parse_args()
    config = yaml.safe_load(open(args.config))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_name       = config["run_name"]
    backbone_name  = config["model"]["backbone"]
    num_classes    = config["model"]["num_classes"]
    img_size       = tuple(config["training"]["img_size"])
    img_size_model = config["model"].get("img_size", 512)

    print(f"\n{'=' * 55}")
    print(f"  SSD Detection Inference")
    print(f"{'=' * 55}")
    print(f"  Run name     : {run_name}")
    print(f"  Backbone     : {backbone_name}")
    print(f"  Score thresh : {args.score}")
    print(f"  Device       : {device}")
    print(f"{'=' * 55}\n")

    # ── Output directory ──────────────────────────────────────────────────────
    output_dir = Path(args.output) if args.output else \
                 PROJECT_ROOT / "experiments" / "inference_detection" / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load model ────────────────────────────────────────────────────────────
    print("Loading model...")
    model = get_detection_model(
        backbone_name  = backbone_name,
        num_classes    = num_classes,
        pretrained     = False,
        img_size       = img_size_model,
        score_thresh   = args.score,
        nms_thresh     = 0.45,
        max_detections = 200,
    ).to(device)

    ckpt_path = (PROJECT_ROOT / "experiments" / "checkpoints"
                 / run_name / "detection_best.pth")

    if not ckpt_path.exists():
        print(f"  [ERROR] Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"  Checkpoint loaded ✓  (epoch {ckpt['epoch']}, "
          f"best_map={ckpt['best_map']:.4f})\n")

    # ── Run inference ─────────────────────────────────────────────────────────
    if args.image:
        # Single image
        print(f"Running on: {args.image}\n")
        run_on_image(
            model        = model,
            image_path   = Path(args.image),
            output_dir   = output_dir,
            score_thresh = args.score,
            device       = device,
            img_size     = img_size_model,
        )

    elif args.folder:
        # Folder of images
        folder = Path(args.folder)
        images = sorted(folder.glob("*.png")) + sorted(folder.glob("*.jpg"))
        images = images[:args.max]
        print(f"Running on {len(images)} images from {folder}\n")
        for img_path in images:
            print(f"  {img_path.name}")
            run_on_image(
                model        = model,
                image_path   = img_path,
                output_dir   = output_dir,
                score_thresh = args.score,
                device       = device,
                img_size     = img_size_model,
            )

    else:
        # Default: val dataloader
        print("Running on val set...\n")
        _, val_loader, _ = get_detection_dataloaders(
            project_root = PROJECT_ROOT,
            batch_size   = 1,
            img_size     = img_size,
            num_workers  = 0,
        )
        saved = run_on_dataloader(
            model        = model,
            loader       = val_loader,
            output_dir   = output_dir,
            score_thresh = args.score,
            max_images   = args.max,
            device       = device,
            img_size     = img_size_model,
        )
        print(f"\n  Saved {saved} visualizations")

    print(f"\n  Output → {output_dir}")
    print(f"{'=' * 55}\n")


if __name__ == "__main__":
    main()