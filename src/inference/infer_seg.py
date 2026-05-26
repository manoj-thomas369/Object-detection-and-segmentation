"""
infer_seg.py
────────────────────────────────────────────────────────────────────────────────
Inference Script — Semantic Segmentation
Project: Autonomous Perception — Object Detection & Semantic Segmentation

What this does:
    Loads a trained DeepLabV3+ checkpoint and runs inference on:
        - A single image (--image)
        - All images in a folder (--folder)

    For each image, saves a 3-panel visualization:
        Original Image | Segmentation Mask | Overlay

    Also prints which classes were detected and their pixel coverage.

Usage:
    # Single image
    python src/inference/infer_seg.py \
        --image data/processed/test/images/lindau_000003_000019_leftImg8bit.png

    # All Lindau test images
    python src/inference/infer_seg.py \
        --folder data/processed/test/images/

    # Custom checkpoint
    python src/inference/infer_seg.py \
        --image path/to/image.png \
        --checkpoint experiments/checkpoints/exp08_resnet50_ce_dice/segmentation_best.pth

    # Custom output directory
    python src/inference/infer_seg.py \
        --folder data/processed/test/images/ \
        --output experiments/inference/
────────────────────────────────────────────────────────────────────────────────
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import cv2
from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.models.backbone          import get_backbone
from src.models.segmentation_head import DeepLabV3PlusHead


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

CITYSCAPES_MEAN = [0.3325, 0.3618, 0.3187]
CITYSCAPES_STD  = [0.1875, 0.1907, 0.1892]

NUM_CLASSES  = 19
IGNORE_INDEX = 255


# ─────────────────────────────────────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────────────────────────────────────
class DeepLabV3Plus(nn.Module):
    def __init__(self, backbone_name="resnet50", num_classes=19,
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
# Image processing
# ─────────────────────────────────────────────────────────────────────────────
def preprocess(image_path: Path, img_size: tuple = (256, 256)) -> tuple:
    """
    Load and preprocess image for model inference.

    Returns:
        tensor : (1, 3, H, W) normalized float32
        orig   : original PIL image for visualization
    """
    orig  = Image.open(image_path).convert("RGB")
    img   = orig.resize((img_size[1], img_size[0]), Image.BILINEAR)
    img_np = np.array(img).astype(np.float32) / 255.0

    mean = np.array(CITYSCAPES_MEAN, dtype=np.float32)
    std  = np.array(CITYSCAPES_STD,  dtype=np.float32)
    img_np = (img_np - mean) / std

    tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).float()
    return tensor, orig


def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    """Convert class index mask (H, W) to RGB color image (H, W, 3)."""
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for i, color in enumerate(CITYSCAPES_COLORS):
        rgb[mask == i] = color
    return rgb


def denormalize(tensor: torch.Tensor) -> np.ndarray:
    """Reverse normalization for visualization."""
    mean = torch.tensor(CITYSCAPES_MEAN).view(3, 1, 1)
    std  = torch.tensor(CITYSCAPES_STD).view(3, 1, 1)
    img  = tensor.squeeze(0).cpu() * std + mean
    img  = img.permute(1, 2, 0).numpy()
    return np.clip(img, 0, 1)


# ─────────────────────────────────────────────────────────────────────────────
# Visualization
# ─────────────────────────────────────────────────────────────────────────────
def save_visualization(
    img_tensor  : torch.Tensor,
    pred_mask   : np.ndarray,
    image_path  : Path,
    output_dir  : Path,
    class_stats : dict,
):
    """
    Save 3-panel visualization:
        Original Image | Segmentation Mask | Overlay

    Args:
        img_tensor  : (1, 3, H, W) normalized tensor
        pred_mask   : (H, W) int array of predicted class indices
        image_path  : path to original image (for title)
        output_dir  : directory to save output
        class_stats : dict of {class_name: pixel_percentage}
    """
    img_display  = denormalize(img_tensor)
    mask_rgb     = mask_to_rgb(pred_mask)
    overlay      = (img_display * 0.55 + mask_rgb / 255.0 * 0.45)
    overlay      = np.clip(overlay, 0, 1)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(
        f"Segmentation Inference — {image_path.name}",
        fontsize=12, fontweight="bold"
    )

    axes[0].imshow(img_display)
    axes[0].set_title("Original Image", fontsize=10, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(mask_rgb)
    axes[1].set_title("Segmentation Mask", fontsize=10, fontweight="bold")
    axes[1].axis("off")

    axes[2].imshow(overlay)
    axes[2].set_title("Overlay", fontsize=10, fontweight="bold")
    axes[2].axis("off")

    # Color legend — only detected classes
    detected = [(name, pct) for name, pct in class_stats.items() if pct > 0.5]
    detected = sorted(detected, key=lambda x: -x[1])[:10]
    legend_patches = []
    for name, pct in detected:
        idx   = CLASS_NAMES.index(name)
        color = [c/255 for c in CITYSCAPES_COLORS[idx]]
        legend_patches.append(
            mpatches.Patch(color=color, label=f"{name} ({pct:.1f}%)")
        )

    if legend_patches:
        fig.legend(
            handles     = legend_patches,
            loc         = "lower center",
            ncol        = min(5, len(legend_patches)),
            fontsize    = 8,
            bbox_to_anchor = (0.5, -0.08),
        )

    plt.tight_layout()
    output_path = output_dir / f"{image_path.stem}_inference.png"
    plt.savefig(output_path, bbox_inches="tight", dpi=120)
    plt.close()
    return output_path


# ─────────────────────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────────────────────
def run_inference(
    model      : nn.Module,
    image_path : Path,
    output_dir : Path,
    device     : torch.device,
    img_size   : tuple = (256, 256),
) -> dict:
    """
    Run inference on a single image.

    Returns:
        dict with class_stats and output_path
    """
    # Preprocess
    img_tensor, orig = preprocess(image_path, img_size)
    img_tensor = img_tensor.to(device)

    # Forward pass
    model.eval()
    with torch.no_grad():
        logits, _ = model(img_tensor, target_size=img_size)
        pred_mask = logits.argmax(dim=1).squeeze(0).cpu().numpy()

    # Class statistics
    total_pixels = pred_mask.size
    class_stats  = {}
    for i, name in enumerate(CLASS_NAMES):
        count = (pred_mask == i).sum()
        class_stats[name] = count / total_pixels * 100

    # Save visualization
    output_path = save_visualization(
        img_tensor.cpu(), pred_mask,
        image_path, output_dir, class_stats
    )

    return {"class_stats": class_stats, "output_path": output_path}


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="Run segmentation inference on Lindau test images"
    )
    parser.add_argument("--image",      type=str, default=None,
                        help="Path to single image")
    parser.add_argument("--folder",     type=str, default=None,
                        help="Path to folder of images")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to checkpoint .pth file")
    parser.add_argument("--output",     type=str, default=None,
                        help="Output directory for visualizations")
    parser.add_argument("--backbone",   type=str, default=None,
                        help="Backbone name (auto-detected from checkpoint name)")
    parser.add_argument("--img_size",   type=int, nargs=2, default=[256, 256],
                        help="Image size H W (default: 256 256)")
    return parser.parse_args()


def detect_backbone_from_checkpoint(ckpt_path: Path) -> str:
    """Auto-detect backbone from checkpoint directory name."""
    name = ckpt_path.parent.name.lower()
    if "resnet50"    in name: return "resnet50"
    if "resnet34"    in name: return "resnet34"
    if "mobilenetv2" in name or "mobilenet_v2" in name: return "mobilenet_v2"
    return "resnet18"


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Checkpoint ────────────────────────────────────────────────────────────
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
    else:
        # Default: best experiment (exp08 ResNet-50)
        ckpt_path = (PROJECT_ROOT / "experiments" / "checkpoints"
                     / "exp08_resnet50_ce_dice" / "segmentation_best.pth")
        if not ckpt_path.exists():
            # Fall back to exp07
            ckpt_path = (PROJECT_ROOT / "experiments" / "checkpoints"
                         / "exp07_resnet34_ce_dice" / "segmentation_best.pth")

    if not ckpt_path.exists():
        print(f"[ERROR] Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    # ── Backbone ──────────────────────────────────────────────────────────────
    backbone_name = args.backbone or detect_backbone_from_checkpoint(ckpt_path)

    # ── Output directory ──────────────────────────────────────────────────────
    if args.output:
        output_dir = Path(args.output)
    else:
        output_dir = PROJECT_ROOT / "experiments" / "inference"
    output_dir.mkdir(parents=True, exist_ok=True)

    img_size = tuple(args.img_size)

    print(f"\n{'═' * 55}")
    print(f"  Segmentation Inference")
    print(f"{'═' * 55}")
    print(f"  Device     : {device}")
    print(f"  Backbone   : {backbone_name}")
    print(f"  Checkpoint : {ckpt_path.name}")
    print(f"  Image size : {img_size}")
    print(f"  Output     : {output_dir}")

    # ── Model ─────────────────────────────────────────────────────────────────
    print(f"\nLoading model...")
    model = DeepLabV3Plus(
        backbone_name = backbone_name,
        num_classes   = NUM_CLASSES,
        pretrained    = False,
        output_stride = 16,
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"  Loaded ✓  (best val mIoU: {ckpt.get('best_miou', 'unknown')})")

    # ── Images ────────────────────────────────────────────────────────────────
    if args.image:
        image_paths = [Path(args.image)]
    elif args.folder:
        folder = Path(args.folder)
        image_paths = sorted(folder.glob("*.png")) + sorted(folder.glob("*.jpg"))
    else:
        # Default: all Lindau test images
        default_folder = PROJECT_ROOT / "data" / "processed" / "test" / "images"
        image_paths = sorted(default_folder.glob("*.png"))
        print(f"\n  No input specified — using default: {default_folder}")

    if not image_paths:
        print("[ERROR] No images found.")
        sys.exit(1)

    print(f"\nRunning inference on {len(image_paths)} image(s)...\n")

    # ── Run inference ─────────────────────────────────────────────────────────
    for i, image_path in enumerate(image_paths):
        print(f"  [{i+1}/{len(image_paths)}] {image_path.name}")

        result = run_inference(model, image_path, output_dir, device, img_size)

        # Print top detected classes
        top_classes = sorted(
            result["class_stats"].items(), key=lambda x: -x[1]
        )[:5]
        for name, pct in top_classes:
            if pct > 0.5:
                print(f"    {name:<18} {pct:5.1f}%")

        print(f"    Saved → {result['output_path'].name}\n")

    print(f"{'═' * 55}")
    print(f"  Done. Results saved to: {output_dir}")
    print(f"{'═' * 55}\n")


if __name__ == "__main__":
    main()