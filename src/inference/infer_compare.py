"""
infer_compare.py
────────────────────────────────────────────────────────────────────────────────
Side-by-side comparison of two SSD models on unseen images
Project: Autonomous Perception — Object Detection & Semantic Segmentation

Output per image:
    3-panel: Original | exp02 (ResNet-50 CIoU AdamW) | exp05 (MobileNetV2 CIoU AdamW)

Usage:
    python -m src.inference.infer_compare
────────────────────────────────────────────────────────────────────────────────
"""

import sys
import time
import numpy as np
import cv2
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.models.detection_model import get_detection_model

# ── Constants ─────────────────────────────────────────────────────────────────
THING_CLASSES = [
    "person", "rider", "car", "truck",
    "bus", "train", "motorcycle", "bicycle",
]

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

IMG_SIZE     = 512
SCORE_THRESH = 0.3

# ── Model configs ─────────────────────────────────────────────────────────────
MODELS = [
    {
        "name"     : "exp02 — ResNet-50 + CIoU + AdamW (Best)",
        "run_name" : "det_exp02_resnet50_ssd_ciou_adamw",
        "backbone" : "resnet50",
        "color"    : "#58A6FF",
    },
    {
        "name"     : "exp05 — MobileNetV2 + CIoU + AdamW (Edge)",
        "run_name" : "det_exp05_mobilenetv2_ciou_adamw",
        "backbone" : "mobilenet_v2",
        "color"    : "#3FB950",
    },
]

UNSEEN_DIR = Path(r"C:\Users\BTI-001988\Desktop\unseen")
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "inference_detection" / "unseen_comparison"


def load_image(image_path: Path) -> np.ndarray:
    """Load image — handles jpg, png, avif."""
    suffix = image_path.suffix.lower()

    if suffix == ".avif":
        # PIL handles avif if pillow-avif-plugin is installed
        # fallback to imageio if not
        try:
            img = Image.open(image_path).convert("RGB")
            return np.array(img)
        except Exception:
            try:
                import imageio
                img = imageio.imread(str(image_path))
                if img.ndim == 2:
                    img = np.stack([img]*3, axis=-1)
                return img[:, :, :3]
            except Exception as e:
                print(f"  [ERROR] Cannot load AVIF: {e}")
                print(f"  Install: pip install pillow-avif-plugin  or  pip install imageio[ffmpeg]")
                return None
    else:
        img_bgr = cv2.imread(str(image_path))
        if img_bgr is None:
            print(f"  [ERROR] Cannot load: {image_path}")
            return None
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def preprocess(img_rgb: np.ndarray, device: torch.device) -> torch.Tensor:
    """Resize + normalize image to tensor."""
    img = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    img = img.astype(np.float32) / 255.0
    img = (img - CITYSCAPES_MEAN) / CITYSCAPES_STD
    tensor = torch.from_numpy(img.transpose(2, 0, 1)).float().to(device)
    return tensor


def draw_predictions(ax, img_rgb, pred, title, score_thresh=SCORE_THRESH):
    """Draw predicted boxes on axis."""
    ax.imshow(img_rgb)
    ax.set_title(title, fontsize=8, fontweight="bold", pad=4)
    ax.axis("off")

    count = 0
    for box, label, score in zip(pred["boxes"], pred["labels"], pred["scores"]):
        if score < score_thresh:
            continue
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
            linewidth = 2,
            edgecolor = color,
            facecolor = (*color, 0.06),
        )
        ax.add_patch(rect)
        ax.text(
            x1, max(y1 - 4, 10),
            f"{cls_name} {score:.2f}",
            fontsize   = 6.5,
            color      = "white",
            fontweight = "bold",
            bbox       = dict(boxstyle="round,pad=0.15", facecolor=color, alpha=0.85),
        )
        count += 1

    return count


def load_model(cfg: dict, device: torch.device):
    """Load SSD model from checkpoint."""
    model = get_detection_model(
        backbone_name  = cfg["backbone"],
        num_classes    = 9,
        pretrained     = False,
        img_size       = IMG_SIZE,
        score_thresh   = SCORE_THRESH,
        nms_thresh     = 0.45,
        max_detections = 200,
    ).to(device)

    ckpt_path = (PROJECT_ROOT / "experiments" / "checkpoints"
                 / cfg["run_name"] / "detection_best.pth")

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"  {cfg['backbone']} loaded ✓  "
          f"(epoch {ckpt['epoch']}, best_map={ckpt['best_map']:.4f})")
    return model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 55}")
    print(f"  Unseen Image Comparison — exp02 vs exp05")
    print(f"{'=' * 55}")
    print(f"  Input  : {UNSEEN_DIR}")
    print(f"  Output : {OUTPUT_DIR}")
    print(f"  Device : {device}\n")

    # ── Load both models ──────────────────────────────────────────────────────
    print("Loading models...")
    models = []
    for cfg in MODELS:
        m = load_model(cfg, device)
        models.append(m)
    print()

    # ── Get image files ───────────────────────────────────────────────────────
    image_files = sorted(
        list(UNSEEN_DIR.glob("*.jpg")) +
        list(UNSEEN_DIR.glob("*.jpeg")) +
        list(UNSEEN_DIR.glob("*.png")) +
        list(UNSEEN_DIR.glob("*.avif"))
    )

    if not image_files:
        print(f"  [ERROR] No images found in {UNSEEN_DIR}")
        return

    print(f"  Found {len(image_files)} images\n")

    # ── Process each image ────────────────────────────────────────────────────
    for img_idx, img_path in enumerate(image_files):
        print(f"  [{img_idx+1}/{len(image_files)}] {img_path.name}")

        img_rgb = load_image(img_path)
        if img_rgb is None:
            continue

        # Resize for display (keep original aspect ratio)
        display_img = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))

        # Preprocess
        tensor = preprocess(img_rgb, device)

        # Run both models
        preds = []
        times = []
        with torch.no_grad():
            for model in models:
                t0   = time.perf_counter()
                pred = model([tensor])
                t1   = time.perf_counter()
                preds.append(pred[0])
                times.append((t1 - t0) * 1000)

        # ── Build 3-panel figure ──────────────────────────────────────────────
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        fig.patch.set_facecolor("#0D1117")

        fig.suptitle(
            f"Unseen Image Comparison — {img_path.name}",
            fontsize   = 11,
            fontweight = "bold",
            color      = "white",
            y          = 1.01,
        )

        # Panel 1 — Original
        axes[0].imshow(display_img)
        axes[0].set_title("Original", fontsize=9, fontweight="bold",
                           color="white", pad=4)
        axes[0].axis("off")

        # Panel 2 — exp02 (best)
        n02 = draw_predictions(
            axes[1], display_img, preds[0],
            title = f"exp02 — ResNet-50 + CIoU + AdamW\n"
                    f"mAP=0.126 | {times[0]:.1f}ms | 28.9M params",
        )
        axes[1].set_title(
            f"exp02 — ResNet-50 + CIoU + AdamW\n"
            f"mAP=0.126 | {times[0]:.1f}ms | {n02} detections",
            fontsize=8, fontweight="bold", color="white", pad=4
        )

        # Panel 3 — exp05 (edge)
        n05 = draw_predictions(
            axes[2], display_img, preds[1],
            title = f"exp05 — MobileNetV2 + CIoU + AdamW\n"
                    f"mAP=0.072 | {times[1]:.1f}ms | 5.1M params",
        )
        axes[2].set_title(
            f"exp05 — MobileNetV2 + CIoU + AdamW\n"
            f"mAP=0.072 | {times[1]:.1f}ms | {n05} detections",
            fontsize=8, fontweight="bold", color="white", pad=4
        )

        # Set dark background for all axes
        for ax in axes:
            ax.set_facecolor("#0D1117")

        # Legend
        legend_patches = [
            patches.Patch(color=CLASS_COLORS[i], label=THING_CLASSES[i])
            for i in range(len(THING_CLASSES))
        ]
        fig.legend(
            handles        = legend_patches,
            loc            = "lower center",
            ncol           = 8,
            fontsize       = 7,
            bbox_to_anchor = (0.5, -0.04),
            facecolor      = "#161B22",
            labelcolor     = "white",
            edgecolor      = "#30363D",
        )

        plt.tight_layout()

        out_path = OUTPUT_DIR / f"{img_path.stem}_comparison.png"
        plt.savefig(out_path, bbox_inches="tight", dpi=120,
                    facecolor="#0D1117")
        plt.close()

        print(f"    exp02: {n02} detections  {times[0]:.1f}ms")
        print(f"    exp05: {n05} detections  {times[1]:.1f}ms")
        print(f"    Saved → {out_path.name}\n")

    print(f"{'=' * 55}")
    print(f"  Done. {len(image_files)} comparison images saved.")
    print(f"  Output → {OUTPUT_DIR}")
    print(f"{'=' * 55}\n")


if __name__ == "__main__":
    main()