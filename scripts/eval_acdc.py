"""
eval_acdc.py
────────────────────────────────────────────────────────────────────────────────
Cross-Dataset Evaluation — ACDC (Adverse Conditions Dataset)
Project: Autonomous Perception — Semantic Segmentation

What this does:
    1. Loads ACDC val images + gt_labelTrainIds masks
    2. Runs ONNX inference (exp08 best segmentation model)
    3. Computes mIoU per condition (fog, night, rain, snow)
    4. Compares with Cityscapes val results
    5. Saves visualizations per condition

ACDC structure:
    rgb_anon/{condition}/val/{seq}/*_rgb_anon.png       ← images
    gt/{condition}/val/{seq}/*_gt_labelTrainIds.png     ← masks (0-18, 255=ignore)

Same 19 Cityscapes train IDs → zero remapping needed

Usage:
    python scripts/eval_acdc.py
    python scripts/eval_acdc.py --conditions fog night rain snow
    python scripts/eval_acdc.py --max 100
────────────────────────────────────────────────────────────────────────────────
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import cv2
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

try:
    import onnxruntime as ort
except ImportError:
    print("[ERROR] pip install onnxruntime")
    sys.exit(1)

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

# ── Constants ─────────────────────────────────────────────────────────────────
ACDC_ROOT = Path(r"C:\Users\BTI-001988\Desktop\acdc")

IMG_DIR = ACDC_ROOT / "rgb_anon_trainvaltest" / "rgb_anon"
GT_DIR  = ACDC_ROOT / "gt_trainval" / "gt"

CONDITIONS = ["fog", "night", "rain", "snow"]

CITYSCAPES_MEAN = np.array([0.3325, 0.3618, 0.3187], dtype=np.float32)
CITYSCAPES_STD  = np.array([0.1875, 0.1907, 0.1892], dtype=np.float32)

NUM_CLASSES = 19
IGNORE_IDX  = 255
IMG_SIZE    = 256   # same as training

# Cityscapes train ID → class name
TRAIN_ID_TO_NAME = {
    0 : "road",        1 : "sidewalk",    2 : "building",
    3 : "wall",        4 : "fence",       5 : "pole",
    6 : "traffic light", 7: "traffic sign", 8: "vegetation",
    9 : "terrain",     10: "sky",         11: "person",
    12: "rider",       13: "car",         14: "truck",
    15: "bus",         16: "train",       17: "motorcycle",
    18: "bicycle",
}

# Colors for visualization (Cityscapes colors)
LABEL_COLORS = np.array([
    [128, 64, 128], [244, 35, 232], [70, 70, 70],
    [102, 102, 156], [190, 153, 153], [153, 153, 153],
    [250, 170, 30], [220, 220, 0], [107, 142, 35],
    [152, 251, 152], [70, 130, 180], [220, 20, 60],
    [255, 0, 0], [0, 0, 142], [0, 0, 70],
    [0, 60, 100], [0, 80, 100], [0, 0, 230],
    [119, 11, 32],
], dtype=np.uint8)

OUTPUT_DIR = PROJECT_ROOT / "experiments" / "inference_seg" / "acdc_eval"

# Best segmentation model
ONNX_CONFIG = {
    "name"         : "exp08 — ResNet-50 + CE+Dice+Smooth",
    "onnx_file"    : "exp08_resnet50_ce_dice_256x256.onnx",
    "cityscapes_miou": 0.2571,
    "img_size"     : 256,
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--conditions", nargs="+",
                   default=["fog", "night", "rain", "snow"])
    p.add_argument("--split",  type=str, default="val")
    p.add_argument("--max",    type=int, default=None,
                   help="Max images per condition (default: all)")
    p.add_argument("--save_images", type=int, default=5,
                   help="Visualizations per condition")
    return p.parse_args()


# ── ONNX session ──────────────────────────────────────────────────────────────
def load_onnx_model(cfg: dict):
    onnx_path = PROJECT_ROOT / "onnx" / "models" / cfg["onnx_file"]
    if not onnx_path.exists():
        print(f"  [ERROR] ONNX not found: {onnx_path}")
        print(f"  Run: python onnx/export_segmentation.py")
        sys.exit(1)

    providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                 if "CUDAExecutionProvider" in ort.get_available_providers()
                 else ["CPUExecutionProvider"])

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = \
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session    = ort.InferenceSession(str(onnx_path), sess_options, providers)
    input_name = session.get_inputs()[0].name
    provider   = session.get_providers()[0]

    onnx_mb = onnx_path.stat().st_size / (1024*1024)
    print(f"  ONNX loaded: {cfg['onnx_file']}")
    print(f"  Provider   : {provider}")
    print(f"  Size       : {onnx_mb:.1f} MB")
    print(f"  Cityscapes mIoU: {cfg['cityscapes_miou']:.4f}\n")

    return session, input_name


# ── Preprocessing ─────────────────────────────────────────────────────────────
def preprocess(img_rgb: np.ndarray, size: int) -> np.ndarray:
    img = cv2.resize(img_rgb, (size, size))
    img = img.astype(np.float32) / 255.0
    img = (img - CITYSCAPES_MEAN) / CITYSCAPES_STD
    return img.transpose(2, 0, 1)[np.newaxis].astype(np.float32)


def load_gt_mask(mask_path: Path, size: int) -> np.ndarray:
    """Load gt_labelTrainIds mask and resize."""
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    # Resize with nearest neighbor to preserve class IDs
    mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    return mask


# ── Metrics ───────────────────────────────────────────────────────────────────
class IoUMetric:
    """Compute per-class IoU and mIoU."""

    def __init__(self, num_classes: int, ignore_idx: int = 255):
        self.num_classes = num_classes
        self.ignore_idx  = ignore_idx
        self.confusion   = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, pred: np.ndarray, gt: np.ndarray):
        valid    = gt != self.ignore_idx
        pred_v   = pred[valid]
        gt_v     = gt[valid]
        mask     = (gt_v >= 0) & (gt_v < self.num_classes) & \
                   (pred_v >= 0) & (pred_v < self.num_classes)
        combined = self.num_classes * gt_v[mask].astype(np.int64) + pred_v[mask].astype(np.int64)
        self.confusion += np.bincount(
            combined, minlength=self.num_classes**2
        ).reshape(self.num_classes, self.num_classes)

    def compute(self):
        tp = np.diag(self.confusion)
        fp = self.confusion.sum(axis=0) - tp
        fn = self.confusion.sum(axis=1) - tp

        iou_per_class = tp / (tp + fp + fn + 1e-7)
        valid_classes = (tp + fp + fn) > 0
        miou = iou_per_class[valid_classes].mean()

        return miou, iou_per_class

    def reset(self):
        self.confusion = np.zeros(
            (self.num_classes, self.num_classes), dtype=np.int64
        )


# ── Visualization ─────────────────────────────────────────────────────────────
def mask_to_color(mask: np.ndarray) -> np.ndarray:
    """Convert label mask to color image."""
    color = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for cls_id, col in enumerate(LABEL_COLORS):
        color[mask == cls_id] = col
    return color


def save_visualization(img_rgb, gt_mask, pred_mask,
                       condition, img_name, output_dir, miou):
    import matplotlib.patches as mpatches

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.patch.set_facecolor("#0D1117")

    # ── Panel 1: Original ─────────────────────────────────────────────────────
    axes[0].imshow(img_rgb)
    axes[0].set_title(f"Original — {condition.upper()}",
                      fontsize=9, fontweight="bold", color="white", pad=4)
    axes[0].axis("off")
    axes[0].set_facecolor("#0D1117")

    # ── Panel 2: Ground Truth ─────────────────────────────────────────────────
    gt_color = mask_to_color(gt_mask)
    axes[1].imshow(gt_color)

    # GT class percentages
    gt_valid   = gt_mask[gt_mask != IGNORE_IDX]
    gt_total   = gt_valid.size if gt_valid.size > 0 else 1
    gt_stats   = {}
    for i in range(NUM_CLASSES):
        pct = (gt_valid == i).sum() / gt_total * 100
        if pct > 0.5:
            gt_stats[TRAIN_ID_TO_NAME[i]] = pct

    gt_text = "  ".join(["{}: {:.1f}%".format(n, p) for n, p in
                          sorted(gt_stats.items(), key=lambda x: -x[1])[:5]])
    axes[1].set_title("Ground Truth\n" + gt_text,
                      fontsize=7.5, fontweight="bold", color="white", pad=4)
    axes[1].axis("off")
    axes[1].set_facecolor("#0D1117")

    # ── Panel 3: Prediction ───────────────────────────────────────────────────
    pred_color = mask_to_color(pred_mask)
    axes[2].imshow(pred_color)

    # Prediction class percentages
    pred_total = pred_mask.size
    pred_stats = {}
    for i in range(NUM_CLASSES):
        pct = (pred_mask == i).sum() / pred_total * 100
        if pct > 0.5:
            pred_stats[TRAIN_ID_TO_NAME[i]] = pct

    pred_text = "  ".join(["{}: {:.1f}%".format(n, p) for n, p in
                            sorted(pred_stats.items(), key=lambda x: -x[1])[:5]])
    axes[2].set_title("Prediction  mIoU={:.4f}\n".format(miou) + pred_text,
                      fontsize=7.5, fontweight="bold", color="white", pad=4)
    axes[2].axis("off")
    axes[2].set_facecolor("#0D1117")

    # ── Legend — top predicted classes ────────────────────────────────────────
    patches = []
    for name, pct in sorted(pred_stats.items(), key=lambda x: -x[1])[:8]:
        idx   = list(TRAIN_ID_TO_NAME.values()).index(name)
        color = [c/255 for c in LABEL_COLORS[idx].tolist()]
        patches.append(mpatches.Patch(color=color,
                                       label=f"{name} ({pct:.1f}%)"))
    if patches:
        fig.legend(
            handles        = patches,
            loc            = "lower center",
            ncol           = min(4, len(patches)),
            fontsize       = 7.5,
            bbox_to_anchor = (0.5, -0.06),
            facecolor      = "#161B22",
            labelcolor     = "white",
            edgecolor      = "#30363D",
        )

    fig.suptitle(
        f"ACDC {condition.upper()} — {img_name}  |  mIoU={miou:.4f}",
        fontsize=9, fontweight="bold", color="white", y=1.01
    )

    plt.tight_layout()
    out = output_dir / condition / f"{Path(img_name).stem}_acdc.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=110, facecolor="#0D1117", bbox_inches="tight")
    plt.close()
    return out


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  ACDC Cross-Dataset Segmentation Evaluation")
    print(f"{'='*60}")
    print(f"  Conditions : {args.conditions}")
    print(f"  Split      : {args.split}\n")

    # Load ONNX model
    print("Loading ONNX segmentation model...")
    session, input_name = load_onnx_model(ONNX_CONFIG)

    img_size = ONNX_CONFIG["img_size"]
    all_results = {}
    overall_metric = IoUMetric(NUM_CLASSES, IGNORE_IDX)

    # ── Per condition ─────────────────────────────────────────────────────────
    for condition in args.conditions:
        if condition not in CONDITIONS:
            print(f"  [WARN] Unknown condition: {condition}")
            continue

        img_root = IMG_DIR / condition / args.split
        gt_root  = GT_DIR  / condition / args.split

        if not img_root.exists():
            print(f"  [WARN] Images not found: {img_root}")
            continue

        # Get all images recursively
        img_files = sorted(img_root.rglob("*_rgb_anon.png"))
        if args.max:
            img_files = img_files[:args.max]

        print(f"  {condition.upper()}: {len(img_files)} images")

        metric    = IoUMetric(NUM_CLASSES, IGNORE_IDX)
        times     = []
        saved_viz = 0

        for img_path in tqdm(img_files, desc=f"  {condition}", ncols=70):
            # Find corresponding GT mask
            # Image: GOPR0476_frame_000761_rgb_anon.png
            # GT   : GOPR0476_frame_000761_gt_labelTrainIds.png
            stem     = img_path.stem.replace("_rgb_anon", "")
            seq_name = img_path.parent.name
            gt_path  = gt_root / seq_name / f"{stem}_gt_labelTrainIds.png"

            if not gt_path.exists():
                continue

            # Load image
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            # Load GT
            gt_mask = load_gt_mask(gt_path, img_size)
            if gt_mask is None:
                continue

            # Preprocess
            img_np = preprocess(img_rgb, img_size)

            # ONNX inference
            t0     = time.perf_counter()
            output = session.run(None, {input_name: img_np})
            t1     = time.perf_counter()
            times.append((t1-t0)*1000)

            # Get prediction
            logits    = output[0]  # (1, num_classes, H, W)
            pred_mask = logits[0].argmax(axis=0).astype(np.uint8)

            # Update metrics
            metric.update(pred_mask, gt_mask)
            overall_metric.update(pred_mask, gt_mask)

            # Save visualization
            if saved_viz < args.save_images:
                img_display = cv2.resize(img_rgb, (img_size, img_size))
                cond_miou, _ = metric.compute()
                save_visualization(
                    img_display, gt_mask, pred_mask,
                    condition, img_path.name, OUTPUT_DIR, cond_miou
                )
                saved_viz += 1

        # Compute condition metrics
        miou, iou_per_class = metric.compute()
        avg_ms = float(np.mean(times)) if times else 0

        all_results[condition] = {
            "miou"          : round(float(miou), 4),
            "avg_ms"        : round(avg_ms, 2),
            "n_images"      : len(img_files),
            "iou_per_class" : {
                TRAIN_ID_TO_NAME[i]: round(float(iou_per_class[i]), 4)
                for i in range(NUM_CLASSES)
            },
        }

        print(f"  {condition.upper()} mIoU: {miou:.4f}  "
              f"({avg_ms:.1f}ms avg)\n")

    # ── Overall metrics ───────────────────────────────────────────────────────
    overall_miou, overall_per_class = overall_metric.compute()

    # ── Print results ─────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  ACDC RESULTS — exp08 ResNet-50")
    print(f"{'='*60}")
    print(f"  Cityscapes val mIoU : {ONNX_CONFIG['cityscapes_miou']:.4f}")
    print(f"  ACDC overall mIoU   : {overall_miou:.4f}")
    drop = overall_miou - ONNX_CONFIG['cityscapes_miou']
    print(f"  Domain shift        : {drop:+.4f}  "
          f"({drop/ONNX_CONFIG['cityscapes_miou']*100:+.1f}%)\n")

    print(f"  Per-condition mIoU:")
    for cond, res in all_results.items():
        bar  = "█" * int(res["miou"] * 40)
        diff = res["miou"] - ONNX_CONFIG["cityscapes_miou"]
        print(f"    {cond:<8} {res['miou']:.4f}  {bar}  "
              f"({diff:+.4f} vs Cityscapes)")

    print(f"\n  Overall per-class IoU (ACDC):")
    for i in range(NUM_CLASSES):
        name = TRAIN_ID_TO_NAME[i]
        iou  = float(overall_per_class[i])
        bar  = "█" * int(iou * 30)
        print(f"    {name:<16} {iou:.4f}  {bar}")

    print(f"\n{'='*60}")
    print(f"  Domain shift analysis:")
    for cond, res in all_results.items():
        diff = res["miou"] - ONNX_CONFIG["cityscapes_miou"]
        pct  = diff / ONNX_CONFIG["cityscapes_miou"] * 100
        print(f"    {cond:<8} {pct:+.1f}% mIoU change vs Cityscapes")
    print(f"{'='*60}\n")

    # ── Save results ──────────────────────────────────────────────────────────
    results_out = {
        "model"           : ONNX_CONFIG["name"],
        "cityscapes_miou" : ONNX_CONFIG["cityscapes_miou"],
        "acdc_overall_miou": round(float(overall_miou), 4),
        "conditions"      : all_results,
        "overall_per_class": {
            TRAIN_ID_TO_NAME[i]: round(float(overall_per_class[i]), 4)
            for i in range(NUM_CLASSES)
        },
    }

    out_json = OUTPUT_DIR / "acdc_results.json"
    with open(out_json, "w") as f:
        json.dump(results_out, f, indent=2)

    print(f"  Results saved → {out_json}")
    print(f"  Images  saved → {OUTPUT_DIR}/{{fog,night,rain,snow}}/\n")


if __name__ == "__main__":
    main()
