"""
infer_compare_gt.py
────────────────────────────────────────────────────────────────────────────────
4-Panel Inference Comparison — GT vs exp02 vs exp05
Project: Autonomous Perception — Object Detection & Semantic Segmentation

Output per image:
    4-panel: Original | Ground Truth | exp02 ResNet-50 | exp05 MobileNetV2
    Title shows latency and model size for each model

Usage:
    # Val set (with ground truth)
    python -m src.inference.infer_compare_gt

    # Unseen images (no ground truth — shows 3 panels)
    python -m src.inference.infer_compare_gt --folder "C:/Users/BTI-001988/Desktop/unseen"
────────────────────────────────────────────────────────────────────────────────
"""

import sys
import time
import argparse
import numpy as np
import cv2
import torch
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

# ── Constants ─────────────────────────────────────────────────────────────────
THING_CLASSES = [
    "person", "rider", "car", "truck",
    "bus", "train", "motorcycle", "bicycle",
]

CLASS_COLORS = [
    (0.98, 0.40, 0.35),   # person
    (0.99, 0.65, 0.10),   # rider
    (0.20, 0.63, 0.92),   # car
    (0.18, 0.80, 0.44),   # truck
    (0.61, 0.35, 0.71),   # bus
    (0.99, 0.84, 0.10),   # train
    (0.18, 0.80, 0.80),   # motorcycle
    (0.95, 0.46, 0.71),   # bicycle
]

CITYSCAPES_MEAN = np.array([0.3325, 0.3618, 0.3187])
CITYSCAPES_STD  = np.array([0.1875, 0.1907, 0.1892])

IMG_SIZE     = 512
SCORE_THRESH = 0.3

# ── Model configs ─────────────────────────────────────────────────────────────
MODEL_CONFIGS = [
    {
        "run_name" : "det_exp02_resnet50_ssd_ciou_adamw",
        "backbone" : "resnet50",
        "label"    : "exp02 — ResNet-50",
        "map"      : 0.126,
        "params"   : "28.9M",
        "color"    : "#58A6FF",
    },
    {
        "run_name" : "det_exp05_mobilenetv2_ciou_adamw",
        "backbone" : "mobilenet_v2",
        "label"    : "exp05 — MobileNetV2",
        "map"      : 0.072,
        "params"   : "5.1M",
        "color"    : "#3FB950",
    },
]

OUTPUT_DIR = PROJECT_ROOT / "experiments" / "inference_detection" / "comparison_gt"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=str, default=None,
                        help="Folder of unseen images (no GT)")
    parser.add_argument("--max",    type=int, default=20,
                        help="Max images to process")
    parser.add_argument("--score",  type=float, default=SCORE_THRESH)
    return parser.parse_args()


def denormalize(tensor):
    img = tensor.permute(1, 2, 0).cpu().numpy()
    return np.clip(img * CITYSCAPES_STD + CITYSCAPES_MEAN, 0, 1)


def load_image_raw(image_path):
    """Load any image format including AVIF."""
    suffix = image_path.suffix.lower()
    if suffix == ".avif":
        try:
            from PIL import Image
            return np.array(Image.open(image_path).convert("RGB"))
        except Exception:
            try:
                import imageio
                return imageio.imread(str(image_path))[:, :, :3]
            except Exception as e:
                print(f"  Cannot load AVIF: {e}")
                return None
    else:
        img = cv2.imread(str(image_path))
        if img is None:
            return None
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def preprocess_raw(img_rgb, device):
    img = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
    img = img.astype(np.float32) / 255.0
    img = (img - CITYSCAPES_MEAN) / CITYSCAPES_STD
    return torch.from_numpy(img.transpose(2, 0, 1)).float().to(device)


def draw_boxes_on_ax(ax, img_np, boxes, labels, scores,
                     score_thresh, title, linestyle="-"):
    ax.imshow(img_np)
    ax.set_title(title, fontsize=7.5, fontweight="bold",
                 color="white", pad=3)
    ax.axis("off")
    ax.set_facecolor("#0D1117")

    count = 0
    for i, (box, label) in enumerate(zip(boxes, labels)):
        score = scores[i] if scores is not None else 1.0
        if score < score_thresh:
            continue

        cls_idx = label.item() - 1
        if cls_idx < 0 or cls_idx >= len(THING_CLASSES):
            continue

        x1, y1, x2, y2 = box.tolist()
        color    = CLASS_COLORS[cls_idx]
        cls_name = THING_CLASSES[cls_idx]

        rect = patches.Rectangle(
            (x1, y1), x2-x1, y2-y1,
            linewidth = 1.8,
            edgecolor = color,
            facecolor = (*color, 0.06),
            linestyle = linestyle,
        )
        ax.add_patch(rect)

        label_text = f"{cls_name} {score:.2f}" if scores is not None else cls_name
        ax.text(
            x1, max(y1 - 3, 10),
            label_text,
            fontsize=6, color="white", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.1", facecolor=color, alpha=0.85),
        )
        count += 1
    return count


def load_model(cfg, device):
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
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # Measure checkpoint size
    size_mb = ckpt_path.stat().st_size / (1024 * 1024)
    print(f"  {cfg['backbone']:<14} loaded ✓  "
          f"mAP={cfg['map']:.3f}  params={cfg['params']}  "
          f"ckpt={size_mb:.1f}MB")
    cfg["ckpt_mb"] = round(size_mb, 1)
    return model


def save_comparison(img_np, gt_boxes, gt_labels,
                    preds, times, cfgs,
                    img_name, output_dir, score_thresh):
    """Save 4-panel comparison image."""
    n_panels = 1 + len(preds)   # gt + N models
    fig, axes = plt.subplots(1, n_panels, figsize=(5.5 * n_panels, 5.5))
    fig.patch.set_facecolor("#0D1117")

    # Panel 1 — Ground Truth
    if gt_boxes is not None and len(gt_boxes) > 0:
        n_gt = draw_boxes_on_ax(
            axes[0], img_np, gt_boxes, gt_labels,
            scores=None, score_thresh=0.0,
            title=f"Ground Truth\n{len(gt_boxes)} objects",
            linestyle="--"
        )
    else:
        axes[0].imshow(img_np)
        axes[0].set_title("Ground Truth\n(unavailable)", fontsize=8,
                           color="white", pad=3)
        axes[0].axis("off")

    # Model panels
    for i, (pred, t_ms, cfg) in enumerate(zip(preds, times, cfgs)):
        ax = axes[1 + i]
        # Count detections above threshold first
        n_det = sum(1 for s in pred["scores"] if s >= score_thresh)
        draw_boxes_on_ax(
            ax, img_np,
            pred["boxes"], pred["labels"], pred["scores"],
            score_thresh = score_thresh,
            title = (f"{cfg['label']}\n"
                     f"mAP={cfg['map']:.3f}  "
                     f"{cfg['params']} params  "
                     f"{cfg['ckpt_mb']}MB  "
                     f"{t_ms:.1f}ms  "
                     f"{n_det} det"),
        )

    # Class legend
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

    fig.suptitle(
        f"{img_name}  |  score threshold={score_thresh}",
        fontsize=9, color="white", y=1.01
    )

    plt.tight_layout()
    out_path = output_dir / f"{Path(img_name).stem}_4panel.png"
    plt.savefig(out_path, dpi=110, facecolor="#0D1117",
                bbox_inches="tight")
    plt.close()
    return out_path


def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f"  4-Panel Detection Comparison")
    print(f"{'=' * 60}")
    print(f"  Output : {OUTPUT_DIR}")
    print(f"  Device : {device}\n")

    # Load both models
    print("Loading models...")
    models = [load_model(cfg, device) for cfg in MODEL_CONFIGS]
    print()

    # ── Val set mode (with GT) ─────────────────────────────────────────────────
    if args.folder is None:
        print("Mode: Val set with Ground Truth\n")
        _, val_loader, _ = get_detection_dataloaders(
            project_root = PROJECT_ROOT,
            batch_size   = 1,
            img_size     = (IMG_SIZE, IMG_SIZE),
            num_workers  = 0,
        )

        saved = 0
        with torch.no_grad():
            for images, targets in tqdm(val_loader, desc="  Processing",
                                        ncols=80):
                if saved >= args.max:
                    break

                img_tensor = images[0]
                img_np     = denormalize(img_tensor)
                gt_boxes   = targets[0]["boxes"]
                gt_labels  = targets[0]["labels"]
                img_id     = targets[0]["image_id"].item()

                preds = []
                times = []
                for model in models:
                    inp = [img_tensor.to(device)]
                    t0  = time.perf_counter()
                    p   = model(inp)
                    t1  = time.perf_counter()
                    preds.append({k: v.cpu() for k, v in p[0].items()})
                    times.append((t1 - t0) * 1000)

                out = save_comparison(
                    img_np, gt_boxes, gt_labels,
                    preds, times, MODEL_CONFIGS,
                    f"image_{img_id:06d}.png",
                    OUTPUT_DIR, args.score
                )

                print(f"  [{saved+1}] id={img_id}  "
                      f"gt={len(gt_boxes)}  "
                      f"exp02={len([s for s in preds[0]['scores'] if s>=args.score])}det  "
                      f"exp05={len([s for s in preds[1]['scores'] if s>=args.score])}det  "
                      f"exp02={times[0]:.1f}ms  exp05={times[1]:.1f}ms")

                saved += 1

    # ── Folder mode (unseen images, no GT) ─────────────────────────────────────
    else:
        folder = Path(args.folder)
        image_files = sorted(
            list(folder.glob("*.jpg")) + list(folder.glob("*.jpeg")) +
            list(folder.glob("*.png")) + list(folder.glob("*.avif"))
        )[:args.max]

        print(f"Mode: Unseen images (no GT) — {len(image_files)} images\n")

        import albumentations as A
        from albumentations.pytorch import ToTensorV2
        transform = A.Compose([
            A.Resize(IMG_SIZE, IMG_SIZE),
            A.Normalize(mean=CITYSCAPES_MEAN.tolist(),
                        std =CITYSCAPES_STD.tolist()),
            ToTensorV2(),
        ])

        for img_path in image_files:
            print(f"  {img_path.name}")
            img_rgb = load_image_raw(img_path)
            if img_rgb is None:
                continue

            display = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
            display = display.astype(np.float32) / 255.0

            aug    = transform(image=img_rgb)
            tensor = aug["image"].to(device)

            preds = []
            times = []
            with torch.no_grad():
                for model in models:
                    t0 = time.perf_counter()
                    p  = model([tensor])
                    t1 = time.perf_counter()
                    preds.append({k: v.cpu() for k, v in p[0].items()})
                    times.append((t1 - t0) * 1000)

            out = save_comparison(
                display, None, None,
                preds, times, MODEL_CONFIGS,
                img_path.name, OUTPUT_DIR, args.score
            )
            print(f"    exp02={times[0]:.1f}ms  exp05={times[1]:.1f}ms  "
                  f"→ {out.name}")

    print(f"\n  Output → {OUTPUT_DIR}")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()