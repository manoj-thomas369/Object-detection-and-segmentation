"""
eval_bdd100k.py
────────────────────────────────────────────────────────────────────────────────
Cross-Dataset Evaluation — BDD100K
Project: Autonomous Perception — Object Detection & Semantic Segmentation

What this does:
    1. Reads BDD100K val images + per-image JSON labels
    2. Converts BDD100K format to COCO format
    3. Runs ONNX inference (exp02 + exp05)
    4. Computes mAP, per-class AP on BDD100K val set
    5. Compares with Cityscapes val results

BDD100K label format:
    One JSON per image in labels/val/
    frames[0].objects[] → category + box2d {x1, y1, x2, y2}
    Image size: 1280×720

Class mapping BDD100K → Cityscapes:
    car         → car        (id=3)
    pedestrian  → person     (id=1)
    bike        → bicycle    (id=8)
    motor       → motorcycle (id=7)
    truck       → truck      (id=4)
    bus         → bus        (id=5)
    train       → train      (id=6)
    rider       → rider      (id=2)
    traffic sign, traffic light, lane, area → skip

Usage:
    python scripts/eval_bdd100k.py
    python scripts/eval_bdd100k.py --max 500
    python scripts/eval_bdd100k.py --split val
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
import matplotlib.patches as patches
from pathlib import Path
from tqdm import tqdm

try:
    import onnxruntime as ort
except ImportError:
    print("[ERROR] pip install onnxruntime")
    sys.exit(1)

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.models.detection_model import get_detection_model

# ── Constants ─────────────────────────────────────────────────────────────────
THING_CLASSES = [
    "person", "rider", "car", "truck",
    "bus", "train", "motorcycle", "bicycle",
]

CLASS_COLORS = [
    (0.98, 0.40, 0.35), (0.99, 0.65, 0.10), (0.20, 0.63, 0.92),
    (0.18, 0.80, 0.44), (0.61, 0.35, 0.71), (0.99, 0.84, 0.10),
    (0.18, 0.80, 0.80), (0.95, 0.46, 0.71),
]

# BDD100K category → Cityscapes class index (1-indexed, 0=background)
BDD_TO_CITYSCAPES = {
    "person"     : 1,   # person (BDD100K uses "person" not "pedestrian")
    "rider"      : 2,   # rider
    "car"        : 3,   # car
    "truck"      : 4,   # truck
    "bus"        : 5,   # bus
    "train"      : 6,   # train
    "motor"      : 7,   # motorcycle
    "bike"       : 8,   # bicycle
}

CITYSCAPES_MEAN = np.array([0.3325, 0.3618, 0.3187], dtype=np.float32)
CITYSCAPES_STD  = np.array([0.1875, 0.1907, 0.1892], dtype=np.float32)

IMG_SIZE     = 512
SCORE_THRESH = 0.3

# BDD100K paths
BDD_ROOT = (Path.home() / ".cache" / "kagglehub" / "datasets"
            / "alvaromalfaro" / "bdd100k" / "versions" / "1" / "bdd100k")

# ONNX configs
ONNX_CONFIGS = [
    {
        "name"     : "exp02 — ResNet-50 + CIoU + AdamW",
        "onnx_file": "det_exp02_resnet50_ssd_ciou_adamw_512x512.onnx",
        "backbone" : "resnet50",
        "run_name" : "det_exp02_resnet50_ssd_ciou_adamw",
        "map_cityscapes": 0.1260,
        "params"   : "28.9M",
    },
    {
        "name"     : "exp05 — MobileNetV2 + CIoU + AdamW",
        "onnx_file": "det_exp05_mobilenetv2_ciou_adamw_512x512.onnx",
        "backbone" : "mobilenet_v2",
        "run_name" : "det_exp05_mobilenetv2_ciou_adamw",
        "map_cityscapes": 0.0715,
        "params"   : "5.1M",
    },
]

OUTPUT_DIR = PROJECT_ROOT / "experiments" / "inference_detection" / "bdd100k_eval"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--split", type=str, default="val",
                   choices=["val", "train", "test"])
    p.add_argument("--max",   type=int, default=1000,
                   help="Max images to evaluate (default 1000)")
    p.add_argument("--save_images", type=int, default=20,
                   help="Number of visualization images to save")
    return p.parse_args()


# ── BDD100K reader ────────────────────────────────────────────────────────────
def read_bdd_label(json_path: Path, img_w: int = 1280, img_h: int = 720):
    """
    Read BDD100K label JSON and return boxes + labels.

    Returns:
        boxes  : (N, 4) tensor [x1, y1, x2, y2] in pixel coords
        labels : (N,) tensor of class ids (1-indexed)
    """
    with open(json_path) as f:
        data = json.load(f)

    boxes  = []
    labels = []

    objects = data.get("frames", [{}])[0].get("objects", [])
    for obj in objects:
        cat = obj.get("category", "")
        if cat not in BDD_TO_CITYSCAPES:
            continue
        if "box2d" not in obj:
            continue

        b = obj["box2d"]
        x1 = max(0, float(b["x1"]))
        y1 = max(0, float(b["y1"]))
        x2 = min(img_w, float(b["x2"]))
        y2 = min(img_h, float(b["y2"]))

        if x2 - x1 < 2 or y2 - y1 < 2:
            continue

        boxes.append([x1, y1, x2, y2])
        labels.append(BDD_TO_CITYSCAPES[cat])

    if not boxes:
        return torch.zeros((0, 4)), torch.zeros((0,), dtype=torch.long)

    return (torch.tensor(boxes, dtype=torch.float32),
            torch.tensor(labels, dtype=torch.long))


# ── ONNX Detector ─────────────────────────────────────────────────────────────
class ONNXDetector:
    def __init__(self, cfg: dict, device: torch.device):
        self.cfg    = cfg
        self.device = device

        onnx_path = PROJECT_ROOT / "onnx" / "models" / cfg["onnx_file"]
        if not onnx_path.exists():
            raise FileNotFoundError(f"ONNX not found: {onnx_path}")

        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                     if "CUDAExecutionProvider" in ort.get_available_providers()
                     else ["CPUExecutionProvider"])

        self.session    = ort.InferenceSession(str(onnx_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name

        # PyTorch model for decoding
        self.pt_model = get_detection_model(
            cfg["backbone"], 9, False, IMG_SIZE,
            score_thresh=SCORE_THRESH, nms_thresh=0.45
        ).to(device)
        ckpt = torch.load(
            PROJECT_ROOT / "experiments" / "checkpoints"
            / cfg["run_name"] / "detection_best.pth",
            map_location=device
        )
        self.pt_model.load_state_dict(ckpt["model"])
        self.pt_model.eval()

        # Pre-compute anchors
        with torch.no_grad():
            dummy = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE).to(device)
            f1, f2 = self.pt_model._extract_features(dummy)
            extras  = self.pt_model.extras(f2)
            sizes   = [f.shape[2] for f in [f1, f2] + extras]
            self.anchors = self.pt_model._get_anchors(sizes, device)

        print(f"  {cfg['backbone']:<14} loaded ✓  "
              f"Cityscapes mAP={cfg['map_cityscapes']:.3f}  "
              f"params={cfg['params']}")

    def predict(self, img_np: np.ndarray, score_thresh: float = SCORE_THRESH):
        cls_np, box_np = self.session.run(None, {self.input_name: img_np})
        cls_t = torch.from_numpy(cls_np).to(self.device)
        box_t = torch.from_numpy(box_np).to(self.device)

        orig = self.pt_model.score_thresh
        self.pt_model.score_thresh = score_thresh
        with torch.no_grad():
            result = self.pt_model._decode_predictions(
                cls_t, box_t, self.anchors, 1
            )
        self.pt_model.score_thresh = orig
        return {k: v.cpu() for k, v in result[0].items()}


def preprocess(img_rgb: np.ndarray) -> np.ndarray:
    img = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
    img = img.astype(np.float32) / 255.0
    img = (img - CITYSCAPES_MEAN) / CITYSCAPES_STD
    return img.transpose(2, 0, 1)[np.newaxis].astype(np.float32)


def scale_boxes(boxes: torch.Tensor,
                orig_w: int, orig_h: int,
                new_size: int = IMG_SIZE) -> torch.Tensor:
    """Scale boxes from original image size to model input size."""
    scaled = boxes.clone().float()
    scaled[:, [0, 2]] = scaled[:, [0, 2]] * new_size / orig_w
    scaled[:, [1, 3]] = scaled[:, [1, 3]] * new_size / orig_h
    return scaled


# ── Visualization ─────────────────────────────────────────────────────────────
def save_visualization(img_rgb, gt_boxes, gt_labels,
                       preds, times, detectors,
                       img_name, output_dir, score_thresh):
    has_gt   = gt_boxes is not None and len(gt_boxes) > 0
    n_panels = (1 if has_gt else 0) + len(detectors)

    fig, axes = plt.subplots(1, n_panels, figsize=(5.5*n_panels, 5.5))
    if n_panels == 1:
        axes = [axes]
    fig.patch.set_facecolor("#0D1117")

    img_display = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE)).astype(np.float32)/255.0

    panel = 0
    if has_gt:
        axes[panel].imshow(img_display)
        axes[panel].set_title(f"Ground Truth\n{len(gt_boxes)} objects",
                               fontsize=8, fontweight="bold", color="white", pad=3)
        axes[panel].axis("off")
        axes[panel].set_facecolor("#0D1117")
        for box, label in zip(gt_boxes, gt_labels):
            cls_idx = label.item() - 1
            if not (0 <= cls_idx < len(THING_CLASSES)):
                continue
            x1, y1, x2, y2 = box.tolist()
            color = CLASS_COLORS[cls_idx]
            axes[panel].add_patch(patches.Rectangle(
                (x1,y1), x2-x1, y2-y1,
                linewidth=1.8, edgecolor=color,
                facecolor=(*color, 0.05), linestyle="--"
            ))
            axes[panel].text(x1, max(y1-3,10), THING_CLASSES[cls_idx],
                             fontsize=6, color="white", fontweight="bold",
                             bbox=dict(boxstyle="round,pad=0.1",
                                       facecolor=color, alpha=0.7))
        panel += 1

    for det, pred, t_ms in zip(detectors, preds, times):
        cfg   = det.cfg
        n_det = sum(1 for s in pred["scores"] if s >= score_thresh)
        axes[panel].imshow(img_display)
        axes[panel].set_title(
            f"{cfg['name']}\nBDD100K  {cfg['params']}  {t_ms:.1f}ms  {n_det}det",
            fontsize=7.5, fontweight="bold", color="white", pad=3
        )
        axes[panel].axis("off")
        axes[panel].set_facecolor("#0D1117")

        for box, label, score in zip(pred["boxes"], pred["labels"], pred["scores"]):
            if score < score_thresh:
                continue
            cls_idx = label.item() - 1
            if not (0 <= cls_idx < len(THING_CLASSES)):
                continue
            x1, y1, x2, y2 = box.tolist()
            color = CLASS_COLORS[cls_idx]
            axes[panel].add_patch(patches.Rectangle(
                (x1,y1), x2-x1, y2-y1,
                linewidth=1.8, edgecolor=color, facecolor=(*color, 0.06)
            ))
            axes[panel].text(x1, max(y1-3,10),
                             f"{THING_CLASSES[cls_idx]} {score:.2f}",
                             fontsize=6, color="white", fontweight="bold",
                             bbox=dict(boxstyle="round,pad=0.1",
                                       facecolor=color, alpha=0.85))
        panel += 1

    legend_patches = [
        patches.Patch(color=CLASS_COLORS[i], label=THING_CLASSES[i])
        for i in range(len(THING_CLASSES))
    ]
    fig.legend(handles=legend_patches, loc="lower center", ncol=8,
               fontsize=7, bbox_to_anchor=(0.5, -0.04),
               facecolor="#161B22", labelcolor="white", edgecolor="#30363D")
    fig.suptitle(f"BDD100K — {img_name}", fontsize=9, color="white", y=1.01)
    plt.tight_layout()

    out = output_dir / f"{Path(img_name).stem}_bdd.png"
    plt.savefig(out, dpi=110, facecolor="#0D1117", bbox_inches="tight")
    plt.close()
    return out


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  BDD100K Cross-Dataset Evaluation")
    print(f"{'='*60}")
    print(f"  Split  : {args.split}")
    print(f"  Max    : {args.max} images")
    print(f"  Device : {device}\n")

    # Paths
    img_dir   = BDD_ROOT / "images" / "100k" / args.split
    label_dir = BDD_ROOT / "labels" / args.split

    if not img_dir.exists():
        print(f"  [ERROR] Images not found: {img_dir}")
        sys.exit(1)

    # Load detectors
    print("Loading ONNX models...")
    detectors = [ONNXDetector(cfg, device) for cfg in ONNX_CONFIGS]
    print()

    # Get image list
    img_files = sorted(img_dir.glob("*.jpg"))[:args.max]
    print(f"  Found {len(img_files)} images in {img_dir}\n")

    # ── Inference + collect predictions ───────────────────────────────────────
    all_preds   = [[] for _ in detectors]
    all_targets = []
    all_times   = [[] for _ in detectors]
    saved_viz   = 0

    for img_path in tqdm(img_files, desc="  Evaluating", ncols=80):
        # Load image
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = img_rgb.shape[:2]

        # Load labels
        label_path = label_dir / f"{img_path.stem}.json"
        if label_path.exists():
            gt_boxes, gt_labels = read_bdd_label(label_path, orig_w, orig_h)
            # Scale gt boxes to model input size
            if len(gt_boxes) > 0:
                gt_boxes_scaled = scale_boxes(gt_boxes, orig_w, orig_h, IMG_SIZE)
            else:
                gt_boxes_scaled = gt_boxes
        else:
            gt_boxes_scaled = torch.zeros((0, 4))
            gt_labels       = torch.zeros((0,), dtype=torch.long)
            gt_boxes        = gt_boxes_scaled

        all_targets.append({
            "boxes" : gt_boxes_scaled,
            "labels": gt_labels,
        })

        # Preprocess
        img_np = preprocess(img_rgb)

        # Run inference for each model
        for i, det in enumerate(detectors):
            t0 = time.perf_counter()
            p  = det.predict(img_np, SCORE_THRESH)
            t1 = time.perf_counter()
            all_preds[i].append(p)
            all_times[i].append((t1-t0)*1000)

        # Save visualization
        if saved_viz < args.save_images:
            preds_this = [all_preds[i][-1] for i in range(len(detectors))]
            times_this = [all_times[i][-1] for i in range(len(detectors))]
            save_visualization(
                img_rgb,
                gt_boxes_scaled if len(gt_boxes_scaled) > 0 else None,
                gt_labels if len(gt_labels) > 0 else None,
                preds_this, times_this, detectors,
                img_path.name, OUTPUT_DIR, SCORE_THRESH
            )
            saved_viz += 1

    # ── Compute mAP ───────────────────────────────────────────────────────────
    print(f"\nComputing mAP for {len(img_files)} images...")
    from torchmetrics.detection.mean_ap import MeanAveragePrecision

    results_all = {}
    for i, (det, preds) in enumerate(zip(detectors, all_preds)):
        metric = MeanAveragePrecision(iou_type="bbox", class_metrics=True)

        preds_fmt = []
        targs_fmt = []
        for pred, tgt in zip(preds, all_targets):
            keep = pred["scores"] > 0.01
            preds_fmt.append({
                "boxes" : pred["boxes"][keep],
                "scores": pred["scores"][keep],
                "labels": pred["labels"][keep],
            })
            targs_fmt.append({
                "boxes" : tgt["boxes"],
                "labels": tgt["labels"],
            })

        metric.update(preds_fmt, targs_fmt)
        result = metric.compute()

        map_val  = float(result["map"])
        map50    = float(result["map_50"])
        map75    = float(result["map_75"])
        avg_time = float(np.mean(all_times[i]))

        per_class = {}
        if "map_per_class" in result:
            for j, ap in enumerate(result["map_per_class"].tolist()):
                if j < len(THING_CLASSES):
                    per_class[THING_CLASSES[j]] = round(float(ap), 4)

        results_all[det.cfg["name"]] = {
            "map"    : round(map_val, 4),
            "map50"  : round(map50, 4),
            "map75"  : round(map75, 4),
            "avg_ms" : round(avg_time, 2),
            "per_class_ap": per_class,
            "cityscapes_map": det.cfg["map_cityscapes"],
        }

    # ── Print results ─────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  BDD100K RESULTS — {len(img_files)} val images")
    print(f"{'='*60}")

    for name, res in results_all.items():
        drop = res["map"] - res["cityscapes_map"]
        print(f"\n  {name}")
        print(f"  {'─'*50}")
        print(f"  Cityscapes mAP : {res['cityscapes_map']:.4f}")
        print(f"  BDD100K mAP    : {res['map']:.4f}  "
              f"({'↑' if drop > 0 else '↓'}{abs(drop):.4f} vs Cityscapes)")
        print(f"  BDD100K mAP50  : {res['map50']:.4f}")
        print(f"  BDD100K mAP75  : {res['map75']:.4f}")
        print(f"  Avg latency    : {res['avg_ms']:.2f}ms")
        print(f"\n  Per-class AP:")
        for cls, ap in sorted(res["per_class_ap"].items(), key=lambda x: -x[1]):
            bar = "█" * int(ap * 40)
            print(f"    {cls:<14} {ap:.4f}  {bar}")

    print(f"\n{'='*60}")
    print(f"  Domain shift analysis:")
    for name, res in results_all.items():
        short = name.split("—")[1].strip()
        drop  = res["map"] - res["cityscapes_map"]
        pct   = drop / res["cityscapes_map"] * 100
        print(f"  {short:<35} {pct:+.1f}% mAP change on BDD100K")
    print(f"{'='*60}\n")

    # ── Save results ──────────────────────────────────────────────────────────
    out_json = OUTPUT_DIR / f"bdd100k_{args.split}_results.json"
    with open(out_json, "w") as f:
        json.dump({
            "split"       : args.split,
            "n_images"    : len(img_files),
            "score_thresh": SCORE_THRESH,
            "results"     : results_all,
        }, f, indent=2)
    print(f"  Results saved → {out_json}")
    print(f"  Images  saved → {OUTPUT_DIR}")


if __name__ == "__main__":
    main()