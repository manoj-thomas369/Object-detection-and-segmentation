"""
eval_acdc_detection.py
────────────────────────────────────────────────────────────────────────────────
Cross-Dataset Detection Evaluation — ACDC Adverse Conditions
Project: Autonomous Perception — Object Detection

What this does:
    1. Loads ACDC val COCO detection JSON
    2. Runs ONNX inference (exp02 + exp05) on fog/night/rain/snow images
    3. Computes mAP per condition
    4. Compares with Cityscapes val results
    5. Saves visualizations per condition

ACDC detection JSON:
    instancesonly_val_gt_detection.json (COCO format)
    406 val images, 2794 annotations
    4 conditions: fog(100), night(106), rain(100), snow(100)

ACDC category ID → Cityscapes class:
    24 → person, 25 → rider, 26 → car, 27 → truck
    28 → bus, 31 → train, 32 → motorcycle, 33 → bicycle

Usage:
    python scripts/eval_acdc_detection.py
    python scripts/eval_acdc_detection.py --max 50
────────────────────────────────────────────────────────────────────────────────
"""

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
from collections import defaultdict

try:
    import onnxruntime as ort
except ImportError:
    print("[ERROR] pip install onnxruntime")
    sys.exit(1)

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.models.detection_model import get_detection_model

# ── Constants ─────────────────────────────────────────────────────────────────
ACDC_ROOT   = Path(r"C:\Users\BTI-001988\Desktop\acdc")
IMG_ROOT    = ACDC_ROOT / "rgb_anon_trainvaltest" / "rgb_anon"
DET_JSON    = ACDC_ROOT / "gt_detection_trainval" / "gt_detection" / \
              "instancesonly_val_gt_detection.json"

OUTPUT_DIR  = PROJECT_ROOT / "experiments" / "inference_detection" / "acdc_detection_eval"

THING_CLASSES = [
    "person", "rider", "car", "truck",
    "bus", "train", "motorcycle", "bicycle",
]

CLASS_COLORS = [
    (0.98, 0.40, 0.35), (0.99, 0.65, 0.10), (0.20, 0.63, 0.92),
    (0.18, 0.80, 0.44), (0.61, 0.35, 0.71), (0.99, 0.84, 0.10),
    (0.18, 0.80, 0.80), (0.95, 0.46, 0.71),
]

# ACDC category id → 1-indexed class id (matching your training)
ACDC_CAT_TO_CLS = {
    24: 1,   # person
    25: 2,   # rider
    26: 3,   # car
    27: 4,   # truck
    28: 5,   # bus
    31: 6,   # train
    32: 7,   # motorcycle
    33: 8,   # bicycle
}

CITYSCAPES_MEAN = np.array([0.3325, 0.3618, 0.3187], dtype=np.float32)
CITYSCAPES_STD  = np.array([0.1875, 0.1907, 0.1892], dtype=np.float32)
IMG_SIZE        = 512
SCORE_THRESH    = 0.3

ONNX_CONFIGS = [
    {
        "name"          : "exp02 — ResNet-50 + CIoU + AdamW",
        "onnx_file"     : "det_exp02_resnet50_ssd_ciou_adamw_512x512.onnx",
        "backbone"      : "resnet50",
        "run_name"      : "det_exp02_resnet50_ssd_ciou_adamw",
        "map_cityscapes": 0.1260,
        "params"        : "28.9M",
    },
    {
        "name"          : "exp05 — MobileNetV2 + CIoU + AdamW",
        "onnx_file"     : "det_exp05_mobilenetv2_ciou_adamw_512x512.onnx",
        "backbone"      : "mobilenet_v2",
        "run_name"      : "det_exp05_mobilenetv2_ciou_adamw",
        "map_cityscapes": 0.0715,
        "params"        : "5.1M",
    },
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--max",         type=int, default=None,
                   help="Max images per condition")
    p.add_argument("--save_images", type=int, default=5,
                   help="Visualizations per condition")
    return p.parse_args()


# ── ONNX Detector ─────────────────────────────────────────────────────────────
class ONNXDetector:
    def __init__(self, cfg, device):
        self.cfg    = cfg
        self.device = device

        onnx_path = PROJECT_ROOT / "onnx" / "models" / cfg["onnx_file"]
        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                     if "CUDAExecutionProvider" in ort.get_available_providers()
                     else ["CPUExecutionProvider"])

        self.session    = ort.InferenceSession(str(onnx_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name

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

        with torch.no_grad():
            dummy = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE).to(device)
            f1, f2 = self.pt_model._extract_features(dummy)
            extras  = self.pt_model.extras(f2)
            sizes   = [f.shape[2] for f in [f1, f2] + extras]
            self.anchors = self.pt_model._get_anchors(sizes, device)

        print(f"  {cfg['backbone']:<14} loaded ✓  "
              f"Cityscapes mAP={cfg['map_cityscapes']:.3f}")

    def predict(self, img_np, score_thresh=SCORE_THRESH):
        cls_np, box_np = self.session.run(None, {self.input_name: img_np})
        cls_t = torch.from_numpy(cls_np).to(self.device)
        box_t = torch.from_numpy(box_np).to(self.device)
        orig  = self.pt_model.score_thresh
        self.pt_model.score_thresh = score_thresh
        with torch.no_grad():
            result = self.pt_model._decode_predictions(
                cls_t, box_t, self.anchors, 1
            )
        self.pt_model.score_thresh = orig
        return {k: v.cpu() for k, v in result[0].items()}


def preprocess(img_rgb):
    img = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
    img = img.astype(np.float32) / 255.0
    img = (img - CITYSCAPES_MEAN) / CITYSCAPES_STD
    return img.transpose(2, 0, 1)[np.newaxis].astype(np.float32)


def scale_boxes(boxes, orig_w, orig_h, new_size=IMG_SIZE):
    """Scale boxes from original size to model input size."""
    if len(boxes) == 0:
        return boxes
    scaled = boxes.clone().float()
    scaled[:, [0, 2]] = scaled[:, [0, 2]] * new_size / orig_w
    scaled[:, [1, 3]] = scaled[:, [1, 3]] * new_size / orig_h
    return scaled.clamp(0, new_size)


def save_visualization(img_rgb, gt_boxes, gt_labels,
                       preds, times, detectors,
                       condition, img_name, output_dir, score_thresh):
    has_gt   = gt_boxes is not None and len(gt_boxes) > 0
    n_panels = (1 if has_gt else 0) + len(detectors)

    fig, axes = plt.subplots(1, n_panels, figsize=(5.5*n_panels, 5.5))
    if n_panels == 1:
        axes = [axes]
    fig.patch.set_facecolor("#0D1117")

    img_display = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE)).astype(np.float32)/255.0
    panel = 0

    # GT panel
    if has_gt:
        axes[panel].imshow(img_display)
        axes[panel].set_title(
            "Ground Truth\n" + str(len(gt_boxes)) + " objects",
            fontsize=8, fontweight="bold", color="white", pad=3
        )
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

    # Model panels
    for det, pred, t_ms in zip(detectors, preds, times):
        cfg   = det.cfg
        n_det = sum(1 for s in pred["scores"] if s >= score_thresh)
        axes[panel].imshow(img_display)
        axes[panel].set_title(
            cfg["name"] + "\n" +
            "ACDC " + condition.upper() + "  " +
            cfg["params"] + "  " +
            str(round(t_ms,1)) + "ms  " +
            str(n_det) + " det",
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
            axes[panel].text(
                x1, max(y1-3,10),
                THING_CLASSES[cls_idx] + " " + str(round(score.item(),2)),
                fontsize=6, color="white", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.1", facecolor=color, alpha=0.85)
            )
        panel += 1

    legend_patches = [
        patches.Patch(color=CLASS_COLORS[i], label=THING_CLASSES[i])
        for i in range(len(THING_CLASSES))
    ]
    fig.legend(handles=legend_patches, loc="lower center", ncol=8,
               fontsize=7, bbox_to_anchor=(0.5, -0.04),
               facecolor="#161B22", labelcolor="white", edgecolor="#30363D")
    fig.suptitle(
        "ACDC " + condition.upper() + " — " + img_name,
        fontsize=9, color="white", y=1.01
    )
    plt.tight_layout()

    out_dir = output_dir / condition
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / (Path(img_name).stem + "_acdc_det.png")
    plt.savefig(out, dpi=110, facecolor="#0D1117", bbox_inches="tight")
    plt.close()
    return out


def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "="*60)
    print("  ACDC Detection Cross-Dataset Evaluation")
    print("="*60)
    print("  Device :", device, "\n")

    # Load COCO JSON
    print("Loading ACDC detection annotations...")
    with open(DET_JSON) as f:
        coco = json.load(f)

    # Build image id → info and annotations
    img_info  = {img["id"]: img for img in coco["images"]}
    img_anns  = defaultdict(list)
    for ann in coco["annotations"]:
        if ann["category_id"] in ACDC_CAT_TO_CLS:
            img_anns[ann["image_id"]].append(ann)

    # Group by condition
    condition_imgs = defaultdict(list)
    for img in coco["images"]:
        cond = img["file_name"].split("/")[0]
        condition_imgs[cond].append(img)

    print(f"  Total images     : {len(coco['images'])}")
    print(f"  Total annotations: {len(coco['annotations'])}")
    for cond, imgs in condition_imgs.items():
        print(f"  {cond:<8}: {len(imgs)} images")
    print()

    # Load detectors
    print("Loading ONNX models...")
    detectors = [ONNXDetector(cfg, device) for cfg in ONNX_CONFIGS]
    print()

    # ── Evaluate per condition ─────────────────────────────────────────────────
    all_results = {}

    for condition in ["fog", "night", "rain", "snow"]:
        imgs = condition_imgs[condition]
        if args.max:
            imgs = imgs[:args.max]

        print(f"  {condition.upper()}: {len(imgs)} images")

        all_preds   = [[] for _ in detectors]
        all_targets = []
        all_times   = [[] for _ in detectors]
        saved_viz   = 0

        for img_data in tqdm(imgs, desc="  " + condition, ncols=70):
            img_id   = img_data["id"]
            fname    = img_data["file_name"]
            orig_w   = img_data["width"]
            orig_h   = img_data["height"]

            # Image path
            img_path = IMG_ROOT / fname
            if not img_path.exists():
                continue

            # Load image
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            # Ground truth boxes
            anns = img_anns[img_id]
            if anns:
                boxes_xywh = torch.tensor(
                    [[a["bbox"][0], a["bbox"][1],
                      a["bbox"][0]+a["bbox"][2],
                      a["bbox"][1]+a["bbox"][3]] for a in anns],
                    dtype=torch.float32
                )
                labels = torch.tensor(
                    [ACDC_CAT_TO_CLS[a["category_id"]] for a in anns],
                    dtype=torch.long
                )
                gt_boxes_scaled = scale_boxes(boxes_xywh, orig_w, orig_h)
            else:
                gt_boxes_scaled = torch.zeros((0, 4))
                labels          = torch.zeros((0,), dtype=torch.long)

            all_targets.append({
                "boxes" : gt_boxes_scaled,
                "labels": labels,
            })

            # Preprocess
            img_np = preprocess(img_rgb)

            # Inference
            preds_this = []
            times_this = []
            for i, det in enumerate(detectors):
                t0 = time.perf_counter()
                p  = det.predict(img_np, SCORE_THRESH)
                t1 = time.perf_counter()
                all_preds[i].append(p)
                all_times[i].append((t1-t0)*1000)
                preds_this.append(p)
                times_this.append((t1-t0)*1000)

            # Visualization
            if saved_viz < args.save_images:
                save_visualization(
                    img_rgb,
                    gt_boxes_scaled if len(gt_boxes_scaled) > 0 else None,
                    labels if len(labels) > 0 else None,
                    preds_this, times_this, detectors,
                    condition, Path(fname).name, OUTPUT_DIR, SCORE_THRESH
                )
                saved_viz += 1

        # Compute mAP per model
        from torchmetrics.detection.mean_ap import MeanAveragePrecision

        cond_results = {}
        for det, preds in zip(detectors, all_preds):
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
            result   = metric.compute()
            map_val  = float(result["map"])
            map50    = float(result["map_50"])
            avg_ms   = float(np.mean(all_times[detectors.index(det)]))

            per_class = {}
            if "map_per_class" in result:
                for j, ap in enumerate(result["map_per_class"].tolist()):
                    if j < len(THING_CLASSES):
                        per_class[THING_CLASSES[j]] = round(float(ap), 4)

            cond_results[det.cfg["name"]] = {
                "map"    : round(map_val, 4),
                "map50"  : round(map50, 4),
                "avg_ms" : round(avg_ms, 2),
                "per_class_ap": per_class,
            }
            print(f"    {det.cfg['backbone']:<14} mAP={map_val:.4f}  "
                  f"mAP50={map50:.4f}  {avg_ms:.1f}ms")

        all_results[condition] = cond_results
        print()

    # ── Print summary ─────────────────────────────────────────────────────────
    print("="*60)
    print("  ACDC DETECTION RESULTS SUMMARY")
    print("="*60)

    for cfg in ONNX_CONFIGS:
        name = cfg["name"]
        print("\n  " + name)
        print("  Cityscapes mAP : " + str(cfg["map_cityscapes"]))
        print("  " + "-"*45)
        print("  Condition   mAP    mAP50   vs Cityscapes")
        for cond in ["fog", "night", "rain", "snow"]:
            res  = all_results[cond][name]
            diff = res["map"] - cfg["map_cityscapes"]
            pct  = diff / cfg["map_cityscapes"] * 100
            print("  " + cond.ljust(10) +
                  str(res["map"]).ljust(8) +
                  str(res["map50"]).ljust(8) +
                  str(round(pct,1)) + "%")

    print("\n" + "="*60)
    print("  Domain shift (ACDC vs Cityscapes):")
    for cfg in ONNX_CONFIGS:
        name = cfg["name"]
        maps = [all_results[c][name]["map"] for c in ["fog","night","rain","snow"]]
        avg  = sum(maps) / len(maps)
        diff = avg - cfg["map_cityscapes"]
        pct  = diff / cfg["map_cityscapes"] * 100
        print("  " + cfg["backbone"].ljust(16) +
              "avg ACDC mAP=" + str(round(avg,4)) +
              "  " + str(round(pct,1)) + "% vs Cityscapes")
    print("="*60 + "\n")

    # Save results
    out_json = OUTPUT_DIR / "acdc_detection_results.json"
    with open(out_json, "w") as f:
        json.dump({
            "cityscapes_results": {
                cfg["name"]: cfg["map_cityscapes"] for cfg in ONNX_CONFIGS
            },
            "acdc_results": all_results,
        }, f, indent=2)
    print("  Results saved ->", out_json)
    print("  Images  saved ->", OUTPUT_DIR)


if __name__ == "__main__":
    main()
