"""
evaluate_detection.py
────────────────────────────────────────────────────────────────────────────────
Detection Evaluation Script — SSD
Project: Autonomous Perception — Object Detection & Semantic Segmentation

Metrics computed:
    Tier 1 — Primary:
        mAP (0.50:0.95)   COCO standard
        mAP50             IoU > 0.50
        mAP75             IoU > 0.75

    Tier 2 — Per class:
        AP per class for all 8 thing classes

    Tier 3 — By object size:
        mAP_small         area < 32x32
        mAP_medium        32x32 to 96x96
        mAP_large         area > 96x96

    Tier 4 — Box quality:
        Precision         TP / (TP + FP)
        Recall            TP / (TP + FN)
        F1                2 * P * R / (P + R)

    Tier 5 — Inference speed:
        Latency (ms)
        FPS
        Model params (M)
        Model size (MB)

Usage:
    python scripts/evaluate_detection.py --config configs/detection_exp01.yaml
    python scripts/evaluate_detection.py --config configs/detection_exp01.yaml --split val
────────────────────────────────────────────────────────────────────────────────
"""

import os
import sys
import json
import time
import argparse
import torch
import yaml
import numpy as np
from pathlib import Path
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.datasets.detection_dataset import get_detection_dataloaders
from src.models.detection_model     import get_detection_model

THING_CLASSES = [
    "person", "rider", "car", "truck",
    "bus", "train", "motorcycle", "bicycle",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate SSD detection model")
    parser.add_argument("--config", type=str, required=True,
                        help="Path to config YAML file")
    parser.add_argument("--split", type=str, default="val",
                        choices=["val", "test"],
                        help="Which split to evaluate on (default: val)")
    return parser.parse_args()


def compute_precision_recall_f1(
    predictions : list,
    targets     : list,
    iou_thresh  : float = 0.50,
    score_thresh: float = 0.05,
) -> dict:
    """
    Compute precision, recall, F1 across all classes.

    A prediction is TP if:
        - score > score_thresh
        - IoU with a gt box > iou_thresh
        - that gt box hasn't been matched yet

    Args:
        predictions  : list of {boxes, scores, labels}
        targets      : list of {boxes, labels}
        iou_thresh   : IoU threshold for TP (default 0.50)
        score_thresh : minimum score to count as detection

    Returns:
        dict with precision, recall, f1, tp, fp, fn
    """
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for pred, tgt in zip(predictions, targets):
        gt_boxes   = tgt["boxes"]
        gt_labels  = tgt["labels"]
        pred_boxes = pred["boxes"]
        pred_scores= pred["scores"]
        pred_labels= pred["labels"]

        # Filter by score threshold
        keep        = pred_scores >= score_thresh
        pred_boxes  = pred_boxes[keep]
        pred_labels = pred_labels[keep]

        if gt_boxes.shape[0] == 0 and pred_boxes.shape[0] == 0:
            continue
        if gt_boxes.shape[0] == 0:
            total_fp += pred_boxes.shape[0]
            continue
        if pred_boxes.shape[0] == 0:
            total_fn += gt_boxes.shape[0]
            continue

        # Compute IoU between predictions and gt
        import torchvision
        iou = torchvision.ops.box_iou(pred_boxes, gt_boxes)  # (P, G)

        matched_gt = set()
        for p_idx in range(pred_boxes.shape[0]):
            best_iou, best_gt = iou[p_idx].max(dim=0)
            best_gt = best_gt.item()

            if (best_iou.item() >= iou_thresh and
                best_gt not in matched_gt and
                pred_labels[p_idx].item() == gt_labels[best_gt].item()):
                total_tp += 1
                matched_gt.add(best_gt)
            else:
                total_fp += 1

        # Unmatched gt boxes = false negatives
        total_fn += gt_boxes.shape[0] - len(matched_gt)

    precision = total_tp / (total_tp + total_fp + 1e-7)
    recall    = total_tp / (total_tp + total_fn + 1e-7)
    f1        = 2 * precision * recall / (precision + recall + 1e-7)

    return {
        "precision" : round(precision, 4),
        "recall"    : round(recall, 4),
        "f1"        : round(f1, 4),
        "tp"        : total_tp,
        "fp"        : total_fp,
        "fn"        : total_fn,
    }


def measure_inference_speed(
    model     : torch.nn.Module,
    device    : torch.device,
    img_size  : int   = 512,
    n_warmup  : int   = 10,
    n_runs    : int   = 50,
) -> dict:
    """
    Measure inference latency and FPS.

    Args:
        model    : SSD model in eval mode
        device   : cuda or cpu
        img_size : input image size
        n_warmup : warmup runs (not counted)
        n_runs   : benchmark runs

    Returns:
        dict with latency_ms, fps
    """
    model.eval()
    dummy = [torch.randn(3, img_size, img_size).to(device)]

    # Warmup
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(dummy)

    # GPU sync before timing
    if device.type == "cuda":
        torch.cuda.synchronize()

    times = []
    with torch.no_grad():
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _  = model(dummy)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000)

    avg_ms = float(np.mean(times))
    fps    = 1000.0 / avg_ms

    return {
        "latency_ms" : round(avg_ms, 2),
        "fps"        : round(fps, 1),
        "device"     : str(device),
    }


def get_model_size(model: torch.nn.Module, ckpt_path: Path) -> dict:
    """Get model parameter count and checkpoint file size."""
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    train_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    ckpt_size_mb = ckpt_path.stat().st_size / (1024 * 1024)

    return {
        "total_params_M" : round(total_params, 1),
        "train_params_M" : round(train_params, 1),
        "ckpt_size_mb"   : round(ckpt_size_mb, 1),
    }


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
    print(f"  Detection Evaluation — Full Metrics")
    print(f"{'=' * 55}")
    print(f"  Run name  : {run_name}")
    print(f"  Backbone  : {backbone_name}")
    print(f"  Split     : {args.split}")
    print(f"  Device    : {device}")
    print(f"{'=' * 55}\n")

    # ── Load model ────────────────────────────────────────────────────────────
    print("Loading model...")
    model = get_detection_model(
        backbone_name  = backbone_name,
        num_classes    = num_classes,
        pretrained     = False,
        img_size       = img_size_model,
        score_thresh   = 0.01,
        nms_thresh     = 0.45,
        max_detections = 300,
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

    # ── DataLoader ────────────────────────────────────────────────────────────
    print("Loading dataset...")
    _, val_loader, test_loader = get_detection_dataloaders(
        project_root = PROJECT_ROOT,
        batch_size   = 1,
        img_size     = img_size,
        num_workers  = 0,
    )
    loader = val_loader if args.split == "val" else test_loader
    print(f"  {args.split}: {len(loader.dataset)} images\n")

    # ── Run inference ─────────────────────────────────────────────────────────
    print("Running inference on all images...")
    all_preds   = []
    all_targets = []

    with torch.no_grad():
        for images, targets in tqdm(loader, desc="  Evaluating", ncols=80):
            images_dev = [img.to(device) for img in images]
            preds      = model(images_dev)
            all_preds.extend([{k: v.cpu() for k, v in p.items()} for p in preds])
            all_targets.extend(targets)

    # ── Tier 1+2+3: mAP metrics ───────────────────────────────────────────────
    print("\nComputing mAP metrics (Tier 1, 2, 3)...")
    from torchmetrics.detection.mean_ap import MeanAveragePrecision

    metric = MeanAveragePrecision(
        iou_type      = "bbox",
        class_metrics = True,
    )

    preds_fmt = []
    targs_fmt = []
    for pred, tgt in zip(all_preds, all_targets):
        keep = pred["scores"] > 0.01
        preds_fmt.append({
            "boxes"  : pred["boxes"][keep],
            "scores" : pred["scores"][keep],
            "labels" : pred["labels"][keep],
        })
        targs_fmt.append({
            "boxes"  : tgt["boxes"],
            "labels" : tgt["labels"],
        })

    metric.update(preds_fmt, targs_fmt)
    results = metric.compute()

    map_val    = float(results["map"])
    map50      = float(results["map_50"])
    map75      = float(results["map_75"])
    map_small  = float(results.get("map_small",  torch.tensor(-1)))
    map_medium = float(results.get("map_medium", torch.tensor(-1)))
    map_large  = float(results.get("map_large",  torch.tensor(-1)))

    per_class_ap = {}
    if "map_per_class" in results:
        for i, ap in enumerate(results["map_per_class"].tolist()):
            if i < len(THING_CLASSES):
                per_class_ap[THING_CLASSES[i]] = round(float(ap), 4)

    # ── Tier 4: Precision, Recall, F1 ────────────────────────────────────────
    print("Computing Precision / Recall / F1 (Tier 4)...")
    prf = compute_precision_recall_f1(all_preds, all_targets, iou_thresh=0.50)

    # ── Tier 5: Inference speed ───────────────────────────────────────────────
    print("Measuring inference speed (Tier 5)...")
    speed = measure_inference_speed(model, device, img_size=img_size_model)
    size  = get_model_size(model, ckpt_path)

    # ── Print all results ─────────────────────────────────────────────────────
    print(f"\n{'=' * 55}")
    print(f"  RESULTS — {run_name}")
    print(f"{'=' * 55}")

    print(f"\n  ── Tier 1: Primary Metrics ──")
    print(f"  mAP  (0.50:0.95) : {map_val:.4f}")
    print(f"  mAP50            : {map50:.4f}")
    print(f"  mAP75            : {map75:.4f}")

    print(f"\n  ── Tier 2: Per-Class AP ──")
    for cls, ap in sorted(per_class_ap.items(), key=lambda x: -x[1]):
        bar = "█" * int(ap * 50)
        print(f"  {cls:<14} {ap:.4f}  {bar}")

    print(f"\n  ── Tier 3: By Object Size ──")
    print(f"  mAP small        : {map_small:.4f}  (< 32×32 px)")
    print(f"  mAP medium       : {map_medium:.4f}  (32×32 to 96×96 px)")
    print(f"  mAP large        : {map_large:.4f}  (> 96×96 px)")

    print(f"\n  ── Tier 4: Box Quality ──")
    print(f"  Precision        : {prf['precision']:.4f}")
    print(f"  Recall           : {prf['recall']:.4f}")
    print(f"  F1               : {prf['f1']:.4f}")
    print(f"  TP={prf['tp']}  FP={prf['fp']}  FN={prf['fn']}")

    print(f"\n  ── Tier 5: Inference Speed ──")
    print(f"  Latency          : {speed['latency_ms']} ms")
    print(f"  FPS              : {speed['fps']}")
    print(f"  Device           : {speed['device']}")
    print(f"  Total params     : {size['total_params_M']}M")
    print(f"  Checkpoint size  : {size['ckpt_size_mb']} MB")
    print(f"{'=' * 55}\n")

    # ── Save results ──────────────────────────────────────────────────────────
    results_dir = PROJECT_ROOT / "experiments" / "results" / run_name
    results_dir.mkdir(parents=True, exist_ok=True)

    metrics = {
        "run_name"       : run_name,
        "backbone"       : backbone_name,
        "split"          : args.split,
        "epoch"          : int(ckpt["epoch"]),
        "tier1": {
            "map"        : round(map_val, 4),
            "map50"      : round(map50, 4),
            "map75"      : round(map75, 4),
        },
        "tier2": {
            "per_class_ap": per_class_ap,
        },
        "tier3": {
            "map_small"  : round(map_small, 4),
            "map_medium" : round(map_medium, 4),
            "map_large"  : round(map_large, 4),
        },
        "tier4": prf,
        "tier5": {**speed, **size},
    }

    out_path = results_dir / f"metrics_{args.split}.json"
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"  Results saved → {out_path}")
    print(f"\n  Next: python scripts/infer_detection.py --config {args.config}")


if __name__ == "__main__":
    main()