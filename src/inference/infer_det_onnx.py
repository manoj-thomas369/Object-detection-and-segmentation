"""
infer_det_onnx.py
────────────────────────────────────────────────────────────────────────────────
ONNX Runtime Detection Inference
Project: Autonomous Perception — Object Detection & Semantic Segmentation

Uses ONNX Runtime for backbone + heads, then PyTorch model for decoding.
This gives correct detections while still measuring ONNX inference speed.

Output per image:
    GT | exp02 ONNX | exp05 ONNX

Usage:
    python -m src.inference.infer_det_onnx
    python -m src.inference.infer_det_onnx --folder "C:/Users/BTI-001988/Desktop/unseen"
    python -m src.inference.infer_det_onnx --image "path/to/image.jpg"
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

try:
    import onnxruntime as ort
except ImportError:
    print("[ERROR] pip install onnxruntime")
    sys.exit(1)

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
    (0.98, 0.40, 0.35), (0.99, 0.65, 0.10), (0.20, 0.63, 0.92),
    (0.18, 0.80, 0.44), (0.61, 0.35, 0.71), (0.99, 0.84, 0.10),
    (0.18, 0.80, 0.80), (0.95, 0.46, 0.71),
]
CITYSCAPES_MEAN = np.array([0.3325, 0.3618, 0.3187], dtype=np.float32)
CITYSCAPES_STD  = np.array([0.1875, 0.1907, 0.1892], dtype=np.float32)
IMG_SIZE        = 512

# ── ONNX model configs ────────────────────────────────────────────────────────
ONNX_CONFIGS = [
    {
        "name"      : "exp02 — ResNet-50 + CIoU + AdamW",
        "onnx_file" : "det_exp02_resnet50_ssd_ciou_adamw_512x512.onnx",
        "backbone"  : "resnet50",
        "run_name"  : "det_exp02_resnet50_ssd_ciou_adamw",
        "map"       : 0.126,
        "params"    : "28.9M",
        "onnx_mb"   : 110.3,
    },
    {
        "name"      : "exp05 — MobileNetV2 + CIoU + AdamW",
        "onnx_file" : "det_exp05_mobilenetv2_ciou_adamw_512x512.onnx",
        "backbone"  : "mobilenet_v2",
        "run_name"  : "det_exp05_mobilenetv2_ciou_adamw",
        "map"       : 0.072,
        "params"    : "5.1M",
        "onnx_mb"   : 19.6,
    },
]

OUTPUT_DIR = PROJECT_ROOT / "experiments" / "inference_detection" / "onnx_comparison"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=str, default=None)
    p.add_argument("--image",  type=str, default=None)
    p.add_argument("--max",    type=int, default=20)
    p.add_argument("--score",  type=float, default=0.3)
    return p.parse_args()


# ── ONNX Detector ─────────────────────────────────────────────────────────────
class ONNXDetector:
    """
    ONNX Runtime for forward pass + PyTorch model for decoding.
    This is the correct approach — ONNX handles the heavy computation,
    PyTorch handles the post-processing (anchor generation, NMS).
    """

    def __init__(self, cfg: dict, device: torch.device):
        self.cfg    = cfg
        self.device = device

        # Load ONNX session
        onnx_path = PROJECT_ROOT / "onnx" / "models" / cfg["onnx_file"]
        if not onnx_path.exists():
            raise FileNotFoundError(f"ONNX not found: {onnx_path}\n"
                                    f"Run: python onnx/export_detection.py")

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = \
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                     if "CUDAExecutionProvider" in ort.get_available_providers()
                     else ["CPUExecutionProvider"])

        self.session    = ort.InferenceSession(str(onnx_path),
                                               sess_options, providers)
        self.input_name = self.session.get_inputs()[0].name
        self.provider   = self.session.get_providers()[0]

        # Load PyTorch model for decoding only (no inference)
        self.pt_model = get_detection_model(
            cfg["backbone"], 9, False, IMG_SIZE,
            score_thresh=0.05, nms_thresh=0.45
        ).to(device)
        ckpt_path = (PROJECT_ROOT / "experiments" / "checkpoints"
                     / cfg["run_name"] / "detection_best.pth")
        ckpt = torch.load(ckpt_path, map_location=device)
        self.pt_model.load_state_dict(ckpt["model"])
        self.pt_model.eval()

        # Pre-compute anchors using a dummy forward pass
        with torch.no_grad():
            dummy = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE).to(device)
            f1, f2 = self.pt_model._extract_features(dummy)
            extras  = self.pt_model.extras(f2)
            fmaps   = [f1, f2] + extras
            sizes   = [f.shape[2] for f in fmaps]
            self.anchors = self.pt_model._get_anchors(sizes, device)

        ckpt_mb = ckpt_path.stat().st_size / (1024*1024)
        print(f"  {cfg['backbone']:<14} ONNX loaded ✓  "
              f"mAP={cfg['map']:.3f}  {cfg['params']}  "
              f"ONNX={cfg['onnx_mb']}MB  provider={self.provider}")

    def predict(self, img_np: np.ndarray, score_thresh: float = 0.3):
        """
        Run ONNX inference + PyTorch decoding.

        Args:
            img_np      : (1, 3, H, W) float32 numpy
            score_thresh: minimum confidence

        Returns:
            dict with boxes, scores, labels
        """
        # ONNX forward pass — this is what we benchmark
        cls_np, box_np = self.session.run(
            None, {self.input_name: img_np}
        )

        # PyTorch decoding — reuse model's decode method
        cls_t = torch.from_numpy(cls_np).to(self.device)
        box_t = torch.from_numpy(box_np).to(self.device)

        # Temporarily change score threshold
        orig_thresh = self.pt_model.score_thresh
        self.pt_model.score_thresh = score_thresh

        with torch.no_grad():
            results = self.pt_model._decode_predictions(
                cls_t, box_t, self.anchors, 1
            )

        self.pt_model.score_thresh = orig_thresh
        return {k: v.cpu() for k, v in results[0].items()}


# ── Image utils ───────────────────────────────────────────────────────────────
def load_image(image_path: Path):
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
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def preprocess(img_rgb: np.ndarray) -> np.ndarray:
    img = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
    img = img.astype(np.float32) / 255.0
    img = (img - CITYSCAPES_MEAN) / CITYSCAPES_STD
    return img.transpose(2, 0, 1)[np.newaxis].astype(np.float32)


def denormalize(tensor: torch.Tensor) -> np.ndarray:
    img = tensor.permute(1, 2, 0).cpu().numpy()
    return np.clip(img * CITYSCAPES_STD + CITYSCAPES_MEAN, 0, 1)


def draw_pred(ax, img, pred, title, score_thresh):
    ax.imshow(img)
    ax.set_title(title, fontsize=7.5, fontweight="bold", color="white", pad=3)
    ax.axis("off")
    ax.set_facecolor("#0D1117")
    count = 0
    for box, label, score in zip(pred["boxes"], pred["labels"], pred["scores"]):
        if score < score_thresh:
            continue
        cls_idx = label.item() - 1
        if not (0 <= cls_idx < len(THING_CLASSES)):
            continue
        x1, y1, x2, y2 = box.tolist()
        color = CLASS_COLORS[cls_idx]
        ax.add_patch(patches.Rectangle(
            (x1,y1), x2-x1, y2-y1,
            linewidth=1.8, edgecolor=color, facecolor=(*color, 0.06)
        ))
        ax.text(x1, max(y1-3,10), f"{THING_CLASSES[cls_idx]} {score:.2f}",
                fontsize=6, color="white", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.1", facecolor=color, alpha=0.85))
        count += 1
    return count


def draw_gt(ax, img, gt_boxes, gt_labels, title):
    ax.imshow(img)
    ax.set_title(title, fontsize=7.5, fontweight="bold", color="white", pad=3)
    ax.axis("off")
    ax.set_facecolor("#0D1117")
    for box, label in zip(gt_boxes, gt_labels):
        cls_idx = label.item() - 1
        if not (0 <= cls_idx < len(THING_CLASSES)):
            continue
        x1, y1, x2, y2 = box.tolist()
        color = CLASS_COLORS[cls_idx]
        ax.add_patch(patches.Rectangle(
            (x1,y1), x2-x1, y2-y1,
            linewidth=1.8, edgecolor=color,
            facecolor=(*color, 0.05), linestyle="--"
        ))
        ax.text(x1, max(y1-3,10), THING_CLASSES[cls_idx],
                fontsize=6, color="white", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.1", facecolor=color, alpha=0.7))


def save_figure(img_display, gt_boxes, gt_labels,
                preds, times, detectors, img_name, output_dir, score_thresh):
    has_gt   = gt_boxes is not None and len(gt_boxes) > 0
    n_panels = (1 if has_gt else 0) + len(detectors)

    fig, axes = plt.subplots(1, n_panels, figsize=(5.5*n_panels, 5.5))
    if n_panels == 1:
        axes = [axes]
    fig.patch.set_facecolor("#0D1117")

    panel = 0
    if has_gt:
        draw_gt(axes[panel], img_display, gt_boxes, gt_labels,
                f"Ground Truth\n{len(gt_boxes)} objects")
        panel += 1

    for det, pred, t_ms in zip(detectors, preds, times):
        cfg   = det.cfg
        n_det = sum(1 for s in pred["scores"] if s >= score_thresh)
        draw_pred(
            axes[panel], img_display, pred,
            title = (f"{cfg['name']}\n"
                     f"ONNX  mAP={cfg['map']:.3f}  "
                     f"{cfg['params']}  "
                     f"{cfg['onnx_mb']}MB  "
                     f"{t_ms:.1f}ms  "
                     f"{n_det} det"),
            score_thresh = score_thresh,
        )
        panel += 1

    legend_patches = [
        patches.Patch(color=CLASS_COLORS[i], label=THING_CLASSES[i])
        for i in range(len(THING_CLASSES))
    ]
    fig.legend(handles=legend_patches, loc="lower center", ncol=8,
               fontsize=7, bbox_to_anchor=(0.5, -0.04),
               facecolor="#161B22", labelcolor="white", edgecolor="#30363D")
    fig.suptitle(f"ONNX Detection — {img_name}  score>{score_thresh}",
                 fontsize=9, color="white", y=1.01)
    plt.tight_layout()

    out = output_dir / f"{Path(img_name).stem}_onnx.png"
    plt.savefig(out, dpi=110, facecolor="#0D1117", bbox_inches="tight")
    plt.close()
    return out


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  ONNX Detection Inference")
    print(f"{'='*60}")
    print(f"  Output : {OUTPUT_DIR}\n")

    print("Loading ONNX models + decoders...")
    detectors = [ONNXDetector(cfg, device) for cfg in ONNX_CONFIGS]
    print()

    # ── Single image ──────────────────────────────────────────────────────────
    if args.image:
        img_rgb     = load_image(Path(args.image))
        img_np      = preprocess(img_rgb)
        img_display = cv2.resize(img_rgb, (IMG_SIZE,IMG_SIZE)).astype(np.float32)/255.0

        preds, times = [], []
        for det in detectors:
            t0 = time.perf_counter()
            p  = det.predict(img_np, args.score)
            t1 = time.perf_counter()
            preds.append(p)
            times.append((t1-t0)*1000)
            n = sum(1 for s in p["scores"] if s >= args.score)
            print(f"  {det.cfg['backbone']}: {n} det  {times[-1]:.1f}ms")

        out = save_figure(img_display, None, None,
                          preds, times, detectors,
                          Path(args.image).name, OUTPUT_DIR, args.score)
        print(f"\n  Saved → {out}")

    # ── Folder ────────────────────────────────────────────────────────────────
    elif args.folder:
        folder = Path(args.folder)
        files  = sorted(
            list(folder.glob("*.jpg")) + list(folder.glob("*.jpeg")) +
            list(folder.glob("*.png")) + list(folder.glob("*.avif"))
        )[:args.max]
        print(f"  {len(files)} unseen images\n")

        for img_path in files:
            img_rgb     = load_image(img_path)
            if img_rgb is None:
                continue
            img_np      = preprocess(img_rgb)
            img_display = cv2.resize(img_rgb,(IMG_SIZE,IMG_SIZE)).astype(np.float32)/255.0

            preds, times = [], []
            for det in detectors:
                t0 = time.perf_counter()
                p  = det.predict(img_np, args.score)
                t1 = time.perf_counter()
                preds.append(p)
                times.append((t1-t0)*1000)

            out = save_figure(img_display, None, None,
                              preds, times, detectors,
                              img_path.name, OUTPUT_DIR, args.score)
            print(f"  {img_path.name}  "
                  f"exp02={times[0]:.1f}ms  exp05={times[1]:.1f}ms  → {out.name}")

    # ── Val set with GT ───────────────────────────────────────────────────────
    else:
        print("  Val set with Ground Truth\n")
        _, val_loader, _ = get_detection_dataloaders(
            project_root=PROJECT_ROOT, batch_size=1,
            img_size=(IMG_SIZE,IMG_SIZE), num_workers=0,
        )

        saved = 0
        for images, targets in tqdm(val_loader, desc="  Inferring", ncols=80):
            if saved >= args.max:
                break

            img_np      = images[0].unsqueeze(0).numpy().astype(np.float32)
            img_display = denormalize(images[0])
            gt_boxes    = targets[0]["boxes"]
            gt_labels   = targets[0]["labels"]
            img_id      = targets[0]["image_id"].item()

            preds, times = [], []
            for det in detectors:
                t0 = time.perf_counter()
                p  = det.predict(img_np, args.score)
                t1 = time.perf_counter()
                preds.append(p)
                times.append((t1-t0)*1000)

            out = save_figure(
                img_display, gt_boxes, gt_labels,
                preds, times, detectors,
                f"val_{img_id:06d}.png", OUTPUT_DIR, args.score
            )
            n02 = sum(1 for s in preds[0]["scores"] if s>=args.score)
            n05 = sum(1 for s in preds[1]["scores"] if s>=args.score)
            print(f"  [{saved+1}] id={img_id}  gt={len(gt_boxes)}  "
                  f"exp02={n02}det {times[0]:.1f}ms  "
                  f"exp05={n05}det {times[1]:.1f}ms")
            saved += 1

    print(f"\n  Output → {OUTPUT_DIR}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()