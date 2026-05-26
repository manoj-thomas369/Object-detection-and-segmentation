"""
infer_seg_onnx.py
────────────────────────────────────────────────────────────────────────────────
ONNX Runtime Inference — Semantic Segmentation
Project: Autonomous Perception — Object Detection & Semantic Segmentation

What this does:
    Runs segmentation inference using ONNX Runtime instead of PyTorch.
    Faster on CPU (2.51x speedup), no PyTorch dependency needed.
    This is how you would deploy the model in production.

    For each image saves a 3-panel visualization:
        Original Image | Segmentation Mask | Overlay

Usage:
    # Single image
    python src/inference/infer_seg_onnx.py \
        --image data/processed/test/images/lindau_000003_000019_leftImg8bit.png

    # All Lindau test images
    python src/inference/infer_seg_onnx.py \
        --folder data/processed/test/images/

    # Any random image
    python src/inference/infer_seg_onnx.py \
        --image C:/Users/BTI-001988/Downloads/street_scene.jpg

    # Custom ONNX model
    python src/inference/infer_seg_onnx.py \
        --image path/to/image.jpg \
        --onnx onnx/models/exp08_resnet50_ce_dice_256x256.onnx
────────────────────────────────────────────────────────────────────────────────
"""

import os
import sys
import argparse
import time
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

try:
    import onnxruntime as ort
except ImportError:
    print("[ERROR] onnxruntime not installed.")
    print("  Run: pip install onnxruntime")
    sys.exit(1)

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.append(str(PROJECT_ROOT))


# ── Constants ─────────────────────────────────────────────────────────────────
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

CITYSCAPES_MEAN = np.array([0.3325, 0.3618, 0.3187], dtype=np.float32)
CITYSCAPES_STD  = np.array([0.1875, 0.1907, 0.1892], dtype=np.float32)

NUM_CLASSES  = 19
IMG_SIZE     = (256, 256)


# ── Image processing ──────────────────────────────────────────────────────────
def preprocess(image_path: Path) -> tuple:
    """
    Load and preprocess image for ONNX inference.

    Returns:
        input_tensor : (1, 3, H, W) float32 numpy array
        orig_rgb     : original RGB image for visualization
    """
    # Load image
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")

    orig_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # Resize
    img_resized = cv2.resize(orig_rgb, (IMG_SIZE[1], IMG_SIZE[0]),
                             interpolation=cv2.INTER_LINEAR)

    # Normalize
    img_float = img_resized.astype(np.float32) / 255.0
    img_norm  = (img_float - CITYSCAPES_MEAN) / CITYSCAPES_STD

    # HWC → CHW → NCHW
    input_tensor = img_norm.transpose(2, 0, 1)[np.newaxis, ...]  # (1, 3, H, W)

    return input_tensor.astype(np.float32), orig_rgb


def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    """Convert class index mask (H, W) to RGB (H, W, 3)."""
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for i, color in enumerate(CITYSCAPES_COLORS):
        rgb[mask == i] = color
    return rgb


def denormalize(img_norm: np.ndarray) -> np.ndarray:
    """Reverse normalization for visualization."""
    img = img_norm[0].transpose(1, 2, 0)   # NCHW → HWC
    img = img * CITYSCAPES_STD + CITYSCAPES_MEAN
    return np.clip(img, 0, 1)


# ── ONNX Inference ────────────────────────────────────────────────────────────
class ONNXSegmentationModel:
    """
    Segmentation model wrapper using ONNX Runtime.
    Faster than PyTorch on CPU, no GPU required.
    """

    def __init__(self, onnx_path: Path):
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = \
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        # Use GPU if available, fallback to CPU
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] \
                    if "CUDAExecutionProvider" in ort.get_available_providers() \
                    else ["CPUExecutionProvider"]

        self.session    = ort.InferenceSession(
            str(onnx_path),
            sess_options = sess_options,
            providers    = providers,
        )
        self.input_name  = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.provider    = self.session.get_providers()[0]

        print(f"  ONNX model loaded ✓")
        print(f"  Provider  : {self.provider}")
        print(f"  Input     : {self.input_name}  {self.session.get_inputs()[0].shape}")
        print(f"  Output    : {self.output_name} {self.session.get_outputs()[0].shape}")

    def predict(self, input_tensor: np.ndarray) -> np.ndarray:
        """
        Run inference.

        Args:
            input_tensor : (1, 3, H, W) float32

        Returns:
            pred_mask : (H, W) int32 class indices
        """
        logits   = self.session.run(
            [self.output_name],
            {self.input_name: input_tensor}
        )[0]                                    # (1, 19, H, W)
        pred_mask = logits.argmax(axis=1)[0]    # (H, W)
        return pred_mask.astype(np.int32)


# ── Visualization ─────────────────────────────────────────────────────────────
def save_visualization(
    input_tensor : np.ndarray,
    pred_mask    : np.ndarray,
    image_path   : Path,
    output_dir   : Path,
    class_stats  : dict,
    inference_ms : float,
) -> Path:
    """Save 3-panel: Original | Mask | Overlay"""

    img_display = denormalize(input_tensor)
    mask_rgb    = mask_to_rgb(pred_mask)
    overlay     = np.clip(img_display * 0.55 + mask_rgb / 255.0 * 0.45, 0, 1)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(
        f"ONNX Segmentation — {image_path.name}  "
        f"[inference: {inference_ms:.1f}ms]",
        fontsize=11, fontweight="bold"
    )

    axes[0].imshow(img_display)
    axes[0].set_title("Original Image", fontsize=10, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(mask_rgb)
    axes[1].set_title("Segmentation Mask (ONNX)", fontsize=10, fontweight="bold")
    axes[1].axis("off")

    axes[2].imshow(overlay)
    axes[2].set_title("Overlay", fontsize=10, fontweight="bold")
    axes[2].axis("off")

    # Legend — top detected classes
    detected = [(n, p) for n, p in class_stats.items() if p > 0.5]
    detected = sorted(detected, key=lambda x: -x[1])[:8]
    patches  = []
    for name, pct in detected:
        idx   = CLASS_NAMES.index(name)
        color = [c / 255 for c in CITYSCAPES_COLORS[idx]]
        patches.append(mpatches.Patch(color=color, label=f"{name} ({pct:.1f}%)"))

    if patches:
        fig.legend(handles=patches, loc="lower center",
                   ncol=min(4, len(patches)), fontsize=8,
                   bbox_to_anchor=(0.5, -0.06))

    plt.tight_layout()
    out_path = output_dir / f"{image_path.stem}_onnx_inference.png"
    plt.savefig(out_path, bbox_inches="tight", dpi=120)
    plt.close()
    return out_path


# ── Main ──────────────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="ONNX Runtime segmentation inference"
    )
    parser.add_argument("--image",  type=str, default=None,
                        help="Path to single image")
    parser.add_argument("--folder", type=str, default=None,
                        help="Path to folder of images")
    parser.add_argument("--onnx",   type=str, default=None,
                        help="Path to ONNX model file")
    parser.add_argument("--output", type=str, default=None,
                        help="Output directory")
    return parser.parse_args()


def main():
    args = parse_args()

    # ── ONNX model path ───────────────────────────────────────────────────────
    if args.onnx:
        onnx_path = Path(args.onnx)
    else:
        onnx_dir   = PROJECT_ROOT / "onnx" / "models"
        onnx_files = list(onnx_dir.glob("*.onnx"))
        if not onnx_files:
            print(f"[ERROR] No ONNX model found in {onnx_dir}")
            print(f"  Run: python onnx/export_segmentation.py")
            sys.exit(1)
        onnx_path = max(onnx_files, key=lambda p: p.stat().st_mtime)

    if not onnx_path.exists():
        print(f"[ERROR] ONNX model not found: {onnx_path}")
        sys.exit(1)

    # ── Output directory ──────────────────────────────────────────────────────
    output_dir = Path(args.output) if args.output else \
                 PROJECT_ROOT / "experiments" / "inference_onnx"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 55}")
    print(f"  ONNX Segmentation Inference")
    print(f"{'=' * 55}")
    print(f"  ONNX model : {onnx_path.name}")
    print(f"  Output     : {output_dir}\n")

    # ── Load model ────────────────────────────────────────────────────────────
    model = ONNXSegmentationModel(onnx_path)

    # ── Images ────────────────────────────────────────────────────────────────
    if args.image:
        image_paths = [Path(args.image)]
    elif args.folder:
        folder      = Path(args.folder)
        image_paths = sorted(folder.glob("*.png")) + \
                      sorted(folder.glob("*.jpg")) + \
                      sorted(folder.glob("*.jpeg"))
    else:
        default_folder = PROJECT_ROOT / "data" / "processed" / "test" / "images"
        image_paths    = sorted(default_folder.glob("*.png"))
        print(f"  No input specified — using: {default_folder}\n")

    if not image_paths:
        print("[ERROR] No images found.")
        sys.exit(1)

    print(f"  Running inference on {len(image_paths)} image(s)...\n")

    total_time = 0.0

    for i, image_path in enumerate(image_paths):
        print(f"  [{i+1}/{len(image_paths)}] {image_path.name}")

        # Preprocess
        input_tensor, orig_rgb = preprocess(image_path)

        # Inference — measure time
        t0        = time.perf_counter()
        pred_mask = model.predict(input_tensor)
        t1        = time.perf_counter()
        ms        = (t1 - t0) * 1000
        total_time += ms

        # Class stats
        total_pixels = pred_mask.size
        class_stats  = {
            name: (pred_mask == i).sum() / total_pixels * 100
            for i, name in enumerate(CLASS_NAMES)
        }

        # Save visualization
        out_path = save_visualization(
            input_tensor, pred_mask,
            image_path, output_dir,
            class_stats, ms
        )

        # Print top classes
        top = sorted(class_stats.items(), key=lambda x: -x[1])[:5]
        for name, pct in top:
            if pct > 0.5:
                print(f"    {name:<18} {pct:5.1f}%")
        print(f"    Inference : {ms:.1f}ms")
        print(f"    Saved     → {out_path.name}\n")

    avg_ms = total_time / len(image_paths)
    print(f"{'=' * 55}")
    print(f"  Done.")
    print(f"  Average inference : {avg_ms:.1f}ms  ({1000/avg_ms:.1f} fps)")
    print(f"  Results saved to  : {output_dir}")
    print(f"{'=' * 55}\n")


if __name__ == "__main__":
    main()