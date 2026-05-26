"""
export_segmentation.py
────────────────────────────────────────────────────────────────────────────────
ONNX Export — Semantic Segmentation Model
Project: Autonomous Perception — Object Detection & Semantic Segmentation

What this does:
    Exports the best trained DeepLabV3+ checkpoint to ONNX format.
    ONNX (Open Neural Network Exchange) allows running the model:
        - Without PyTorch installed
        - Faster inference via ONNX Runtime optimizations
        - On edge devices, mobile, cloud APIs
        - In C++, Java, C# without Python

    Verifies the export is correct by comparing PyTorch vs ONNX outputs.

Usage:
    # Export best model (exp08 ResNet-50)
    python onnx/export_segmentation.py

    # Export specific checkpoint
    python onnx/export_segmentation.py \
        --checkpoint experiments/checkpoints/exp07_resnet34_ce_dice/segmentation_best.pth

    # Custom image size
    python onnx/export_segmentation.py --img_size 512 512
────────────────────────────────────────────────────────────────────────────────
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.models.backbone          import get_backbone
from src.models.segmentation_head import DeepLabV3PlusHead


# ─────────────────────────────────────────────────────────────────────────────
# Model wrapper for ONNX export
# We wrap the model to return only the main output (not the tuple)
# ONNX doesn't handle None outputs well
# ─────────────────────────────────────────────────────────────────────────────
class SegModelONNX(nn.Module):
    """
    Wrapper for ONNX export.
    Removes the auxiliary output (None) — ONNX needs a single tensor output.
    Also fixes the target_size since ONNX needs static shapes.
    """
    def __init__(self, backbone_name, num_classes, output_stride, img_size):
        super().__init__()
        backbone   = get_backbone(backbone_name, pretrained=False,
                                  output_stride=output_stride)
        self.backbone  = backbone
        self.head      = DeepLabV3PlusHead(
            high_level_channels = backbone.high_level_channels,
            low_level_channels  = backbone.low_level_channels,
            num_classes         = num_classes,
        )
        self.img_size = img_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : (B, 3, H, W) normalized input
        Returns:
            (B, num_classes, H, W) logits
        """
        features = self.backbone(x)
        out      = self.head(features, input_size=self.img_size)
        return out


def detect_backbone_from_checkpoint(ckpt_path: Path) -> str:
    name = ckpt_path.parent.name.lower()
    if "resnet50"    in name: return "resnet50"
    if "resnet34"    in name: return "resnet34"
    if "mobilenetv2" in name or "mobilenet_v2" in name: return "mobilenet_v2"
    return "resnet18"


def parse_args():
    parser = argparse.ArgumentParser(description="Export segmentation model to ONNX")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--output",     type=str, default=None)
    parser.add_argument("--backbone",   type=str, default=None)
    parser.add_argument("--img_size",   type=int, nargs=2, default=[256, 256])
    parser.add_argument("--opset",      type=int, default=17,
                        help="ONNX opset version (default: 17)")
    return parser.parse_args()


def main():
    args = parse_args()

    device   = torch.device("cpu")   # always export on CPU
    img_size = tuple(args.img_size)

    # ── Checkpoint ────────────────────────────────────────────────────────────
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
    else:
        ckpt_path = (PROJECT_ROOT / "experiments" / "checkpoints"
                     / "exp08_resnet50_ce_dice" / "segmentation_best.pth")
        if not ckpt_path.exists():
            ckpt_path = (PROJECT_ROOT / "experiments" / "checkpoints"
                         / "exp07_resnet34_ce_dice" / "segmentation_best.pth")

    if not ckpt_path.exists():
        print(f"[ERROR] Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    backbone_name = args.backbone or detect_backbone_from_checkpoint(ckpt_path)

    # ── Output path ───────────────────────────────────────────────────────────
    onnx_dir = PROJECT_ROOT / "onnx" / "models"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    if args.output:
        onnx_path = Path(args.output)
    else:
        exp_name  = ckpt_path.parent.name
        onnx_path = onnx_dir / f"{exp_name}_{img_size[0]}x{img_size[1]}.onnx"

    print(f"\n{'═' * 55}")
    print(f"  ONNX Export — Segmentation Model")
    print(f"{'═' * 55}")
    print(f"  Backbone   : {backbone_name}")
    print(f"  Checkpoint : {ckpt_path.name}")
    print(f"  Image size : {img_size}")
    print(f"  ONNX opset : {args.opset}")
    print(f"  Output     : {onnx_path}")

    # ── Build ONNX wrapper model ───────────────────────────────────────────────
    print(f"\nBuilding model...")
    model = SegModelONNX(backbone_name, num_classes=19,
                         output_stride=16, img_size=img_size)

    ckpt = torch.load(ckpt_path, map_location=device)
    # Load weights — SegModelONNX has same backbone+head structure
    # but different forward signature — load backbone and head separately
    state = ckpt["model"]

    # Filter and remap keys
    backbone_state = {k.replace("backbone.", ""): v
                      for k, v in state.items() if k.startswith("backbone.")}
    head_state     = {k.replace("head.", ""): v
                      for k, v in state.items() if k.startswith("head.")}

    model.backbone.load_state_dict(backbone_state, strict=False)
    model.head.load_state_dict(head_state, strict=False)
    model.eval()
    print(f"  Weights loaded ✓")

    # ── Dummy input ───────────────────────────────────────────────────────────
    H, W        = img_size
    dummy_input = torch.randn(1, 3, H, W)

    # ── PyTorch reference output ──────────────────────────────────────────────
    print(f"\nComputing PyTorch reference output...")
    with torch.no_grad():
        pt_output = model(dummy_input)
    print(f"  PyTorch output shape: {tuple(pt_output.shape)}")

    # ── Export to ONNX ────────────────────────────────────────────────────────
    print(f"\nExporting to ONNX (opset {args.opset})...")
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        opset_version    = args.opset,
        input_names      = ["input"],
        output_names     = ["output"],
        dynamic_axes     = {
            "input"  : {0: "batch_size"},
            "output" : {0: "batch_size"},
        },
        do_constant_folding = True,
    )
    print(f"  Exported ✓ → {onnx_path}")
    print(f"  File size : {onnx_path.stat().st_size / 1024 / 1024:.1f} MB")

    # ── Verify with ONNX Runtime ──────────────────────────────────────────────
    print(f"\nVerifying with ONNX Runtime...")
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path),
                                    providers=["CPUExecutionProvider"])
        ort_output = sess.run(None, {"input": dummy_input.numpy()})[0]

        max_diff = np.abs(pt_output.numpy() - ort_output).max()
        print(f"  ONNX output shape : {ort_output.shape}")
        print(f"  Max abs difference: {max_diff:.6f}  (should be < 0.001)")

        if max_diff < 0.001:
            print(f"  Verification PASSED ✓")
        else:
            print(f"  Verification WARNING — diff={max_diff:.4f} > 0.001")

    except ImportError:
        print(f"  onnxruntime not installed — skipping verification")
        print(f"  Install with: pip install onnxruntime")

    print(f"\n{'═' * 55}")
    print(f"  Export complete")
    print(f"  ONNX model: {onnx_path}")
    print(f"  Run benchmark: python onnx/benchmark.py")
    print(f"{'═' * 55}\n")


if __name__ == "__main__":
    main()