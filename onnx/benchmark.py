"""
benchmark.py
────────────────────────────────────────────────────────────────────────────────
ONNX Benchmark — PyTorch vs ONNX Runtime Speed Comparison
Project: Autonomous Perception — Object Detection & Semantic Segmentation

What this does:
    Compares inference speed between:
        - PyTorch (CPU)
        - PyTorch (GPU if available)
        - ONNX Runtime (CPU)
        - ONNX Runtime (GPU if available)

    Reports:
        - Average inference time per image (ms)
        - Throughput (images per second)
        - Speedup ratio (ONNX vs PyTorch)
        - Memory usage

Usage:
    # Benchmark default model (exp08 ResNet-50)
    python onnx/benchmark.py

    # Custom ONNX model
    python onnx/benchmark.py --onnx onnx/models/exp08_resnet50_ce_dice_256x256.onnx

    # More warmup and runs for stable results
    python onnx/benchmark.py --warmup 20 --runs 100
────────────────────────────────────────────────────────────────────────────────
"""

import os
import sys
import time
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
# Model
# ─────────────────────────────────────────────────────────────────────────────
class DeepLabV3Plus(nn.Module):
    def __init__(self, backbone_name, num_classes=19, output_stride=16, img_size=(256,256)):
        super().__init__()
        backbone      = get_backbone(backbone_name, pretrained=False,
                                     output_stride=output_stride)
        self.backbone = backbone
        self.head     = DeepLabV3PlusHead(
            high_level_channels = backbone.high_level_channels,
            low_level_channels  = backbone.low_level_channels,
            num_classes         = num_classes,
        )
        self.img_size = img_size

    def forward(self, x):
        features = self.backbone(x)
        return self.head(features, input_size=self.img_size)


def detect_backbone(onnx_path: Path) -> str:
    name = onnx_path.stem.lower()
    if "resnet50"    in name: return "resnet50"
    if "resnet34"    in name: return "resnet34"
    if "mobilenet"   in name: return "mobilenet_v2"
    return "resnet18"


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark PyTorch vs ONNX Runtime")
    parser.add_argument("--onnx",       type=str, default=None,
                        help="Path to ONNX model")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to PyTorch checkpoint")
    parser.add_argument("--backbone",   type=str, default=None)
    parser.add_argument("--img_size",   type=int, nargs=2, default=[256, 256])
    parser.add_argument("--warmup",     type=int, default=10,
                        help="Warmup iterations before timing (default: 10)")
    parser.add_argument("--runs",       type=int, default=50,
                        help="Benchmark iterations (default: 50)")
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Batch size for benchmarking (default: 1)")
    return parser.parse_args()


def benchmark_pytorch(model, dummy_input, device, warmup=10, runs=50):
    """Benchmark PyTorch inference."""
    model = model.to(device)
    inp   = dummy_input.to(device)
    model.eval()

    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(inp)

    # Sync GPU if available
    if device.type == "cuda":
        torch.cuda.synchronize()

    # Benchmark
    times = []
    with torch.no_grad():
        for _ in range(runs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0  = time.perf_counter()
            out = model(inp)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1  = time.perf_counter()
            times.append((t1 - t0) * 1000)  # ms

    return {
        "mean_ms"  : np.mean(times),
        "std_ms"   : np.std(times),
        "min_ms"   : np.min(times),
        "max_ms"   : np.max(times),
        "fps"      : 1000 / np.mean(times),
    }


def benchmark_onnx(onnx_path, dummy_input_np, provider, warmup=10, runs=50):
    """Benchmark ONNX Runtime inference."""
    try:
        import onnxruntime as ort
    except ImportError:
        return None

    sess_options                           = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_options,
                                providers=[provider])

    input_name = sess.get_inputs()[0].name

    # Warmup
    for _ in range(warmup):
        _ = sess.run(None, {input_name: dummy_input_np})

    # Benchmark
    times = []
    for _ in range(runs):
        t0  = time.perf_counter()
        out = sess.run(None, {input_name: dummy_input_np})
        t1  = time.perf_counter()
        times.append((t1 - t0) * 1000)

    return {
        "mean_ms" : np.mean(times),
        "std_ms"  : np.std(times),
        "min_ms"  : np.min(times),
        "max_ms"  : np.max(times),
        "fps"     : 1000 / np.mean(times),
    }


def print_results(label, results, reference_ms=None):
    if results is None:
        print(f"  {label:<30} UNAVAILABLE")
        return
    speedup = f"  {reference_ms/results['mean_ms']:.2f}x faster" if reference_ms else ""
    print(f"  {label:<30} "
          f"{results['mean_ms']:7.2f} ms  "
          f"({results['fps']:6.1f} fps)"
          f"{speedup}")


def main():
    args     = parse_args()
    img_size = tuple(args.img_size)
    H, W     = img_size
    B        = args.batch_size

    # ── Find ONNX model ───────────────────────────────────────────────────────
    if args.onnx:
        onnx_path = Path(args.onnx)
    else:
        onnx_dir  = PROJECT_ROOT / "onnx" / "models"
        onnx_files = list(onnx_dir.glob("*.onnx"))
        if not onnx_files:
            print(f"\n[ERROR] No ONNX model found in {onnx_dir}")
            print(f"  Run first: python onnx/export_segmentation.py")
            sys.exit(1)
        # Use most recently modified
        onnx_path = max(onnx_files, key=lambda p: p.stat().st_mtime)

    if not onnx_path.exists():
        print(f"[ERROR] ONNX model not found: {onnx_path}")
        sys.exit(1)

    backbone_name = args.backbone or detect_backbone(onnx_path)

    # ── Find PyTorch checkpoint ───────────────────────────────────────────────
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
    else:
        exp_name  = onnx_path.stem.rsplit("_", 2)[0] if "_256x256" in onnx_path.stem else onnx_path.stem
        ckpt_path = (PROJECT_ROOT / "experiments" / "checkpoints"
                     / exp_name / "segmentation_best.pth")
        if not ckpt_path.exists():
            # Try exp08 then exp07
            for exp in ["exp08_resnet50_ce_dice", "exp07_resnet34_ce_dice"]:
                p = PROJECT_ROOT / "experiments" / "checkpoints" / exp / "segmentation_best.pth"
                if p.exists():
                    ckpt_path = p
                    break

    print(f"\n{'═' * 60}")
    print(f"  PyTorch vs ONNX Runtime — Inference Benchmark")
    print(f"{'═' * 60}")
    print(f"  ONNX model   : {onnx_path.name}")
    print(f"  Backbone     : {backbone_name}")
    print(f"  Image size   : {img_size}")
    print(f"  Batch size   : {B}")
    print(f"  Warmup runs  : {args.warmup}")
    print(f"  Benchmark    : {args.runs} runs")

    # ── Dummy input ───────────────────────────────────────────────────────────
    dummy_pt  = torch.randn(B, 3, H, W)
    dummy_np  = dummy_pt.numpy()

    # ── Load PyTorch model ────────────────────────────────────────────────────
    print(f"\nLoading PyTorch model...")
    pt_model = DeepLabV3Plus(backbone_name, num_classes=19,
                             output_stride=16, img_size=img_size)

    if ckpt_path.exists():
        ckpt  = torch.load(ckpt_path, map_location="cpu")
        state = ckpt["model"]
        backbone_state = {k.replace("backbone.", ""): v
                          for k, v in state.items() if k.startswith("backbone.")}
        head_state     = {k.replace("head.", ""): v
                          for k, v in state.items() if k.startswith("head.")}
        pt_model.backbone.load_state_dict(backbone_state, strict=False)
        pt_model.head.load_state_dict(head_state, strict=False)
        print(f"  Checkpoint loaded ✓")
    else:
        print(f"  No checkpoint found — using random weights (for speed test only)")

    # ── Run benchmarks ────────────────────────────────────────────────────────
    print(f"\n{'─' * 60}")
    print(f"  {'Backend':<30} {'Latency':>10}  {'Throughput':>12}  {'Speedup'}")
    print(f"{'─' * 60}")

    results = {}

    # PyTorch CPU
    print(f"  Running PyTorch CPU...")
    cpu_device      = torch.device("cpu")
    results["pt_cpu"] = benchmark_pytorch(pt_model, dummy_pt, cpu_device,
                                           args.warmup, args.runs)
    ref_ms = results["pt_cpu"]["mean_ms"]
    print_results("PyTorch (CPU)", results["pt_cpu"])

    # PyTorch GPU
    if torch.cuda.is_available():
        print(f"  Running PyTorch GPU...")
        gpu_device        = torch.device("cuda")
        results["pt_gpu"] = benchmark_pytorch(pt_model, dummy_pt, gpu_device,
                                               args.warmup, args.runs)
        print_results("PyTorch (GPU)", results["pt_gpu"], ref_ms)

    # ONNX CPU
    print(f"  Running ONNX Runtime CPU...")
    results["onnx_cpu"] = benchmark_onnx(onnx_path, dummy_np,
                                          "CPUExecutionProvider",
                                          args.warmup, args.runs)
    print_results("ONNX Runtime (CPU)", results["onnx_cpu"], ref_ms)

    # ONNX GPU
    try:
        import onnxruntime as ort
        if "CUDAExecutionProvider" in ort.get_available_providers():
            print(f"  Running ONNX Runtime GPU...")
            results["onnx_gpu"] = benchmark_onnx(onnx_path, dummy_np,
                                                   "CUDAExecutionProvider",
                                                   args.warmup, args.runs)
            print_results("ONNX Runtime (GPU)", results["onnx_gpu"], ref_ms)
    except ImportError:
        pass

    print(f"{'─' * 60}")

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n  Summary:")
    print(f"  Reference (PyTorch CPU): {results['pt_cpu']['mean_ms']:.2f} ms")

    if results.get("onnx_cpu"):
        speedup = results["pt_cpu"]["mean_ms"] / results["onnx_cpu"]["mean_ms"]
        print(f"  ONNX CPU speedup      : {speedup:.2f}x")

    if results.get("pt_gpu"):
        speedup = results["pt_cpu"]["mean_ms"] / results["pt_gpu"]["mean_ms"]
        print(f"  GPU speedup (PyTorch) : {speedup:.2f}x")

    if results.get("onnx_gpu"):
        speedup = results["pt_cpu"]["mean_ms"] / results["onnx_gpu"]["mean_ms"]
        print(f"  GPU speedup (ONNX)    : {speedup:.2f}x")

    # ── Model size ────────────────────────────────────────────────────────────
    print(f"\n  Model sizes:")
    onnx_mb = onnx_path.stat().st_size / 1024 / 1024
    print(f"  ONNX model : {onnx_mb:.1f} MB")

    if ckpt_path.exists():
        ckpt_mb = ckpt_path.stat().st_size / 1024 / 1024
        print(f"  PyTorch checkpoint : {ckpt_mb:.1f} MB")

    print(f"\n{'═' * 60}")
    print(f"  Benchmark complete")
    print(f"{'═' * 60}\n")


if __name__ == "__main__":
    main()