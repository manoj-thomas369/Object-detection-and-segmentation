"""
export_detection.py
────────────────────────────────────────────────────────────────────────────────
ONNX Export + Benchmark — SSD Detection Model
Project: Autonomous Perception — Object Detection & Semantic Segmentation

What this does:
    1. Loads best checkpoint from detection experiment
    2. Exports to ONNX format
    3. Verifies ONNX output matches PyTorch output
    4. Benchmarks:
        - PyTorch CPU
        - PyTorch GPU
        - ONNX Runtime CPU
        - ONNX Runtime GPU (if available)
    5. Compares model sizes

Usage:
    python onnx/export_detection.py --config configs/detection_exp02.yaml
    python onnx/export_detection.py --config configs/detection_exp05.yaml
────────────────────────────────────────────────────────────────────────────────
"""

import os
import sys
import time
import argparse
import numpy as np
import torch
import yaml
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.models.detection_model import get_detection_model


def parse_args():
    parser = argparse.ArgumentParser(description="Export SSD detection to ONNX")
    parser.add_argument("--config", type=str, required=True,
                        help="Path to config YAML")
    parser.add_argument("--opset", type=int, default=17,
                        help="ONNX opset version (default 17)")
    parser.add_argument("--warmup", type=int, default=10,
                        help="Warmup runs for benchmark")
    parser.add_argument("--runs", type=int, default=50,
                        help="Benchmark runs")
    return parser.parse_args()


def benchmark_pytorch(model, dummy_input, device, n_warmup=10, n_runs=50):
    """Benchmark PyTorch inference."""
    model.eval()
    inp = [dummy_input.to(device)]

    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(inp)

    if device.type == "cuda":
        torch.cuda.synchronize()

    times = []
    with torch.no_grad():
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _  = model(inp)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000)

    return float(np.mean(times))


def benchmark_onnx(session, dummy_np, input_name, n_warmup=10, n_runs=50):
    """Benchmark ONNX Runtime inference."""
    for _ in range(n_warmup):
        _ = session.run(None, {input_name: dummy_np})

    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _  = session.run(None, {input_name: dummy_np})
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)

    return float(np.mean(times))


def main():
    args   = parse_args()
    config = yaml.safe_load(open(args.config))

    run_name       = config["run_name"]
    backbone_name  = config["model"]["backbone"]
    num_classes    = config["model"]["num_classes"]
    img_size_model = config["model"].get("img_size", 512)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'=' * 60}")
    print(f"  ONNX Export — Detection Model")
    print(f"{'=' * 60}")
    print(f"  Run name  : {run_name}")
    print(f"  Backbone  : {backbone_name}")
    print(f"  Image size: {img_size_model}x{img_size_model}")
    print(f"  Opset     : {args.opset}")
    print(f"  Device    : {device}")
    print(f"{'=' * 60}\n")

    # ── Load model ────────────────────────────────────────────────────────────
    print("Building model...")
    model = get_detection_model(
        backbone_name  = backbone_name,
        num_classes    = num_classes,
        pretrained     = False,
        img_size       = img_size_model,
        score_thresh   = 0.05,
        nms_thresh     = 0.45,
        max_detections = 200,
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

    # ── Dummy input ───────────────────────────────────────────────────────────
    dummy = torch.randn(3, img_size_model, img_size_model).to(device)

    # ── Compute PyTorch reference output ─────────────────────────────────────
    print("Computing PyTorch reference output...")
    with torch.no_grad():
        # SSD needs batch processing — we export backbone+heads only
        # Extract features through model in eval mode
        x = dummy.unsqueeze(0)   # (1, 3, H, W)

        # Test forward pass works
        ref_preds = model([dummy])
        print(f"  PyTorch boxes shape : {ref_preds[0]['boxes'].shape}")
        print(f"  PyTorch scores shape: {ref_preds[0]['scores'].shape}\n")

    # ── ONNX Export ───────────────────────────────────────────────────────────
    # Export the backbone + prediction heads (without NMS for ONNX compatibility)
    # We export a wrapper that returns raw cls_preds and box_preds
    class SSDExportWrapper(torch.nn.Module):
        """Wrapper that exports backbone + heads without NMS."""
        def __init__(self, ssd_model):
            super().__init__()
            self.model = ssd_model

        def forward(self, x):
            # x: (1, 3, H, W)
            B = x.shape[0]
            f1, f2 = self.model._extract_features(x)
            extra   = self.model.extras(f2)
            feature_maps = [f1, f2] + extra

            all_cls = []
            all_box = []
            for feat, head in zip(feature_maps, self.model.heads):
                cls, box = head(feat)
                all_cls.append(cls)
                all_box.append(box)

            cls_preds = torch.cat(all_cls, dim=1)  # (1, N, num_classes)
            box_preds = torch.cat(all_box, dim=1)  # (1, N, 4)
            return cls_preds, box_preds

    wrapper = SSDExportWrapper(model).to(device)
    wrapper.eval()

    onnx_dir  = PROJECT_ROOT / "onnx" / "models"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = onnx_dir / f"{run_name}_{img_size_model}x{img_size_model}.onnx"

    print(f"Exporting to ONNX (opset {args.opset})...")
    dummy_batch = dummy.unsqueeze(0)  # (1, 3, H, W)

    torch.onnx.export(
        wrapper,
        dummy_batch,
        str(onnx_path),
        opset_version    = args.opset,
        input_names      = ["input"],
        output_names     = ["cls_preds", "box_preds"],
        dynamic_axes     = {
            "input"    : {0: "batch_size"},
            "cls_preds": {0: "batch_size"},
            "box_preds": {0: "batch_size"},
        },
        do_constant_folding = True,
    )

    onnx_size_mb = onnx_path.stat().st_size / (1024 * 1024)
    ckpt_size_mb = ckpt_path.stat().st_size / (1024 * 1024)
    print(f"  Exported ✓ → {onnx_path.name}")
    print(f"  File size : {onnx_size_mb:.1f} MB\n")

    # ── Verify ONNX ───────────────────────────────────────────────────────────
    print("Verifying with ONNX Runtime...")
    try:
        import onnxruntime as ort
        import onnx
        onnx.checker.check_model(str(onnx_path))

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = \
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        sess_cpu = ort.InferenceSession(
            str(onnx_path),
            sess_options = sess_options,
            providers    = ["CPUExecutionProvider"],
        )

        input_name = sess_cpu.get_inputs()[0].name
        dummy_np   = dummy_batch.cpu().numpy()

        # Compare outputs
        with torch.no_grad():
            pt_cls, pt_box = wrapper(dummy_batch)
        ort_cls, ort_box = sess_cpu.run(None, {input_name: dummy_np})

        max_diff_cls = float(np.abs(pt_cls.cpu().numpy() - ort_cls).max())
        max_diff_box = float(np.abs(pt_box.cpu().numpy() - ort_box).max())

        print(f"  Max diff cls : {max_diff_cls:.8f}  (should be < 0.001)")
        print(f"  Max diff box : {max_diff_box:.8f}  (should be < 0.001)")

        if max_diff_cls < 0.001 and max_diff_box < 0.001:
            print(f"  Verification PASSED ✓\n")
        else:
            print(f"  Verification WARNING — diff > 0.001\n")

    except ImportError:
        print("  [WARN] onnxruntime not installed — skipping verification")
        print("  Install: pip install onnxruntime-gpu\n")
        return

    # ── Benchmark ─────────────────────────────────────────────────────────────
    print(f"{'─' * 60}")
    print(f"  Benchmarking  (warmup={args.warmup}, runs={args.runs})")
    print(f"{'─' * 60}")

    results = {}

    # PyTorch CPU
    print("  Running PyTorch CPU...")
    model_cpu = get_detection_model(backbone_name, num_classes, False,
                                     img_size_model).cpu()
    model_cpu.load_state_dict(ckpt["model"])
    model_cpu.eval()
    ms_pt_cpu = benchmark_pytorch(model_cpu, dummy.cpu(),
                                   torch.device("cpu"), args.warmup, args.runs)
    results["PyTorch CPU"] = ms_pt_cpu
    print(f"  PyTorch (CPU)         {ms_pt_cpu:8.2f} ms  ({1000/ms_pt_cpu:6.1f} fps)")

    # PyTorch GPU
    if torch.cuda.is_available():
        print("  Running PyTorch GPU...")
        ms_pt_gpu = benchmark_pytorch(model, dummy.to(device),
                                       device, args.warmup, args.runs)
        results["PyTorch GPU"] = ms_pt_gpu
        speedup = ms_pt_cpu / ms_pt_gpu
        print(f"  PyTorch (GPU)         {ms_pt_gpu:8.2f} ms  ({1000/ms_pt_gpu:6.1f} fps)"
              f"  {speedup:.2f}x faster")

    # ONNX CPU
    print("  Running ONNX CPU...")
    ms_onnx_cpu = benchmark_onnx(sess_cpu, dummy_np, input_name,
                                  args.warmup, args.runs)
    results["ONNX CPU"] = ms_onnx_cpu
    speedup_onnx = ms_pt_cpu / ms_onnx_cpu
    print(f"  ONNX Runtime (CPU)    {ms_onnx_cpu:8.2f} ms  ({1000/ms_onnx_cpu:6.1f} fps)"
          f"  {speedup_onnx:.2f}x faster")

    # ONNX GPU
    if "CUDAExecutionProvider" in ort.get_available_providers():
        print("  Running ONNX GPU...")
        sess_gpu = ort.InferenceSession(
            str(onnx_path),
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        ms_onnx_gpu = benchmark_onnx(sess_gpu, dummy_np, input_name,
                                      args.warmup, args.runs)
        results["ONNX GPU"] = ms_onnx_gpu
        speedup_onnx_gpu = ms_pt_cpu / ms_onnx_gpu
        print(f"  ONNX Runtime (GPU)    {ms_onnx_gpu:8.2f} ms  ({1000/ms_onnx_gpu:6.1f} fps)"
              f"  {speedup_onnx_gpu:.2f}x faster")

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print(f"  SUMMARY — {run_name}")
    print(f"{'=' * 60}")
    print(f"\n  Model sizes:")
    print(f"  PyTorch checkpoint : {ckpt_size_mb:.1f} MB")
    print(f"  ONNX model         : {onnx_size_mb:.1f} MB  "
          f"({ckpt_size_mb/onnx_size_mb:.1f}x smaller)")

    print(f"\n  Inference speed:")
    print(f"  Reference (PyTorch CPU) : {ms_pt_cpu:.2f} ms")
    if "PyTorch GPU" in results:
        print(f"  PyTorch GPU speedup     : {ms_pt_cpu/results['PyTorch GPU']:.2f}x")
    print(f"  ONNX CPU speedup        : {ms_pt_cpu/ms_onnx_cpu:.2f}x")
    if "ONNX GPU" in results:
        print(f"  ONNX GPU speedup        : {ms_pt_cpu/results['ONNX GPU']:.2f}x")

    print(f"\n  ONNX model saved:")
    print(f"  {onnx_path}")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()