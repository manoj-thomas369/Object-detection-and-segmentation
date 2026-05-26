"""
compute_class_weights.py
────────────────────────────────────────────────────────────────────────────────
Compute inverse-frequency class weights from EDA pixel counts.

What this does:
    Reads pixel_counts.json produced by EDA Cell 16 and computes
    inverse-frequency weights for each of the 19 Cityscapes training classes.

    Formula:
        freq_c   = pixel_count_c / total_pixels
        weight_c = 1 / (freq_c + eps)
        weight_c = weight_c / mean(weight_c)   normalised so mean = 1.0

    Output: experiments/class_weights.pt  (torch tensor, shape [19])

Why this matters:
    road    = 33.2% of pixels → weight = 0.28  (downweighted)
    train   = 0.005% of pixels → weight = ~18   (heavily upweighted)
    Without this, CE loss is dominated by road/building/vegetation and
    the model learns to ignore rare classes entirely.

Usage:
    Run AFTER EDA Cell 16 has generated pixel_counts.json:
    python scripts/compute_class_weights.py

    Then set use_class_weights: true in configs/exp06_class_weights.yaml
────────────────────────────────────────────────────────────────────────────────
"""

import json
import torch
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

# Cityscapes class names — index = train_id
CLASS_NAMES = [
    "road", "sidewalk", "building", "wall", "fence", "pole",
    "traffic_light", "traffic_sign", "vegetation", "terrain",
    "sky", "person", "rider", "car", "truck", "bus",
    "train", "motorcycle", "bicycle",
]


def compute_class_weights(
    pixel_counts : dict,
    num_classes  : int   = 19,
    eps          : float = 1e-6,
) -> torch.Tensor:
    """
    Inverse-frequency class weights.

    Args:
        pixel_counts : {train_id (str or int): pixel_count}
        num_classes  : 19 for Cityscapes
        eps          : small constant for numerical stability

    Returns:
        (num_classes,) float32 tensor, normalised so mean = 1.0
    """
    counts = torch.tensor(
        [float(pixel_counts.get(str(i), pixel_counts.get(i, 1)))
         for i in range(num_classes)],
        dtype = torch.float32,
    )
    freq    = counts / counts.sum()
    weights = 1.0 / (freq + eps)
    weights = weights / weights.mean()   # normalise — mean weight = 1.0
    return weights


def main():
    # ── Load pixel counts from EDA ────────────────────────────────────────────
    counts_path = PROJECT_ROOT / "experiments" / "pixel_counts.json"
    if not counts_path.exists():
        print(f"\n  [ERROR] {counts_path} not found.")
        print("  Run EDA notebook Cell 16 first, then add this cell at the end:")
        print()
        print("    import json")
        print("    save_path = PROJECT_ROOT / 'experiments' / 'pixel_counts.json'")
        print("    save_path.parent.mkdir(parents=True, exist_ok=True)")
        print("    with open(save_path, 'w') as f:")
        print("        json.dump({str(k): v for k, v in pixel_counts.items()}, f)")
        print()
        sys.exit(1)

    with open(counts_path) as f:
        pixel_counts = json.load(f)

    print(f"\n{'═' * 55}")
    print(f"  Computing Class Weights from EDA Pixel Counts")
    print(f"{'═' * 55}\n")

    # ── Compute weights ───────────────────────────────────────────────────────
    weights = compute_class_weights(pixel_counts, num_classes=19)

    total_pixels = sum(float(v) for v in pixel_counts.values())

    # ── Print table ───────────────────────────────────────────────────────────
    print(f"  {'ID':<5} {'Class':<18} {'Pixels':>12} {'%':>8} {'Weight':>8}")
    print(f"  {'─'*55}")
    for i in range(19):
        count  = float(pixel_counts.get(str(i), 0))
        pct    = count / total_pixels * 100
        weight = weights[i].item()
        flag   = " ←" if weight > 5 else ""
        print(f"  {i:<5} {CLASS_NAMES[i]:<18} {count:>12,.0f} "
              f"{pct:>7.3f}% {weight:>8.3f}{flag}")

    print(f"\n  Summary:")
    print(f"    min weight : {weights.min():.3f}  ({CLASS_NAMES[weights.argmin()]})")
    print(f"    max weight : {weights.max():.3f}  ({CLASS_NAMES[weights.argmax()]})")
    print(f"    mean weight: {weights.mean():.3f}  (always 1.0 after normalisation)")

    # ── Save ──────────────────────────────────────────────────────────────────
    save_path = PROJECT_ROOT / "experiments" / "class_weights.pt"
    torch.save(weights, save_path)
    print(f"\n  Saved → {save_path}")

    # ── Verify it loads correctly ─────────────────────────────────────────────
    loaded = torch.load(save_path)
    assert loaded.shape == torch.Size([19]), "Shape mismatch after save/load"
    assert abs(loaded.mean().item() - 1.0) < 1e-4, "Mean not 1.0 after save/load"
    print(f"  Verified: shape={loaded.shape}  mean={loaded.mean():.4f}  ✓")
    print(f"\n  Ready for exp06:")
    print(f"  python scripts/train.py --config configs/exp06_class_weights.yaml")
    print(f"{'═' * 55}\n")


if __name__ == "__main__":
    main()