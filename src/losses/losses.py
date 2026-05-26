"""
losses.py
────────────────────────────────────────────────────────────────────────────────
Loss Functions — Semantic Segmentation
Project: Autonomous Perception — Object Detection & Semantic Segmentation

Losses implemented:
    1. CrossEntropyLoss  — standard per-pixel classification loss
                           supports label_smoothing and class_weights
    2. FocalLoss         — downweights easy pixels, focuses on hard ones
    3. DiceLoss          — overlap-based, handles class imbalance
                           vectorised — no Python loop over classes
    4. SegmentationLoss  — combined wrapper, all variants controlled by config

Experiment mapping:
    exp01: CE only                        baseline
    exp02: CE + Dice                      rare class improvement
    exp03: CE only, MobileNetV2 backbone  backbone comparison
    exp04: CE + label_smoothing=0.1       regularisation
    exp05: Focal + Dice                   hard example focus + class balance
    exp06: CE + class_weights             frequency-based weighting after EDA
────────────────────────────────────────────────────────────────────────────────
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# CrossEntropyLoss
# ─────────────────────────────────────────────────────────────────────────────
class CrossEntropyLoss(nn.Module):
    """
    Standard per-pixel cross-entropy loss for semantic segmentation.

    Formula:
        CE = -log(p_correct_class)  averaged over all valid pixels

    Enhancements:
        label_smoothing : prevents overconfidence — correct class target
                          becomes (1 - smoothing) instead of 1.0
                          Regularises the model, improves mIoU ~0.5-1%
                          on small datasets like our 248-image subset.

        class_weights   : inverse frequency weights from EDA pixel counts
                          upweights rare classes (train, bicycle, rider)
                          computed via compute_class_weights() after EDA

    Args:
        num_classes     : number of semantic classes (19 for Cityscapes)
        ignore_index    : void pixel label to exclude from loss (255)
        class_weights   : optional (num_classes,) weight tensor
        label_smoothing : 0.0 = standard CE, 0.1 = recommended
    """

    def __init__(
        self,
        num_classes     : int          = 19,
        ignore_index    : int          = 255,
        class_weights   : torch.Tensor = None,
        label_smoothing : float        = 0.0,
    ):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss(
            weight          = class_weights,
            ignore_index    = ignore_index,
            reduction       = "mean",
            label_smoothing = label_smoothing,
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits  : (B, num_classes, H, W) float32 — raw logits (no softmax)
            targets : (B, H, W) int64 — class indices

        Returns:
            scalar loss
        """
        assert logits.shape[0]   == targets.shape[0], \
            f"Batch mismatch: logits {logits.shape[0]} vs targets {targets.shape[0]}"
        assert logits.shape[-2:] == targets.shape[-2:], \
            f"Spatial mismatch: logits {logits.shape[-2:]} vs targets {targets.shape[-2:]}"
        return self.criterion(logits, targets)


# ─────────────────────────────────────────────────────────────────────────────
# FocalLoss
# ─────────────────────────────────────────────────────────────────────────────
class FocalLoss(nn.Module):
    """
    Focal Loss — Lin et al. (RetinaNet, 2017).

    Addresses easy/hard pixel imbalance by downweighting easy pixels
    so the model focuses on hard ones (boundaries, rare classes).

    Formula:
        FL = -(1 - p_correct)^gamma × log(p_correct)

        gamma=0 → standard CrossEntropy
        gamma=2 → recommended — hard pixels get 4x more weight than easy ones

    Why useful for segmentation:
        Road pixels become easy after a few epochs — focal loss
        automatically reduces their gradient contribution.
        Boundary pixels between classes are always hard — focal
        loss maintains strong gradient signal on them throughout.

    Args:
        num_classes     : number of classes (19)
        ignore_index    : void pixel label (255)
        gamma           : focusing parameter (default 2.0)
        alpha           : optional per-class weight tensor
        label_smoothing : applied before focal weighting
    """

    def __init__(
        self,
        num_classes     : int          = 19,
        ignore_index    : int          = 255,
        gamma           : float        = 2.0,
        alpha           : torch.Tensor = None,
        label_smoothing : float        = 0.0,
    ):
        super().__init__()
        self.num_classes     = num_classes
        self.ignore_index    = ignore_index
        self.gamma           = gamma
        self.alpha           = alpha
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits  : (B, num_classes, H, W) float32
            targets : (B, H, W) int64

        Returns:
            scalar focal loss
        """
        B, C, H, W = logits.shape

        # Flatten spatial dims
        logits_flat  = logits.permute(0, 2, 3, 1).reshape(-1, C)
        targets_flat = targets.reshape(-1)

        # Exclude void pixels
        valid_mask   = targets_flat != self.ignore_index
        logits_flat  = logits_flat[valid_mask]
        targets_flat = targets_flat[valid_mask]

        if logits_flat.shape[0] == 0:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)

        # Per-pixel CE loss (with optional label smoothing)
        ce_loss = F.cross_entropy(
            logits_flat, targets_flat,
            weight          = self.alpha,
            reduction       = "none",
            label_smoothing = self.label_smoothing,
        )

        # p_correct — softmax probability assigned to correct class
        probs     = F.softmax(logits_flat, dim=1)
        p_correct = probs.gather(1, targets_flat.unsqueeze(1)).squeeze(1)

        # Focal weighting
        focal_weight = (1.0 - p_correct) ** self.gamma
        return (focal_weight * ce_loss).mean()


# ─────────────────────────────────────────────────────────────────────────────
# DiceLoss — vectorised
# ─────────────────────────────────────────────────────────────────────────────
class DiceLoss(nn.Module):
    """
    Soft Dice Loss — vectorised (no Python loop over classes).

    Dice = (2 × |pred ∩ gt|) / (|pred| + |gt|)  per class
    Loss = 1 - mean(Dice_c)  averaged over all C classes equally

    Why vectorised:
        Loop version   : 19 iterations × tensor ops = slow on GPU
        Vectorised     : single batched op = ~10x faster on Colab T4
        At 512×512, batch=8 on T4: ~200ms/step difference

    Why Dice helps:
        CE weights pixels by frequency → road dominates gradient
        Dice weights classes equally → train/bicycle same gradient as road
        regardless of pixel count

    Args:
        num_classes  : number of classes (19)
        ignore_index : void pixel label (255)
        smooth       : numerical stability constant (default 1.0)
    """

    def __init__(
        self,
        num_classes  : int   = 19,
        ignore_index : int   = 255,
        smooth       : float = 1.0,
    ):
        super().__init__()
        self.num_classes  = num_classes
        self.ignore_index = ignore_index
        self.smooth       = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits  : (B, C, H, W) float32 — raw logits
            targets : (B, H, W)    int64   — class indices

        Returns:
            scalar Dice loss
        """
        B, C, H, W = logits.shape

        probs = F.softmax(logits, dim=1)           # (B, C, H, W)

        # Valid pixel mask
        valid        = (targets != self.ignore_index)   # (B, H, W)
        targets_safe = targets.clone()
        targets_safe[~valid] = 0                   # safe — masked out below

        # One-hot encode: (B, H, W) → (B, C, H, W)
        targets_one_hot = F.one_hot(targets_safe, num_classes=C)
        targets_one_hot = targets_one_hot.permute(0, 3, 1, 2).float()

        # Zero out void pixels in both pred and gt
        valid_exp       = valid.unsqueeze(1).float()
        probs           = probs * valid_exp
        targets_one_hot = targets_one_hot * valid_exp

        # Flatten spatial: (B, C, H*W)
        probs_flat = probs.view(B, C, -1)
        gt_flat    = targets_one_hot.view(B, C, -1)

        # Vectorised Dice over all classes simultaneously
        intersection   = (probs_flat * gt_flat).sum(dim=2)         # (B, C)
        union          = probs_flat.sum(dim=2) + gt_flat.sum(dim=2)
        dice_per_class = (2.0 * intersection + self.smooth) / (union + self.smooth)

        return 1.0 - dice_per_class.mean()


# ─────────────────────────────────────────────────────────────────────────────
# SegmentationLoss — combined wrapper
# ─────────────────────────────────────────────────────────────────────────────
class SegmentationLoss(nn.Module):
    """
    Combined segmentation loss — all experiment variants controlled by config.

    Formula:
        total = primary + dice_weight × dice + aux_weight × aux

    Where primary is CrossEntropy or FocalLoss depending on use_focal.

    Returns (total, primary, dice, aux) — all four logged separately
    in TensorBoard for full experiment diagnostics.

    Args:
        num_classes     : number of classes (19)
        ignore_index    : void pixel label (255)
        aux_weight      : auxiliary loss weight — 0.0 for DeepLabV3+
        use_dice        : add Dice component
        dice_weight     : weight for Dice (default 0.5)
        use_focal       : use Focal instead of CE as primary loss
        focal_gamma     : focal gamma parameter (default 2.0)
        label_smoothing : applied to CE or Focal (default 0.0)
        class_weights   : optional inverse-frequency weight tensor
    """

    def __init__(
        self,
        num_classes     : int          = 19,
        ignore_index    : int          = 255,
        aux_weight      : float        = 0.0,
        use_dice        : bool         = False,
        dice_weight     : float        = 0.5,
        use_focal       : bool         = False,
        focal_gamma     : float        = 2.0,
        label_smoothing : float        = 0.0,
        class_weights   : torch.Tensor = None,
    ):
        super().__init__()
        self.aux_weight  = aux_weight
        self.use_dice    = use_dice
        self.dice_weight = dice_weight

        # Primary loss
        if use_focal:
            self.primary = FocalLoss(
                num_classes     = num_classes,
                ignore_index    = ignore_index,
                gamma           = focal_gamma,
                alpha           = class_weights,
                label_smoothing = label_smoothing,
            )
        else:
            self.primary = CrossEntropyLoss(
                num_classes     = num_classes,
                ignore_index    = ignore_index,
                class_weights   = class_weights,
                label_smoothing = label_smoothing,
            )

        # Dice loss
        self.dice = DiceLoss(num_classes, ignore_index) if use_dice else None

        # CE for auxiliary head (always CE regardless of primary choice)
        self.ce_for_aux = CrossEntropyLoss(
            num_classes  = num_classes,
            ignore_index = ignore_index,
        )

    def forward(
        self,
        main_out : torch.Tensor,
        aux_out  : torch.Tensor,
        targets  : torch.Tensor,
    ) -> tuple:
        """
        Args:
            main_out : (B, num_classes, H, W)     — final output
            aux_out  : (B, num_classes, H/8, W/8) — auxiliary output or None
            targets  : (B, H, W) int64            — ground-truth masks

        Returns:
            (total_loss, primary_loss, dice_loss, aux_loss)

            total_loss   : scalar — used for backward()
            primary_loss : CE or Focal — logged as Loss/primary
            dice_loss    : Dice component — logged as Loss/dice
            aux_loss     : auxiliary component — logged as Loss/aux
        """
        zero = torch.tensor(0.0, device=main_out.device)

        # Primary
        primary_loss = self.primary(main_out, targets)

        # Dice
        dice_loss = self.dice(main_out, targets) if self.use_dice else zero

        # Auxiliary
        if aux_out is not None:
            aux_h, aux_w = aux_out.shape[-2:]
            aux_targets  = F.interpolate(
                targets.unsqueeze(1).float(),
                size = (aux_h, aux_w),
                mode = "nearest",
            ).squeeze(1).long()
            aux_loss = self.ce_for_aux(aux_out, aux_targets)
        else:
            aux_loss = zero

        # Total
        total_loss = (primary_loss
                      + self.dice_weight * dice_loss
                      + self.aux_weight  * aux_loss)

        return total_loss, primary_loss, dice_loss, aux_loss


# ─────────────────────────────────────────────────────────────────────────────
# Utility — compute class weights from EDA pixel counts
# ─────────────────────────────────────────────────────────────────────────────
def compute_class_weights(
    pixel_counts : dict,
    num_classes  : int = 19,
    device       : str = "cpu",
) -> torch.Tensor:
    """
    Compute inverse-frequency class weights from EDA pixel counts.

    Formula:
        freq_c   = pixel_counts[c] / total_pixels
        weight_c = 1 / (freq_c + eps)
        weight_c = weight_c / mean(weight_c)   normalised so mean = 1.0

    Usage — after running EDA Cell 16:
        from src.losses.losses import compute_class_weights
        weights   = compute_class_weights(pixel_counts, num_classes=19)
        criterion = SegmentationLoss(..., class_weights=weights.to(device))

    Args:
        pixel_counts : dict {train_id: pixel_count} from EDA Cell 16
        num_classes  : 19 for Cityscapes
        device       : "cpu" or "cuda"

    Returns:
        (num_classes,) float tensor — normalised inverse frequency weights
    """
    counts  = torch.tensor(
        [float(pixel_counts.get(i, 1)) for i in range(num_classes)],
        dtype = torch.float32,
    )
    freq    = counts / counts.sum()
    weights = 1.0 / (freq + 1e-6)
    weights = weights / weights.mean()
    return weights.to(device)


# ─────────────────────────────────────────────────────────────────────────────
# Verification — python src/losses/losses.py
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\nVerifying all loss functions...\n")

    B, C, H, W = 2, 19, 256, 256
    main_out   = torch.randn(B, C, H, W)
    aux_out    = torch.randn(B, C, H // 8, W // 8)
    targets    = torch.randint(0, C, (B, H, W))
    targets[0, :10, :10] = 255

    tests = [
        ("exp01 — CE only",
         dict(use_focal=False, use_dice=False, label_smoothing=0.0)),
        ("exp02 — CE + Dice",
         dict(use_focal=False, use_dice=True,  dice_weight=0.5)),
        ("exp04 — CE + label smoothing",
         dict(use_focal=False, use_dice=False, label_smoothing=0.1)),
        ("exp05 — Focal + Dice",
         dict(use_focal=True,  focal_gamma=2.0, use_dice=True, dice_weight=0.5)),
        ("exp06 — CE + class weights",
         dict(use_focal=False, use_dice=False,
              class_weights=torch.ones(C) * 0.5)),
    ]

    for name, kwargs in tests:
        crit = SegmentationLoss(num_classes=C, ignore_index=255, **kwargs)
        total, primary, dice, aux = crit(main_out, aux_out, targets)
        print(f"  {name}")
        print(f"    total={total.item():.4f}  primary={primary.item():.4f}  "
              f"dice={dice.item():.4f}  aux={aux.item():.4f}")
        main_g = torch.randn(B, C, H, W, requires_grad=True)
        t, _, _, _ = crit(main_g, None, targets)
        t.backward()
        assert main_g.grad is not None
        print(f"    backward ✓\n")

    print("  compute_class_weights")
    fake = {i: max(100, (19-i)*10000) for i in range(19)}
    w    = compute_class_weights(fake)
    print(f"    shape={w.shape}  min={w.min():.3f}  max={w.max():.3f}  "
          f"mean={w.mean():.3f}")
    print(f"    rare(id=18)={w[18]:.3f}  common(id=0)={w[0]:.3f}")
    print(f"    ✓\n")
    print("  All tests passed.")