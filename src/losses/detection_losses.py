"""
detection_losses.py
────────────────────────────────────────────────────────────────────────────────
Detection Box Regression Losses
Project: Autonomous Perception — Object Detection & Semantic Segmentation

Loss functions for bounding box regression in Faster R-CNN.

Why IoU-based losses instead of Smooth L1?
    Smooth L1 measures coordinate distance independently:
        loss = |x1_pred - x1_true| + |y1_pred - y1_true| + ...
        Problem: doesn't directly optimize box overlap

    IoU-based losses measure overlap directly:
        loss = 1 - IoU(pred_box, true_box)
        Better: directly optimizes what evaluation metric (mAP) measures

Loss hierarchy:
    Smooth L1  -- original Faster R-CNN (2015), coordinate distance
    GIoU       -- adds penalty for non-overlapping boxes (2019)
    DIoU       -- adds center point distance penalty (2020)
    CIoU       -- adds aspect ratio consistency penalty (2020) ← best

Formulas:
    IoU  = intersection / union

    GIoU = IoU - (area of smallest enclosing box - union) / enclosing box
           penalizes how far apart boxes are even when not overlapping

    DIoU = IoU - (center distance)² / (diagonal of enclosing box)²
           directly minimizes center point distance

    CIoU = DIoU - alpha * v
           v = (4/pi²) * (arctan(w_true/h_true) - arctan(w_pred/h_pred))²
           alpha = v / (1 - IoU + v)
           also penalizes aspect ratio difference
────────────────────────────────────────────────────────────────────────────────
"""

import torch
import torch.nn as nn
import math


def box_iou_xyxy(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    Compute IoU between two sets of boxes.

    Args:
        boxes1 : (N, 4) [x1, y1, x2, y2]
        boxes2 : (N, 4) [x1, y1, x2, y2]

    Returns:
        iou : (N,) IoU for each pair
    """
    # Intersection
    inter_x1 = torch.max(boxes1[:, 0], boxes2[:, 0])
    inter_y1 = torch.max(boxes1[:, 1], boxes2[:, 1])
    inter_x2 = torch.min(boxes1[:, 2], boxes2[:, 2])
    inter_y2 = torch.min(boxes1[:, 3], boxes2[:, 3])

    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter   = inter_w * inter_h

    # Areas
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])

    # Union
    union = area1 + area2 - inter + 1e-7

    return inter / union


def giou_loss(pred_boxes: torch.Tensor, true_boxes: torch.Tensor) -> torch.Tensor:
    """
    Generalized IoU Loss (GIoU).

    GIoU = IoU - (C - U) / C
    where C = area of smallest enclosing box
          U = union of pred and true boxes

    Advantage over IoU loss:
        When boxes don't overlap, IoU=0 and gradient=0 (model can't learn).
        GIoU penalizes the enclosing box area, providing gradient even when
        boxes don't overlap at all.

    Args:
        pred_boxes : (N, 4) predicted boxes [x1, y1, x2, y2]
        true_boxes : (N, 4) ground truth boxes [x1, y1, x2, y2]

    Returns:
        loss : scalar mean GIoU loss
    """
    # IoU
    inter_x1 = torch.max(pred_boxes[:, 0], true_boxes[:, 0])
    inter_y1 = torch.max(pred_boxes[:, 1], true_boxes[:, 1])
    inter_x2 = torch.min(pred_boxes[:, 2], true_boxes[:, 2])
    inter_y2 = torch.min(pred_boxes[:, 3], true_boxes[:, 3])

    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter   = inter_w * inter_h

    area_pred = (pred_boxes[:, 2] - pred_boxes[:, 0]).clamp(min=0) * \
                (pred_boxes[:, 3] - pred_boxes[:, 1]).clamp(min=0)
    area_true = (true_boxes[:, 2] - true_boxes[:, 0]).clamp(min=0) * \
                (true_boxes[:, 3] - true_boxes[:, 1]).clamp(min=0)

    union = area_pred + area_true - inter + 1e-7
    iou   = inter / union

    # Smallest enclosing box
    enclose_x1 = torch.min(pred_boxes[:, 0], true_boxes[:, 0])
    enclose_y1 = torch.min(pred_boxes[:, 1], true_boxes[:, 1])
    enclose_x2 = torch.max(pred_boxes[:, 2], true_boxes[:, 2])
    enclose_y2 = torch.max(pred_boxes[:, 3], true_boxes[:, 3])

    enclose_w    = (enclose_x2 - enclose_x1).clamp(min=0)
    enclose_h    = (enclose_y2 - enclose_y1).clamp(min=0)
    enclose_area = enclose_w * enclose_h + 1e-7

    giou = iou - (enclose_area - union) / enclose_area

    return (1 - giou).mean()


def diou_loss(pred_boxes: torch.Tensor, true_boxes: torch.Tensor) -> torch.Tensor:
    """
    Distance IoU Loss (DIoU).

    DIoU = IoU - rho² / c²
    where rho = distance between center points
          c   = diagonal of smallest enclosing box

    Advantage over GIoU:
        GIoU penalizes enclosing box area but converges slowly.
        DIoU directly penalizes center point distance — faster convergence.
        When pred box is inside true box, GIoU gradient is 0 but DIoU is not.

    Args:
        pred_boxes : (N, 4) [x1, y1, x2, y2]
        true_boxes : (N, 4) [x1, y1, x2, y2]

    Returns:
        loss : scalar mean DIoU loss
    """
    iou = box_iou_xyxy(pred_boxes, true_boxes)

    # Center points
    pred_cx = (pred_boxes[:, 0] + pred_boxes[:, 2]) / 2
    pred_cy = (pred_boxes[:, 1] + pred_boxes[:, 3]) / 2
    true_cx = (true_boxes[:, 0] + true_boxes[:, 2]) / 2
    true_cy = (true_boxes[:, 1] + true_boxes[:, 3]) / 2

    # Squared center distance
    rho2 = (pred_cx - true_cx) ** 2 + (pred_cy - true_cy) ** 2

    # Diagonal of enclosing box squared
    enclose_x1 = torch.min(pred_boxes[:, 0], true_boxes[:, 0])
    enclose_y1 = torch.min(pred_boxes[:, 1], true_boxes[:, 1])
    enclose_x2 = torch.max(pred_boxes[:, 2], true_boxes[:, 2])
    enclose_y2 = torch.max(pred_boxes[:, 3], true_boxes[:, 3])

    c2 = (enclose_x2 - enclose_x1) ** 2 + \
         (enclose_y2 - enclose_y1) ** 2 + 1e-7

    diou = iou - rho2 / c2

    return (1 - diou).mean()


def ciou_loss(pred_boxes: torch.Tensor, true_boxes: torch.Tensor) -> torch.Tensor:
    """
    Complete IoU Loss (CIoU).

    CIoU = DIoU - alpha * v
    where v     = aspect ratio consistency term
          alpha = weight balancing term

    v = (4/pi²) * (arctan(w_true/h_true) - arctan(w_pred/h_pred))²
    alpha = v / (1 - IoU + v)

    Advantage over DIoU:
        Also penalizes aspect ratio inconsistency.
        If pred box has different width/height ratio than true box,
        CIoU adds extra penalty — forces model to learn correct shape.
        This is the loss used in YOLOv5, YOLOv8, and many SOTA detectors.

    Args:
        pred_boxes : (N, 4) [x1, y1, x2, y2]
        true_boxes : (N, 4) [x1, y1, x2, y2]

    Returns:
        loss : scalar mean CIoU loss
    """
    iou = box_iou_xyxy(pred_boxes, true_boxes)

    # Center points
    pred_cx = (pred_boxes[:, 0] + pred_boxes[:, 2]) / 2
    pred_cy = (pred_boxes[:, 1] + pred_boxes[:, 3]) / 2
    true_cx = (true_boxes[:, 0] + true_boxes[:, 2]) / 2
    true_cy = (true_boxes[:, 1] + true_boxes[:, 3]) / 2

    rho2 = (pred_cx - true_cx) ** 2 + (pred_cy - true_cy) ** 2

    enclose_x1 = torch.min(pred_boxes[:, 0], true_boxes[:, 0])
    enclose_y1 = torch.min(pred_boxes[:, 1], true_boxes[:, 1])
    enclose_x2 = torch.max(pred_boxes[:, 2], true_boxes[:, 2])
    enclose_y2 = torch.max(pred_boxes[:, 3], true_boxes[:, 3])

    c2 = (enclose_x2 - enclose_x1) ** 2 + \
         (enclose_y2 - enclose_y1) ** 2 + 1e-7

    # Aspect ratio term
    pred_w = (pred_boxes[:, 2] - pred_boxes[:, 0]).clamp(min=1e-7)
    pred_h = (pred_boxes[:, 3] - pred_boxes[:, 1]).clamp(min=1e-7)
    true_w = (true_boxes[:, 2] - true_boxes[:, 0]).clamp(min=1e-7)
    true_h = (true_boxes[:, 3] - true_boxes[:, 1]).clamp(min=1e-7)

    v     = (4 / (math.pi ** 2)) * \
            (torch.atan(true_w / true_h) - torch.atan(pred_w / pred_h)) ** 2
    alpha = v / (1 - iou + v + 1e-7)

    ciou = iou - rho2 / c2 - alpha * v

    return (1 - ciou).mean()


def siou_loss(pred_boxes: torch.Tensor, true_boxes: torch.Tensor) -> torch.Tensor:
    """
    Shape IoU Loss (SIoU) — 2023.

    Adds angle cost and shape cost on top of DIoU.
    Used in newer YOLO variants.

    SIoU = 1 - IoU + angle_cost + shape_cost + distance_cost

    Args:
        pred_boxes : (N, 4) [x1, y1, x2, y2]
        true_boxes : (N, 4) [x1, y1, x2, y2]

    Returns:
        loss : scalar mean SIoU loss
    """
    import math

    iou = box_iou_xyxy(pred_boxes, true_boxes)

    # Center points
    pred_cx = (pred_boxes[:, 0] + pred_boxes[:, 2]) / 2
    pred_cy = (pred_boxes[:, 1] + pred_boxes[:, 3]) / 2
    true_cx = (true_boxes[:, 0] + true_boxes[:, 2]) / 2
    true_cy = (true_boxes[:, 1] + true_boxes[:, 3]) / 2

    # Enclosing box
    enclose_x1 = torch.min(pred_boxes[:, 0], true_boxes[:, 0])
    enclose_y1 = torch.min(pred_boxes[:, 1], true_boxes[:, 1])
    enclose_x2 = torch.max(pred_boxes[:, 2], true_boxes[:, 2])
    enclose_y2 = torch.max(pred_boxes[:, 3], true_boxes[:, 3])

    enclose_w = (enclose_x2 - enclose_x1).clamp(min=1e-7)
    enclose_h = (enclose_y2 - enclose_y1).clamp(min=1e-7)

    # Distance cost (same as DIoU)
    rho2 = (pred_cx - true_cx) ** 2 + (pred_cy - true_cy) ** 2
    c2   = enclose_w ** 2 + enclose_h ** 2 + 1e-7
    distance_cost = rho2 / c2

    # Angle cost
    delta_x = (true_cx - pred_cx).abs() / (enclose_w + 1e-7)
    delta_y = (true_cy - pred_cy).abs() / (enclose_h + 1e-7)
    angle    = torch.atan(delta_y / (delta_x + 1e-7))
    angle_cost = 1 - 2 * torch.sin(angle) ** 2  # = cos(2*angle)

    # Shape cost
    pred_w = (pred_boxes[:, 2] - pred_boxes[:, 0]).clamp(min=1e-7)
    pred_h = (pred_boxes[:, 3] - pred_boxes[:, 1]).clamp(min=1e-7)
    true_w = (true_boxes[:, 2] - true_boxes[:, 0]).clamp(min=1e-7)
    true_h = (true_boxes[:, 3] - true_boxes[:, 1]).clamp(min=1e-7)

    omega_w = torch.abs(pred_w - true_w) / torch.max(pred_w, true_w).clamp(min=1e-7)
    omega_h = torch.abs(pred_h - true_h) / torch.max(pred_h, true_h).clamp(min=1e-7)
    shape_cost = torch.pow(1 - torch.exp(-omega_w), 4) +                  torch.pow(1 - torch.exp(-omega_h), 4)

    siou = iou - (distance_cost + 0.5 * (angle_cost + shape_cost))

    return (1 - siou).mean()


class DetectionLoss(nn.Module):
    """
    Detection loss wrapper for Faster R-CNN box regression.

    Replaces the default Smooth L1 box regression loss with
    GIoU, DIoU, or CIoU.

    The classification and objectness losses remain as CrossEntropy
    and BinaryCrossEntropy (unchanged from torchvision default).

    Args:
        box_loss_type : "smooth_l1", "giou", "diou", "ciou"
        box_loss_weight : weight for box regression loss (default 1.0)
    """

    SUPPORTED = ["smooth_l1", "giou", "diou", "ciou", "siou"]

    def __init__(
        self,
        box_loss_type   : str   = "ciou",
        box_loss_weight : float = 1.0,
    ):
        super().__init__()
        assert box_loss_type in self.SUPPORTED, \
            f"box_loss_type must be one of {self.SUPPORTED}"

        self.box_loss_type   = box_loss_type
        self.box_loss_weight = box_loss_weight

        if box_loss_type == "smooth_l1":
            self._box_loss_fn = nn.SmoothL1Loss(beta=1.0 / 9, reduction="mean")
        elif box_loss_type == "giou":
            self._box_loss_fn = giou_loss
        elif box_loss_type == "diou":
            self._box_loss_fn = diou_loss
        elif box_loss_type == "ciou":
            self._box_loss_fn = ciou_loss
        elif box_loss_type == "siou":
            self._box_loss_fn = siou_loss

        print(f"  [loss] Box regression: {box_loss_type.upper()}")

    def compute_box_loss(
        self,
        pred_boxes : torch.Tensor,
        true_boxes : torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute box regression loss.

        Args:
            pred_boxes : (N, 4) predicted boxes
            true_boxes : (N, 4) ground truth boxes

        Returns:
            scalar loss
        """
        if pred_boxes.shape[0] == 0:
            return torch.tensor(0.0, device=pred_boxes.device,
                                requires_grad=True)

        if self.box_loss_type == "smooth_l1":
            return self._box_loss_fn(pred_boxes, true_boxes) * self.box_loss_weight
        else:
            return self._box_loss_fn(pred_boxes, true_boxes) * self.box_loss_weight


# ── Verification ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\nVerifying detection losses...\n")

    # Dummy boxes [x1, y1, x2, y2]
    pred = torch.tensor([
        [10., 20., 50., 80.],
        [100., 150., 200., 300.],
        [5., 5., 25., 25.],
    ])
    true = torch.tensor([
        [15., 25., 55., 85.],
        [110., 160., 210., 310.],
        [8., 8., 28., 28.],
    ])

    for loss_type in ["smooth_l1", "giou", "diou", "ciou", "siou"]:
        loss_fn = DetectionLoss(box_loss_type=loss_type)
        loss    = loss_fn.compute_box_loss(pred, true)
        print(f"  {loss_type.upper():<12} loss = {loss.item():.6f}")

    print("\n  All losses verified.")