"""
detection_model.py
────────────────────────────────────────────────────────────────────────────────
SSD (Single Shot MultiBox Detector) — Detection Model
Project: Autonomous Perception — Object Detection & Semantic Segmentation

Architecture: SSD
    Backbone → Feature maps at multiple scales → SSD heads → NMS → Predictions

Why SSD over Faster R-CNN for edge deployment?
    Faster R-CNN : two stage (RPN + detection head) → ~200ms CPU → 5fps
    SSD          : one stage (single forward pass)  → ~40ms CPU  → 25fps
    SSD + ONNX   : ~20ms CPU → 50fps → real-time capable on edge device

How SSD works:
    1. Backbone extracts feature maps at different scales
    2. At each scale, a small conv head predicts:
       - class scores for each anchor box
       - box offset (dx, dy, dw, dh) for each anchor box
    3. Anchors are fixed boxes of different sizes/ratios at each location
    4. NMS removes duplicate detections
    5. Final output: boxes + labels + scores

Anchor boxes:
    At each feature map location, k anchor boxes are placed
    Each anchor has a fixed size and aspect ratio
    Model predicts offsets from these anchors → final boxes
    Different feature map scales handle different object sizes:
      Large feature map (32x32) → small anchors → small objects
      Small feature map (1x1)   → large anchors → large objects

Supported backbones:
    resnet18     — 11M params, fast
    resnet34     — 21M params, deeper
    resnet50     — 25M params, best accuracy
    mobilenet_v2 — 3.4M params, edge-ready

Factory:
    model = get_detection_model("resnet50", num_classes=9)
────────────────────────────────────────────────────────────────────────────────
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.ops import box_convert, batched_nms
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.append(str(PROJECT_ROOT))


# ─────────────────────────────────────────────────────────────────────────────
# SSD Extra Feature Layers
# ─────────────────────────────────────────────────────────────────────────────
class SSDExtraLayers(nn.Module):
    """
    Extra conv layers added after backbone to produce
    additional feature maps at smaller spatial scales.
    These capture large objects that need bigger receptive fields.
    """
    def __init__(self, in_channels: int):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, 256, 1), nn.ReLU(inplace=True),
                nn.Conv2d(256, 512, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            ),
            nn.Sequential(
                nn.Conv2d(512, 128, 1), nn.ReLU(inplace=True),
                nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            ),
            nn.Sequential(
                nn.Conv2d(256, 128, 1), nn.ReLU(inplace=True),
                nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(inplace=True),
            ),
            nn.Sequential(
                nn.Conv2d(256, 128, 1), nn.ReLU(inplace=True),
                nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(inplace=True),
            ),
        ])

    def forward(self, x):
        extras = []
        for layer in self.layers:
            x = layer(x)
            extras.append(x)
        return extras


# ─────────────────────────────────────────────────────────────────────────────
# SSD Prediction Head
# ─────────────────────────────────────────────────────────────────────────────
class SSDHead(nn.Module):
    """
    Prediction head for one feature map scale.
    For each spatial location predicts:
        - num_anchors x num_classes class scores
        - num_anchors x 4 box offsets (dx, dy, dw, dh)
    """
    def __init__(self, in_channels: int, num_anchors: int, num_classes: int):
        super().__init__()
        self.cls_head    = nn.Conv2d(in_channels, num_anchors * num_classes, 3, padding=1)
        self.box_head    = nn.Conv2d(in_channels, num_anchors * 4, 3, padding=1)
        self.num_anchors = num_anchors
        self.num_classes = num_classes

    def forward(self, x):
        B, _, H, W = x.shape
        cls = self.cls_head(x).permute(0,2,3,1).contiguous().view(B, -1, self.num_classes)
        box = self.box_head(x).permute(0,2,3,1).contiguous().view(B, -1, 4)
        return cls, box


# ─────────────────────────────────────────────────────────────────────────────
# Anchor Generator
# ─────────────────────────────────────────────────────────────────────────────
class AnchorGenerator:
    """
    Generates default anchor boxes for SSD.
    At each feature map location, generates anchors of different
    sizes and aspect ratios.
    """
    def __init__(self, img_size, feature_sizes, min_sizes, max_sizes, aspect_ratios):
        self.img_size      = img_size
        self.feature_sizes = feature_sizes
        self.min_sizes     = min_sizes
        self.max_sizes     = max_sizes
        self.aspect_ratios = aspect_ratios

    def generate(self, device):
        anchors = []
        for idx, fsize in enumerate(self.feature_sizes):
            min_s = self.min_sizes[idx] / self.img_size
            max_s = self.max_sizes[idx] / self.img_size
            ratios = self.aspect_ratios[idx]
            for i in range(fsize):
                for j in range(fsize):
                    cx = (j + 0.5) / fsize
                    cy = (i + 0.5) / fsize
                    anchors.append([cx, cy, min_s, min_s])
                    s_prime = (min_s * max_s) ** 0.5
                    anchors.append([cx, cy, s_prime, s_prime])
                    for r in ratios:
                        anchors.append([cx, cy, min_s*(r**0.5), min_s/(r**0.5)])
                        anchors.append([cx, cy, min_s/(r**0.5), min_s*(r**0.5)])
        return torch.tensor(anchors, dtype=torch.float32, device=device).clamp(0, 1)


# ─────────────────────────────────────────────────────────────────────────────
# Full SSD Model
# ─────────────────────────────────────────────────────────────────────────────
class SSD(nn.Module):
    """
    Single Shot MultiBox Detector.
    Training: returns loss dict
    Eval    : returns list of prediction dicts
    """

    def __init__(
        self,
        backbone_name  : str   = "resnet50",
        num_classes    : int   = 9,
        img_size       : int   = 512,
        pretrained     : bool  = True,
        score_thresh   : float = 0.05,
        nms_thresh     : float = 0.45,
        max_detections : int   = 200,
    ):
        super().__init__()
        self.num_classes    = num_classes
        self.img_size       = img_size
        self.score_thresh   = score_thresh
        self.nms_thresh     = nms_thresh
        self.max_detections = max_detections
        self.backbone_name  = backbone_name

        # Backbone
        backbone_out_ch = self._build_backbone(backbone_name, pretrained)

        # Extra layers
        self.extras = SSDExtraLayers(backbone_out_ch)

        # Feature map configs: (spatial_size, in_channels, num_anchors)
        self.feature_configs = [
            (32, backbone_out_ch // 2, 4),
            (16, backbone_out_ch,      6),
            (8,  512,                  6),
            (4,  256,                  6),
            (4,  256,                  4),
            (4,  256,                  4),
        ]

        # Fix channel mismatch for mobilenet_v2
        if backbone_name == "mobilenet_v2":
            self.feature_configs[0] = (32, 96,  4)   # layer3 output = 96ch
            self.feature_configs[1] = (16, 320, 6)   # layer4 output = 320ch
            self.feature_configs[2] = (8,  512, 6)
            self.feature_configs[3] = (4,  256, 6)
            self.feature_configs[4] = (4,  256, 4)
            self.feature_configs[5] = (4,  256, 4)

        # Prediction heads
        self.heads = nn.ModuleList([
            SSDHead(in_ch, n_anchors, num_classes)
            for _, in_ch, n_anchors in self.feature_configs
        ])

        # Anchor generator — uses dynamic feature sizes computed at runtime
        # Feature sizes depend on input resolution so we compute them dynamically
        self.anchor_aspect_ratios = [[2], [2,3], [2,3], [2,3], [2], [2]]
        self.anchor_min_sizes     = [30,  60,  111, 162, 213, 264]
        self.anchor_max_sizes     = [60,  111, 162, 213, 264, 315]
        self._cached_anchors      = None
        self._cached_img_size     = None

        total_params = sum(p.numel() for p in self.parameters()) / 1e6
        print(f"  [SSD] {backbone_name} + SSD  {total_params:.1f}M params")
        if pretrained:
            print(f"  [SSD] ImageNet pretrained backbone loaded ✓")

    def _build_backbone(self, name, pretrained):
        import torchvision.models as models
        weights = "IMAGENET1K_V1" if pretrained else None

        if name in ("resnet18", "resnet34", "resnet50"):
            if name == "resnet18":
                base = models.resnet18(weights=weights)
            elif name == "resnet34":
                base = models.resnet34(weights=weights)
            else:
                base = models.resnet50(weights=weights)

            self.backbone_stem   = nn.Sequential(base.conv1, base.bn1,
                                                  base.relu, base.maxpool)
            self.backbone_layer1 = base.layer1
            self.backbone_layer2 = base.layer2
            self.backbone_layer3 = base.layer3
            self.backbone_layer4 = base.layer4
            return 512 if name in ("resnet18", "resnet34") else 2048

        elif name == "mobilenet_v2":
            base = models.mobilenet_v2(weights=weights).features
            self.backbone_stem   = base[:4]
            self.backbone_layer1 = base[4:7]
            self.backbone_layer2 = base[7:11]
            self.backbone_layer3 = base[11:14]
            self.backbone_layer4 = base[14:18]
            return 320

        else:
            raise ValueError(f"Unknown backbone: {name}. Use resnet18/34/50 or mobilenet_v2")

    def _extract_features(self, x):
        x  = self.backbone_stem(x)
        x  = self.backbone_layer1(x)
        x  = self.backbone_layer2(x)
        f1 = self.backbone_layer3(x)
        f2 = self.backbone_layer4(f1)
        return f1, f2

    def forward(self, images, targets=None):
        x = torch.stack(images) if isinstance(images, list) else images
        B = x.shape[0]
        device = x.device

        f1, f2 = self._extract_features(x)
        extra_features = self.extras(f2)
        feature_maps   = [f1, f2] + extra_features

        all_cls_preds = []
        all_box_preds = []
        for feat, head in zip(feature_maps, self.heads):
            cls_pred, box_pred = head(feat)
            all_cls_preds.append(cls_pred)
            all_box_preds.append(box_pred)

        cls_preds = torch.cat(all_cls_preds, dim=1)
        box_preds = torch.cat(all_box_preds, dim=1)
        # Generate anchors dynamically based on actual feature map sizes
        actual_feature_sizes = [f.shape[2] for f in feature_maps]
        anchors = self._get_anchors(actual_feature_sizes, device)

        if self.training and targets is not None:
            return self._compute_loss(cls_preds, box_preds, anchors, targets, device)
        else:
            return self._decode_predictions(cls_preds, box_preds, anchors, B)

    def _get_anchors(self, feature_sizes: list, device: torch.device) -> torch.Tensor:
        """Generate anchors dynamically based on actual feature map sizes."""
        key = str(feature_sizes)
        if self._cached_img_size == key and self._cached_anchors is not None:
            return self._cached_anchors.to(device)

        gen = AnchorGenerator(
            img_size      = self.img_size,
            feature_sizes = feature_sizes,
            min_sizes     = self.anchor_min_sizes,
            max_sizes     = self.anchor_max_sizes,
            aspect_ratios = self.anchor_aspect_ratios,
        )
        anchors = gen.generate(device)
        self._cached_anchors  = anchors
        self._cached_img_size = key
        return anchors

    def _compute_loss(self, cls_preds, box_preds, anchors, targets, device):
        from src.losses.detection_losses import ciou_loss

        batch_cls_loss = []
        batch_box_loss = []
        anchors_xyxy   = box_convert(anchors, "cxcywh", "xyxy")

        for i in range(len(targets)):
            gt_boxes  = targets[i]["boxes"].to(device)
            gt_labels = targets[i]["labels"].to(device)

            if gt_boxes.shape[0] == 0:
                cls_loss = F.cross_entropy(
                    cls_preds[i],
                    torch.zeros(cls_preds.shape[1], dtype=torch.long, device=device),
                    reduction="mean"
                )
                batch_cls_loss.append(cls_loss)
                batch_box_loss.append(torch.tensor(0.0, device=device, requires_grad=True))
                continue

            # Normalise gt boxes to 0-1
            gt_boxes_norm = gt_boxes.clone().float()
            gt_boxes_norm[:, [0,2]] /= self.img_size
            gt_boxes_norm[:, [1,3]] /= self.img_size

            # Match anchors to gt boxes
            iou = torchvision.ops.box_iou(anchors_xyxy, gt_boxes_norm)
            best_gt_iou, best_gt_idx = iou.max(dim=1)
            _, best_anchor_idx       = iou.max(dim=0)
            best_gt_iou[best_anchor_idx] = 1.0
            best_gt_idx[best_anchor_idx] = torch.arange(gt_boxes.shape[0], device=device)

            pos_mask = best_gt_iou > 0.5
            num_pos  = pos_mask.sum().item()

            # Classification targets
            cls_targets = torch.zeros(cls_preds.shape[1], dtype=torch.long, device=device)
            if num_pos > 0:
                cls_targets[pos_mask] = gt_labels[best_gt_idx[pos_mask]]

            # Hard negative mining
            cls_loss_all = F.cross_entropy(cls_preds[i], cls_targets, reduction="none")
            neg_mask     = ~pos_mask
            neg_loss     = cls_loss_all[neg_mask]
            num_neg      = min(max(num_pos * 3, 10), neg_mask.sum().item())
            topk_neg     = neg_loss.topk(num_neg).values if num_neg > 0 else neg_loss[:0]
            pos_cls_loss = cls_loss_all[pos_mask].sum() if num_pos > 0 else torch.tensor(0.0, device=device)
            cls_loss     = (pos_cls_loss + topk_neg.sum()) / max(num_pos + num_neg, 1)

            # CIoU box loss on positive anchors
            if num_pos > 0:
                pos_anchors   = anchors[pos_mask]
                pos_box_preds = box_preds[i][pos_mask]

                pred_cx = pos_box_preds[:,0] * pos_anchors[:,2] + pos_anchors[:,0]
                pred_cy = pos_box_preds[:,1] * pos_anchors[:,3] + pos_anchors[:,1]
                pred_w  = pos_anchors[:,2] * torch.exp(pos_box_preds[:,2].clamp(-4,4))
                pred_h  = pos_anchors[:,3] * torch.exp(pos_box_preds[:,3].clamp(-4,4))

                pred_boxes = box_convert(
                    torch.stack([pred_cx, pred_cy, pred_w, pred_h], dim=1),
                    "cxcywh", "xyxy"
                )
                matched_gt = gt_boxes_norm[best_gt_idx[pos_mask]]
                box_loss   = ciou_loss(pred_boxes.clamp(0,1), matched_gt.clamp(0,1))
            else:
                box_loss = torch.tensor(0.0, device=device, requires_grad=True)

            batch_cls_loss.append(cls_loss)
            batch_box_loss.append(box_loss)

        return {
            "loss_classifier" : torch.stack(batch_cls_loss).mean(),
            "loss_box_reg"    : torch.stack(batch_box_loss).mean(),
            "loss_objectness" : torch.tensor(0.0, device=device),
            "loss_rpn_box_reg": torch.tensor(0.0, device=device),
        }

    def _decode_predictions(self, cls_preds, box_preds, anchors, batch_size):
        results = []
        for i in range(batch_size):
            scores_all = F.softmax(cls_preds[i], dim=-1)

            pred_cx = box_preds[i,:,0] * anchors[:,2] + anchors[:,0]
            pred_cy = box_preds[i,:,1] * anchors[:,3] + anchors[:,1]
            pred_w  = anchors[:,2] * torch.exp(box_preds[i,:,2].clamp(-4,4))
            pred_h  = anchors[:,3] * torch.exp(box_preds[i,:,3].clamp(-4,4))

            boxes = box_convert(
                torch.stack([pred_cx, pred_cy, pred_w, pred_h], dim=1),
                "cxcywh", "xyxy"
            ).clamp(0,1) * self.img_size

            all_boxes  = []
            all_scores = []
            all_labels = []

            for cls_idx in range(1, self.num_classes):
                cls_scores = scores_all[:, cls_idx]
                keep       = cls_scores > self.score_thresh
                if keep.sum() == 0:
                    continue
                all_boxes.append(boxes[keep])
                all_scores.append(cls_scores[keep])
                all_labels.append(torch.full((keep.sum(),), cls_idx,
                                              dtype=torch.int64, device=cls_preds.device))

            if not all_boxes:
                results.append({
                    "boxes" : torch.zeros((0,4), device=cls_preds.device),
                    "scores": torch.zeros((0,),  device=cls_preds.device),
                    "labels": torch.zeros((0,),  dtype=torch.int64, device=cls_preds.device),
                })
                continue

            all_boxes  = torch.cat(all_boxes)
            all_scores = torch.cat(all_scores)
            all_labels = torch.cat(all_labels)
            keep       = batched_nms(all_boxes, all_scores, all_labels, self.nms_thresh)
            keep       = keep[:self.max_detections]

            results.append({
                "boxes" : all_boxes[keep],
                "scores": all_scores[keep],
                "labels": all_labels[keep],
            })

        return results


# ─────────────────────────────────────────────────────────────────────────────
# Factory function
# ─────────────────────────────────────────────────────────────────────────────
def get_detection_model(
    backbone_name  : str   = "resnet50",
    num_classes    : int   = 9,
    pretrained     : bool  = True,
    img_size       : int   = 512,
    score_thresh   : float = 0.05,
    nms_thresh     : float = 0.45,
    max_detections : int   = 200,
    **kwargs,
) -> nn.Module:
    """
    Build SSD detection model.
    Args:
        backbone_name : "resnet18", "resnet34", "resnet50", "mobilenet_v2"
        num_classes   : INCLUDING background (8 thing classes + 1 = 9)
        pretrained    : ImageNet backbone weights
        img_size      : 512 recommended
    """
    return SSD(
        backbone_name  = backbone_name,
        num_classes    = num_classes,
        img_size       = img_size,
        pretrained     = pretrained,
        score_thresh   = score_thresh,
        nms_thresh     = nms_thresh,
        max_detections = max_detections,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Verification
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nVerifying SSD models on {device}...\n")

    for name in ["resnet18", "resnet34", "resnet50", "mobilenet_v2"]:
        print(f"  Testing {name}...")
        model = get_detection_model(name, num_classes=9, pretrained=False,
                                    img_size=512).to(device)
        model.eval()
        dummy = [torch.randn(3, 512, 512).to(device)]
        with torch.no_grad():
            out = model(dummy)
        print(f"    Output keys : {list(out[0].keys())}")
        print(f"    Boxes shape : {out[0]['boxes'].shape}")
        print(f"    Scores      : {out[0]['scores'].shape}")
        print(f"    passed\n")

    print("  All SSD models verified.")