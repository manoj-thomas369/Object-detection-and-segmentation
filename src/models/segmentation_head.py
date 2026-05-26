"""
segmentation_head.py
────────────────────────────────────────────────────────────────────────────────
DeepLabV3+ Head — ASPP + Decoder
Project: Autonomous Perception — Object Detection & Semantic Segmentation

What this file does:
  Implements the DeepLabV3+ segmentation head that sits on top of ResNet-18.
  Takes two feature maps from the backbone and produces a full-resolution
  per-pixel class prediction map.

  Two components:
    1. ASPP (Atrous Spatial Pyramid Pooling)
       - Takes high-level features from backbone (B, 512, H/16, W/16)
       - Applies 4 parallel atrous convolutions at different dilation rates
       - Also applies global average pooling for full-image context
       - Captures multi-scale context without losing spatial resolution
       - Output: (B, 256, H/16, W/16)

    2. Decoder
       - Takes ASPP output + low-level features from backbone
       - Low-level features provide fine spatial detail (edges, boundaries)
       - Concatenates and refines → produces full resolution output
       - Output: (B, num_classes, H, W)

  Why DeepLabV3+ over PSPNet?
    - ASPP captures context at multiple scales simultaneously
    - Decoder skip connection from backbone preserves fine boundary detail
    - Better performance on thin objects (poles, bicycles, traffic signs)
    - Cleaner class boundaries — important for autonomous driving
    - Widely used in production ADAS systems

  DeepLabV3+ forward flow:
    Input image (B, 3, H, W)
        ↓ Backbone (ResNet-18)
    low_level  (B, 64,  H/4,  W/4)  ← fine detail
    high_level (B, 512, H/16, W/16) ← rich semantics
        ↓ ASPP
    aspp_out   (B, 256, H/16, W/16)
        ↓ Decoder
    output     (B, num_classes, H, W)

Usage:
  from src.models.segmentation_head import DeepLabV3PlusHead

  head     = DeepLabV3PlusHead(
      high_level_channels = 512,
      low_level_channels  = 64,
      num_classes         = 19,
  )
  out = head(backbone_features)   # backbone_features = {"low_level": ..., "high_level": ...}
  # out : (B, 19, H, W)

────────────────────────────────────────────────────────────────────────────────
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ASPPConv(nn.Module):
    """
    Single atrous (dilated) convolution branch in ASPP.

    Atrous convolution inserts zeros between kernel elements, effectively
    increasing the receptive field without increasing parameters or
    reducing spatial resolution.

    dilation=1  → standard 3x3, receptive field = 3x3
    dilation=6  → atrous 3x3,   receptive field = 13x13
    dilation=12 → atrous 3x3,   receptive field = 25x25
    dilation=18 → atrous 3x3,   receptive field = 37x37

    Each branch captures features at a different scale. Combining them
    allows the model to understand context at multiple scales simultaneously.

    Args:
        in_channels  : input channels (512 from ResNet-18 layer4)
        out_channels : output channels (256, standard for DeepLabV3+)
        dilation     : dilation rate — controls receptive field size
    """

    def __init__(self, in_channels: int, out_channels: int, dilation: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                kernel_size = 3,
                padding     = dilation,
                dilation    = dilation,
                bias        = False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ASPPPooling(nn.Module):
    """
    Global Average Pooling branch in ASPP.

    Pools the entire feature map to 1x1 — captures the global image context.
    For example: "is this a highway or a city street?" — answered by the
    global context, which helps classify ambiguous local regions.

    After pooling, the single vector is upsampled back to the original
    feature map size so it can be concatenated with other branches.

    Args:
        in_channels  : input channels
        out_channels : output channels (256)
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),                          # → (B, C, 1, 1)
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        out  = self.block(x)                                  # (B, 256, 1, 1)
        return F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)


class ASPP(nn.Module):
    """
    Atrous Spatial Pyramid Pooling module.

    Runs 5 parallel branches on the input feature map:
      Branch 1: 1x1 conv          — point-wise projection
      Branch 2: atrous conv, d=6  — small receptive field
      Branch 3: atrous conv, d=12 — medium receptive field
      Branch 4: atrous conv, d=18 — large receptive field
      Branch 5: global avg pool   — full image context

    All 5 branches output 256 channels at the same spatial size.
    They are concatenated (5×256 = 1280 channels) then projected to 256.

    Why multiple scales?
      A pedestrian close to the camera needs local context (d=6).
      A pedestrian far away needs larger context (d=18) to be recognized.
      Global pooling handles scene-level understanding.
      Running all scales in parallel ensures nothing is missed.

    Args:
        in_channels  : channels from backbone high-level output (512 for ResNet-18)
        out_channels : output channels after projection (256)
        dilations    : dilation rates for atrous convs (default: 6, 12, 18)
    """

    def __init__(
        self,
        in_channels  : int  = 512,
        out_channels : int  = 256,
        dilations    : tuple = (6, 12, 18),
    ):
        super().__init__()

        # Branch 1: 1x1 conv (no dilation — captures local features)
        self.conv1x1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        # Branches 2-4: atrous convs at different dilation rates
        self.atrous_convs = nn.ModuleList([
            ASPPConv(in_channels, out_channels, d)
            for d in dilations
        ])

        # Branch 5: global average pooling
        self.global_pool = ASPPPooling(in_channels, out_channels)

        # Project concatenated branches back to out_channels
        # 5 branches × out_channels = 5 × 256 = 1280 → 256
        num_branches    = 1 + len(dilations) + 1   # 1x1 + atrous + global
        concat_channels = num_branches * out_channels

        self.project = nn.Sequential(
            nn.Conv2d(concat_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),   # regularization — ASPP output is dropout before decoder
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : high-level backbone features (B, 512, H/16, W/16)

        Returns:
            (B, 256, H/16, W/16)
        """
        # Run all branches in parallel
        branch_outputs = [
            self.conv1x1(x),
            *[atrous(x) for atrous in self.atrous_convs],
            self.global_pool(x),
        ]

        # Concatenate along channel dim: (B, 1280, H/16, W/16)
        out = torch.cat(branch_outputs, dim=1)

        # Project to 256 channels: (B, 256, H/16, W/16)
        return self.project(out)


class DeepLabV3PlusDecoder(nn.Module):
    """
    DeepLabV3+ Decoder — fuses ASPP output with low-level backbone features.

    The decoder is what makes DeepLabV3+ better than DeepLabV3:
      DeepLabV3  — directly upsamples ASPP output to full resolution (blurry)
      DeepLabV3+ — uses skip connection from backbone for sharp boundaries

    Decoder steps:
      1. Project low-level features from 64 → 48 channels (reduce before concat)
      2. Upsample ASPP output 4x to match low-level spatial size
      3. Concatenate ASPP (256ch) + low-level (48ch) = 304 channels
      4. Two 3x3 convs to refine the concatenated features → 256 channels
      5. Upsample 4x to full input resolution
      6. 1x1 conv to num_classes

    Why project low-level features to 48 channels?
      Low-level features have 64 channels (ResNet-18 layer1).
      ASPP output has 256 channels.
      If we concatenated directly: 64 + 256 = 320 channels.
      Reducing to 48 first: 48 + 256 = 304 channels.
      More importantly, 48ch limits the influence of low-level features
      so ASPP semantics dominate — empirically gives better results.

    Args:
        aspp_channels      : channels from ASPP output (256)
        low_level_channels : channels from backbone low-level (64 for ResNet-18)
        num_classes        : number of semantic classes (19 for Cityscapes)
        decoder_channels   : intermediate channels in decoder (256)
    """

    def __init__(
        self,
        aspp_channels      : int = 256,
        low_level_channels : int = 64,
        num_classes        : int = 19,
        decoder_channels   : int = 256,
        low_level_proj_ch  : int = 48,
    ):
        super().__init__()

        # ── Project low-level features: 64 → 48 ───────────────────────────────
        self.low_level_proj = nn.Sequential(
            nn.Conv2d(low_level_channels, low_level_proj_ch, 1, bias=False),
            nn.BatchNorm2d(low_level_proj_ch),
            nn.ReLU(inplace=True),
        )

        # ── Refinement convs after concatenation ──────────────────────────────
        # Input: aspp_channels + low_level_proj_ch = 256 + 48 = 304
        concat_ch = aspp_channels + low_level_proj_ch

        self.refine = nn.Sequential(
            nn.Conv2d(concat_ch, decoder_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(decoder_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(decoder_channels, decoder_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(decoder_channels),
            nn.ReLU(inplace=True),
        )

        # ── Final classification layer ─────────────────────────────────────────
        # 1x1 conv: decoder_channels → num_classes
        # Raw logits — no softmax (CrossEntropyLoss applies it internally)
        self.classifier = nn.Conv2d(decoder_channels, num_classes, 1)

    def forward(
        self,
        aspp_out   : torch.Tensor,
        low_level  : torch.Tensor,
        input_size : tuple,
    ) -> torch.Tensor:
        """
        Args:
            aspp_out   : ASPP output       (B, 256, H/16, W/16)
            low_level  : backbone layer1   (B, 64,  H/4,  W/4)
            input_size : (H, W) of original input — for final upsample

        Returns:
            (B, num_classes, H, W) — full resolution logits

        Shape trace for 512x512 input:
            aspp_out   : (B, 256, 32,  32)
            low_level  : (B, 64,  128, 128)

            1. project low_level : (B, 48,  128, 128)
            2. upsample aspp 4x  : (B, 256, 128, 128)
            3. concatenate       : (B, 304, 128, 128)
            4. refine            : (B, 256, 128, 128)
            5. upsample 4x       : (B, 256, 512, 512)
            6. classify          : (B, 19,  512, 512)
        """
        # Project low-level features
        low_level = self.low_level_proj(low_level)   # (B, 48, H/4, W/4)

        # Upsample ASPP output to match low-level spatial size
        aspp_up = F.interpolate(
            aspp_out,
            size         = low_level.shape[-2:],
            mode         = "bilinear",
            align_corners = False,
        )   # (B, 256, H/4, W/4)

        # Concatenate ASPP + low-level features
        x = torch.cat([aspp_up, low_level], dim=1)   # (B, 304, H/4, W/4)

        # Refine with two 3x3 convs
        x = self.refine(x)   # (B, 256, H/4, W/4)

        # Upsample to full input resolution
        x = F.interpolate(
            x,
            size         = input_size,
            mode         = "bilinear",
            align_corners = False,
        )   # (B, 256, H, W)

        # Classify each pixel
        return self.classifier(x)   # (B, num_classes, H, W)


class DeepLabV3PlusHead(nn.Module):
    """
    Full DeepLabV3+ head: ASPP + Decoder.

    Connects to ResNet-18 backbone with output_stride=16.

    Args:
        high_level_channels : channels from backbone high-level output (512)
        low_level_channels  : channels from backbone low-level output (64)
        num_classes         : number of semantic classes (19 for Cityscapes)
        aspp_out_channels   : ASPP output channels (256)
        decoder_channels    : decoder intermediate channels (256)
        dilations           : ASPP dilation rates (6, 12, 18)
    """

    def __init__(
        self,
        high_level_channels : int   = 512,
        low_level_channels  : int   = 64,
        num_classes         : int   = 19,
        aspp_out_channels   : int   = 256,
        decoder_channels    : int   = 256,
        dilations           : tuple = (6, 12, 18),
    ):
        super().__init__()

        self.aspp    = ASPP(high_level_channels, aspp_out_channels, dilations)
        self.decoder = DeepLabV3PlusDecoder(
            aspp_channels      = aspp_out_channels,
            low_level_channels = low_level_channels,
            num_classes        = num_classes,
            decoder_channels   = decoder_channels,
        )

    def forward(self, backbone_features: dict, input_size: tuple) -> torch.Tensor:
        """
        Args:
            backbone_features : dict from ResNet18Backbone
                                {"low_level": (B, 64, H/4, W/4),
                                 "high_level": (B, 512, H/16, W/16)}
            input_size        : (H, W) of original input image

        Returns:
            (B, num_classes, H, W) — full resolution class logits
        """
        low_level  = backbone_features["low_level"]    # (B, 64,  H/4,  W/4)
        high_level = backbone_features["high_level"]   # (B, 512, H/16, W/16)

        aspp_out = self.aspp(high_level)               # (B, 256, H/16, W/16)
        out      = self.decoder(aspp_out, low_level, input_size)  # (B, 19, H, W)

        return out


# ── quick verification ────────────────────────────────────────────────────────
# python src/models/segmentation_head.py
if __name__ == "__main__":
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))

    from src.models.backbone import ResNet18Backbone

    print("\nVerifying DeepLabV3PlusHead...\n")

    B, H, W  = 2, 512, 512
    dummy    = torch.randn(B, 3, H, W)

    backbone = ResNet18Backbone(pretrained=False, output_stride=16)
    head     = DeepLabV3PlusHead(
        high_level_channels = 512,
        low_level_channels  = 64,
        num_classes         = 19,
    )

    backbone.eval()
    head.eval()

    with torch.no_grad():
        features = backbone(dummy)
        out      = head(features, input_size=(H, W))

    print("  Backbone outputs:")
    for name, feat in features.items():
        print(f"    {name:<12} : {tuple(feat.shape)}")

    print("\n  DeepLabV3+ Head output:")
    print(f"    out : {tuple(out.shape)}")

    print()
    print("Expected:")
    print(f"  low_level  : ({B}, 64,  128, 128)")
    print(f"  high_level : ({B}, 512, 32,  32)")
    print(f"  out        : ({B}, 19,  {H}, {W})")