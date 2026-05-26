"""
src/models/backbone.py
─────────────────────────────────────────────────────────────────────────────
Backbone feature extractors for segmentation and detection tasks.

Supported backbones:
    resnet18     -- 11M params, BasicBlock [2,2,2,2], fast, CPU-friendly
    resnet34     -- 21M params, BasicBlock [3,4,6,3], deeper, better features
    resnet50     -- 25M params, Bottleneck [3,4,6,3], richer features
    mobilenet_v2 -- 3.4M params, InvertedResidual, lightweight, mobile-friendly

All backbones:
    - Accept output_stride in {8, 16}
    - Return {"low_level": tensor, "high_level": tensor} for DeepLabV3+ decoder
    - Expose .low_level_channels and .high_level_channels attributes
    - Support frozen_stages to freeze early layers during training
    - Load ImageNet pretrained weights from PyTorch Hub

Output shapes at 512x512 input, output_stride=16:
    resnet18     low=(B,64,128,128)    high=(B,512,32,32)
    resnet34     low=(B,64,128,128)    high=(B,512,32,32)
    resnet50     low=(B,256,128,128)   high=(B,2048,32,32)
    mobilenet_v2 low=(B,24,128,128)    high=(B,320,32,32)

Key difference ResNet-50 vs ResNet-34:
    ResNet-34 uses BasicBlock (two 3x3 convs, expansion=1)
    ResNet-50 uses Bottleneck (1x1 + 3x3 + 1x1, expansion=4)
    Bottleneck outputs 4x more channels: layer1=256, layer4=2048
    Richer features but ~2x more computation than ResNet-34

Factory function:
    backbone = get_backbone("resnet50", pretrained=True, output_stride=16)
"""

import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────────────────────
# Pretrained weight URLs
# ─────────────────────────────────────────────────────────────────────────────
WEIGHT_URLS = {
    "resnet18"     : "https://download.pytorch.org/models/resnet18-f37072fd.pth",
    "resnet34"     : "https://download.pytorch.org/models/resnet34-b627a593.pth",
    "resnet50"     : "https://download.pytorch.org/models/resnet50-11ad3fa6.pth",
    "mobilenet_v2" : "https://download.pytorch.org/models/mobilenet_v2-b0353104.pth",
}


# ─────────────────────────────────────────────────────────────────────────────
# BasicBlock -- ResNet-18 / ResNet-34
# ─────────────────────────────────────────────────────────────────────────────
class BasicBlock(nn.Module):
    """
    ResNet-18 / ResNet-34 building block.
    Architecture: x -> Conv3x3 -> BN -> ReLU -> Conv3x3 -> BN -> (+shortcut) -> ReLU
    """
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, dilation=1, downsample=None):
        super().__init__()
        self.conv1      = nn.Conv2d(in_channels, out_channels, 3, stride=stride,
                                    padding=dilation, dilation=dilation, bias=False)
        self.bn1        = nn.BatchNorm2d(out_channels)
        self.relu       = nn.ReLU(inplace=True)
        self.conv2      = nn.Conv2d(out_channels, out_channels, 3, stride=1,
                                    padding=dilation, dilation=dilation, bias=False)
        self.bn2        = nn.BatchNorm2d(out_channels)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


# ─────────────────────────────────────────────────────────────────────────────
# Bottleneck -- ResNet-50 / ResNet-101 / ResNet-152
# ─────────────────────────────────────────────────────────────────────────────
class Bottleneck(nn.Module):
    """
    ResNet-50 building block -- Bottleneck architecture.

    Why Bottleneck instead of BasicBlock?
        Bottleneck uses 1x1 -> 3x3 -> 1x1 convolutions.
        The 1x1 convs reduce then expand channels (bottleneck).
        This allows deeper networks without proportionally more computation.
        expansion=4: a layer with out_channels=64 actually outputs 256 channels.

    Architecture:
        x -> Conv1x1(reduce) -> BN -> ReLU
          -> Conv3x3          -> BN -> ReLU
          -> Conv1x1(expand)  -> BN
          -> (+shortcut) -> ReLU

    Output channels = out_channels * 4 (expansion=4)
    So layer1 with out_channels=64  outputs 256  channels
       layer4 with out_channels=512 outputs 2048 channels
    """
    expansion = 4

    def __init__(self, in_channels, out_channels, stride=1, dilation=1, downsample=None):
        super().__init__()
        # 1x1 -- reduce channels
        self.conv1 = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_channels)
        # 3x3 -- spatial convolution (with optional dilation)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride=stride,
                               padding=dilation, dilation=dilation, bias=False)
        self.bn2   = nn.BatchNorm2d(out_channels)
        # 1x1 -- expand channels (out_channels * 4)
        self.conv3 = nn.Conv2d(out_channels, out_channels * self.expansion, 1, bias=False)
        self.bn3   = nn.BatchNorm2d(out_channels * self.expansion)
        self.relu  = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


# ─────────────────────────────────────────────────────────────────────────────
# Shared layer builder
# ─────────────────────────────────────────────────────────────────────────────
def _make_resnet_layer(block, in_channels, out_channels, num_blocks,
                       stride=1, dilation=1):
    downsample = None
    if stride != 1 or in_channels != out_channels * block.expansion:
        downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels * block.expansion,
                      kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm2d(out_channels * block.expansion),
        )
    layers = [block(in_channels, out_channels, stride=stride,
                    dilation=dilation, downsample=downsample)]
    in_ch  = out_channels * block.expansion
    for _ in range(1, num_blocks):
        layers.append(block(in_ch, out_channels, dilation=dilation))
    return nn.Sequential(*layers)


# ─────────────────────────────────────────────────────────────────────────────
# ResNet-18 Backbone
# ─────────────────────────────────────────────────────────────────────────────
class ResNet18Backbone(nn.Module):
    """
    ResNet-18: BasicBlock [2,2,2,2], ~11M params
    low_level  : (B, 64,  H/4,  W/4)
    high_level : (B, 512, H/16, W/16)
    """
    low_level_channels  : int = 64
    high_level_channels : int = 512

    def __init__(self, pretrained=True, frozen_stages=1, output_stride=16):
        super().__init__()
        assert output_stride in (8, 16)
        if output_stride == 16:
            l3_stride, l3_dil, l4_stride, l4_dil = 2, 1, 1, 2
        else:
            l3_stride, l3_dil, l4_stride, l4_dil = 1, 2, 1, 4

        self.conv1   = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.bn1     = nn.BatchNorm2d(64)
        self.relu    = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.layer1  = _make_resnet_layer(BasicBlock, 64,  64,  2, stride=1)
        self.layer2  = _make_resnet_layer(BasicBlock, 64,  128, 2, stride=2)
        self.layer3  = _make_resnet_layer(BasicBlock, 128, 256, 2, stride=l3_stride, dilation=l3_dil)
        self.layer4  = _make_resnet_layer(BasicBlock, 256, 512, 2, stride=l4_stride, dilation=l4_dil)

        self._freeze_stages(frozen_stages)
        if pretrained:
            self._load_pretrained("resnet18")

    def _freeze_stages(self, n):
        if n >= 1:
            for m in [self.conv1, self.bn1]:
                for p in m.parameters(): p.requires_grad = False
        if n >= 2:
            for p in self.layer1.parameters(): p.requires_grad = False

    def _load_pretrained(self, name):
        sd = torch.hub.load_state_dict_from_url(WEIGHT_URLS[name], progress=True)
        missing, _ = self.load_state_dict(sd, strict=False)
        real_missing = set(missing) - {"fc.weight", "fc.bias"}
        if real_missing: print(f"  [backbone] missing: {real_missing}")
        print(f"  [backbone] ResNet-18 ImageNet weights loaded ✓")

    def forward(self, x):
        x          = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        low_level  = self.layer1(x)
        x          = self.layer2(low_level)
        x          = self.layer3(x)
        high_level = self.layer4(x)
        return {"low_level": low_level, "high_level": high_level}


# ─────────────────────────────────────────────────────────────────────────────
# ResNet-34 Backbone
# ─────────────────────────────────────────────────────────────────────────────
class ResNet34Backbone(nn.Module):
    """
    ResNet-34: BasicBlock [3,4,6,3], ~21M params
    low_level  : (B, 64,  H/4,  W/4)
    high_level : (B, 512, H/16, W/16)
    """
    low_level_channels  : int = 64
    high_level_channels : int = 512

    def __init__(self, pretrained=True, frozen_stages=1, output_stride=16):
        super().__init__()
        assert output_stride in (8, 16)
        if output_stride == 16:
            l3_stride, l3_dil, l4_stride, l4_dil = 2, 1, 1, 2
        else:
            l3_stride, l3_dil, l4_stride, l4_dil = 1, 2, 1, 4

        self.conv1   = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.bn1     = nn.BatchNorm2d(64)
        self.relu    = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.layer1  = _make_resnet_layer(BasicBlock, 64,  64,  3, stride=1)
        self.layer2  = _make_resnet_layer(BasicBlock, 64,  128, 4, stride=2)
        self.layer3  = _make_resnet_layer(BasicBlock, 128, 256, 6, stride=l3_stride, dilation=l3_dil)
        self.layer4  = _make_resnet_layer(BasicBlock, 256, 512, 3, stride=l4_stride, dilation=l4_dil)

        self._freeze_stages(frozen_stages)
        if pretrained:
            self._load_pretrained("resnet34")

    def _freeze_stages(self, n):
        if n >= 1:
            for m in [self.conv1, self.bn1]:
                for p in m.parameters(): p.requires_grad = False
        if n >= 2:
            for p in self.layer1.parameters(): p.requires_grad = False

    def _load_pretrained(self, name):
        sd = torch.hub.load_state_dict_from_url(WEIGHT_URLS[name], progress=True)
        missing, _ = self.load_state_dict(sd, strict=False)
        real_missing = set(missing) - {"fc.weight", "fc.bias"}
        if real_missing: print(f"  [backbone] missing: {real_missing}")
        print(f"  [backbone] ResNet-34 ImageNet weights loaded ✓")

    def forward(self, x):
        x          = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        low_level  = self.layer1(x)
        x          = self.layer2(low_level)
        x          = self.layer3(x)
        high_level = self.layer4(x)
        return {"low_level": low_level, "high_level": high_level}


# ─────────────────────────────────────────────────────────────────────────────
# ResNet-50 Backbone
# ─────────────────────────────────────────────────────────────────────────────
class ResNet50Backbone(nn.Module):
    """
    ResNet-50 feature extractor for dense prediction tasks.

    Architecture: Bottleneck [3, 4, 6, 3], ~25M params
    Pretrained  : ImageNet (PyTorch Hub)

    Key difference from ResNet-34:
        Uses Bottleneck blocks (1x1 + 3x3 + 1x1) with expansion=4.
        Each block outputs 4x more channels than its out_channels argument.
        This results in much richer feature representations:
            layer1 output: 64  * 4 = 256  channels  (vs 64  in ResNet-34)
            layer4 output: 512 * 4 = 2048 channels  (vs 512 in ResNet-34)

    The ASPP head in DeepLabV3+ receives 2048 channels instead of 512.
    This is automatically handled because the head reads .high_level_channels
    dynamically -- no code changes needed in segmentation_head.py.

    output_stride=16 (recommended):
        layer3 stride=2, layer4 dilation=2
        high_level features at H/16 x W/16

    Outputs:
        low_level  : layer1 output  (B, 256,  H/4,  W/4)
        high_level : layer4 output  (B, 2048, H/16, W/16)
    """

    low_level_channels  : int = 256    # Bottleneck: 64 * expansion(4) = 256
    high_level_channels : int = 2048   # Bottleneck: 512 * expansion(4) = 2048

    def __init__(self, pretrained=True, frozen_stages=1, output_stride=16):
        super().__init__()
        assert output_stride in (8, 16), "output_stride must be 8 or 16"

        if output_stride == 16:
            l3_stride, l3_dil, l4_stride, l4_dil = 2, 1, 1, 2
        else:
            l3_stride, l3_dil, l4_stride, l4_dil = 1, 2, 1, 4

        # ── Stem (same as ResNet-18/34) ───────────────────────────────────────
        self.conv1   = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.bn1     = nn.BatchNorm2d(64)
        self.relu    = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)

        # ── Stages (Bottleneck blocks, expansion=4) ───────────────────────────
        # layer1: in=64,  out=64,  blocks=3 -> output = 64*4  = 256
        # layer2: in=256, out=128, blocks=4 -> output = 128*4 = 512
        # layer3: in=512, out=256, blocks=6 -> output = 256*4 = 1024
        # layer4: in=1024,out=512, blocks=3 -> output = 512*4 = 2048
        self.layer1 = _make_resnet_layer(Bottleneck, 64,   64,  3, stride=1)
        self.layer2 = _make_resnet_layer(Bottleneck, 256,  128, 4, stride=2)
        self.layer3 = _make_resnet_layer(Bottleneck, 512,  256, 6, stride=l3_stride, dilation=l3_dil)
        self.layer4 = _make_resnet_layer(Bottleneck, 1024, 512, 3, stride=l4_stride, dilation=l4_dil)

        self._freeze_stages(frozen_stages)
        if pretrained:
            self._load_pretrained()

    def _freeze_stages(self, n):
        if n >= 1:
            for m in [self.conv1, self.bn1]:
                for p in m.parameters(): p.requires_grad = False
        if n >= 2:
            for p in self.layer1.parameters(): p.requires_grad = False

    def _load_pretrained(self):
        sd = torch.hub.load_state_dict_from_url(WEIGHT_URLS["resnet50"], progress=True)
        missing, _ = self.load_state_dict(sd, strict=False)
        real_missing = set(missing) - {"fc.weight", "fc.bias"}
        if real_missing: print(f"  [backbone] missing: {real_missing}")
        print(f"  [backbone] ResNet-50 ImageNet weights loaded ✓")

    def forward(self, x):
        x          = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        low_level  = self.layer1(x)     # (B, 256,  H/4,  W/4)
        x          = self.layer2(low_level)
        x          = self.layer3(x)
        high_level = self.layer4(x)     # (B, 2048, H/16, W/16)
        return {"low_level": low_level, "high_level": high_level}


# ─────────────────────────────────────────────────────────────────────────────
# MobileNetV2 Backbone
# ─────────────────────────────────────────────────────────────────────────────
class MobileNetV2Backbone(nn.Module):
    """
    MobileNetV2 feature extractor for dense prediction tasks.
    Uses torchvision directly -- no manual weight mapping needed.

    Parameters  : ~3.4M
    low_level  : (B, 24,  H/4,  W/4)
    high_level : (B, 320, H/16, W/16)
    """
    low_level_channels  : int = 24
    high_level_channels : int = 320

    def __init__(self, pretrained=True, frozen_stages=1, output_stride=16):
        super().__init__()
        assert output_stride in (8, 16)
        import torchvision.models as models
        base          = models.mobilenet_v2(weights="IMAGENET1K_V1" if pretrained else None)
        self.features = base.features[:18]

        if output_stride == 16:
            self._apply_output_stride_16()
        elif output_stride == 8:
            self._apply_output_stride_8()

        self._freeze_stages(frozen_stages)
        if pretrained:
            print(f"  [backbone] MobileNetV2 ImageNet weights loaded via torchvision ✓")

    def _apply_output_stride_16(self):
        for layer in [self.features[14], self.features[15], self.features[16]]:
            for m in layer.modules():
                if isinstance(m, nn.Conv2d) and m.kernel_size == (3, 3):
                    m.stride = (1, 1); m.dilation = (2, 2); m.padding = (2, 2)
            for m in layer.modules():
                if isinstance(m, nn.Conv2d) and m.kernel_size == (1, 1) and m.stride == (2, 2):
                    m.stride = (1, 1)

    def _apply_output_stride_8(self):
        for layer in [self.features[11], self.features[12], self.features[13]]:
            for m in layer.modules():
                if isinstance(m, nn.Conv2d) and m.kernel_size == (3, 3):
                    m.stride = (1, 1); m.dilation = (2, 2); m.padding = (2, 2)
        for layer in [self.features[14], self.features[15], self.features[16]]:
            for m in layer.modules():
                if isinstance(m, nn.Conv2d) and m.kernel_size == (3, 3):
                    m.stride = (1, 1); m.dilation = (4, 4); m.padding = (4, 4)

    def _freeze_stages(self, n):
        if n >= 1:
            for p in self.features[0].parameters(): p.requires_grad = False
        if n >= 2:
            for layer in self.features[1:4]:
                for p in layer.parameters(): p.requires_grad = False

    def forward(self, x):
        x         = self.features[0](x)
        x         = self.features[1](x)
        x         = self.features[2](x)
        low_level = self.features[3](x)
        x         = low_level
        for i in range(4, 18):
            x = self.features[i](x)
        return {"low_level": low_level, "high_level": x}


# ─────────────────────────────────────────────────────────────────────────────
# Factory function
# ─────────────────────────────────────────────────────────────────────────────
_BACKBONE_REGISTRY = {
    "resnet18"     : ResNet18Backbone,
    "resnet34"     : ResNet34Backbone,
    "resnet50"     : ResNet50Backbone,
    "mobilenet_v2" : MobileNetV2Backbone,
}


def get_backbone(name, pretrained=True, frozen_stages=1, output_stride=16):
    """
    Factory function -- instantiate a backbone by name.

    Args:
        name          : "resnet18", "resnet34", "resnet50", "mobilenet_v2"
        pretrained    : load ImageNet weights
        frozen_stages : 1 = freeze stem only (recommended)
        output_stride : 16 (recommended) or 8

    Returns:
        backbone with .low_level_channels and .high_level_channels
        forward() returns {"low_level": tensor, "high_level": tensor}
    """
    name = name.lower().strip()
    if name not in _BACKBONE_REGISTRY:
        raise ValueError(f"Unknown backbone '{name}'. Available: {list(_BACKBONE_REGISTRY.keys())}")
    return _BACKBONE_REGISTRY[name](
        pretrained=pretrained,
        frozen_stages=frozen_stages,
        output_stride=output_stride,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Verification -- python src/models/backbone.py
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dummy  = torch.zeros(2, 3, 512, 512).to(device)

    for name in ["resnet18", "resnet34", "resnet50", "mobilenet_v2"]:
        print(f"\n{'─'*55}")
        print(f"  Testing {name} ...")
        backbone = get_backbone(name, pretrained=False, output_stride=16).to(device)
        backbone.eval()
        with torch.no_grad():
            out = backbone(dummy)
        ll     = out["low_level"]
        hl     = out["high_level"]
        params = sum(p.numel() for p in backbone.parameters()) / 1e6
        print(f"  low_level  : {tuple(ll.shape)}  channels={backbone.low_level_channels}")
        print(f"  high_level : {tuple(hl.shape)}  channels={backbone.high_level_channels}")
        print(f"  parameters : {params:.1f}M")
        assert ll.shape[1] == backbone.low_level_channels
        assert hl.shape[1] == backbone.high_level_channels
        print(f"  passed")

    print(f"\n{'─'*55}")
    print("  All backbones verified.")
    sys.exit(0)