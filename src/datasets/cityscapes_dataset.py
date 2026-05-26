"""
cityscapes_dataset.py
────────────────────────────────────────────────────────────────────────────────
PyTorch Dataset class for the Cityscapes subset.
Project: Autonomous Perception — Object Detection & Semantic Segmentation

What this file does:
  - Reads the manifest JSON files created by create_subset.py
  - Loads image + mask pairs on demand (lazy loading — one pair per __getitem__ call)
  - Remaps raw Cityscapes label IDs (0-33) to training IDs (0-18, 255 for void)
  - Applies transforms: resize, random flip, normalize for training
                        resize, normalize only for val/test
  - Returns (image_tensor, mask_tensor) ready for the model

Why lazy loading?
  Loading all 248 images into RAM at once would use ~5GB of memory.
  Instead, each image is loaded only when the DataLoader requests it.

Output shapes:
  image_tensor : (3, H, W)  float32  — normalized RGB
  mask_tensor  : (H, W)     int64    — class indices 0-18, 255 for void

Usage:
  from src.datasets.cityscapes_dataset import CityscapesDataset, get_dataloaders

  train_loader, val_loader, test_loader = get_dataloaders(
      project_root = Path("C:/Users/.../autonomous-perception"),
      batch_size   = 4,
      img_size     = (512, 512),
  )

────────────────────────────────────────────────────────────────────────────────
"""

import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from PIL import Image
import torchvision.transforms.functional as TF
import random


# ── Cityscapes label ID → training ID mapping ─────────────────────────────────
# Raw masks use label IDs 0-33.
# Remapped to 19 training classes (0-18) + 255 for void/ignore.
# 255 is excluded from loss computation via ignore_index=255 in CrossEntropyLoss.
LABEL_TO_TRAINID = {
    0:  255, 1:  255, 2:  255, 3:  255, 4:  255, 5:  255, 6:  255,
    7:  0,   8:  1,   9:  255, 10: 255, 11: 2,   12: 3,   13: 4,
    14: 255, 15: 255, 16: 255, 17: 5,   18: 255, 19: 6,   20: 7,
    21: 8,   22: 9,   23: 10,  24: 11,  25: 12,  26: 13,  27: 14,
    28: 15,  29: 255, 30: 255, 31: 16,  32: 17,  33: 18,
}

# ── ImageNet normalization stats ───────────────────────────────────────────────
# ResNet-50 backbone was pretrained on ImageNet.
# Inputs must be normalized with the same mean and std used during pretraining.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


class CityscapesDataset(Dataset):
    """
    PyTorch Dataset for the Cityscapes subset.

    Args:
        manifest_path : Path to the manifest JSON file for this split
        project_root  : Absolute path to the project root folder
        img_size      : (height, width) to resize images and masks to
        split         : "train", "val", or "test"
                        Training split applies random augmentations.
                        Val and test apply only resize + normalize.
    """

    def __init__(
        self,
        manifest_path : Path,
        project_root  : Path,
        img_size      : tuple = (512, 512),
        split         : str   = "train",
    ):
        self.project_root = Path(project_root)
        self.img_size     = img_size    # (H, W)
        self.split        = split

        # Load manifest
        with open(manifest_path, "r") as f:
            self.entries = json.load(f)

        print(f"  CityscapesDataset [{split}] — {len(self.entries)} images loaded")

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> tuple:
        """
        Load one image-mask pair, apply transforms, return tensors.

        Steps:
          1. Load image as PIL RGB
          2. Load mask as PIL grayscale (pixel values = raw label IDs 0-33)
          3. Resize both to img_size
          4. Apply training augmentations (train split only)
          5. Remap mask label IDs → training IDs
          6. Convert image to tensor and normalize
          7. Convert mask to int64 tensor
        """
        entry = self.entries[idx]

        img_path  = self.project_root / entry["image"]
        mask_path = self.project_root / entry["mask"]

        # ── 1. Load image and mask ─────────────────────────────────────────────
        image = Image.open(img_path).convert("RGB")     # (2048, 1024) PIL
        mask  = Image.open(mask_path)                   # grayscale, values 0-33

        # ── 2. Resize ──────────────────────────────────────────────────────────
        # Image: bilinear interpolation (smooth, preserves color gradients)
        # Mask:  nearest neighbor (preserves exact integer class labels)
        #        NEVER use bilinear on masks — it creates invalid class IDs
        h, w  = self.img_size
        image = TF.resize(image, (h, w), interpolation=TF.InterpolationMode.BILINEAR)
        mask  = TF.resize(mask,  (h, w), interpolation=TF.InterpolationMode.NEAREST)

        # ── 3. Training augmentations ──────────────────────────────────────────
        # Applied only to training split.
        # Every spatial transform must be applied identically to image AND mask.
        if self.split == "train":
            image, mask = self._augment(image, mask)

        # ── 4. Remap label IDs → training IDs ─────────────────────────────────
        # Raw mask pixel values are label IDs (0-33).
        # Remap to training IDs (0-18) and void (255).
        mask_np = np.array(mask, dtype=np.int32)
        train_mask = np.full_like(mask_np, 255)         # default: void

        for label_id, train_id in LABEL_TO_TRAINID.items():
            train_mask[mask_np == label_id] = train_id

        # ── 5. Image → normalized tensor ──────────────────────────────────────
        # ToTensor: PIL (H, W, 3) uint8 → torch (3, H, W) float32, values 0-1
        # Normalize: subtract ImageNet mean, divide by std
        image_tensor = TF.to_tensor(image)              # (3, H, W) float32
        image_tensor = TF.normalize(image_tensor, IMAGENET_MEAN, IMAGENET_STD)

        # ── 6. Mask → int64 tensor ─────────────────────────────────────────────
        # CrossEntropyLoss expects target as int64 (torch.long)
        mask_tensor = torch.from_numpy(train_mask).long()   # (H, W) int64

        return image_tensor, mask_tensor

    def _augment(self, image: Image.Image, mask: Image.Image) -> tuple:
        """
        Apply random augmentations to image and mask.

        Spatial transforms (flip, crop) are applied identically to both.
        Color transforms are applied to image only — mask class IDs must not change.
        """
        # Random horizontal flip (p=0.5)
        # Mirrors the image left-right — car on the left becomes car on the right
        if random.random() > 0.5:
            image = TF.hflip(image)
            mask  = TF.hflip(mask)

        # Random color jitter (image only)
        # Simulates different lighting and camera conditions
        if random.random() > 0.5:
            image = TF.adjust_brightness(image, brightness_factor=random.uniform(0.7, 1.3))
        if random.random() > 0.5:
            image = TF.adjust_contrast(image, contrast_factor=random.uniform(0.7, 1.3))
        if random.random() > 0.5:
            image = TF.adjust_saturation(image, saturation_factor=random.uniform(0.7, 1.3))

        return image, mask


def get_dataloaders(
    project_root : Path,
    batch_size   : int   = 4,
    img_size     : tuple = (512, 512),
    num_workers  : int   = 2,
) -> tuple:
    """
    Build and return train, val, and test DataLoaders.

    Args:
        project_root : absolute path to the project root
        batch_size   : number of images per batch (keep at 4 for 4GB GPU)
        img_size     : (height, width) — images and masks resized to this
        num_workers  : parallel data loading workers
                       set to 0 on Windows if you get multiprocessing errors

    Returns:
        (train_loader, val_loader, test_loader)
    """
    project_root   = Path(project_root)
    processed_root = project_root / "data" / "processed"

    train_dataset = CityscapesDataset(
        manifest_path = processed_root / "train_manifest.json",
        project_root  = project_root,
        img_size      = img_size,
        split         = "train",
    )
    val_dataset = CityscapesDataset(
        manifest_path = processed_root / "val_manifest.json",
        project_root  = project_root,
        img_size      = img_size,
        split         = "val",
    )
    test_dataset = CityscapesDataset(
        manifest_path = processed_root / "test_manifest.json",
        project_root  = project_root,
        img_size      = img_size,
        split         = "test",
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size  = batch_size,
        shuffle     = True,        # shuffle training data every epoch
        num_workers = num_workers,
        pin_memory  = True,        # faster CPU → GPU transfer
        drop_last   = True,        # drop incomplete last batch (keeps batch size consistent)
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size  = 1,           # val and test use batch=1 — evaluate one image at a time
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size  = 1,
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = True,
    )

    return train_loader, val_loader, test_loader


# ── quick verification ────────────────────────────────────────────────────────
# Run this file directly to verify the dataset loads correctly:
#   python src/datasets/cityscapes_dataset.py
if __name__ == "__main__":
    import os

    PROJECT_ROOT = Path(__file__).parent.parent.parent

    print("\nVerifying CityscapesDataset...\n")

    train_loader, val_loader, test_loader = get_dataloaders(
        project_root = PROJECT_ROOT,
        batch_size   = 4,
        img_size     = (512, 512),
        num_workers  = 0,          # 0 for quick test — avoids multiprocessing overhead
    )

    # Check one batch from each loader
    for name, loader in [("train", train_loader), ("val", val_loader), ("test", test_loader)]:
        images, masks = next(iter(loader))
        print(f"  {name} batch:")
        print(f"    images shape : {images.shape}   dtype: {images.dtype}")
        print(f"    masks shape  : {masks.shape}    dtype: {masks.dtype}")
        print(f"    image min/max: {images.min():.3f} / {images.max():.3f}")
        print(f"    mask unique values (sample): {masks[0].unique()[:10].tolist()}")
        print()

    print("Dataset verification complete.")
    print("Expected:")
    print("  images shape : torch.Size([4, 3, 512, 512])  dtype: torch.float32")
    print("  masks shape  : torch.Size([4, 512, 512])     dtype: torch.int64")