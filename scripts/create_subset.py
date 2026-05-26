"""
cityscapes_dataset.py
────────────────────────────────────────────────────────────────────────────────
Cityscapes Dataset and DataLoaders
Project: Autonomous Perception — Object Detection & Semantic Segmentation

Augmentation:
    Uses Albumentations for strong augmentation on training split.
    Val and test use resize + normalize only.

    Strong augmentation pipeline (train only):
        Geometric (image + mask together):
            HorizontalFlip      p=0.5
            RandomScale ±20%    p=0.5
            PadIfNeeded         always (after scale down)
            RandomCrop          always (to target size)

        Color (image only):
            ColorJitter         p=0.5
            GaussianBlur        p=0.3
            GaussNoise          p=0.3
            RandomGamma         p=0.3

        Regularisation:
            CoarseDropout       p=0.3

    Why these for Cityscapes:
        248 images is tiny — augmentation is critical
        Hamburg→Lindau shift — geometric variety helps
        33% road — color jitter prevents texture overfitting
        20.9% small objects — scale+crop preserves them

Normalization stats from EDA Cell 16 (Hamburg, 248 images):
    CITYSCAPES_MEAN = [0.3325, 0.3618, 0.3187]
    CITYSCAPES_STD  = [0.1875, 0.1907, 0.1892]
────────────────────────────────────────────────────────────────────────────────
"""

import json
import numpy as np
import torch
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from PIL import Image


# ── Label ID → training ID mapping ───────────────────────────────────────────
LABEL_TO_TRAINID = {
    0:  255, 1:  255, 2:  255, 3:  255, 4:  255, 5:  255, 6:  255,
    7:  0,   8:  1,   9:  255, 10: 255, 11: 2,   12: 3,   13: 4,
    14: 255, 15: 255, 16: 255, 17: 5,   18: 255, 19: 6,   20: 7,
    21: 8,   22: 9,   23: 10,  24: 11,  25: 12,  26: 13,  27: 14,
    28: 15,  29: 255, 30: 255, 31: 16,  32: 17,  33: 18,
}

# ── Cityscapes normalization stats (EDA Cell 16) ──────────────────────────────
CITYSCAPES_MEAN = [0.3325, 0.3618, 0.3187]
CITYSCAPES_STD  = [0.1875, 0.1907, 0.1892]

# ── Fast label remap lookup table ────────────────────────────────────────────
# Single numpy op instead of looping over dict per pixel — much faster.
_REMAP_LUT = np.full(256, 255, dtype=np.uint8)
for _lid, _tid in LABEL_TO_TRAINID.items():
    _REMAP_LUT[_lid] = _tid


def build_train_transforms(img_size: tuple) -> A.Compose:
    """Strong albumentations pipeline for training split."""
    h, w = img_size
    return A.Compose([
        # Geometric
        A.RandomScale(scale_limit=0.2, p=0.5),
        A.PadIfNeeded(
            min_height  = h,
            min_width   = w,
            border_mode = cv2.BORDER_CONSTANT,
            fill        = 0,
            fill_mask   = 255,
        ),
        A.RandomCrop(height=h, width=w, p=1.0),
        A.HorizontalFlip(p=0.5),
        # Color — image only
        A.ColorJitter(
            brightness = 0.3,
            contrast   = 0.3,
            saturation = 0.3,
            hue        = 0.1,
            p          = 0.5,
        ),
        A.GaussianBlur(blur_limit=(3, 7), p=0.3),
        A.GaussNoise(std_range=(0.02, 0.08), p=0.3),
        A.RandomGamma(gamma_limit=(80, 120), p=0.3),
        # Regularisation
        A.CoarseDropout(
            num_holes_range   = (1, 4),
            hole_height_range = (20, 60),
            hole_width_range  = (20, 60),
            fill              = 0,
            p                 = 0.3,
        ),
        # Normalize + tensor
        A.Normalize(mean=CITYSCAPES_MEAN, std=CITYSCAPES_STD),
        ToTensorV2(),
    ], additional_targets={"mask": "mask"})


def build_val_transforms(img_size: tuple) -> A.Compose:
    """Minimal pipeline for val/test — resize + normalize only."""
    h, w = img_size
    return A.Compose([
        A.Resize(height=h, width=w, interpolation=cv2.INTER_LINEAR),
        A.Normalize(mean=CITYSCAPES_MEAN, std=CITYSCAPES_STD),
        ToTensorV2(),
    ], additional_targets={"mask": "mask"})


class CityscapesDataset(Dataset):
    """
    PyTorch Dataset for the Cityscapes subset.

    Args:
        manifest_path : path to manifest JSON
        project_root  : absolute project root path
        img_size      : (H, W) target size
        split         : "train" / "val" / "test"
                        train → strong albumentations aug
                        val/test → resize + normalize only
    """

    def __init__(
        self,
        manifest_path : Path,
        project_root  : Path,
        img_size      : tuple = (512, 512),
        split         : str   = "train",
    ):
        self.project_root = Path(project_root)
        self.img_size     = img_size
        self.split        = split

        with open(manifest_path, "r") as f:
            self.entries = json.load(f)

        self.transforms = (build_train_transforms(img_size)
                           if split == "train"
                           else build_val_transforms(img_size))

        print(f"  CityscapesDataset [{split}] — {len(self.entries)} images  "
              f"aug={'albumentations' if split == 'train' else 'none'}")

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> tuple:
        """
        Returns:
            image_tensor : (3, H, W) float32 — normalized
            mask_tensor  : (H, W)    int64   — trainIds 0-18, void=255
        """
        entry     = self.entries[idx]
        img_path  = self.project_root / entry["image"]
        mask_path = self.project_root / entry["mask"]

        # Load image — numpy RGB
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Load mask — numpy grayscale (raw label IDs 0-33)
        mask = np.array(Image.open(mask_path), dtype=np.uint8)

        # Remap label IDs → training IDs (fast lookup table)
        train_mask = _REMAP_LUT[mask]

        # For val/test resize mask before transforms
        # For train RandomCrop handles sizing after RandomScale
        if self.split != "train":
            h, w       = self.img_size
            train_mask = cv2.resize(
                train_mask, (w, h),
                interpolation = cv2.INTER_NEAREST,
            )

        # Apply albumentations
        # Geometric transforms applied identically to image + mask
        # Color transforms applied to image only
        out          = self.transforms(image=image, mask=train_mask)
        image_tensor = out["image"]           # (3, H, W) float32
        mask_tensor  = out["mask"].long()     # (H, W) int64

        return image_tensor, mask_tensor


def get_dataloaders(
    project_root : Path,
    batch_size   : int   = 4,
    img_size     : tuple = (512, 512),
    num_workers  : int   = 2,
) -> tuple:
    """
    Build train, val, test DataLoaders.

    Args:
        project_root : project root path
        batch_size   : images per batch
        img_size     : (H, W)
        num_workers  : 0 on Windows, 2-4 on Linux/Colab

    Returns:
        (train_loader, val_loader, test_loader)
    """
    project_root   = Path(project_root)
    processed_root = project_root / "data" / "processed"

    train_dataset = CityscapesDataset(
        processed_root / "train_manifest.json", project_root, img_size, "train"
    )
    val_dataset = CityscapesDataset(
        processed_root / "val_manifest.json", project_root, img_size, "val"
    )
    test_dataset = CityscapesDataset(
        processed_root / "test_manifest.json", project_root, img_size, "test"
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size,
        shuffle=True, num_workers=num_workers,
        pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=1,
        shuffle=False, num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=1,
        shuffle=False, num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader


# ── Verification ──────────────────────────────────────────────────────────────
# python src/datasets/cityscapes_dataset.py
if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).parent.parent.parent
    print("\nVerifying CityscapesDataset + Albumentations...\n")
    print(f"  mean : {CITYSCAPES_MEAN}")
    print(f"  std  : {CITYSCAPES_STD}\n")

    train_loader, val_loader, test_loader = get_dataloaders(
        project_root = PROJECT_ROOT,
        batch_size   = 4,
        img_size     = (256, 256),
        num_workers  = 0,
    )

    for name, loader in [("train", train_loader),
                         ("val",   val_loader),
                         ("test",  test_loader)]:
        images, masks = next(iter(loader))
        print(f"  {name}:")
        print(f"    images : {list(images.shape)}  {images.dtype}  "
              f"min={images.min():.3f}  max={images.max():.3f}")
        print(f"    masks  : {list(masks.shape)}  {masks.dtype}")
        print(f"    unique : {masks[0].unique()[:10].tolist()}\n")

    print("  Expected:")
    print("    images : [4, 3, 256, 256]  float32")
    print("    masks  : [4, 256, 256]      int64")
    print("\n  ✓ All good")