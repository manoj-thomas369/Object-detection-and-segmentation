"""
detection_dataset.py
────────────────────────────────────────────────────────────────────────────────
Detection Dataset — COCO Format for Faster R-CNN
Project: Autonomous Perception — Object Detection & Semantic Segmentation

What this does:
    PyTorch Dataset that loads images and COCO format bounding box annotations
    for Faster R-CNN training with torchvision.

    Returns per sample:
        image  : (3, H, W) float32 tensor — normalized RGB
        target : dict with boxes, labels, image_id, area, iscrowd

    torchvision Faster R-CNN expects exactly this format.

Augmentation (train split):
    RandomScale      -- zoom in/out +/- 20%
    PadIfNeeded      -- pad if scaled below target size
    RandomCrop       -- crop to target size
    HorizontalFlip   -- mirror left/right
    ColorJitter      -- brightness, contrast, saturation, hue
    GaussianBlur     -- camera defocus simulation
    GaussNoise       -- sensor noise simulation

    All transforms use bbox_params so bounding boxes transform
    identically with the image — critical for detection.

Val/Test: resize + normalize only.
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


# ── Cityscapes-specific normalization stats (from EDA) ────────────────────────
CITYSCAPES_MEAN = [0.3325, 0.3618, 0.3187]
CITYSCAPES_STD  = [0.1875, 0.1907, 0.1892]

THING_CLASSES = [
    "person", "rider", "car", "truck",
    "bus", "train", "motorcycle", "bicycle",
]


def build_detection_train_transforms(img_size: tuple) -> A.Compose:
    """
    Augmentation pipeline for detection training.

    Uses bbox_params so albumentations transforms bounding boxes
    identically with the image. This is critical — if you flip the
    image without flipping the boxes, the model learns wrong locations.

    Steps:
        1. Resize to 120% of target (gives room for random crop)
        2. RandomScale +/-20% -- zoom in/out
        3. PadIfNeeded -- ensure minimum size after scale
        4. RandomCrop -- crop to exact target size
        5. HorizontalFlip -- mirror scene
        6. ColorJitter -- lighting variation
        7. GaussianBlur -- camera defocus
        8. GaussNoise -- sensor noise
        9. Normalize + ToTensor
    """
    h, w = img_size
    return A.Compose([
        A.Resize(
            height        = int(h * 1.2),
            width         = int(w * 1.2),
            interpolation = cv2.INTER_LINEAR,
        ),
        A.RandomScale(scale_limit=0.2, p=0.5),
        A.PadIfNeeded(
            min_height   = h,
            min_width    = w,
            border_mode  = cv2.BORDER_CONSTANT,
            fill         = 0,
        ),
        A.RandomCrop(height=h, width=w, p=1.0),
        A.HorizontalFlip(p=0.5),
        A.ColorJitter(
            brightness = 0.3,
            contrast   = 0.3,
            saturation = 0.3,
            hue        = 0.1,
            p          = 0.5,
        ),
        A.GaussianBlur(blur_limit=(3, 7), p=0.3),
        A.GaussNoise(std_range=(0.01, 0.05), p=0.2),
        A.Normalize(mean=CITYSCAPES_MEAN, std=CITYSCAPES_STD),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(
        format         = "pascal_voc",   # [x1, y1, x2, y2]
        label_fields   = ["category_ids"],
        min_area       = 16.0,           # drop boxes smaller than 16px2 after crop
        min_visibility = 0.2,            # drop boxes >80% cropped out
    ))


def build_detection_val_transforms(img_size: tuple) -> A.Compose:
    """Minimal pipeline for val/test -- resize + normalize only."""
    h, w = img_size
    return A.Compose([
        A.Resize(height=h, width=w, interpolation=cv2.INTER_LINEAR),
        A.Normalize(mean=CITYSCAPES_MEAN, std=CITYSCAPES_STD),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(
        format       = "pascal_voc",
        label_fields = ["category_ids"],
        min_area     = 1.0,
    ))


class DetectionDataset(Dataset):
    """
    PyTorch Dataset for Cityscapes detection using COCO format annotations.

    Args:
        coco_path    : path to COCO format JSON file
        project_root : project root path
        img_size     : (H, W) target size
        split        : "train", "val", or "test"
    """

    def __init__(
        self,
        coco_path    : Path,
        project_root : Path,
        img_size     : tuple = (512, 512),
        split        : str   = "train",
    ):
        self.project_root = Path(project_root)
        self.img_size     = img_size
        self.split        = split

        with open(coco_path) as f:
            coco = json.load(f)

        # Build lookup: image_id -> image info
        self.images = {img["id"]: img for img in coco["images"]}

        # Build lookup: image_id -> list of annotations
        self.annotations = {}
        for ann in coco["annotations"]:
            iid = ann["image_id"]
            if iid not in self.annotations:
                self.annotations[iid] = []
            self.annotations[iid].append(ann)

        # Category ID -> name
        self.categories = {cat["id"]: cat["name"] for cat in coco["categories"]}
        self.image_ids  = list(self.images.keys())

        # Build transforms
        if split == "train":
            self.transforms = build_detection_train_transforms(img_size)
        else:
            self.transforms = build_detection_val_transforms(img_size)

        print(f"  DetectionDataset [{split}] -- {len(self.image_ids)} images  "
              f"aug={'strong' if split == 'train' else 'none'}")

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int) -> tuple:
        """
        Returns:
            image  : (3, H, W) float32 normalized tensor
            target : dict with boxes, labels, image_id, area, iscrowd
        """
        image_id   = self.image_ids[idx]
        image_info = self.images[image_id]
        img_path   = self.project_root / image_info["file_name"]

        # Load image
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        orig_h, orig_w = image.shape[:2]

        # Get annotations for this image
        anns = self.annotations.get(image_id, [])

        boxes        = []
        category_ids = []
        areas        = []
        iscrowds     = []

        for ann in anns:
            # COCO bbox: [x, y, w, h] -> pascal_voc: [x1, y1, x2, y2]
            x, y, w, h = ann["bbox"]
            x1 = max(0.0, x)
            y1 = max(0.0, y)
            x2 = min(float(orig_w), x + w)
            y2 = min(float(orig_h), y + h)

            if x2 <= x1 or y2 <= y1:
                continue

            boxes.append([x1, y1, x2, y2])
            category_ids.append(ann["category_id"])
            areas.append(ann["area"])
            iscrowds.append(ann.get("iscrowd", 0))

        # Apply albumentations transforms
        if boxes:
            augmented    = self.transforms(
                image        = image,
                bboxes       = boxes,
                category_ids = category_ids,
            )
            image_tensor = augmented["image"]
            boxes        = list(augmented["bboxes"])
            category_ids = list(augmented["category_ids"])
        else:
            augmented    = self.transforms(
                image        = image,
                bboxes       = [],
                category_ids = [],
            )
            image_tensor = augmented["image"]

        # Build target dict -- Faster R-CNN expects this exact format
        if boxes:
            boxes_tensor  = torch.tensor(boxes, dtype=torch.float32)
            labels_tensor = torch.tensor(category_ids, dtype=torch.int64)
            areas_tensor  = (boxes_tensor[:, 2] - boxes_tensor[:, 0]) * \
                            (boxes_tensor[:, 3] - boxes_tensor[:, 1])
            crowd_tensor  = torch.zeros(len(boxes), dtype=torch.int64)
        else:
            boxes_tensor  = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,),   dtype=torch.int64)
            areas_tensor  = torch.zeros((0,),   dtype=torch.float32)
            crowd_tensor  = torch.zeros((0,),   dtype=torch.int64)

        target = {
            "boxes"    : boxes_tensor,
            "labels"   : labels_tensor,
            "image_id" : torch.tensor([image_id], dtype=torch.int64),
            "area"     : areas_tensor,
            "iscrowd"  : crowd_tensor,
        }

        return image_tensor, target


def collate_fn(batch):
    """
    Custom collate for detection.
    Faster R-CNN expects list of (image, target) -- not stacked tensors.
    Each image can have different numbers of boxes so targets cant be stacked.
    """
    images  = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    return images, targets


def get_detection_dataloaders(
    project_root : Path,
    batch_size   : int   = 4,
    img_size     : tuple = (512, 512),
    num_workers  : int   = 0,
) -> tuple:
    """
    Build train, val, test DataLoaders for detection.

    Returns:
        (train_loader, val_loader, test_loader)
    """
    project_root = Path(project_root)
    det_root     = project_root / "data" / "processed" / "detection"

    train_dataset = DetectionDataset(
        det_root / "train_coco.json", project_root, img_size, "train"
    )
    val_dataset = DetectionDataset(
        det_root / "val_coco.json", project_root, img_size, "val"
    )
    test_dataset = DetectionDataset(
        det_root / "test_coco.json", project_root, img_size, "test"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size  = batch_size,
        shuffle     = True,
        num_workers = num_workers,
        pin_memory  = True,
        drop_last   = True,
        collate_fn  = collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size  = 1,
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = True,
        collate_fn  = collate_fn,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size  = 1,
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = True,
        collate_fn  = collate_fn,
    )

    return train_loader, val_loader, test_loader


# ── Verification ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).parent.parent.parent
    print("\nVerifying DetectionDataset...\n")

    train_loader, val_loader, test_loader = get_detection_dataloaders(
        project_root = PROJECT_ROOT,
        batch_size   = 2,
        img_size     = (512, 512),
        num_workers  = 0,
    )

    images, targets = next(iter(train_loader))
    print(f"  Batch size : {len(images)}")
    print(f"  Image shape: {images[0].shape}")
    print(f"  Boxes      : {targets[0]['boxes'].shape}")
    print(f"  Labels     : {targets[0]['labels'].tolist()}")
    print(f"  Categories : {[THING_CLASSES[l-1] for l in targets[0]['labels'].tolist()]}")
    print(f"\n  DetectionDataset verified")