"""
create_detection_dataset.py
────────────────────────────────────────────────────────────────────────────────
Detection Dataset Creation — Cityscapes Polygon JSON to COCO Format
Project: Autonomous Perception — Object Detection & Semantic Segmentation

What this does:
    Reads Cityscapes polygon JSON annotation files and converts them to
    COCO format JSON files for object detection training.

    COCO format is the standard for Faster R-CNN in torchvision.
    It stores all annotations in a single JSON with:
        - images   : list of {id, file_name, width, height}
        - annotations : list of {id, image_id, category_id, bbox, area}
        - categories  : list of {id, name}

    Bounding boxes are derived from polygon min/max coordinates.
    Only THING classes are included (not stuff like road/sky/building).

Thing classes (8 total):
    person, rider, car, truck, bus, train, motorcycle, bicycle

Usage:
    python scripts/create_detection_dataset.py

Output:
    data/processed/detection/
        train_coco.json
        val_coco.json
        test_coco.json
────────────────────────────────────────────────────────────────────────────────
"""

import os
import sys
import json
import numpy as np
from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

# ── Thing classes — only these get bounding boxes ─────────────────────────────
# Stuff classes (road, building, sky etc.) are regions — no bounding boxes
THING_CLASSES = [
    "person", "rider", "car", "truck",
    "bus", "train", "motorcycle", "bicycle",
]

# COCO category IDs (1-indexed as per COCO standard)
CATEGORY_MAP = {name: idx + 1 for idx, name in enumerate(THING_CLASSES)}

# Cityscapes polygon label names that map to our thing classes
# Some Cityscapes labels need remapping
LABEL_REMAP = {
    "person"    : "person",
    "rider"     : "rider",
    "car"       : "car",
    "truck"     : "truck",
    "bus"       : "bus",
    "train"     : "train",
    "motorcycle": "motorcycle",
    "bicycle"   : "bicycle",
    "caravan"   : "truck",    # caravan → truck
    "trailer"   : "truck",    # trailer → truck
}


def polygon_to_bbox(polygon: list, img_w: int, img_h: int) -> dict:
    """
    Convert polygon points to axis-aligned bounding box.

    Args:
        polygon : list of [x, y] points
        img_w   : image width (for clipping)
        img_h   : image height (for clipping)

    Returns:
        dict with COCO bbox [x, y, w, h] and area
    """
    pts = np.array(polygon)
    x1  = max(0, float(pts[:, 0].min()))
    y1  = max(0, float(pts[:, 1].min()))
    x2  = min(img_w, float(pts[:, 0].max()))
    y2  = min(img_h, float(pts[:, 1].max()))

    w = x2 - x1
    h = y2 - y1

    return {
        "bbox" : [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
        "area" : round(w * h, 2),
    }


def process_split(
    manifest_path : Path,
    project_root  : Path,
    split_name    : str,
) -> dict:
    """
    Process one split (train/val/test) and return COCO format dict.

    Args:
        manifest_path : path to manifest JSON
        project_root  : project root path
        split_name    : "train", "val", or "test"

    Returns:
        COCO format dict with images, annotations, categories
    """
    with open(manifest_path) as f:
        entries = json.load(f)

    coco = {
        "info"       : {"description": f"Cityscapes {split_name} split — thing classes only"},
        "categories" : [{"id": CATEGORY_MAP[n], "name": n} for n in THING_CLASSES],
        "images"     : [],
        "annotations": [],
    }

    image_id = 0
    ann_id   = 0
    skipped  = 0
    total    = 0

    for entry in entries:
        img_path  = project_root / entry["image"]
        poly_path = project_root / entry.get("polygons", "")

        # Get image size from file
        try:
            with Image.open(img_path) as img:
                img_w, img_h = img.size
        except Exception:
            print(f"  [WARN] Cannot open image: {img_path}")
            continue

        # Add image entry
        coco["images"].append({
            "id"        : image_id,
            "file_name" : str(img_path.relative_to(project_root)).replace("\\", "/"),
            "width"     : img_w,
            "height"    : img_h,
        })

        # Derive polygon path from image path
        # Image:   data/processed/train/images/hamburg_000000_073999_leftImg8bit.png
        # Polygon: data/raw/cityscapes/gtFine/train/hamburg/hamburg_000000_073999_gtFine_polygons.json
        img_stem  = img_path.stem.replace("_leftImg8bit", "")
        city      = entry.get("city", img_stem.split("_")[0])
        split_dir = entry.get("split", "train")
        poly_path = (project_root / "data" / "raw" / "cityscapes" / "gtFine"
                     / split_dir / city / f"{img_stem}_gtFine_polygons.json")

        if not poly_path.exists():
            image_id += 1
            continue

        with open(poly_path) as f:
            poly_data = json.load(f)

        # Process each object
        for obj in poly_data.get("objects", []):
            label   = obj.get("label", "")
            polygon = obj.get("polygon", [])

            # Remap label
            mapped_label = LABEL_REMAP.get(label)
            if mapped_label is None:
                continue
            if len(polygon) < 3:
                skipped += 1
                continue

            bbox_info = polygon_to_bbox(polygon, img_w, img_h)
            w, h      = bbox_info["bbox"][2], bbox_info["bbox"][3]

            # Skip degenerate boxes (too small)
            if w < 2 or h < 2:
                skipped += 1
                continue

            coco["annotations"].append({
                "id"          : ann_id,
                "image_id"    : image_id,
                "category_id" : CATEGORY_MAP[mapped_label],
                "bbox"        : bbox_info["bbox"],
                "area"        : bbox_info["area"],
                "iscrowd"     : 0,
            })
            ann_id += 1
            total  += 1

        image_id += 1

    print(f"  {split_name}: {image_id} images, {total} annotations, {skipped} skipped")
    return coco


def main():
    print(f"\n{'=' * 55}")
    print(f"  Creating Detection Dataset — COCO Format")
    print(f"{'=' * 55}")

    processed_root = PROJECT_ROOT / "data" / "processed"
    output_dir     = processed_root / "detection"
    output_dir.mkdir(parents=True, exist_ok=True)

    splits = [
        ("train", processed_root / "train_manifest.json"),
        ("val",   processed_root / "val_manifest.json"),
        ("test",  processed_root / "test_manifest.json"),
    ]

    for split_name, manifest_path in splits:
        if not manifest_path.exists():
            print(f"  [WARN] Manifest not found: {manifest_path}")
            continue

        print(f"\nProcessing {split_name}...")
        coco = process_split(manifest_path, PROJECT_ROOT, split_name)

        out_path = output_dir / f"{split_name}_coco.json"
        with open(out_path, "w") as f:
            json.dump(coco, f, indent=2)
        print(f"  Saved → {out_path}")

    # Print summary
    print(f"\n{'=' * 55}")
    print(f"  Detection dataset created")
    print(f"  Output: {output_dir}")
    print(f"  Categories: {', '.join(THING_CLASSES)}")
    print(f"\n  Next step:")
    print(f"  python scripts/train_detection.py --config configs/detection_exp01.yaml")
    print(f"{'=' * 55}\n")


if __name__ == "__main__":
    main()