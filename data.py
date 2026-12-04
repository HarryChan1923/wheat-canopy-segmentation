"""Load paired EWS photos and masks from a raw or prepared dataset."""

from pathlib import Path

import cv2
import numpy as np

SOURCE_SPLITS = {"train": "train", "val": "validation", "test": "test"}


def image_pairs(root, split):
    prepared = Path(root) / split / "images"
    if prepared.is_dir():
        images, masks = prepared, prepared.parent / "masks"
    else:
        images = masks = Path(root) / SOURCE_SPLITS[split]
    pairs = [(image, masks / f"{image.stem}_mask.png") for image in sorted(images.glob("*.png"))
             if not image.stem.endswith("_mask")]
    if not pairs:
        raise FileNotFoundError(f"No PNG images for split {split}: {images}")
    for _, mask in pairs:
        if not mask.is_file():
            raise FileNotFoundError(f"Missing mask: {mask}")
    return pairs


def read_pair(pair, foreground):
    image_path, mask_path = pair
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if bgr is None or mask is None or bgr.shape[:2] != mask.shape:
        raise ValueError(f"Unreadable or mismatched image and mask: {image_path}, {mask_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb, mask <= 127 if foreground == "black" else mask > 127


def excess_green(rgb):
    red, green, blue = rgb.astype(np.float32, copy=False).transpose(2, 0, 1)
    return 2 * green - red - blue
