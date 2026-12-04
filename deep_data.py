"""Prepare four-channel RGB and Excess Green tensors for neural segmentation."""

import numpy as np
import torch
from torch.utils.data import Dataset

from data import excess_green, read_pair


def augmentation():
    import albumentations as A
    import cv2

    return A.Compose([
        A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.2),
        A.Rotate(limit=15, border_mode=cv2.BORDER_CONSTANT, p=0.3),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.GaussNoise(var_limit=(5.0, 30.0), p=0.2),
        A.GaussianBlur(blur_limit=(3, 5), p=0.1),
    ])


class SegmentationDataset(Dataset):
    def __init__(self, pairs, size, foreground, transform=None):
        self.pairs = pairs
        self.size = size
        self.foreground = foreground
        self.transform = transform
        self.mean = np.array([0.485, 0.456, 0.406, 0.5], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225, 0.5], dtype=np.float32)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        rgb, mask = read_pair(self.pairs[index], self.foreground)
        height, width = mask.shape
        if max(height, width) > self.size:
            raise ValueError(f"{self.pairs[index][0]} exceeds --image-size {self.size}")
        pad = ((0, self.size - height), (0, self.size - width))
        rgb = np.pad(rgb, (*pad, (0, 0)))
        mask = np.pad(mask.astype(np.uint8), pad)
        exg = excess_green(rgb)
        green = 255 * (exg - exg.min()) / (np.ptp(exg) + 1e-8)
        image = np.dstack([rgb, green.astype(np.uint8)])
        if self.transform is not None:
            transformed = self.transform(image=image, mask=mask)
            image, mask = transformed["image"], transformed["mask"]
        normalized = (image.astype(np.float32) / 255 - self.mean) / self.std
        return torch.from_numpy(normalized.transpose(2, 0, 1)), torch.from_numpy(mask[None].astype(np.float32)), torch.tensor([height, width])
