"""Optionally organize the original EWS dataset into image and mask directories."""

import argparse
from pathlib import Path
from shutil import copyfile

from data import SOURCE_SPLITS, image_pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Root of the extracted EWS dataset")
    parser.add_argument("--output", type=Path, required=True, help="Destination of the prepared splits")
    args = parser.parse_args()
    if args.data.resolve() == args.output.resolve():
        parser.error("use a separate destination for the prepared splits")
    splits = {split: image_pairs(args.data, split) for split in SOURCE_SPLITS}
    for split, pairs in splits.items():
        images, masks = args.output / split / "images", args.output / split / "masks"
        images.mkdir(parents=True, exist_ok=True)
        masks.mkdir(parents=True, exist_ok=True)
        for image, mask in pairs:
            copyfile(image, images / image.name)
            copyfile(mask, masks / mask.name)
        print(f"{split}: {len(pairs)} image-mask pairs")


if __name__ == "__main__":
    main()
