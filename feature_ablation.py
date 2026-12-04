"""Compare the original Random Forest feature subsets and visualize feature importance."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

from data import image_pairs
from features import FEATURE_NAMES
from pixel_models import evaluate_pixels, make_estimator, sample_pixels
from plots import save_importance, save_metric_bars


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/ablation"))
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--foreground", choices=("black", "white"), default="black")
    parser.add_argument("--limit-images", type=int)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.samples < 1 or (args.limit_images is not None and args.limit_images < 1):
        parser.error("sample and image limits must be positive")

    train = image_pairs(args.data, "train")[:args.limit_images]
    held_out = image_pairs(args.data, args.split)[:args.limit_images]
    x, y = sample_pixels(train, args.foreground, args.samples, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    results = {}
    subsets = {"All 18": list(range(18)), "No Gabor": list(range(10)), "Top five": [8, 7, 6, 9, 3]}
    for name, columns in subsets.items():
        start = perf_counter()
        model = make_estimator("rf", args.seed).fit(x[:, columns], y)
        elapsed = perf_counter() - start
        results[name] = {"n_features": len(columns), "train_seconds": elapsed,
                         **evaluate_pixels(model, held_out, args.foreground, columns)}
        print(f"{name} ({args.split}): IoU={results[name]['iou']:.4f}, {elapsed:.2f}s train")
        if len(columns) == len(FEATURE_NAMES):
            save_importance(FEATURE_NAMES, model.feature_importances_, args.output / "feature_importance.png")
    with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["subset", *next(iter(results.values()))])
        writer.writeheader()
        writer.writerows({"subset": name, **metrics} for name, metrics in results.items())
    save_metric_bars(results, "iou", args.output / "ablation_iou.png", f"{args.split.title()} IoU")
    save_metric_bars(results, "train_seconds", args.output / "ablation_runtime.png", "Train time (seconds)")


if __name__ == "__main__":
    main()
