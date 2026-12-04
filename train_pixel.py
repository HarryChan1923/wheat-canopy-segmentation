"""Train and evaluate Random Forest and linear SVM wheat pixel classifiers."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import joblib

from data import image_pairs
from pixel_models import evaluate_pixels, make_estimator, sample_pixels
from plots import save_metric_bars


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/pixel"))
    parser.add_argument("--models", nargs="+", choices=("rf", "svm"), default=["rf", "svm"])
    parser.add_argument("--rf-samples", type=int, default=5000, help="Pixels per training image")
    parser.add_argument("--svm-samples", type=int, default=1000, help="Pixels per training image")
    parser.add_argument("--foreground", choices=("black", "white"), default="black")
    parser.add_argument("--limit-images", type=int)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.rf_samples, args.svm_samples) < 1 or (args.limit_images is not None and args.limit_images < 1):
        parser.error("sample and image limits must be positive")

    splits = {split: image_pairs(args.data, split)[:args.limit_images] for split in ("train", "val", "test")}
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    comparison = {}
    for name in args.models:
        sample_size = args.rf_samples if name == "rf" else args.svm_samples
        train_x, train_y = sample_pixels(splits["train"], args.foreground, sample_size, args.seed)
        model = make_estimator(name, args.seed)
        start = perf_counter()
        model.fit(train_x, train_y)
        train_seconds = perf_counter() - start
        joblib.dump(model, args.output / f"{name}.joblib")
        if name == "rf":
            for label, columns in (("RGB", slice(0, 3)), ("RGB + vegetation", slice(0, 10)), ("All features", slice(None))):
                variant = model
                if columns.stop is not None:
                    variant = make_estimator("rf", args.seed).fit(train_x[:, columns], train_y)
                comparison[label] = evaluate_pixels(variant, splits["val"], args.foreground, columns)
                rows.append({"model": f"rf: {label}", "split": "feature_validation", "train_seconds": "", **comparison[label]})
        for split in ("val", "test"):
            case_dir = args.output / "cases" / name if split == "test" else None
            scores = evaluate_pixels(model, splits[split], args.foreground, case_dir=case_dir)
            rows.append({"model": name, "split": split, "train_seconds": train_seconds, **scores})
            print(f"{name} {split}: IoU={scores['iou']:.4f}, F1={scores['f1']:.4f}")
    with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if comparison:
        save_metric_bars(comparison, "iou", args.output / "feature_validation.png", "Validation IoU")


if __name__ == "__main__":
    main()
