"""Train or evaluate the four wheat segmentation networks from the command line."""

import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import image_pairs, read_pair
from deep_data import SegmentationDataset, augmentation
from deep_models import MODEL_NAMES, SegmentationLoss, build_model, probabilities
from metrics import mask_scores, mean_image_scores
from plots import save_case, save_learning_curves, save_metric_bars, save_panels


@torch.inference_mode()
def validation(model, batches, criterion, device):
    model.eval()
    losses, scores = [], []
    for images, masks, sizes in batches:
        images, masks = images.to(device), masks.to(device)
        logits = model(images)
        losses.append(float(criterion(logits, masks)))
        predictions = logits.sigmoid().cpu().numpy()[:, 0] > 0.5
        for target, prediction, (height, width) in zip(masks.cpu().numpy()[:, 0], predictions, sizes.tolist()):
            scores.append(mask_scores(target[:height, :width], prediction[:height, :width]))
    return float(np.mean(losses)), mean_image_scores(scores)["iou"][0]


def train(model_name, train_loader, val_loader, args, device):
    output = args.output / model_name
    output.mkdir(parents=True, exist_ok=True)
    model = build_model(model_name, args.pretrained).to(device)
    criterion = SegmentationLoss(focal=args.loss == "focal_dice")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    best, stale = -1.0, 0
    history = {"train_loss": [], "val_loss": [], "val_iou": []}
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for images, masks, _ in train_loader:
            optimizer.zero_grad()
            logits = model(images.to(device))
            loss = criterion(logits, masks.to(device))
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        val_loss, val_iou = validation(model, val_loader, criterion, device)
        history["train_loss"].append(float(np.mean(losses)))
        history["val_loss"].append(val_loss)
        history["val_iou"].append(val_iou)
        scheduler.step()
        print(f"{model_name} epoch {epoch}: train loss={history['train_loss'][-1]:.4f}, val IoU={val_iou:.4f}")
        if val_iou > best:
            best, stale = val_iou, 0
            torch.save(model.state_dict(), output / "best.pth")
        else:
            stale += 1
            if stale >= args.patience:
                break
    save_learning_curves(history, output / "learning_curves.png")


@torch.inference_mode()
def evaluate(model_name, batches, args, device):
    output = args.output / model_name
    model = build_model(model_name).to(device)
    model.load_state_dict(torch.load(output / "best.pth", map_location=device, weights_only=True))
    model.eval()
    variants = {"single": [], "flip_tta": []}
    examples = []
    for images, masks, sizes in batches:
        images = images.to(device)
        base = probabilities(model, images)
        tta = probabilities(model, images, flips=True, original=base)
        for target, normal, augmented, (h, w) in zip(masks.numpy()[:, 0], base.cpu().numpy()[:, 0],
                                                      tta.cpu().numpy()[:, 0], sizes.tolist()):
            target = target[:h, :w].astype(bool)
            normal, augmented = normal[:h, :w] > 0.5, augmented[:h, :w] > 0.5
            variants["single"].append(mask_scores(target, normal))
            variants["flip_tta"].append(mask_scores(target, augmented))
            examples.append((target, normal, augmented))
    for mode, mode_index in (("single", 1), ("flip_tta", 2)):
        ious = [record["iou"] for record in variants[mode]]
        index = int(np.argmin(ious))
        image, _ = read_pair(batches.dataset.pairs[index], args.foreground)
        save_case(image, examples[index][0], examples[index][mode_index], ious[index], output / f"failure_{mode}.png", overlay=True)
    image, _ = read_pair(batches.dataset.pairs[0], args.foreground)
    target, normal, augmented = examples[0]
    save_panels([("RGB", image), ("Ground truth", target), ("Single pass", normal), ("Flip TTA", augmented)],
                output / "prediction_comparison.png")
    return {mode: mean_image_scores(scores) for mode, scores in variants.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "evaluate", "all"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/deep"))
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--foreground", choices=("black", "white"), default="black")
    parser.add_argument("--image-size", type=int, default=352)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-images", type=int)
    parser.add_argument("--loss", choices=("bce_dice", "focal_dice"), default="bce_dice")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, help="Limit PyTorch CPU threads")
    args = parser.parse_args()
    if min(args.batch_size, args.epochs, args.patience) < 1 or args.image_size < 32 or args.image_size % 32:
        parser.error("batch size, epochs and patience must be positive; image size must be a multiple of 32")
    if args.limit_images is not None and args.limit_images < 1:
        parser.error("--limit-images must be positive")
    if args.threads is not None:
        if args.threads < 1:
            parser.error("--threads must be positive")
        torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    def dataset(split, transform=None):
        return SegmentationDataset(image_pairs(args.data, split)[:args.limit_images], args.image_size, args.foreground, transform)

    if args.stage in ("train", "all"):
        training = dataset("train", augmentation())
        if "deeplabv3plus" in args.models and min(len(training), args.batch_size) < 2:
            parser.error("DeepLabV3+ training needs at least two examples per batch for batch normalization")
        train_loader = DataLoader(training, batch_size=args.batch_size, shuffle=True,
                                  drop_last="deeplabv3plus" in args.models and len(training) % args.batch_size == 1)
        val_loader = DataLoader(dataset("val"), batch_size=args.batch_size)
        for name in args.models:
            train(name, train_loader, val_loader, args, device)
    if args.stage in ("evaluate", "all"):
        test_loader = DataLoader(dataset("test"), batch_size=args.batch_size)
        rows, bars = [], {}
        for name in args.models:
            for mode, scores in evaluate(name, test_loader, args, device).items():
                row = {"model": name, "inference": mode}
                for key, (mean, std) in scores.items():
                    row.update({key: mean, f"{key}_std": std})
                rows.append(row)
                bars[f"{name} {mode}"] = row
                print(f"{name} {mode}: IoU={row['iou']:.4f}, F1={row['f1']:.4f}")
        with (args.output / "test_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        save_metric_bars(bars, "iou", args.output / "test_iou.png", "Mean test IoU")


if __name__ == "__main__":
    main()
