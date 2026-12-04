"""Headless figures for masks, feature studies, and training curves."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_figure(figure, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(figure)


def save_panels(panels, path):
    figure, axes = plt.subplots(1, len(panels), figsize=(3.7 * len(panels), 4), squeeze=False)
    for axis, (label, content) in zip(axes[0], panels):
        options = {"cmap": "gray", "vmin": 0, "vmax": 1} if content.ndim == 2 else {}
        axis.imshow(content, **options)
        axis.set_title(label)
        axis.axis("off")
    save_figure(figure, path)


def save_case(image, target, prediction, iou, path, overlay=False):
    panels = [("RGB image", image), ("Ground truth", target), (f"Prediction (IoU {iou:.3f})", prediction)]
    if overlay:
        visualization = image.astype(np.float32)
        for mask, color in ((target & prediction, [0, 255, 0]), (~target & prediction, [255, 0, 0]),
                            (target & ~prediction, [0, 0, 255])):
            visualization[mask] = 0.6 * visualization[mask] + 0.4 * np.array(color)
        panels.append(("TP / FP / FN overlay", visualization.astype(np.uint8)))
    save_panels(panels, path)


def save_metric_bars(results, key, path, ylabel):
    figure, axis = plt.subplots(figsize=(8, 4))
    axis.bar(list(results), [record[key] for record in results.values()])
    axis.set_ylabel(ylabel)
    axis.tick_params(axis="x", labelrotation=15)
    save_figure(figure, path)


def save_importance(names, scores, path):
    order = np.argsort(scores)
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.barh(np.asarray(names)[order], np.asarray(scores)[order])
    axis.set_xlabel("Random Forest feature importance")
    save_figure(figure, path)


def save_learning_curves(history, path):
    figure, (loss, iou) = plt.subplots(1, 2, figsize=(9, 4))
    for name in ("train_loss", "val_loss"):
        loss.plot(range(1, len(history[name]) + 1), history[name], label=name)
    loss.legend()
    loss.set_xlabel("Epoch")
    loss.set_ylabel("Loss")
    iou.plot(range(1, len(history["val_iou"]) + 1), history["val_iou"])
    iou.set_xlabel("Epoch")
    iou.set_ylabel("Validation IoU")
    save_figure(figure, path)
