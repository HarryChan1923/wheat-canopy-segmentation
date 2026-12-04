"""Binary-mask metrics shared by the segmentation experiments."""

import numpy as np


def mask_scores(target, prediction):
    target = np.asarray(target, dtype=bool)
    prediction = np.asarray(prediction, dtype=bool)
    if target.shape != prediction.shape:
        raise ValueError("Target and prediction have different shapes")
    tp = np.count_nonzero(target & prediction)
    fp = np.count_nonzero(~target & prediction)
    fn = np.count_nonzero(target & ~prediction)
    return {
        "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn), "iou": tp / max(1, tp + fp + fn),
        "accuracy": (target.size - fp - fn) / max(1, target.size),
    }


def mean_image_scores(rows):
    return {key: (float(np.mean([r[key] for r in rows])), float(np.std([r[key] for r in rows]))) for key in rows[0]}
