"""Sampling, estimators, and mask evaluation shared by the pixel experiments."""

from time import perf_counter

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data import read_pair
from features import pixel_features
from metrics import mask_scores
from plots import save_case


def sample_pixels(pairs, foreground, samples, seed):
    random = np.random.default_rng(seed)
    features, labels = [], []
    for pair in pairs:
        image, target = read_pair(pair, foreground)
        values = pixel_features(image)
        idx = random.choice(len(values), size=min(samples, len(values)), replace=False)
        features.append(values[idx])
        labels.append(target.ravel()[idx])
    return np.concatenate(features), np.concatenate(labels)


def make_estimator(name, seed):
    if name == "rf":
        return RandomForestClassifier(n_estimators=50, max_depth=10, n_jobs=-1, random_state=seed)
    if name == "svm":
        return make_pipeline(StandardScaler(), SVC(kernel="linear", C=1.0, random_state=seed))
    raise ValueError(f"Unknown estimator: {name}")


def evaluate_pixels(model, pairs, foreground, columns=slice(None), case_dir=None):
    start = perf_counter()
    all_targets, all_predictions = [], []
    case_counts = {"success": 0, "failure": 0}
    cases = []
    for pair in pairs:
        image, target = read_pair(pair, foreground)
        prediction = model.predict(pixel_features(image)[:, columns]).reshape(target.shape)
        all_targets.append(target.ravel())
        all_predictions.append(prediction.ravel())
        if case_dir is not None:
            iou = mask_scores(target, prediction)["iou"]
            label = "success" if iou >= 0.85 else "failure" if iou < 0.75 else None
            if label and case_counts[label] < 3:
                case_counts[label] += 1
                cases.append((image, target, prediction, iou, case_dir / f"{label}_{case_counts[label]}.png"))
    timing = perf_counter() - start
    for case in cases:
        save_case(*case)
    return {**mask_scores(np.concatenate(all_targets), np.concatenate(all_predictions)), "infer_seconds": timing}
