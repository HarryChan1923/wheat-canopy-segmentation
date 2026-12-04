"""SLIC superpixels and a binary graph cut for wheat canopy segmentation."""

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import networkx as nx
import numpy as np
from skimage.feature import local_binary_pattern
from skimage.filters import threshold_otsu
from skimage.segmentation import mark_boundaries, slic
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from data import excess_green, image_pairs, read_pair
from metrics import mask_scores, mean_image_scores
from plots import save_case, save_panels


def superpixel_features(image, regions):
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    texture = local_binary_pattern(gray, P=8, R=1, method="uniform")
    exg = excess_green(image)
    features = []
    for index in range(int(regions.max()) + 1):
        region = regions == index
        histogram, _ = np.histogram(texture[region], bins=10, range=(0, 10), density=True)
        features.append(np.r_[lab[region].mean(0), hsv[region].mean(0), exg[region].mean(),
                              image[region].std(0), histogram])
    return np.asarray(features)


def unary_costs(features, scaled):
    lab_a, exg = -features[:, 1], features[:, 6]
    score = 0.5 * (lab_a - lab_a.min()) / (np.ptp(lab_a) + 1e-8)
    score += 0.5 * (exg - exg.min()) / (np.ptp(exg) + 1e-8)
    foreground = score > threshold_otsu(score)
    if min(foreground.sum(), (~foreground).sum()) < 2:
        score = (score - score.min()) / (np.ptp(score) + 1e-8)
        return np.column_stack([score, 1 - score])

    costs = []
    for labels in (~foreground, foreground):
        model = GaussianMixture(n_components=2, covariance_type="diag", random_state=42)
        model.fit(scaled[labels])
        costs.append(-model.score_samples(scaled))
    unary = np.column_stack(costs)
    # Adding the same constant to both labels leaves the solution unchanged.
    return unary - unary.min(axis=1, keepdims=True)


def boundaries(regions, scaled, smoothness):
    horizontal = np.column_stack([regions[:, :-1].ravel(), regions[:, 1:].ravel()])
    vertical = np.column_stack([regions[:-1, :].ravel(), regions[1:, :].ravel()])
    neighbors = np.sort(np.concatenate([horizontal, vertical]), axis=1)
    edges, lengths = np.unique(neighbors[neighbors[:, 0] != neighbors[:, 1]], axis=0, return_counts=True)
    if not len(edges):
        return edges, np.empty(0)
    delta = scaled[edges[:, 0], :7] - scaled[edges[:, 1], :7]
    distances = (delta ** 2).sum(axis=1)
    weights = smoothness * lengths / lengths.mean() * np.exp(-distances / (2 * distances.mean() + 1e-8))
    return edges, weights


def segment(image, segments=500, compactness=8, smoothness=0.5):
    regions = slic(image, n_segments=segments, compactness=compactness, sigma=1, start_label=0)
    features = superpixel_features(image, regions)
    scaled = StandardScaler().fit_transform(features)
    unary = unary_costs(features, scaled)
    edges, weights = boundaries(regions, scaled, smoothness)
    graph = nx.Graph()
    for i, (background, foreground) in enumerate(unary):
        graph.add_edge("source", i, capacity=float(foreground))
        graph.add_edge(i, "sink", capacity=float(background))
    graph.add_weighted_edges_from(((int(a), int(b), float(w)) for (a, b), w in zip(edges, weights)), weight="capacity")
    _, (_, foreground) = nx.minimum_cut(graph, "source", "sink")
    mask = np.isin(regions, [node for node in foreground if isinstance(node, int)])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool), regions


def evaluate(data, split, foreground, parameters, limit=None, output=None):
    cases = []
    for pair in image_pairs(data, split)[:limit]:
        image, target = read_pair(pair, foreground)
        start = perf_counter()
        prediction, regions = segment(image, *parameters)
        cases.append((mask_scores(target, prediction), perf_counter() - start, image, target, prediction, regions))
    summary = mean_image_scores([row[0] for row in cases])
    timing = np.mean([row[1] for row in cases])
    print(f"{split}: {len(cases)} images, IoU={summary['iou'][0]:.4f}, F1={summary['f1'][0]:.4f}, {timing:.2f}s/image")
    if output is not None:
        by_iou = sorted(cases, key=lambda row: row[0]["iou"])
        for name, case in (("lowest_iou", by_iou[0]), ("highest_iou", by_iou[-1])):
            scores, _, image, target, prediction, _ = case
            save_case(image, target, prediction, scores["iou"], output / f"{name}.png", overlay=True)
        _, _, image, _, prediction, regions = cases[0]
        save_panels([("RGB", image), ("SLIC boundaries", mark_boundaries(image, regions)),
                     ("Graph cut", prediction)], output / "pipeline.png")
    return summary["iou"][0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/classical"))
    parser.add_argument("--foreground", choices=("black", "white"), default="black")
    parser.add_argument("--limit-images", type=int)
    parser.add_argument("--tune", action="store_true", help="Compare the original parameter grid on validation images")
    args = parser.parse_args()
    if args.limit_images is not None and args.limit_images < 1:
        parser.error("--limit-images must be positive")
    parameters = (500, 8, 0.5)
    if args.tune:
        candidates = [(300, 12, 3.0), (400, 5, 1.0), (500, 5, 0.5), (500, 5, 1.0),
                      (500, 8, 0.5), (500, 8, 1.0), (400, 8, 1.0), (400, 8, 0.5)]
        parameters = max(candidates, key=lambda p: evaluate(args.data, "val", args.foreground, p, args.limit_images))
    print(f"Graph-cut parameters: {parameters}")
    evaluate(args.data, "test", args.foreground, parameters, args.limit_images, args.output)


if __name__ == "__main__":
    main()
