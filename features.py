"""The 18 color, vegetation, and Gabor features used by the pixel classifiers."""

import cv2
import numpy as np

from data import excess_green

FEATURE_NAMES = (
    "R", "G", "B", "H", "S", "V", "ExG", "ExGR", "CIVE", "NDI",
    *(f"Gabor_{angle}deg_s{sigma}" for angle in (0, 45, 90, 135) for sigma in (1, 3)),
)


def pixel_features(image):
    rgb = image.astype(np.float32) / 255
    red, green, blue = rgb.transpose(2, 0, 1)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32) / np.array([179, 255, 255], dtype=np.float32)
    exg = excess_green(rgb)
    vegetation = [exg, exg - (1.4 * red - green), 0.441 * red - 0.811 * green + 0.385 * blue + 18.787,
                  (green - red) / (green + red + 1e-6)]
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    texture = []
    for theta in (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
        for sigma in (1, 3):
            kernel = cv2.getGaborKernel((11, 11), sigma, theta, 6.0, 0.5, 0, ktype=cv2.CV_32F)
            texture.append(cv2.filter2D(gray, cv2.CV_32F, kernel))
    values = np.dstack([rgb, hsv, *vegetation, *texture])
    return values.reshape(-1, len(FEATURE_NAMES))
