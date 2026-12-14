"""Image-only localization, geometric normalization and enhancement."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

PRESETS = ("raw", "normalize", "gamma", "stretch", "denoise", "equalize", "clahe", "adaptive")
_GAMMA = np.uint8(255 * (np.arange(256) / 255) ** 0.6)
_TARGET = np.float32([[19, 26], [45, 26]])


@dataclass(frozen=True)
class Detection:
    eyes: np.ndarray | None
    crop: np.ndarray | None
    score: float


def validate(im):
    if not isinstance(im, np.ndarray) or im.ndim != 2 or im.dtype != np.uint8 or min(im.shape) < 24:
        raise ValueError("Expected a grayscale uint8 image at least 24 by 24 pixels")


def _template(scale):
    eye = np.full((19, 25), 176, np.uint8)
    cv.ellipse(eye, (12, 9), (10, 7), 0, 0, 360, 245, -1, cv.LINE_AA)
    cv.ellipse(eye, (12, 9), (10, 7), 0, 0, 360, 38, 1, cv.LINE_AA)
    cv.circle(eye, (12, 9), 4, 15, -1, cv.LINE_AA)
    cv.circle(eye, (11, 8), 1, 220, -1, cv.LINE_AA)
    return cv.resize(eye, None, fx=scale, fy=scale)


_TEMPLATES = tuple(_template(s) for s in (0.88, 1.0, 1.12))


def detect(image: np.ndarray) -> Detection:
    """Find a geometrically plausible pair of cartoon eyes by normalized correlation."""
    validate(image)
    if image.shape != (160, 160):
        raise ValueError("Scenes must be 160 by 160")
    roi = cv.GaussianBlur(image[30:116, 16:144], (3, 3), 0.7)
    candidates = []
    for template in _TEMPLATES:
        h, w = template.shape
        response = cv.matchTemplate(roi, template, cv.TM_CCOEFF_NORMED)
        for _ in range(4):
            _, peak, _, (x, y) = cv.minMaxLoc(response)
            if peak < 0.28:
                break
            candidates.append((peak, 16 + x + (w - 1) / 2, 30 + y + (h - 1) / 2))
            cv.circle(response, (x, y), 10, 0, -1)
    best, pair = 0.0, None
    for a, x, y in candidates:
        for b, u, v in candidates:
            if 29 <= u - x <= 58 and abs(v - y) <= 0.36 * (u - x):
                score = 0.5 * (a + b)
                if score > best:
                    best, pair = score, np.float32([[x, y], [u, v]])
    if pair is None or best < 0.39:
        return Detection(None, None, best)
    dx, dy = pair[1] - pair[0]
    matrix = cv.getRotationMatrix2D(
        tuple(map(float, pair[0])),
        float(np.degrees(np.arctan2(dy, dx))),
        float(26 / np.hypot(dx, dy)),
    )
    matrix[:, 2] += _TARGET[0] - pair[0]
    crop = cv.warpAffine(image, matrix, (64, 64), borderMode=cv.BORDER_REFLECT_101)
    return Detection(pair, crop, best)


def quality(im):
    validate(im)
    return {
        "brightness": float(im.mean()),
        "contrast": float(im.std()),
        "laplacian_variance": float(cv.Laplacian(im, cv.CV_32F).var()),
    }


def enhance(crop, method):
    validate(crop)
    if method == "raw":
        return crop.copy()
    if method == "normalize":
        return cv.normalize(crop, None, 0, 255, cv.NORM_MINMAX)
    if method == "gamma":
        return cv.LUT(crop, _GAMMA)
    if method == "stretch":
        lo, hi = np.percentile(crop, [2, 98])
        if hi <= lo:
            return crop.copy()
        return np.clip((crop.astype(float) - lo) * 255 / (hi - lo), 0, 255).astype(np.uint8)
    if method == "denoise":
        return cv.GaussianBlur(crop, (5, 5), 0.95)
    if method == "equalize":
        return cv.equalizeHist(crop)
    if method == "clahe":
        return cv.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(crop)
    if method == "adaptive":
        stats = quality(crop)
        if stats["laplacian_variance"] > 5500:
            crop = enhance(crop, "denoise")
        if stats["contrast"] < 26:
            crop = enhance(crop, "stretch")
        return crop
    raise ValueError(f"Unknown preprocessing method {method}")
