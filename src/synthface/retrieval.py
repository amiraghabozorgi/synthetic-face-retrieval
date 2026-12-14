"""Small-sample discriminant learning and exhaustive reference search."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .config import Config
from .scenes import render
from .vision import PRESETS, detect, enhance

FEATURES = ("pixels", "hog", "fisher", "fusion")
METRICS = ("cosine", "l1")
_HOG = cv.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)


def unit(x):
    return x / max(float(np.linalg.norm(x)), 1e-8)


def pixels(crop):
    x = cv.resize(crop, (16, 16), interpolation=cv.INTER_AREA).astype(np.float32).ravel()
    return unit(x - x.mean())


@dataclass(frozen=True)
class Fisher:
    mean: np.ndarray
    matrix: np.ndarray

    def project(self, x):
        return unit(np.einsum("ij,j->i", self.matrix, x - self.mean))


def fit(cfg: Config) -> Fisher:
    """Whiten regularized within-class scatter, then diagonalize between-class scatter."""
    means, residuals = [], []
    for i in range(cfg.train):
        views = []
        for j, c in enumerate(("clean", "clean", "noise", "mixed", "small", "occlusion")):
            crop = detect(render(cfg, "train", i, j, c).image).crop
            if crop is not None:
                views.append(pixels(crop))
        if len(views) >= 2:
            center = np.mean(views, axis=0)
            means.append(center)
            residuals.extend(np.asarray(views) - center)
    if len(means) < 3:
        raise ValueError("Insufficient training detections")
    residuals = np.asarray(residuals, dtype=float)
    means = np.asarray(means, dtype=float)
    center = means.mean(axis=0)
    within = residuals.T @ residuals / len(residuals)
    values, basis = np.linalg.eigh(within)
    ridge = 0.5 * np.trace(within) / len(values) + 1e-8
    transform = basis / np.sqrt(np.maximum(values, 0) + ridge)
    whitened = (means - center) @ transform
    _, vectors = np.linalg.eigh(whitened.T @ whitened)
    k = min(64, len(means) - 1)
    return Fisher(center.astype(np.float32), (transform @ vectors[:, -k:]).T.astype(np.float32))


def describe(crop, feature, model=None):
    if feature == "pixels":
        return pixels(crop)
    if feature == "hog":
        return unit(_HOG.compute(crop).ravel())
    if feature not in ("fisher", "fusion") or model is None:
        raise ValueError("Choose a supported descriptor and fit Fisher for learned features")
    learned = model.project(pixels(crop))
    if feature == "fisher":
        return learned
    return unit(np.concatenate((learned, describe(crop, "hog"))))


def similarities(queries, refs, metric):
    """Both inputs are row-wise unit descriptors. Larger values always rank first."""
    if queries.ndim != 2 or refs.ndim != 2 or queries.shape[1] != refs.shape[1] or not len(refs):
        raise ValueError("Incompatible descriptor matrices")
    if not np.isfinite(queries).all() or not np.isfinite(refs).all():
        raise ValueError("Non-finite descriptor")
    if metric == "cosine":
        return cv.gemm(queries, refs, 1, None, 0, flags=cv.GEMM_2_T)
    if metric == "l1":
        distances, idx = cv.batchDistance(
            queries, refs, cv.CV_32F, normType=cv.NORM_L1, K=len(refs)
        )
        ordered = np.empty_like(distances)
        np.put_along_axis(ordered, idx, distances, axis=1)
        return 1 - ordered / np.sqrt(float(queries.shape[1]))
    raise ValueError("Invalid metric")


@dataclass(frozen=True)
class Policy:
    preprocessing: str
    feature: str
    metric: str
    threshold: float
    margin: float

    def __post_init__(self):
        if (
            self.preprocessing not in PRESETS
            or self.feature not in FEATURES
            or self.metric not in METRICS
        ):
            raise ValueError("Invalid method")
        if not np.isfinite([self.threshold, self.margin]).all() or self.margin < 0:
            raise ValueError("Invalid rejection boundary")

    def accepts(self, score, gap):
        return (score >= self.threshold) & (gap >= self.margin)


def rank(scores):
    """References are interleaved by view within each class."""
    if scores.ndim != 2 or scores.shape[1] < 4 or scores.shape[1] % 2:
        raise ValueError("Two references per class required")
    per_class = scores.reshape(len(scores), -1, 2).max(axis=2)
    order = np.argsort(-per_class, axis=1, kind="stable")
    best = np.take_along_axis(per_class, order, axis=1)
    return order, best


def encode(crops, method, feature, model):
    return np.stack([describe(enhance(c, method), feature, model) for c in crops])


def gallery(cfg, split):
    items = [render(cfg, split, i, j).image for i in range(cfg.known) for j in (0, 1)]
    crops = [detect(im).crop for im in items]
    if any(c is None for c in crops):
        raise ValueError("Missing gallery detection. Cannot construct a complete reference set")
    return items, crops
