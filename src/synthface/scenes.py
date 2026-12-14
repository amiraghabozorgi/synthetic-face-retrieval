"""A procedural grayscale portrait collection with image-space eye annotations."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .config import CONDITIONS, SPLITS, Config

SIZE = 160
AA = cv.LINE_AA


@dataclass(frozen=True)
class Scene:
    image: np.ndarray
    eyes: np.ndarray


def _draw(person, take):
    """Stable morphology, variable expression and lighting. No labels are drawn."""

    def sample(low, high):
        return int(person.integers(low, high + 1))

    bg = int(take.integers(172, 238))
    im = np.full((SIZE, SIZE), bg, np.uint8)
    x, y = 80, 80
    w, h = sample(42, 55), sample(52, 62)
    skin, ink = sample(138, 219), sample(19, 51)
    hair = sample(42, 119)
    cv.ellipse(im, (80, 166), (62, 36), 0, 0, 360, int(take.integers(80, 165)), -1, AA)
    cv.rectangle(im, (64, 113), (96, 146), skin - 28, -1)
    for sign in (-1, 1):
        cv.ellipse(im, (x + sign * w, 87), (8, 12), 0, 0, 360, skin - 22, -1, AA)
    cv.ellipse(im, (x, y), (w, h), 0, 0, 360, skin, -1, AA)
    cv.ellipse(im, (x, y), (w, h), 0, 0, 360, ink, 2, AA)
    # A fringe whose depth, part and number of waves vary by portrait.
    part, waves, depth = sample(-23, 23), sample(2, 7), sample(5, 19)
    theta = np.linspace(np.pi, 2 * np.pi, 80)
    cap = np.c_[x + (w + 2) * np.cos(theta), y - 3 + (h + 3) * np.sin(theta)]
    t = np.linspace(1, -1, 80)
    edge = np.c_[
        x + t * (w + 1), y - h + depth + 29 * t**2 + 4 * np.cos(waves * np.pi * (t - part / w))
    ]
    cv.fillPoly(im, [np.round(np.vstack((cap, edge))).astype(np.int32)], hair, AA)
    cv.polylines(im, [np.int32(edge)], False, ink, 2, AA)

    gap, eye_y = sample(18, 25), sample(68, 77)
    eye_w, eye_h = sample(9, 12), sample(6, 8)
    brow, slope, weight = sample(11, 17), sample(-5, 5), sample(1, 4)
    gaze = int(take.integers(-1, 2))
    eyes = []
    for side in (-1, 1):
        cx = x + side * gap
        cv.line(
            im,
            (cx - side * 9, eye_y - brow + slope),
            (cx + side * 10, eye_y - brow - slope),
            ink,
            weight,
            AA,
        )
        cv.ellipse(im, (cx, eye_y), (eye_w, eye_h), 0, 0, 360, 248, -1, AA)
        cv.ellipse(im, (cx, eye_y), (eye_w, eye_h), 0, 0, 360, ink, 1, AA)
        cv.circle(im, (cx + gaze, eye_y), 4, 14, -1, AA)
        cv.circle(im, (cx + gaze - 1, eye_y - 1), 1, 221, -1, AA)
        eyes.append((cx + gaze, eye_y))
    nx, ny = sample(3, 10), sample(89, 101)
    cv.polylines(im, [np.int32([[81, 81], [80 - nx, ny - 2], [83, ny]])], False, skin - 78, 2, AA)
    if sample(0, 1):
        for _ in range(sample(4, 16)):
            cv.circle(
                im,
                (80 + sample(15, 35) * (-1) ** sample(0, 1), sample(88, 99)),
                1,
                skin - 66,
                -1,
                AA,
            )
    width, cy = sample(10, 23), sample(106, 119)
    bend = sample(-3, 8) + int(take.integers(-3, 4))
    t = np.linspace(-1, 1, 24)
    lip = np.c_[80 + width * t, cy - bend * t**2]
    cv.polylines(im, [np.int32(lip)], False, ink, sample(1, 4), AA)
    if sample(0, 3) == 0:
        cv.ellipse(im, (80, 101), (sample(13, 20), 4), 0, 0, 360, hair, -1, AA)
    return im, np.float32(eyes)


def _degrade(image, condition, rng):
    if condition == "clean":
        return image
    if condition == "blur":
        return cv.GaussianBlur(image, (0, 0), 2.1)
    if condition == "small":
        return cv.resize(
            cv.resize(image, (42, 42), interpolation=cv.INTER_AREA),
            (SIZE, SIZE),
            interpolation=cv.INTER_CUBIC,
        )
    if condition == "occlusion":
        result = image.copy()
        cv.rectangle(result, (33, 96), (127, 125), 96, -1)
        return result
    x = image.astype(np.float32)
    if condition == "dim":
        x = 0.43 * x
    elif condition == "contrast":
        x = 128 + 0.29 * (x - 128)
    elif condition == "noise":
        x += rng.normal(0, 24, x.shape)
    elif condition == "mixed":
        x = cv.GaussianBlur(x, (0, 0), 1.25) * np.linspace(0.23, 0.82, SIZE) + rng.normal(
            0, 12, x.shape
        )
    else:
        raise ValueError(f"Unknown condition {condition}")
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def render(cfg: Config, split: str, index: int, view: int, condition: str = "clean") -> Scene:
    """Views 0 and 1 are references. Conditions share the same underlying capture."""
    if split not in SPLITS or condition not in CONDITIONS:
        raise ValueError("Invalid split or condition")
    limit = cfg.train if split == "train" else cfg.known + cfg.unknown
    if not 0 <= index < limit or not 0 <= view < (6 if split == "train" else cfg.captures + 2):
        raise ValueError("Portrait or view outside the configured collection")
    base = [cfg.seed, SPLITS[split], index]
    pose = np.random.default_rng(base + [1, view])
    im, eyes = _draw(np.random.default_rng(base + [0]), pose)
    angle = 6 if view < 2 else 16
    matrix = cv.getRotationMatrix2D((80, 80), pose.uniform(-angle, angle), pose.uniform(0.87, 1.10))
    matrix[:, 2] += pose.uniform(-10, 10, 2)
    im = cv.warpAffine(im, matrix, (SIZE, SIZE), borderMode=cv.BORDER_REPLICATE)
    im = cv.convertScaleAbs(im, alpha=pose.uniform(0.91, 1.04), beta=pose.uniform(-5, 6))
    return Scene(_degrade(im, condition, pose), cv.transform(eyes[None], matrix)[0])
