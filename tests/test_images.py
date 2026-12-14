import cv2 as cv
import numpy as np
import pytest

from synthface.config import CONDITIONS
from synthface.scenes import render
from synthface.vision import PRESETS, detect, enhance, quality


def test_split_and_view_separation(cfg):
    imgs = [
        render(cfg, split, 0, j).image.tobytes()
        for split in ("train", "dev", "test", "demo")
        for j in range(4)
    ]
    assert len(set(imgs)) == len(imgs)


@pytest.mark.parametrize("condition", CONDITIONS)
def test_degradation_replay(cfg, condition):
    scene = render(cfg, "dev", 3, 2, condition)
    clean = render(cfg, "dev", 3, 2)
    assert np.array_equal(scene.eyes, clean.eyes)
    assert np.array_equal(scene.image, render(cfg, "dev", 3, 2, condition).image)
    assert np.array_equal(scene.image, clean.image) == (condition == "clean")


@pytest.mark.parametrize(
    "args",
    [("external", 1, 2), ("dev", -1, 2), ("dev", 120, 2), ("dev", 0, 4), ("demo", 2, 3, "video")],
)
def test_bad_scene(cfg, args):
    with pytest.raises(ValueError):
        render(cfg, *args)


@pytest.mark.parametrize(
    "image",
    [
        None,
        np.zeros((2, 2), np.uint8),
        np.zeros((160, 160, 3), np.uint8),
        np.ones((160, 160)),
        np.zeros((96, 96), np.uint8),
    ],
)
def test_bad_detector_input(image):
    with pytest.raises(ValueError):
        detect(image)


def test_landmarks(cfg):
    scene = render(cfg, "dev", 1, 2)
    det = detect(scene.image)
    assert np.linalg.norm(scene.eyes - det.eyes, axis=1).max() < 2
    assert det.crop.shape == (64, 64)
    for x in (19, 45):
        # A rendered catchlight can cover the center of the iris.
        assert np.median(det.crop[25:28, x - 1 : x + 2]) < 90


def test_blank():
    assert detect(np.full((160, 160), 128, np.uint8)).crop is None


@pytest.mark.parametrize("method", PRESETS)
def test_enhancement(cfg, method):
    im = detect(render(cfg, "dev", 1, 2, "mixed").image).crop
    before = im.copy()
    result = enhance(im, method)
    assert result.dtype == np.uint8 and result.shape == im.shape and np.array_equal(im, before)
    assert np.isfinite(enhance(np.zeros_like(im), method)).all()


def test_enhancement_effects(cfg):
    crop = detect(render(cfg, "dev", 1, 2, "dim").image).crop
    assert quality(enhance(crop, "stretch"))["contrast"] > quality(crop)["contrast"]
    assert enhance(crop, "gamma").mean() > crop.mean()
    assert (
        cv.Laplacian(enhance(crop, "denoise"), cv.CV_32F).var()
        < quality(crop)["laplacian_variance"]
    )
    with pytest.raises(ValueError):
        enhance(crop, "missing")
