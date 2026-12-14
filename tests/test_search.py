import numpy as np
import pytest

from experiments.benchmark import auc, calibrate, evaluate, operating, summary
from synthface.retrieval import FEATURES, Policy, describe, fit, rank, similarities
from synthface.scenes import render
from synthface.vision import detect


@pytest.mark.parametrize("feature,dim", zip(FEATURES, (256, 1764, 64, 1828)))
def test_dimensions(engine, feature, dim):
    x = describe(detect(engine.images[0]).crop, feature, engine.model)
    assert len(x) == dim
    assert np.isclose(np.linalg.norm(x), 1)


def test_reproducible_projection(cfg, engine):
    new = fit(cfg)
    # Eigenvector signs are arbitrary. Compare the induced quadratic forms.
    assert np.allclose(
        new.matrix.T @ new.matrix, engine.model.matrix.T @ engine.model.matrix, atol=0.01
    )


def test_model_required():
    with pytest.raises(ValueError):
        describe(np.zeros((64, 64), np.uint8), "fisher")


@pytest.mark.parametrize("name", ["cosine", "l1"])
def test_metric(name):
    x = np.eye(2, dtype=np.float32)
    y = np.vstack((x, -x))
    found = similarities(x, y, name)
    expected = x @ y.T if name == "cosine" else 1 - np.abs(x[:, None] - y).sum(axis=2) / np.sqrt(2)
    np.testing.assert_allclose(found, expected, atol=1e-6)


def test_similarity_guardrails():
    x = np.eye(2, dtype=np.float32)
    for y, m in [(np.ones((2, 3)), "cosine"), (x, "pearson"), (x * np.nan, "l1")]:
        with pytest.raises(ValueError):
            similarities(x, y, m)
    with pytest.raises(ValueError):
        rank(np.ones((4, 5)))


def test_rank_class_pool_and_ties():
    ids, scores = rank(np.array([[0.5, 0.4, 0.7, 0.71, 0.1, 0.5]]))
    assert ids.tolist() == [[1, 0, 2]]
    assert scores.tolist() == [[0.71, 0.5, 0.5]]


def test_image_ap_and_misses():
    scores = np.array([[0.9, 0.2, 0.6, 0.4], [0.2, 0.1, 0.9, 0.8], [0.9, 0.1, 0.8, 0.2]])
    out = evaluate(scores, np.array([0, 1, 2]), np.array([True, False, True]))
    assert out["ap"].tolist() == [0.75, 0, 0]
    assert summary(out) == dict(top1=0.5, top5=0.5, map=0.375)
    assert out["prediction"][1] == -1


def test_auc_midrank():
    assert auc(np.array([1.0, 2.0]), np.array([0.0, 1.0])) == 0.875


def test_dev_threshold_counts_ties():
    out = evaluate(
        np.array([[0.99, 0.1, 0.8, 0.7], [0.9, 0.8, 0.4, 0.3], [0.9, 0.8, 0.4, 0.3]]),
        np.array([0, 2, 3]),
        np.ones(3, bool),
    )
    p = Policy("raw", "pixels", "cosine", *calibrate(out, 0.5))
    stats = operating(out, p)
    assert stats["far"] == 0 and stats["dir"] == 1


def test_boundary():
    p = Policy("raw", "hog", "cosine", 0.7, 0.1)
    assert p.accepts(0.7, 0.1)
    assert not p.accepts(0.69, 0.2) and not p.accepts(0.99, 0.099)


@pytest.mark.parametrize(
    "portrait,condition,accepted",
    [(7, "mixed", True), (119, "occlusion", False), (1, "clean", True)],
)
def test_demo_query(engine, portrait, condition, accepted):
    result = engine.query(render(engine.cfg, "demo", portrait, 2, condition).image)
    assert result.details["accepted"] == accepted
    assert bool(result.details["metadata"]) == accepted
    assert len(result.details["candidates"]) == 3
    if accepted:
        assert result.details["candidates"][0]["id"] == portrait


def test_empty_scene_stops_search(engine):
    result = engine.query(np.zeros((160, 160), np.uint8))
    assert not result.details["accepted"] and not result.details["candidates"]
    assert result.enhanced is None and result.details["metadata"] is None
