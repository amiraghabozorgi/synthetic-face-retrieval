"""Fit on train, select and calibrate on dev, then measure the frozen test protocol."""

import argparse
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from synthface.config import CONDITIONS, load
from synthface.retrieval import FEATURES, METRICS, Policy, encode, fit, gallery, rank, similarities
from synthface.scenes import render
from synthface.vision import PRESETS, detect

from .files import save_csv, save_json
from .text_eval import evaluate_text


@dataclass
class Batch:
    images: list
    crops: list
    ids: np.ndarray
    labels: list
    views: list
    errors: np.ndarray
    refs: list
    ref_crops: list

    @property
    def detected(self):
        return self.errors >= 0


def collect(cfg, split):
    items, crops = gallery(cfg, split)
    batch = Batch([], [], [], [], [], [], items, crops)
    for i in range(cfg.known + cfg.unknown):
        for v in range(2, 2 + cfg.captures):
            for condition in CONDITIONS:
                scene = render(cfg, split, i, v, condition)
                det = detect(scene.image)
                error = (
                    -1
                    if det.eyes is None
                    else float(np.linalg.norm(scene.eyes - det.eyes, axis=1).max())
                )
                batch.images.append(scene.image)
                batch.crops.append(
                    det.crop if det.crop is not None else np.zeros((64, 64), np.uint8)
                )
                batch.ids.append(i)
                batch.labels.append(condition)
                batch.views.append(v)
                batch.errors.append(error)
    batch.ids = np.asarray(batch.ids)
    batch.errors = np.asarray(batch.errors)
    return batch


def evaluate(scores, ids, detected):
    """Use the best view for class rank, both relevant views for image AP."""
    order, best = rank(scores)
    best = best.astype(float)
    known = ids < order.shape[1]
    valid = known & detected
    ranks = np.zeros(len(ids), int)
    ranks[valid] = np.argmax(order[valid] == ids[valid, None], axis=1) + 1
    r1, r2 = np.zeros((2, len(ids)), int)
    ranking = np.argsort(-scores[valid], axis=1, kind="stable") // 2
    positions = np.where(ranking == ids[valid, None])[1].reshape(-1, 2) + 1
    r1[valid], r2[valid] = positions.T
    ap = np.zeros(len(ids))
    ap[valid] = 0.5 / r1[valid] + 1 / r2[valid]
    return dict(
        known=known,
        rank=ranks,
        first=r1,
        second=r2,
        ap=ap,
        prediction=np.where(detected, order[:, 0], -1),
        score=np.where(detected, best[:, 0], -2.0),
        gap=np.where(detected, best[:, 0] - best[:, 1], 0.0),
    )


def summary(out):
    k = out["known"]
    r = out["rank"][k]
    return dict(
        top1=float(np.mean(r == 1)),
        top5=float(np.mean((r > 0) & (r <= 5))),
        map=float(out["ap"][k].mean()),
    )


def calibrate(out, budget):
    """Scan 101 gap cutoffs. Set the least strict score threshold satisfying the budget."""
    known, score, gap = out["known"], out["score"], out["gap"]
    cap = int((~known).sum() * budget)
    candidates = []
    for margin in np.linspace(0, 0.25, 101):
        eligible = (gap >= margin) & (out["prediction"] >= 0)
        unknown = np.sort(score[eligible & ~known])[::-1]
        threshold = float(np.nextafter(unknown[cap], np.inf)) if len(unknown) > cap else -1.0
        accepted = eligible & (score >= threshold)
        correct = (out["rank"] == 1) & accepted
        candidates.append(
            (int(correct.sum()), -int((accepted & ~correct).sum()), -float(margin), threshold)
        )
    _, _, neg_margin, threshold = max(candidates)
    return threshold, -neg_margin


def auc(positive, negative):
    neg = np.sort(negative)
    return float(
        (np.searchsorted(neg, positive, "left") + np.searchsorted(neg, positive, "right")).mean()
        / (2 * len(neg))
    )


def operating(out, policy):
    known = out["known"]
    accepted = policy.accepts(out["score"], out["gap"]) & (out["prediction"] >= 0)
    true = int(np.sum((out["rank"] == 1) & accepted))
    wrong = int(np.sum(known & accepted & (out["rank"] != 1)))
    false = int(np.sum(~known & accepted))
    return dict(
        accepted_correct=true,
        accepted_wrong=wrong,
        accepted_unknown=false,
        rejected_known=int(np.sum(known & ~accepted)),
        dir=float(true / known.sum()),
        far=float(false / (~known).sum()),
        frr=float((~accepted)[known].mean()),
        auc=auc(out["score"][known], out["score"][~known]),
    )


def select(cfg, batch, model):
    rows = []
    best_key = (-1.0, -1.0)
    for method in PRESETS:
        for feature in FEATURES:
            start = perf_counter()
            vectors = encode(batch.ref_crops + batch.crops, method, feature, model)
            duration = (perf_counter() - start) * 1000 / len(vectors)
            refs, queries = np.split(vectors, [len(batch.refs)])
            for metric in METRICS:
                start = perf_counter()
                scores = similarities(queries, refs, metric)
                ms = (perf_counter() - start) * 1000 / len(queries)
                out = evaluate(scores, batch.ids, batch.detected)
                stats = summary(out)
                rows.append(
                    dict(
                        preprocessing=method,
                        feature=feature,
                        metric=metric,
                        **stats,
                        dimensions=refs.shape[1],
                        encode_ms=duration,
                        score_ms=ms,
                    )
                )
                key = (stats["map"], stats["top1"])
                if key > best_key:
                    best_key = key
                    winner = method, feature, metric
                    best = out
    policy = Policy(*winner, *calibrate(best, cfg.far_budget))
    return policy, rows, {**summary(best), **operating(best, policy)}


def variants(policy):
    m, f, d = policy.preprocessing, policy.feature, policy.metric
    yield "selected", m, f, d
    for other in PRESETS:
        if other != m:
            yield "preprocessing", other, f, d
    for other in FEATURES:
        if other != f:
            yield "feature", m, other, d
    for other in METRICS:
        if other != d:
            yield "metric", m, f, other
    yield "fixed crop", m, f, d


def compare(batch, model, policy):
    rows = []
    for axis, method, feature, metric in variants(policy):
        refs, crops = batch.ref_crops, batch.crops
        detected = batch.detected
        if axis == "fixed crop":
            refs, crops = [
                [cv.resize(im[28:132, 28:132], (64, 64)) for im in group]
                for group in (batch.refs, batch.images)
            ]
            detected = np.ones(len(crops), bool)
        features = encode(refs + crops, method, feature, model)
        gallery_vectors, queries = np.split(features, [len(refs)])
        out = evaluate(similarities(queries, gallery_vectors, metric), batch.ids, detected)
        rows.append(
            dict(change=axis, preprocessing=method, feature=feature, metric=metric, **summary(out))
        )
        if axis == "selected":
            chosen = out
    return chosen, rows


def split_summary(batch, out, policy):
    rows = []
    for c in CONDITIONS:
        mask = np.array(batch.labels) == c
        subset = {k: v[mask] for k, v in out.items()}
        rows.append(
            dict(
                condition=c,
                localized=float(np.mean(batch.detected[mask] & (batch.errors[mask] <= 4))),
                **summary(subset),
                **operating(subset, policy),
            )
        )
    return rows


def interval(cfg, out):
    """Bootstrap whole identities to retain repeated captures and paired treatments."""
    per_id = (out["rank"][out["known"]] == 1).reshape(cfg.known, -1).mean(axis=1)
    rng = np.random.default_rng([cfg.seed, 99])
    draws = rng.choice(per_id, size=(5000, cfg.known)).mean(axis=1)
    return np.percentile(draws, [2.5, 97.5]).tolist()


def negatives(cfg):
    rng = np.random.default_rng([cfg.seed, 90])
    rows = []
    for family in ("flat", "noise", "shapes"):
        positives = 0
        for _ in range(100):
            image = np.full((160, 160), rng.integers(30, 225), np.uint8)
            if family == "noise":
                image = rng.integers(0, 256, image.shape, dtype=np.uint8)
            if family == "shapes":
                for _ in range(10):
                    cv.circle(
                        image,
                        tuple(rng.integers(0, 160, 2)),
                        int(rng.integers(3, 25)),
                        int(rng.integers(0, 256)),
                        -1,
                    )
            positives += detect(image).eyes is not None
        rows.append({"family": family, "count": 100, "detections": positives})
    return rows


def run(cfg, root):
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    root.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    model = fit(cfg)
    train_seconds = perf_counter() - start
    policy, grid, dev = select(cfg, collect(cfg, "dev"), model)
    print("Selected on development", policy, dev, flush=True)
    save_csv(root / "development.csv", grid)
    save_json(root / "policy.json", dict(config=asdict(cfg), policy=asdict(policy)))
    test = collect(cfg, "test")
    out, comparisons = compare(test, model, policy)
    save_csv(root / "ablation.csv", comparisons)
    save_csv(root / "conditions.csv", split_summary(test, out, policy))
    save_csv(root / "negatives.csv", negatives(cfg))
    rows = []
    for i, label in enumerate(test.labels):
        rows.append(
            dict(
                portrait=test.ids[i],
                view=test.views[i],
                condition=label,
                eye_error=test.errors[i],
                **{key: value[i] for key, value in out.items()},
            )
        )
    save_csv(root / "queries.csv", rows)
    stats = dict(
        python=platform.python_version(),
        opencv=cv.__version__,
        numpy=np.__version__,
        train_seconds=train_seconds,
        development=dev,
        test={
            **summary(out),
            **operating(out, policy),
            "top1_ci": interval(cfg, out),
            "queries": len(test.ids),
            "detected": int(test.detected.sum()),
            "localized": int(np.sum(test.detected & (test.errors <= 4))),
        },
    )
    save_json(root / "metrics.json", stats)
    evaluate_text(root)
    print(stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, default=Path("build/results"))
    args = parser.parse_args()
    run(load(args.config), args.output)
