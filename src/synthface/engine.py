"""One in-memory collection. Only the image array enters the ranking path."""

import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from .config import Config
from .records import documents, extract
from .retrieval import Policy, describe, encode, fit, gallery, rank, similarities
from .vision import detect, enhance, quality


def read_policy(path: Path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return Config(**data["config"]), Policy(**data["policy"])
    except (TypeError, KeyError, ValueError) as exc:
        raise ValueError(f"Malformed policy file {path.name}") from exc


@dataclass
class Result:
    details: dict
    aligned: np.ndarray | None
    enhanced: np.ndarray | None


class Collection:
    def __init__(self, cfg: Config, policy: Policy, split="demo", model=None):
        if split not in ("demo", "test", "dev"):
            raise ValueError("Invalid collection")
        self.cfg, self.policy, self.split = cfg, policy, split
        self.model = model
        if self.model is None and policy.feature in ("fisher", "fusion"):
            self.model = fit(cfg)
        self.images, crops = gallery(cfg, split)
        self.vectors = encode(crops, policy.preprocessing, policy.feature, self.model)

    def query(self, image) -> Result:
        start = perf_counter()
        q = quality(image)
        det = detect(image)
        info = dict(
            quality=q,
            detector_score=det.score,
            accepted=False,
            candidates=[],
            gap=None,
            metadata=None,
            warnings=[],
        )
        if q["contrast"] < 26:
            info["warnings"].append("Low contrast")
        if q["brightness"] < 95:
            info["warnings"].append("Low brightness")
        enhanced = None
        if det.crop is None:
            info["warnings"].append("No reliable eye pair")
        else:
            p = self.policy
            enhanced = enhance(det.crop, p.preprocessing)
            vec = describe(enhanced, p.feature, self.model)
            scores = similarities(vec[None], self.vectors, p.metric)
            order, best = rank(scores)
            gap = float(best[0, 0]) - float(best[0, 1])
            info["gap"] = gap
            for i, score in zip(order[0, :3], best[0, :3]):
                j = np.argmax(scores[0, 2 * i : 2 * i + 2])
                info["candidates"].append(dict(id=int(i), view=int(j), score=float(score)))
            info["accepted"] = bool(p.accepts(float(best[0, 0]), gap))
            if info["accepted"]:
                info["metadata"] = extract(documents(int(order[0, 0])))
            else:
                info["warnings"].append("Score or separation below the acceptance boundary")
        info["ms"] = (perf_counter() - start) * 1000
        return Result(info, det.crop, enhanced)


def configure_cpu():
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
