"""Measure standalone query latency in a process separate from model selection."""

import argparse
import csv
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from synthface.config import CONDITIONS
from synthface.engine import Collection, configure_cpu, read_policy
from synthface.scenes import render

from .files import save_csv, save_json


def profile(root):
    configure_cpu()
    cfg, policy = read_policy(root / "policy.json")
    t = perf_counter()
    engine = Collection(cfg, policy, "test")
    startup = perf_counter() - t
    for i in range(12):
        engine.query(render(cfg, "test", i % cfg.known, 2).image)
    with (root / "queries.csv").open(encoding="utf-8") as f:
        expected = list(csv.DictReader(f))
    times = []
    for row in expected:
        im = render(cfg, "test", int(row["portrait"]), int(row["view"]), row["condition"]).image
        result = engine.query(im).details
        got = result["candidates"][0]["id"] if result["candidates"] else -1
        decision = (
            policy.accepts(float(row["score"]), float(row["gap"])) and int(row["prediction"]) >= 0
        )
        if got != int(row["prediction"]) or decision != result["accepted"]:
            raise ValueError(f"Single query disagrees with batch for {row}")
        times.append(
            dict(
                portrait=row["portrait"],
                view=row["view"],
                condition=row["condition"],
                ms=result["ms"],
            )
        )
    if len(times) != (cfg.known + cfg.unknown) * cfg.captures * len(CONDITIONS):
        raise ValueError("Incomplete query log")
    save_csv(root / "times.csv", times)
    peak = None
    if sys.platform in ("linux", "darwin"):
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
            1024 if sys.platform == "linux" else 1024**2
        )
    values = np.array([r["ms"] for r in times])
    info = dict(
        system=platform.system(),
        machine=platform.machine(),
        count=len(times),
        startup_seconds=startup,
        peak_rss_mib=peak,
        reference_bytes=engine.vectors.nbytes,
        median_ms=float(np.median(values)),
        p95_ms=float(np.percentile(values, 95)),
        mean_ms=float(np.mean(values)),
    )
    save_json(root / "runtime.json", info)
    print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("build/results"))
    profile(parser.parse_args().output)
