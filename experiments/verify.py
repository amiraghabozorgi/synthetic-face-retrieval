"""Cross-check released aggregates using the query and annotation logs alone."""

import argparse
import ast
import csv
import json
from math import isclose
from pathlib import Path
from statistics import median


def require(condition, message):
    if not condition:
        raise ValueError(f"Inconsistent experiment: {message}")


def verify(root):
    def read(name):
        with (root / name).open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def obj(name):
        return json.loads((root / name).read_text("utf-8"))

    p = obj("policy.json")
    cfg, p = p["config"], p["policy"]
    stats = obj("metrics.json")["test"]
    dev = read("development.csv")
    require(
        len(dev) == len({(r["preprocessing"], r["feature"], r["metric"]) for r in dev}) == 64,
        "grid coverage",
    )
    winner = max(dev, key=lambda r: (float(r["map"]), float(r["top1"])))
    require(all(p[k] == winner[k] for k in ("preprocessing", "feature", "metric")), "selection")
    rows = read("queries.csv")
    conditions = read("conditions.csv")
    ids = {(int(r["portrait"]), int(r["view"]), r["condition"]) for r in rows}
    expected = {
        (i, v, c["condition"])
        for i in range(cfg["known"] + cfg["unknown"])
        for v in range(2, 2 + cfg["captures"])
        for c in conditions
    }
    require(ids == expected and len(ids) == len(rows) == stats["queries"], "query coverage")
    for r in rows:
        first, second = int(r["first"]), int(r["second"])
        require((first == second == 0) or 0 < first < second <= 2 * cfg["known"], "reference ranks")
        ap = 0.5 / first + 1 / second if first else 0
        require(isclose(ap, float(r["ap"])), "AP")
        require((int(r["portrait"]) < cfg["known"]) == (r["known"] == "True"), "membership")
        require((int(r["portrait"]) == int(r["prediction"])) == (int(r["rank"]) == 1), "rank")
        r["ok"] = (
            int(r["prediction"]) >= 0
            and float(r["score"]) >= p["threshold"]
            and float(r["gap"]) >= p["margin"]
        )
    for summary in [stats, *conditions]:
        subset = [r for r in rows if r["condition"] == summary.get("condition", r["condition"])]
        known = [r for r in subset if r["known"] == "True"]
        unknown = [r for r in subset if r["known"] != "True"]
        correct = sum(r["ok"] and r["rank"] == "1" for r in known)
        rejected = sum(not r["ok"] for r in known)
        false = sum(r["ok"] for r in unknown)
        checks = dict(
            top1=sum(r["rank"] == "1" for r in known) / len(known),
            top5=sum(1 <= int(r["rank"]) <= 5 for r in known) / len(known),
            map=sum(float(r["ap"]) for r in known) / len(known),
            dir=correct / len(known),
            far=false / len(unknown),
            frr=rejected / len(known),
            accepted_unknown=false,
            accepted_correct=correct,
            rejected_known=rejected,
            accepted_wrong=len(known) - correct - rejected,
        )
        for key, value in checks.items():
            require(isclose(float(summary[key]), value), key)
    text = read("text_cases.csv")
    for row in read("text.csv"):
        tp = fp = fn = 0
        for case in text:
            if case["method"] != row["method"]:
                continue
            gold = set(ast.literal_eval(case["expected"]))
            got = set(ast.literal_eval(case["extracted"]))
            tp += len(gold & got)
            fp += len(got - gold)
            fn += len(gold - got)
        require(isclose(float(row["f1"]), 2 * tp / (2 * tp + fp + fn)), "text F1")
    time = read("times.csv")
    require(
        len(time) == len(rows)
        and isclose(median(float(r["ms"]) for r in time), obj("runtime.json")["median_ms"]),
        "runtime",
    )
    print(
        f"Verified {len(rows)} queries, {len(dev)} configurations and {len(text)} text evaluations."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    verify(parser.parse_args().output)
