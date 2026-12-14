"""Run an offline synthetic query or build a self-contained results explorer."""

import argparse
import base64
import json
from dataclasses import asdict
from pathlib import Path

try:
    import cv2 as cv

    from .config import CONDITIONS
    from .engine import Collection, configure_cpu, read_policy
    from .scenes import render


except ModuleNotFoundError as exc:
    if exc.name not in {"cv2", "numpy"}:
        raise
    raise SystemExit("Install dependencies with python -m pip install -r requirements.txt") from exc


def png(image):
    if image is None:
        return None
    ok, encoded = cv.imencode(".png", image)
    if not ok:
        raise ValueError("Image encoding failed")
    return "data:image/png;base64," + base64.b64encode(encoded).decode("ascii")


def explorer(collection, destination):
    cfg = collection.cfg
    ids = list(
        dict.fromkeys(
            [
                i
                for i in (0, 1, 7, 12, 23, 38, cfg.known, cfg.known + cfg.unknown - 1)
                if i < cfg.known + cfg.unknown
            ]
        )
    )
    data = dict(
        policy=asdict(collection.policy),
        known=cfg.known,
        portraits=ids,
        conditions=CONDITIONS,
        queries={},
        refs={},
    )
    for i in ids:
        for c in CONDITIONS:
            image = render(cfg, collection.split, i, 2, c).image
            result = collection.query(image)
            data["queries"][f"{i}-{c}"] = dict(
                **result.details,
                input=png(image),
                aligned=png(result.aligned),
                enhanced=png(result.enhanced),
            )
            for match in result.details["candidates"]:
                key = 2 * match["id"] + match["view"]
                if key not in data["refs"]:
                    data["refs"][key] = png(collection.images[key])
    page = Path(__file__).with_name("explorer.html").read_text("utf-8")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    destination.parent.mkdir(exist_ok=True, parents=True)
    destination.write_text(page.replace("/*DATA*/", payload), "utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=Path("results/policy.json"))
    sub = parser.add_subparsers(dest="action", required=True)
    command = sub.add_parser("query")
    command.add_argument("portrait", type=int)
    command.add_argument("--condition", choices=CONDITIONS, default="clean")
    command.add_argument("--view", type=int, default=2)
    sub.add_parser("demo").add_argument("--output", type=Path, default=Path("build/explorer.html"))
    args = parser.parse_args()
    configure_cpu()
    try:
        cfg, policy = read_policy(args.policy)
        if args.action == "query":
            if args.view < 2:
                raise ValueError("Choose a query view, starting at 2")
            scene = render(cfg, "demo", args.portrait, args.view, args.condition)
            result = Collection(cfg, policy).query(scene.image)
            print(json.dumps(result.details, indent=2, allow_nan=False))
        else:
            explorer(Collection(cfg, policy), args.output)
            print(f"Open {args.output} in a browser")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
