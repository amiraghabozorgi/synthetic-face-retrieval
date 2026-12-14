import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from experiments.benchmark import run
from experiments.figures import run as plot
from experiments.profile import profile
from synthface.cli import explorer
from synthface.config import load
from synthface.engine import read_policy

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize(
    "key,value",
    [("known", True), ("seed", -1), ("unknown", 0), ("far_budget", 1.0), ("captures", 99)],
)
def test_invalid_config(cfg, key, value):
    with pytest.raises(ValueError):
        replace(cfg, **{key: value})


def test_config_file(tmp_path):
    p = tmp_path / "settings.toml"
    with pytest.raises(FileNotFoundError):
        load(p)
    p.write_text("test = 3")
    with pytest.raises(ValueError):
        load(p)


@pytest.mark.parametrize("bad", [b"{", b'{"config":{}}', b"\xff", b"[]"])
def test_corrupt_policy(tmp_path, bad):
    p = tmp_path / "policy.json"
    p.write_bytes(bad)
    with pytest.raises(ValueError):
        read_policy(p)


def test_policy_guardrails(tmp_path):
    values = json.loads((ROOT / "results/policy.json").read_text())
    values["policy"]["margin"] = -1
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(values))
    with pytest.raises(ValueError):
        read_policy(path)


def test_cli_error():
    call = subprocess.run(
        [sys.executable, "-m", "synthface.cli", "query", "-1"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert call.returncode == 2 and "outside" in call.stderr


def test_explorer(engine, tmp_path):
    path = tmp_path / "demo.html"
    explorer(engine, path)
    page = path.read_text("utf-8")
    assert "/*DATA*/" not in page and "https://" not in page
    payload = json.loads(page.split("const data=", 1)[1].split(";\nconst el=", 1)[0])
    assert len(payload["queries"]) == 64 and payload["refs"]
    assert payload["queries"]["7-mixed"]["metadata"]["fields"]["region"]["state"] == "conflict"


def test_tiny_protocol(cfg, tmp_path):
    small = replace(cfg, known=5, unknown=3, captures=1, train=8)
    run(small, tmp_path)
    profile(tmp_path)
    plot(tmp_path)
    assert json.loads((tmp_path / "metrics.json").read_text())["test"]["queries"] == 64
    assert len((tmp_path / "development.csv").read_text().splitlines()) == 65
    assert (tmp_path / "print/conditions.png").stat().st_size > 10000
    assert (tmp_path / "figures/conditions.svg").stat().st_size > 10000


def test_release_metrics():
    from experiments.verify import verify

    verify(ROOT / "results")


def test_without_runtime_packages():
    import os

    result = subprocess.run(
        [sys.executable, "-S", "-m", "synthface.cli", "query", "1"],
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert result.returncode != 0 and "requirements.txt" in result.stderr


def test_offline_guide():
    import re

    from experiments.guide import guide

    html = guide()
    assert html == (ROOT / "index.html").read_text(encoding="utf-8")
    assert '"Courier New"' in html and "#0a0a0a" in html
    for target in re.findall(r'(?:href|src)="(.*?)"', html):
        if target.startswith("#"):
            assert f'id="{target[1:]}"' in html
        elif not target.startswith("https://"):
            assert (ROOT / target).exists(), target


def test_screen_and_print_artifacts():
    from xml.etree import ElementTree

    gallery = (ROOT / "docs/explorer.html").read_text(encoding="utf-8")
    assert '"Courier New"' in gallery and "#0a0a0a" in gallery and "/*DATA*/" not in gallery
    for name in ("cases", "conditions", "boundary"):
        svg = ROOT / f"results/figures/{name}.svg"
        ElementTree.parse(svg)
        source = svg.read_text(encoding="utf-8")
        assert "Courier New" in source and "#0a0a0a" in source
        assert (ROOT / f"report/figures/{name}.png").read_bytes().startswith(b"\x89PNG")
