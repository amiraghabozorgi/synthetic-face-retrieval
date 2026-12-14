from pathlib import Path

import pytest

from synthface.config import load
from synthface.engine import Collection, configure_cpu, read_policy

ROOT = Path(__file__).parents[1]
configure_cpu()


@pytest.fixture(scope="session")
def cfg():
    return load()


@pytest.fixture(scope="session")
def engine():
    return Collection(*read_policy(ROOT / "results/policy.json"))
