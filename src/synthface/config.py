"""Public protocol parameters. Split codes form separate PRNG namespaces."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

CONDITIONS = ("clean", "dim", "contrast", "noise", "blur", "small", "mixed", "occlusion")
SPLITS = {"train": 1, "dev": 2, "test": 3, "demo": 4}


@dataclass(frozen=True)
class Config:
    seed: int
    train: int
    known: int
    unknown: int
    captures: int
    far_budget: float

    def __post_init__(self):
        for name, lower, upper in (
            ("seed", 0, 2**32 - 1),
            ("train", 4, 500),
            ("known", 3, 500),
            ("unknown", 1, 200),
            ("captures", 1, 10),
        ):
            value = getattr(self, name)
            if type(value) is not int or not lower <= value <= upper:
                raise ValueError(f"{name} must be an integer in [{lower}, {upper}]")
        if type(self.far_budget) is not float or not 0 <= self.far_budget < 1:
            raise ValueError("far_budget must be a float in [0, 1)")


def load(path: Path | None = None) -> Config:
    raw = tomllib.loads((path or Path(__file__).with_name("defaults.toml")).read_text("utf-8"))
    try:
        return Config(**raw)
    except TypeError as exc:
        raise ValueError("Missing or unexpected configuration key") from exc
