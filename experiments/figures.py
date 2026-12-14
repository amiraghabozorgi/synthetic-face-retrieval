"""Render the same measurements for the dark gallery and the printed report."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from synthface.engine import Collection, configure_cpu, read_policy
from synthface.scenes import render


@dataclass(frozen=True)
class Theme:
    paper: str
    ink: str
    highlight: str
    contrast: str
    muted: str
    rule: str
    extension: str

    def settings(self):
        return {
            "font.family": "monospace" if self.extension == "svg" else "serif",
            "font.monospace": ["Courier New", "Courier", "Liberation Mono", "DejaVu Sans Mono"],
            "font.serif": ["DejaVu Serif"],
            "font.size": 11,
            "svg.fonttype": "none",
            "svg.hashsalt": "synthetic-face-retrieval",
            "figure.facecolor": self.paper,
            "axes.facecolor": self.paper,
            "axes.labelcolor": self.ink,
            "text.color": self.ink,
            "axes.edgecolor": self.rule,
            "xtick.color": self.muted,
            "ytick.color": self.ink,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }


SCREEN = Theme("#0a0a0a", "#aad2ff", "#70adff", "#adbbff", "#86a9d8", "#253a55", "svg")
PRINT = Theme("white", "black", "#163b78", "#545454", "#333333", "#d3d8de", "png")


def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def finish(fig, path, theme):
    fig.savefig(
        path.with_suffix("." + theme.extension),
        dpi=205,
        bbox_inches="tight",
        pad_inches=0.25,
        facecolor=theme.paper,
        metadata={"Date": None} if theme.extension == "svg" else {"Software": "Matplotlib"},
    )
    plt.close(fig)
    if theme.extension == "svg":
        svg = path.with_suffix(".svg")
        lines = svg.read_text(encoding="utf-8").splitlines()
        svg.write_text("".join(line.rstrip() + "\n" for line in lines), encoding="utf-8")


def cases(root, engine, queries, theme):
    chosen = []
    for group in ("hit", "miss", "false"):
        for r in queries:
            known = r["known"] == "True"
            accepted = engine.policy.accepts(float(r["score"]), float(r["gap"]))
            if (
                group == "hit"
                and known
                and accepted
                and int(r["rank"]) == 1
                and r["condition"] == "mixed"
                or group == "miss"
                and known
                and not accepted
                and int(r["rank"]) > 1
                or group == "false"
                and not known
                and accepted
            ):
                chosen.append(r)
                break
    if not chosen:
        return
    fig, axes = plt.subplots(
        len(chosen),
        6,
        figsize=(11.5, 2.01 * len(chosen)),
        squeeze=False,
        gridspec_kw={"width_ratios": [1, 1, 1, 1, 1, 1.84], "wspace": 0.20, "hspace": 0.26},
    )
    for ax, title in zip(axes[0], ["Query", "Aligned", "Enhanced", "Rank 1", "Rank 2", "Decision"]):
        ax.set_title(title, fontsize=12, weight="bold", pad=10)
    for row, r in zip(axes, chosen):
        index = int(r["portrait"])
        im = render(engine.cfg, "test", index, int(r["view"]), r["condition"]).image
        result = engine.query(im)
        info = result.details
        refs = info["candidates"][:2]
        frames = [im, result.aligned, result.enhanced] + [
            engine.images[m["id"] * 2 + m["view"]] for m in refs
        ]
        for ax, frame in zip(row, frames):
            ax.imshow(frame, cmap="gray", vmin=0, vmax=255)
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
        row[0].set_xlabel(f"P{index:03} · {r['condition']}", fontsize=10)
        for ax, m in zip(row[3:5], refs):
            ax.set_xlabel(f"P{m['id']:03} · {m['score']:.3f}", fontsize=10)
        ax = row[-1]
        ax.axis("off")
        label = (
            "Abstained"
            if not info["accepted"]
            else ("Correct match" if index == refs[0]["id"] else "False accept")
        )
        ax.text(
            0.08,
            0.69,
            label,
            weight="bold",
            color=theme.highlight if label == "Correct match" else theme.contrast,
            fontsize=12,
        )
        ax.text(0.08, 0.45, f"Score gap  {info['gap']:.3f}", fontsize=11)
        ax.text(
            0.08,
            0.21,
            "Enrolled" if index < engine.cfg.known else "Absent",
            color=theme.muted,
            fontsize=10,
        )
    finish(fig, root / "cases", theme)


def robustness(root, rows, theme):
    labels = [r["condition"].capitalize() for r in rows]
    labels[5] = "Low resolution"
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(9.4, 4.2))
    for key, marker, color, label, offset in (
        ("top1", "o", theme.ink, "Ranked first", -0.13),
        ("dir", "s", theme.highlight, "Correct and accepted", 0.13),
    ):
        scores = np.array([float(r[key]) * 100 for r in rows])
        ax.scatter(scores, x + offset, marker=marker, color=color, s=44, label=label, zorder=3)
        for i, s in enumerate(scores):
            if key == "dir":
                ax.text(
                    s - 0.45,
                    i + offset + 0.06,
                    f"{s:.1f}",
                    ha="right",
                    va="center",
                    fontsize=10,
                    color=color,
                )
    ax.set_yticks(x, labels)
    ax.invert_yaxis()
    ax.set_xlim(83, 101)
    ax.set_xticks([85, 90, 95, 100])
    ax.set_xlabel("Share of enrolled queries (%)")
    ax.grid(axis="x", color=theme.rule)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False)
    finish(fig, root / "conditions", theme)


def boundary(root, queries, policy, theme):
    fig, ax = plt.subplots(figsize=(9.4, 4.3))
    for known, label, color in [
        ("True", "Enrolled", theme.highlight),
        ("False", "Absent", theme.contrast),
    ]:
        points = np.array(
            [
                [float(r["score"]), float(r["gap"])]
                for r in queries
                if r["known"] == known and int(r["prediction"]) >= 0
            ]
        )
        if len(points):
            ax.scatter(
                *points.T,
                s=13,
                alpha=0.65,
                marker="o" if known == "True" else "^",
                linewidth=0,
                color=color,
                label=label,
            )
    ax.axvline(policy.threshold, ls="--", color=theme.ink, lw=1)
    ax.axhline(policy.margin, ls="--", color=theme.ink, lw=1)
    ax.set(xlabel="Highest similarity", ylabel="Gap between first and second class")
    ax.legend(loc="upper left", ncol=2, frameon=False)
    finish(fig, root / "boundary", theme)


def run(directory, paper_dir=None):
    configure_cpu()
    cfg, p = read_policy(directory / "policy.json")
    records = read(directory / "queries.csv")
    engine = Collection(cfg, p, "test")
    conditions = read(directory / "conditions.csv")
    for theme, root in ((SCREEN, directory / "figures"), (PRINT, paper_dir or directory / "print")):
        root.mkdir(exist_ok=True, parents=True)
        with plt.rc_context(theme.settings()):
            cases(root, engine, records, theme)
            robustness(root, conditions, theme)
            boundary(root, records, p, theme)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("build/results"))
    parser.add_argument("--paper-dir", type=Path, help="Directory for printable PNG figures")
    args = parser.parse_args()
    run(args.output, args.paper_dir)
