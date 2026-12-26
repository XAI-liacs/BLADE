"""Draw the research figures of the talk from their published sources.

* ``ceg.png``: the code evolution graph of one real leaderboard run, read from
  the raw data on Zenodo (only that run's log is downloaded).
* ``paper-*.png``: figures cropped from our papers on arXiv.

Needs ``pdftoppm`` (poppler). Run from the repository root:

    uv run --with remotezip python docs/presentation/make_figures.py
"""

import json
import math
import subprocess
import tempfile
import urllib.request
from pathlib import Path

import lizard
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MPath
from PIL import Image
from remotezip import RemoteZip

ASSETS = Path(__file__).parent / "assets"

ZENODO_RECORD = "https://zenodo.org/api/records/25082696"
RUN = "run-LLaMEA-5+5-qwen3.8-27b-BBOB-g1-10d-0"
LOG = (
    "blade-leaderboard-qwen3.8-27b/results/leaderboard-qwen3.8-27b-methods/"
    f"{RUN}/log.jsonl"
)

# name: (arXiv id, page, left, top, right, bottom) as fractions of the page
CROPS = {
    "tsne": ("2503.16668", 5, 0.085, 0.108, 0.485, 0.458),
    "cegs": ("2503.16668", 6, 0.50, 0.091, 0.915, 0.414),
    "stn": ("2507.03605", 14, 0.215, 0.140, 0.785, 0.415),
    "sage": ("2601.21511", 6, 0.515, 0.085, 0.925, 0.330),
}

PINK, SOFT, MUTED, LIGHT = "#ff7ab6", "#b8a9ff", "#8592bc", "#dce3f7"
SCORE = LinearSegmentedColormap.from_list(
    "blade", ["#4b3f9e", "#7c5cff", "#ff7ab6", "#ffb547", "#8ee6c0"]
)


def load_run():
    """The evaluated algorithms of the run, in the order of evaluation."""
    with urllib.request.urlopen(ZENODO_RECORD, timeout=60) as response:
        files = json.load(response)["files"]
    url = next(f["links"]["self"] for f in files if "qwen" in f["key"])
    with RemoteZip(url) as archive:
        lines = archive.read(LOG).decode().splitlines()
    return [json.loads(line) for line in lines]


def draw_ceg(run):
    """Plot code size against evaluation, linking each algorithm to its parent."""
    scores, sizes = [], []
    for row in run:
        try:
            score = float(row["fitness"])
        except (TypeError, ValueError):
            score = math.nan
        scores.append(score if math.isfinite(score) else None)
        code = row["code"] or ""
        sizes.append(lizard.analyze_file.analyze_source_code("a.py", code).token_count)
    index = {row["id"]: i for i, row in enumerate(run)}
    parents = [
        [index[p] for p in (row["parent_ids"] or []) if p in index] for row in run
    ]
    scored = [i for i, s in enumerate(scores) if s is not None]
    best = max(scored, key=lambda i: scores[i])
    lineage, todo = {best}, [best]
    while todo:
        for parent in parents[todo.pop()]:
            if parent not in lineage:
                lineage.add(parent)
                todo.append(parent)
    children = [0] * len(run)
    for row_parents in parents:
        for parent in row_parents:
            children[parent] += 1

    plt.rcParams.update(
        {
            "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "text.color": LIGHT,
            "axes.labelcolor": LIGHT,
            "xtick.color": LIGHT,
            "ytick.color": LIGHT,
        }
    )
    fig, ax = plt.subplots(figsize=(8.4, 5.0), dpi=220)
    ax.set_facecolor("none")
    x = [i + 1 for i in range(len(run))]
    for child, row_parents in enumerate(parents):
        for parent in row_parents:
            on = child in lineage and parent in lineage
            (ax0, ay0), (bx, by) = (x[parent], sizes[parent]), (x[child], sizes[child])
            mid = (ax0 + bx) / 2
            curve = MPath(
                [(ax0, ay0), (mid, ay0), (mid, by), (bx, by)],
                [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4],
            )
            ax.add_patch(
                PathPatch(
                    curve,
                    fill=False,
                    edgecolor=PINK if on else SOFT,
                    linewidth=2.4 if on else 0.6,
                    alpha=0.95 if on else 0.28,
                    zorder=3 if on else 1,
                )
            )
    area = [14 + 2.6 * children[i] for i in range(len(run))]
    failed = [i for i, s in enumerate(scores) if s is None]
    ax.scatter(
        [x[i] for i in failed],
        [sizes[i] for i in failed],
        s=[area[i] for i in failed],
        facecolors="none",
        edgecolors=MUTED,
        linewidths=0.9,
        zorder=2,
    )
    dots = ax.scatter(
        [x[i] for i in scored],
        [sizes[i] for i in scored],
        s=[area[i] for i in scored],
        c=[scores[i] for i in scored],
        cmap=SCORE,
        vmin=0,
        vmax=scores[best],
        linewidths=0,
        zorder=4,
    )
    ax.scatter(
        [x[best]],
        [sizes[best]],
        s=240,
        facecolors="none",
        edgecolors="white",
        linewidths=1.8,
        zorder=5,
    )
    ax.set_xlim(-2, len(run) + 3)
    ax.set_ylim(-80, max(sizes) * 1.04)
    ax.set_xlabel("evaluation", fontsize=12)
    ax.set_ylabel("code size (tokens)", fontsize=12)
    ax.tick_params(labelsize=10, length=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color((1, 1, 1, 0.3))
    bar = fig.colorbar(dots, ax=ax, fraction=0.03, pad=0.02)
    bar.set_label("score (AOCC, higher is better)", fontsize=11)
    bar.ax.tick_params(labelsize=10, length=0)
    bar.outline.set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(ASSETS / "ceg.png", transparent=True)
    plt.close(fig)
    print(
        f"ceg.png: {len(run)} algorithms, {len(failed)} failed, best "
        f"{scores[best]:.3f} at evaluation {x[best]}, lineage {len(lineage)}"
    )


def crop_papers():
    """Crop the figures named in ``CROPS`` from the arXiv PDFs."""
    with tempfile.TemporaryDirectory() as folder:
        for name, (paper, page, left, top, right, bottom) in CROPS.items():
            pdf = Path(folder) / f"{paper}.pdf"
            if not pdf.exists():
                urllib.request.urlretrieve(f"https://arxiv.org/pdf/{paper}", pdf)
            out = Path(folder) / name
            subprocess.run(
                ["pdftoppm", "-r", "220", "-png", "-singlefile"]
                + ["-f", str(page), "-l", str(page), str(pdf), str(out)],
                check=True,
            )
            image = Image.open(f"{out}.png").convert("RGB")
            w, h = image.size
            box = (int(left * w), int(top * h), int(right * w), int(bottom * h))
            image.crop(box).save(ASSETS / f"paper-{name}.png", optimize=True)
            print(f"paper-{name}.png")


if __name__ == "__main__":
    draw_ceg(load_run())
    crop_papers()
