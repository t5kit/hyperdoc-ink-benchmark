"""Draw the README figures from local data and results: ``uv run python docs/make_figures.py``.

Needs the fetched data and the outputs of ``train``, ``train-cnn``, ``repeat-cnn``,
``evaluate`` and ``map``.
"""

import csv
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from hyperdoc_ink_benchmark import clean, cli, data

DOCS, DATA, RESULTS = Path("docs"), Path("data"), Path("results")
BANNER = ("00347", "genealogies", 1)  # minicube, subset, a split that tests it
MAPS = {"Genealogies_06": "map_good.png", "Genealogies_11": "map_hard.png"}


def banner_images() -> tuple[np.ndarray, np.ndarray]:
    """Color view of the banner's document and its predicted ink classes."""
    number, subset, seed = BANNER
    labels = data.read_labels(DATA, number, subset)
    vnir = data.read_cube(DATA / "minicubes" / f"{number}-VNIR-{subset}.h5")
    run = cli.load_run(RESULTS, seed)
    at = run["number"] == number
    image = clean.clean_map(clean.to_map(labels, run["pred_CNN"][at]))
    bands = [int(np.argmin(np.abs(vnir.wavelengths - nm))) for nm in (640, 550, 460)]
    view = vnir.data[..., bands]
    return np.clip(view / np.percentile(view, 99), 0, 1) ** (1 / 2.2), image


def banner() -> None:
    view, image = banner_images()
    fig = plt.figure(figsize=(12.8, 3.6), facecolor="white")
    fig.text(0.03, 0.70, "hyperdoc-ink-benchmark", fontsize=25, weight="bold", color=cli.INK)
    fig.text(
        0.03, 0.36, "Ink classification in historical documents\nfrom hyperspectral images, "
        "400-1700 nm.\nUnofficial and open.", fontsize=13, color=cli.MUTED, linespacing=1.5,
    )  # fmt: skip
    colors = ListedColormap(["#efefef", *cli.CLASS_COLORS.values()])
    for left, picture, title in (
        (0.45, view, "Document (color view)"),
        (0.73, image, "Predicted ink class (CNN, cleaned)"),
    ):
        ax = fig.add_axes((left, 0.14, 0.25, 0.72))
        ax.imshow(picture, cmap=colors, vmin=-1, vmax=2, interpolation="none")
        ax.set_title(title, fontsize=10, color=cli.MUTED, loc="left")
        ax.axis("off")
    x = 0.03
    for name, color in cli.CLASS_COLORS.items():
        fig.text(x, 0.13, "\u25a0", color=color, fontsize=13)
        fig.text(x + 0.015, 0.135, cli.CLASS_NAMES[name], color=cli.INK, fontsize=8)
        x += 0.135
    fig.savefig(DOCS / "banner.png", dpi=150)
    plt.close(fig)


def social_preview() -> None:
    """The banner's content at 1280 x 640, the size GitHub asks for."""
    view, image = banner_images()
    rows = round(view.shape[1] * (0.53 * 6.4) / (0.44 * 12.8))  # crop to fill the panels
    view, image = view[:rows], image[:rows]
    fig = plt.figure(figsize=(12.8, 6.4), facecolor="white")
    fig.text(0.05, 0.86, "hyperdoc-ink-benchmark", fontsize=36, weight="bold", color=cli.INK)
    fig.text(
        0.05, 0.775, "Ink classification in historical documents from hyperspectral images",
        fontsize=19, color=cli.MUTED,
    )  # fmt: skip
    fig.text(
        0.95, 0.885, "Unofficial\nData: HYPERDOC, CC BY 4.0", fontsize=11, color=cli.MUTED,
        ha="right", va="center", linespacing=1.5,
    )  # fmt: skip
    colors = ListedColormap(["#efefef", *cli.CLASS_COLORS.values()])
    for left, picture, title in (
        (0.05, view, "Document (color view)"),
        (0.51, image, "Predicted ink class (CNN, cleaned)"),
    ):
        ax = fig.add_axes((left, 0.15, 0.44, 0.53))
        ax.imshow(picture, cmap=colors, vmin=-1, vmax=2, interpolation="none")
        ax.set_title(title, fontsize=15, color=cli.MUTED, loc="left")
        ax.axis("off")
    for x, (name, color) in zip((0.05, 0.33, 0.61), cli.CLASS_COLORS.items(), strict=True):
        fig.text(x, 0.065, "\u25a0", color=color, fontsize=21)
        fig.text(x + 0.022, 0.07, cli.CLASS_NAMES[name], color=cli.INK, fontsize=15)
    fig.savefig(DOCS / "social_preview.png", dpi=100)
    plt.close(fig)


def table() -> None:
    """Print the results table of the README.

    The CNN counts with its mean over all trainings on a split, so that the standard
    deviation is over the splits for every model.
    """
    rows = []
    for path in (RESULTS / "cleaning_scores.csv", *sorted(RESULTS.glob("cnn_repeats/*.csv"))):
        with path.open() as f:
            rows += csv.DictReader(f)

    def cell(model: str, scope: str, window: int, name: str) -> str:
        by_split = defaultdict(list)
        for r in rows:
            if (r["model"], r["scope"], r["window"]) == (model, scope, str(window)):
                by_split[r["seed"]].append(100 * float(r[name]))
        v = [np.mean(scores) for scores in by_split.values()]
        return f"{np.mean(v):.1f} ± {np.std(v, ddof=1):.1f}"

    for model in ("SVM", "CNN", "RF", "KNN", "LDA", "PLS-DA"):
        cells = [
            cell(model, scope, window, name)
            for scope in ("all", "historical")
            for name in ("accuracy", "macro_f1")
            for window in (0, clean.WINDOW)
        ]
        print(f"| {model} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    banner()
    social_preview()
    for document, name in MAPS.items():
        shutil.copyfile(RESULTS / "maps" / f"{document}.png", DOCS / name)
    table()
