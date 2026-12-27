"""Command line: ``python -m hyperdoc_ink_benchmark.cli {list,fetch,inspect}``."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import data


def cmd_list(args: argparse.Namespace) -> None:
    members = data.load_index(args.data)
    if args.numbers:
        members = data.select(members, args.numbers)
        for m in members:
            print(f"{m.name:32} {m.compressed / 1e6:8.1f} MB  ({m.size / 1e6:.1f} MB unpacked)")
    else:
        for subset in data.SUBSETS:
            group = [m for m in members if m.subset == subset]
            size = sum(m.compressed for m in group) / 1e6
            print(f"{subset:12} {len({m.number for m in group}):4} minicubes {size:10.1f} MB")
    print(f"total: {len(members)} files, {sum(m.compressed for m in members) / 1e6:.1f} MB")


def cmd_fetch(args: argparse.Namespace) -> None:
    data.fetch_metadata(args.data)
    members = data.select(data.load_index(args.data), args.numbers)
    fetched = data.fetch_minicubes(args.data, members)
    print(f"fetched {len(fetched)} files, {len(members) - len(fetched)} already there")


def cmd_inspect(args: argparse.Namespace) -> None:
    info = data.read_info(args.data)
    panels = []
    for member in data.select(data.load_index(args.data), args.numbers):
        cube = data.read_cube(args.data / "minicubes" / member.name)
        labels = data.read_labels(args.data, member.number, member.subset)
        means = data.mean_spectra(cube, labels)
        recorded = cube.recorded_means()
        wl, row = cube.wavelengths, info[member.name]
        print(f"\n{member.name}  ({row['parent cube']}, {row['substrate/support']})")
        print(f"  shape {cube.data.shape} (height, width, bands), {cube.data.dtype}")
        print(f"  bands {wl[0]:.0f}-{wl[-1]:.0f} nm, step {np.unique(np.diff(wl))} nm")
        print(
            f"  reflectance {cube.data.min():.3f} to {cube.data.max():.3f}, "
            f"{np.count_nonzero(~np.isfinite(cube.data))} non-finite values"
        )
        for code, mean in means.items():
            count = np.count_nonzero(labels == code)
            if code in recorded:
                check = f"max |mean - recorded mean| {np.abs(mean - recorded[code]).max():.1e}"
            else:
                check = "no recorded mean"
            print(f"  label {code:2} {data.LABELS[code]:27} {count:7} px  {check}")
        if not panels or panels[-1][0] != member.number:
            panels.append((member.number, row["parent cube"].removesuffix("_reg"), []))
        panels[-1][2].append((wl, means))
    path = args.results / "step1_spectra.png"
    plot_spectra(panels, path)
    print(f"\nfigure: {path}")


INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
CLASS_COLORS = {"MGP": "#257de0", "CC": "#f47230", "NCC": "#00b894"}
CLASS_NAMES = {
    "MGP": "Pure metallo-gallate ink",
    "CC": "Carbon-containing ink",
    "NCC": "Non-carbon-containing ink",
}
OTHER_COLOR = "#8c8c8c"


def label_color(code: int) -> str:
    for name, codes in data.INK_CLASSES.items():
        if code in codes:
            return CLASS_COLORS[name]
    return OTHER_COLOR


def plot_spectra(panels: list, path: Path) -> None:
    """Mean spectrum per label, one panel per minicube; the two sensors are not joined."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    cols = min(3, len(panels))
    rows = -(-len(panels) // cols)
    fig, axes = plt.subplots(
        rows, cols, figsize=(4.6 * cols, 3.3 * rows + 0.9), sharex=True, sharey=True, squeeze=False
    )
    for ax in axes.flat[len(panels) :]:
        ax.set_visible(False)
    for i, (ax, (number, parent, sensors)) in enumerate(zip(axes.flat, panels, strict=False)):
        for wl, means in sensors:
            for code, mean in means.items():
                ax.plot(wl, mean, color=label_color(code), lw=2, solid_capstyle="round")
        wl, means = max(sensors, key=lambda s: s[0][-1])  # names go at the long-wave end
        ends = sorted((float(mean[-1]), code) for code, mean in means.items())
        y = -np.inf
        for end, code in ends:
            y = max(end, y + 0.07)  # keep names apart; a thin line leads back to the curve
            ax.annotate(
                data.LABELS[code],
                (wl[-1], end),
                (wl[-1] + 40, y),
                color=INK,
                fontsize=8,
                va="center",
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.6},
            )
        ax.set_title(f"{number}  {parent}", loc="left", fontsize=10, color=INK)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=8, length=0)
        ax.set_xlim(400, 2300)
        ax.set_xticks([400, 700, 1000, 1300, 1700])
        if i + cols >= len(panels):
            ax.set_xlabel("Wavelength (nm)", fontsize=9, color=MUTED)
            ax.tick_params(labelbottom=True)
        if i % cols == 0:
            ax.set_ylabel("Reflectance", fontsize=9, color=MUTED)
    axes[0, 0].set_ylim(bottom=0)
    keys = [Line2D([], [], color=CLASS_COLORS[c], lw=2, label=CLASS_NAMES[c]) for c in CLASS_COLORS]
    keys.append(Line2D([], [], color=OTHER_COLOR, lw=2, label="Substrate, pencil or other"))
    fig.suptitle(
        "Mean spectrum per label, VNIR (400-1000 nm) and SWIR (900-1700 nm) as measured",
        x=0.01,
        ha="left",
        fontsize=11,
        color=INK,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.99))
    fig.legend(handles=keys, loc="lower left", ncols=4, frameon=False, fontsize=9, labelcolor=INK)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="hyperdoc_ink_benchmark.cli", description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"), help="data folder")
    commands = parser.add_subparsers(required=True)

    p = commands.add_parser("list", help="sizes of the minicubes on Figshare")
    p.add_argument("numbers", nargs="*", help="minicube numbers; none for a summary")
    p.set_defaults(run=cmd_list)

    p = commands.add_parser("fetch", help="download the sheets, labels and given minicubes")
    p.add_argument("numbers", nargs="+", help="minicube numbers, such as 00296")
    p.set_defaults(run=cmd_fetch)

    p = commands.add_parser("inspect", help="print shapes, bands and labels; plot spectra")
    p.add_argument("numbers", nargs="+", help="minicube numbers, already fetched")
    p.add_argument("--results", type=Path, default=Path("results"), help="figure folder")
    p.set_defaults(run=cmd_inspect)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
