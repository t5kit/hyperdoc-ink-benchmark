"""Command line: ``python -m hyperdoc_ink_benchmark.cli <command>``; see ``--help``."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import joblib
import numpy as np

from . import classical, clean, data, evaluate, splits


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
    title = "Mean spectrum per label, VNIR (400-1000 nm) and SWIR (900-1700 nm) as measured"
    plot_spectra(panels, path, title)
    print(f"\nfigure: {path}")


def cmd_fuse(args: argparse.Namespace) -> None:
    index = data.load_index(args.data)
    numbers = args.numbers or sorted({p.name[:5] for p in (args.data / "minicubes").glob("*.h5")})
    info = data.read_info(args.data)
    table = ["minicube,parent_cube,label,name,pixels,step_percent"]
    panels = []
    for number in numbers:
        pair = {m.sensor: m for m in data.select(index, [number])}
        vnir, swir = (data.read_cube(args.data / "minicubes" / pair[s].name) for s in data.SENSORS)
        member = pair["VNIR"]
        parent = info[member.name]["parent cube"].removesuffix("_reg")
        labels = data.read_labels(args.data, member.number, member.subset)
        cube, wl = data.fuse(vnir, swir)
        print(f"{member.number}  {parent}  {cube.shape}, {wl[0]:.0f}-{wl[-1]:.0f} nm")
        for code, step in data.join_steps(vnir, swir, labels).items():
            name, count = data.LABELS[code], np.count_nonzero(labels == code)
            print(f"  {name:27} {count:7} px  step at {data.JOIN_NM:.0f} nm {100 * step:+6.1f}%")
            table.append(f"{member.number},{parent},{code},{name},{count},{100 * step:.2f}")
        means = {int(c): cube[labels == c].mean(axis=0) for c in np.unique(labels)}
        panels.append((member.number, parent, [(wl, means)]))
    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / "step2_join_steps.csv").write_text("\n".join(table) + "\n")
    title = f"Mean fused spectrum per label, joined at {data.JOIN_NM:.0f} nm without correction"
    plot_spectra(panels, args.results / "step2_fused.png", title, join_nm=data.JOIN_NM)
    print(f"\nwritten: {args.results}/step2_join_steps.csv, {args.results}/step2_fused.png")


def cmd_split(args: argparse.Namespace) -> None:
    data.fetch_metadata(args.data)
    items = splits.load_items(args.data)
    by_number = {i.number: i for i in items}
    sizes: dict[str, int] = {}
    for m in data.load_index(args.data):
        sizes[m.number] = sizes.get(m.number, 0) + m.compressed
    mockups = splits.choose_mockups(items, sizes)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "mockups.json").write_text(json.dumps(mockups, indent=1) + "\n")
    print(f"{len(items)} minicubes with ink, {len({i.document for i in items})} documents")
    for seed in range(args.seeds):
        split = splits.make_split(items, seed)
        splits.check_split(split, items)
        path = splits.save_split(split, args.out)
        train, test = ([by_number[n] for n in side] for side in (split.train, split.test))
        pixels = [np.sum([i.pixels for i in side], axis=0) for side in (train, test)]
        share = pixels[1] / (pixels[0] + pixels[1])
        shares = ", ".join(f"{c} {x:.0%}" for c, x in zip(data.INK_CLASSES, share, strict=True))
        documents = [len({i.document for i in side}) for side in (train, test)]
        print(f"{path}: documents {documents[0]} / {documents[1]}, test pixels {shares}")
        print("  historical test:", *sorted({i.document for i in test if i.subset != "mock-up"}))


def load_split_pixels(args: argparse.Namespace) -> tuple[classical.Pixels, classical.Pixels]:
    """Training pixels (a sample) and test pixels (all) of a split; the same for all models."""
    split = splits.load_split(args.splits / f"seed{args.seed}.json")
    mockups = set(json.loads((args.splits / "mockups.json").read_text()))
    items = [
        i for i in splits.load_items(args.data) if i.subset != "mock-up" or i.number in mockups
    ]
    train_numbers, test_numbers = set(split.train), set(split.test)
    pool = classical.load_pixels(args.data, [i for i in items if i.number in train_numbers])
    test = classical.load_pixels(args.data, [i for i in items if i.number in test_numbers])
    train = classical.subsample(pool, classical.TRAIN_PIXELS, args.seed)
    if set(train.document) & set(test.document):
        raise RuntimeError("a document is in both the training and the test pixels")
    print(f"seed {args.seed}: {len(train.y)} training and {len(test.y)} test pixels", flush=True)
    return train, test


def cmd_train(args: argparse.Namespace) -> None:
    train, test = load_split_pixels(args)
    folder = args.results / "classical"
    (folder / "models").mkdir(parents=True, exist_ok=True)

    keep = classical.outside_overlap(train.wavelengths)
    models = classical.make_models(args.seed, args.jobs)
    runs = [(name, *model, slice(None)) for name, model in models.items()]
    svm, grid = classical.make_models(args.seed, args.jobs)["SVM"]
    runs.append(("SVM-no-overlap", svm, grid, keep))
    out = {"y": test.y, "number": test.number, "document": test.document, "subset": test.subset}
    chosen = {}
    for name, model, grid, bands in runs:
        start = time.perf_counter()
        part = replace(train, x=train.x[:, bands])
        model, chosen[name] = classical.fit(model, grid, part, args.seed)
        fitted = time.perf_counter()
        out[f"pred_{name}"] = classical.predict(model, test.x[:, bands], args.jobs)
        done = time.perf_counter()
        print(
            f"seed {args.seed} {name:15} fit {fitted - start:5.1f} s, "
            f"predict {done - fitted:5.1f} s, {chosen[name]}",
            flush=True,
        )
        joblib.dump(model, folder / "models" / f"seed{args.seed}_{name}.joblib")
    np.savez_compressed(folder / f"seed{args.seed}.npz", **out)
    (folder / f"seed{args.seed}_settings.json").write_text(json.dumps(chosen, indent=1) + "\n")


def cmd_train_cnn(args: argparse.Namespace) -> None:
    import torch

    from . import cnn

    train, test = load_split_pixels(args)
    device = cnn.default_device()
    start = time.perf_counter()
    model, history = cnn.fit(train, args.seed, device)
    fitted = time.perf_counter()
    predicted = cnn.predict(model, test.x, device)
    print(
        f"seed {args.seed} CNN on {device.type}: fit {fitted - start:.1f} s, "
        f"predict {time.perf_counter() - fitted:.1f} s, best epoch {history.best_epoch + 1} "
        f"of {len(history.macro_f1)}, validation macro F1 "
        f"{history.macro_f1[history.best_epoch]:.3f}",
        flush=True,
    )
    folder = args.results / "cnn"
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), folder / f"seed{args.seed}.pt")
    np.savez_compressed(
        folder / f"seed{args.seed}.npz",
        y=test.y,
        number=test.number,
        document=test.document,
        subset=test.subset,
        pred_CNN=predicted,
    )
    (folder / f"seed{args.seed}_history.json").write_text(json.dumps(asdict(history)) + "\n")


def cmd_repeat_cnn(args: argparse.Namespace) -> None:
    from . import cnn

    train, test = load_split_pixels(args)
    subset = dict(zip(test.number.tolist(), test.subset.tolist(), strict=True))
    label_images = {n: data.read_labels(args.data, n, s) for n, s in subset.items()}
    base = {"y": test.y, "document": test.document, "subset": test.subset}
    device = cnn.default_device()
    rows = []
    for k in range(1, args.repeats + 1):
        init = args.seed + 100 * k  # never the value used by train-cnn
        model, history = cnn.fit(train, args.seed, device, init=init)
        raw = cnn.predict(model, test.x, device)
        cleaned = clean.clean_predictions(label_images, test.number, raw, clean.WINDOW)
        for window, predicted in ((0, raw), (clean.WINDOW, cleaned)):
            by_scope, _ = evaluate.evaluate_run(base | {"pred_CNN": predicted}, args.seed)
            rows += [{"init": init, "window": window, **row} for row in by_scope]
        print(f"seed {args.seed} init {init}: best epoch {history.best_epoch + 1}", flush=True)
    evaluate.write_csv(args.results / "cnn_repeats" / f"seed{args.seed}.csv", rows)


def cmd_check_svm(args: argparse.Namespace) -> None:
    """Score the SVM with other training sets than the benchmark's, to explain its scores."""
    if args.mockups == "all" and args.split != "documents":
        raise SystemExit("--mockups all works only with --split documents")
    mockups = set(json.loads((args.splits / "mockups.json").read_text()))
    published = splits.load_split(args.splits / f"seed{args.seed}.json")
    if args.mockups == "all":  # more to train on; the test minicubes stay the same
        mockups |= set(published.train)
    items = [
        i for i in splits.load_items(args.data) if i.subset != "mock-up" or i.number in mockups
    ]
    parts = {
        "documents": lambda: [published],
        "shared": lambda: splits.halve_test(published, items, args.seed),
        "minicubes": lambda: [splits.make_minicube_split(items, args.seed)],
    }[args.split]()
    pixels = classical.load_pixels(args.data, items)

    def run(split: splits.Split) -> tuple[np.ndarray, np.ndarray]:
        pool = pixels.take(np.flatnonzero(np.isin(pixels.number, split.train)))
        train = classical.subsample(pool, args.pixels, args.seed)
        model, grid = classical.make_models(args.seed, 1)["SVM"]
        model, _ = classical.fit(model, grid, train, args.seed)
        at = np.flatnonzero(np.isin(pixels.number, split.test))
        return at, classical.predict(model, pixels.x[at], args.jobs)

    done = joblib.Parallel(len(parts), prefer="threads")(joblib.delayed(run)(p) for p in parts)
    at, predicted = (np.concatenate(column) for column in zip(*done, strict=True))
    base = {"y": pixels.y[at], "document": pixels.document[at], "subset": pixels.subset[at]}
    by_scope, _ = evaluate.evaluate_run(base | {"pred_SVM": predicted}, args.seed)
    setting = {"split": args.split, "mockups": args.mockups, "train_pixels": args.pixels}
    rows = [setting | row for row in by_scope]
    prefix = "all-mockups" if args.mockups == "all" else args.split
    name = f"{prefix}_{args.pixels}_seed{args.seed}.csv"
    evaluate.write_csv(args.results / "svm_checks" / name, rows)
    print(f"{name}: accuracy {rows[0]['accuracy']:.4f} on {len(at)} test pixels", flush=True)


def load_run(results: Path, seed: int) -> dict[str, np.ndarray]:
    """Test pixels of a split with the predictions of all models trained on it."""
    run: dict[str, np.ndarray] = {}
    for folder in ("classical", "cnn"):
        path = results / folder / f"seed{seed}.npz"
        if not path.exists():
            continue
        with np.load(path) as part:
            for key in ("y", "number"):
                if key in run and not np.array_equal(run[key], part[key]):
                    raise RuntimeError(f"{path} holds other test pixels than the classical run")
            run |= dict(part)
    if not run:
        raise SystemExit(f"no predictions for seed {seed} in {results}; run train first")
    return run


def cmd_map(args: argparse.Namespace) -> None:
    subset = {m.number: m.subset for m in data.load_index(args.data)}
    label_images: dict[str, np.ndarray] = {}
    summary, table, drawn = [], [], set()
    for seed in args.seeds:
        run = load_run(args.results, seed)
        for n in np.unique(run["number"]).tolist():
            if n not in label_images:
                label_images[n] = data.read_labels(args.data, n, subset[n])
        truth = {
            n: clean.to_map(label_images[n], run["y"][run["number"] == n])
            for n in np.unique(run["number"]).tolist()
        }
        for n, image in truth.items():  # the saved order must match the image positions
            for k, codes in enumerate(data.INK_CLASSES.values()):
                if not np.array_equal(image == k, np.isin(label_images[n], codes)):
                    raise RuntimeError(f"minicube {n}: predictions do not match the labels")
        base = {k: run[k] for k in ("y", "number", "document", "subset")}
        predictions = {k: v for k, v in run.items() if k.startswith("pred_")}
        cleaned = {
            w: {
                k: clean.clean_predictions(label_images, run["number"], v, w)
                for k, v in predictions.items()
            }
            for w in args.windows
        }
        versions = {0: predictions, **cleaned}
        documents = {}
        for window, values in versions.items():
            by_scope, by_document = evaluate.evaluate_run(base | values, seed)
            summary += [{"window": window, **row} for row in by_scope]
            documents[window] = by_document
        for before, after in zip(documents[0], documents[clean.WINDOW], strict=True):
            row = {k: before[k] for k in ("seed", "model", "subset", "document", "pixels")}
            table.append(row | {"before": before["accuracy"], "after": after["accuracy"]})
        historical = np.unique(run["document"][run["subset"] != "mock-up"]).tolist()
        for document in historical:
            if document in drawn:
                continue  # one map per document, from the first split that tests it
            drawn.add(document)
            keep = run["document"] == document
            panels = []
            for n in np.unique(run["number"][keep]).tolist():
                at = run["number"] == n
                images = [truth[n]]
                for model in ("SVM", "CNN"):
                    for values in (predictions, cleaned[clean.WINDOW]):
                        images.append(clean.to_map(label_images[n], values[f"pred_{model}"][at]))
                name = f"{n}-VNIR-{subset[n]}.h5"
                vnir = data.read_cube(args.data / "minicubes" / name)
                panels.append((n, vnir, images))
            plot_maps(panels, document, seed, args.results / "maps" / f"{document}.png")
    evaluate.write_csv(args.results / "cleaning_scores.csv", summary)
    evaluate.write_csv(args.results / "cleaning_per_document.csv", table)
    print(f"mean over {len(args.seeds)} splits, in %; window 0 is without cleaning")
    models = list(dict.fromkeys(r["model"] for r in summary))
    for scope in evaluate.SCOPES:
        for name in ("accuracy", "macro_f1"):
            print(f"\n{scope} {name}\n{'window':8}" + "".join(f"{m:>16}" for m in models))
            for window in (0, *args.windows):
                means = [
                    np.mean(
                        [
                            r[name]
                            for r in summary
                            if (r["window"], r["scope"], r["model"]) == (window, scope, m)
                        ]
                    )
                    for m in models
                ]
                print(f"{window:<8}" + "".join(f"{100 * v:16.1f}" for v in means))
    print(f"\nmaps of {len(drawn)} historical documents: {args.results / 'maps'}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    by_scope, by_document = [], []
    paths = sorted(p for f in ("classical", "cnn") for p in (args.results / f).glob("seed*.npz"))
    if not paths:
        raise SystemExit(f"no predictions in {args.results}; run train first")
    for path in paths:
        with np.load(path) as run:
            scope, document = evaluate.evaluate_run(dict(run), int(path.stem[4:]))
        by_scope += scope
        by_document += document
    evaluate.write_csv(args.results / "scores.csv", by_scope)
    evaluate.write_csv(args.results / "per_document.csv", by_document)
    print(f"mean +- standard deviation over {len({r['seed'] for r in by_scope})} splits, in %")
    summary = evaluate.summarize(by_scope)
    names = ("accuracy", "macro_f1", *(f"f1_{c}" for c in evaluate.CLASSES))
    for scope in evaluate.SCOPES:
        print(f"\n{scope:16}" + "".join(f"{n:>14}" for n in names))
        for (s, model), values in summary.items():
            if s == scope:
                cells = (f"{100 * m:.1f} +- {100 * d:.1f}" for m, d in map(values.get, names))
                print(f"{model:16}" + "".join(f"{c:>14}" for c in cells))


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


def plot_spectra(panels: list, path: Path, title: str, join_nm: float | None = None) -> None:
    """Mean spectrum per label, one panel per minicube, with an optional mark at the join."""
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
        if join_nm is not None:
            ax.axvline(join_nm, color=MUTED, lw=1, ls=(0, (6, 4)), zorder=1)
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
        title,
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


def plot_maps(panels: list, document: str, seed: int, path: Path) -> None:
    """Rows: minicubes. Columns: color view, ground truth, SVM and CNN, raw and cleaned."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    titles = ("Color view", "Ground truth", "SVM", "SVM cleaned", "CNN", "CNN cleaned")
    colors = ListedColormap(["#efefef", *CLASS_COLORS.values()])
    heights = [2.0 * min(1.6, max(0.5, v.data.shape[0] / v.data.shape[1])) for _, v, _ in panels]
    height = sum(heights) + 0.35 * len(panels) + 1.1
    fig, axes = plt.subplots(
        len(panels),
        len(titles),
        figsize=(2.0 * len(titles) + 0.6, height),
        squeeze=False,
        gridspec_kw={"height_ratios": heights},
    )
    for row, (number, vnir, images) in zip(axes, panels, strict=True):
        bands = [int(np.argmin(np.abs(vnir.wavelengths - nm))) for nm in (640, 550, 460)]
        view = vnir.data[..., bands]
        row[0].imshow(np.clip(view / np.percentile(view, 99), 0, 1) ** (1 / 2.2))
        for ax, image in zip(row[1:], images, strict=True):
            ax.imshow(image, cmap=colors, vmin=-1, vmax=len(CLASS_COLORS) - 1, interpolation="none")
        for i, ax in enumerate(row):
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
            if number == panels[0][0]:
                ax.set_title(titles[i], fontsize=9, color=INK)
        row[0].set_ylabel(number, fontsize=9, color=MUTED)
    fig.suptitle(
        f"{document}: ink classes on test split {seed} (ink position from the ground truth)",
        x=0.01,
        ha="left",
        fontsize=11,
        color=INK,
    )
    fig.tight_layout(rect=(0, 0.4 / height, 1, 1))
    keys = [Patch(color=CLASS_COLORS[c], label=CLASS_NAMES[c]) for c in CLASS_COLORS]
    keys.append(Patch(color="#efefef", label="Not ink"))
    fig.legend(handles=keys, loc="lower left", ncols=4, frameon=False, fontsize=9, labelcolor=INK)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor="white")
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

    p = commands.add_parser("fuse", help="join VNIR and SWIR; record the step at the join")
    p.add_argument("numbers", nargs="*", help="minicube numbers; none for all fetched ones")
    p.add_argument("--results", type=Path, default=Path("results"), help="output folder")
    p.set_defaults(run=cmd_fuse)

    p = commands.add_parser("split", help="make the document-level splits")
    p.add_argument("--seeds", type=int, default=5, help="number of splits")
    p.add_argument("--out", type=Path, default=Path("splits"), help="folder for the splits")
    p.set_defaults(run=cmd_split)

    p = commands.add_parser("train", help="fit the classical models on one split")
    p.add_argument("--seed", type=int, required=True, help="which split")
    p.add_argument("--jobs", type=int, default=4, help="threads")
    p.add_argument("--splits", type=Path, default=Path("splits"), help="folder of the splits")
    p.add_argument("--results", type=Path, default=Path("results"), help="output folder")
    p.set_defaults(run=cmd_train)

    p = commands.add_parser("train-cnn", help="train the 1D CNN on one split")
    p.add_argument("--seed", type=int, required=True, help="which split")
    p.add_argument("--splits", type=Path, default=Path("splits"), help="folder of the splits")
    p.add_argument("--results", type=Path, default=Path("results"), help="output folder")
    p.set_defaults(run=cmd_train_cnn)

    p = commands.add_parser("repeat-cnn", help="retrain the CNN from other starting weights")
    p.add_argument("--seed", type=int, required=True, help="which split")
    p.add_argument("--repeats", type=int, default=4, help="number of new trainings")
    p.add_argument("--splits", type=Path, default=Path("splits"), help="folder of the splits")
    p.add_argument("--results", type=Path, default=Path("results"), help="output folder")
    p.set_defaults(run=cmd_repeat_cnn)

    p = commands.add_parser("check-svm", help="score the SVM on other training sets")
    p.add_argument("--seed", type=int, required=True, help="which split")
    p.add_argument(
        "--split",
        choices=("documents", "shared", "minicubes"),
        default="documents",
        help="documents: as published; shared: same test pixels, but training also sees other "
        "minicubes of the test documents; minicubes: a random split that ignores documents",
    )
    p.add_argument(
        "--mockups",
        choices=("listed", "all"),
        default="listed",
        help="mock-ups to train on: those in mockups.json, or all of the training documents",
    )
    p.add_argument("--pixels", type=int, default=classical.TRAIN_PIXELS, help="training pixels")
    p.add_argument("--jobs", type=int, default=2, help="threads for the prediction")
    p.add_argument("--splits", type=Path, default=Path("splits"), help="folder of the splits")
    p.add_argument("--results", type=Path, default=Path("results"), help="output folder")
    p.set_defaults(run=cmd_check_svm)

    p = commands.add_parser("evaluate", help="score the saved predictions of all splits")
    p.add_argument("--results", type=Path, default=Path("results"), help="output folder")
    p.set_defaults(run=cmd_evaluate)

    p = commands.add_parser("map", help="clean the predicted maps; draw the historical ones")
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(5)), help="which splits")
    p.add_argument("--results", type=Path, default=Path("results"), help="output folder")
    p.set_defaults(run=cmd_map, windows=(3, clean.WINDOW, 7))

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
