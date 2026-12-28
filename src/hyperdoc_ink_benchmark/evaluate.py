"""Metrics of saved predictions: per scope, per seed and per document."""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from . import data

CLASSES = tuple(data.INK_CLASSES)
SCOPES = ("all", "mock-up", "historical")


def confusion(y: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Pixel counts, true classes in rows and predicted classes in columns."""
    n = len(CLASSES)
    return np.bincount(y * n + predicted, minlength=n * n).reshape(n, n)


def scores(matrix: np.ndarray) -> dict[str, float]:
    """Micro accuracy, macro F1 and F1 per class. A class never seen or predicted is NaN."""
    hits = np.diag(matrix).astype(float)
    total = matrix.sum(axis=0) + matrix.sum(axis=1)
    f1 = np.divide(2 * hits, total, out=np.full(len(hits), np.nan), where=total > 0)
    return {
        "accuracy": hits.sum() / matrix.sum(),
        "macro_f1": float(np.nanmean(f1)),
        **{f"f1_{c}": float(v) for c, v in zip(CLASSES, f1, strict=True)},
    }


def in_scope(subset: np.ndarray, scope: str) -> np.ndarray:
    if scope == "all":
        return np.ones(len(subset), dtype=bool)
    return (subset == "mock-up") == (scope == "mock-up")


def evaluate_run(run: dict[str, np.ndarray], seed: int) -> tuple[list[dict], list[dict]]:
    """Score rows per model and scope, and rows per model and document."""
    by_scope, by_document = [], []
    models = [k.removeprefix("pred_") for k in run if k.startswith("pred_")]
    for model in models:
        predicted = run[f"pred_{model}"]
        for scope in SCOPES:
            keep = in_scope(run["subset"], scope)
            matrix = confusion(run["y"][keep], predicted[keep])
            row = {"seed": seed, "model": model, "scope": scope, **scores(matrix)}
            for i, true in enumerate(CLASSES):
                row |= {f"n_{true}_as_{c}": int(matrix[i, j]) for j, c in enumerate(CLASSES)}
            by_scope.append(row)
        for document in np.unique(run["document"]):
            keep = run["document"] == document
            matrix = confusion(run["y"][keep], predicted[keep])
            row = {"seed": seed, "model": model, "document": str(document)}
            row |= {"subset": str(run["subset"][keep][0]), "pixels": int(keep.sum())}
            row["accuracy"] = scores(matrix)["accuracy"]
            for i, c in enumerate(CLASSES):
                count = matrix[i].sum()
                row[f"recall_{c}"] = matrix[i, i] / count if count else ""
            by_document.append(row)
    return by_scope, by_document


def summarize(rows: Iterable[dict]) -> dict[tuple[str, str], dict[str, tuple[float, float]]]:
    """Mean and standard deviation over the seeds, by (scope, model)."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["scope"], row["model"]].append(row)
    names = ("accuracy", "macro_f1", *(f"f1_{c}" for c in CLASSES))
    return {
        key: {
            n: (
                float(np.mean([r[n] for r in group])),
                float(np.std([r[n] for r in group], ddof=1)) if len(group) > 1 else float("nan"),
            )
            for n in names
        }
        for key, group in groups.items()
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
