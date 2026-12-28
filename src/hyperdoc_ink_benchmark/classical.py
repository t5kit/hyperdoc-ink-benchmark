"""Classical models of the paper on fused spectra: SVM, KNN, LDA, random forest, PLS-DA.

Only the SVM settings (RBF kernel, C = 10) come from the authors. The settings of the other
models are chosen by cross-validation over documents, inside the training side of a split.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import data, splits

TRAIN_PIXELS = 50_000
TUNE_PIXELS = 15_000
OVERLAP_NM = (900.0, 1000.0)


@dataclass(frozen=True)
class Pixels:
    """Ink pixels of several minicubes; ``y`` indexes ``data.INK_CLASSES``."""

    x: np.ndarray
    y: np.ndarray
    number: np.ndarray
    document: np.ndarray
    subset: np.ndarray
    wavelengths: np.ndarray

    def take(self, index: np.ndarray) -> Pixels:
        return Pixels(
            self.x[index],
            self.y[index],
            self.number[index],
            self.document[index],
            self.subset[index],
            self.wavelengths,
        )


def load_pixels(root: Path, items: Iterable[splits.Item]) -> Pixels:
    """Fused spectra (float32) of all ink pixels of the given minicubes."""
    index = {(m.number, m.sensor): m.name for m in data.load_index(root)}
    x, y, number, document, subset = [], [], [], [], []
    wavelengths = None
    for item in items:
        labels = data.read_labels(root, item.number, item.subset)
        vnir, swir = (
            data.read_cube(root / "minicubes" / index[item.number, s]) for s in data.SENSORS
        )
        cube, wavelengths = data.fuse(vnir, swir)
        for k, codes in enumerate(data.INK_CLASSES.values()):
            spectra = cube[np.isin(labels, codes)].astype(np.float32)
            x.append(spectra)
            y.append(np.full(len(spectra), k))
        count = sum(item.pixels)
        number.append(np.full(count, item.number))
        document.append(np.full(count, item.document))
        subset.append(np.full(count, item.subset))
    if wavelengths is None:
        raise ValueError("no minicubes to load")
    columns = (np.concatenate(c) for c in (x, y, number, document, subset))
    return Pixels(*columns, wavelengths)


def subsample(pixels: Pixels, total: int, seed: int) -> Pixels:
    """At most ``total`` pixels, with one common cap for every (document, class) pair."""
    _, documents = np.unique(pixels.document, return_inverse=True)
    pair = documents * len(data.INK_CLASSES) + pixels.y
    counts = np.unique(pair, return_counts=True)[1]
    low, high = 0, int(counts.max())  # largest cap that keeps the sum within the total
    while low < high:
        cap = (low + high + 1) // 2
        if np.minimum(counts, cap).sum() <= total:
            low = cap
        else:
            high = cap - 1
    rng = np.random.default_rng(seed)
    chosen = [rng.permutation(np.flatnonzero(pair == p))[:low] for p in np.unique(pair)]
    return pixels.take(np.sort(np.concatenate(chosen)))


class PLSDA(ClassifierMixin, BaseEstimator):
    """PLS regression on one-hot classes; the class with the largest output wins."""

    def __init__(self, n_components: int = 10):
        self.n_components = n_components

    def fit(self, x, y):
        self.classes_, codes = np.unique(y, return_inverse=True)
        self.pls_ = PLSRegression(self.n_components).fit(x, np.eye(len(self.classes_))[codes])
        return self

    def predict(self, x):
        return self.classes_[self.pls_.predict(x).argmax(axis=1)]


def make_models(seed: int, jobs: int) -> dict[str, tuple[BaseEstimator, dict]]:
    """Each model with its search grid; an empty grid means fixed settings."""
    forest = RandomForestClassifier(300, random_state=seed, n_jobs=jobs)
    return {
        "SVM": (make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, cache_size=2000)), {}),
        "KNN": (
            make_pipeline(StandardScaler(), KNeighborsClassifier(n_jobs=jobs)),
            {"kneighborsclassifier__n_neighbors": [1, 5, 15, 51]},
        ),
        "LDA": (
            LinearDiscriminantAnalysis(solver="lsqr"),
            {"shrinkage": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]},
        ),
        "RF": (forest, {"max_features": ["sqrt", 0.2], "min_samples_leaf": [1, 5, 20]}),
        "PLS-DA": (PLSDA(), {"n_components": [5, 10, 20, 40]}),
    }


def fit(model: BaseEstimator, grid: dict, train: Pixels, seed: int) -> tuple[BaseEstimator, dict]:
    """Choose the settings on a part of the training pixels, then fit on all of them."""
    chosen = {}
    if grid:
        part = subsample(train, TUNE_PIXELS, seed)
        folds = StratifiedGroupKFold(3, shuffle=True, random_state=seed)
        search = GridSearchCV(model, grid, scoring="f1_macro", cv=folds, refit=False)
        chosen = search.fit(part.x, part.y, groups=part.document).best_params_
    return model.set_params(**chosen).fit(train.x, train.y), chosen


def predict(model: BaseEstimator, x: np.ndarray, jobs: int, chunk: int = 5000) -> np.ndarray:
    """Predict in chunks on several threads (SVM prediction is otherwise single-threaded)."""
    parts = [x[i : i + chunk] for i in range(0, len(x), chunk)]
    return np.concatenate(
        Parallel(jobs, prefer="threads")(delayed(model.predict)(part) for part in parts)
    )


def outside_overlap(wavelengths: np.ndarray) -> np.ndarray:
    """Bands outside 900-1000 nm, where the two sensors meet."""
    return (wavelengths < OVERLAP_NM[0]) | (wavelengths > OVERLAP_NM[1])
