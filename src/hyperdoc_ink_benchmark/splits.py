"""Document-level train/test splits, saved as lists of minicube numbers.

A document is a parent image, with the images of its other side or of a second scan merged
into it. All minicubes of a document go to the same side of a split.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import data

TEST_FRACTION = 0.25
SHARE_RANGE = (0.15, 0.35)  # accepted test share of the pixels of each ink class
MAX_DRAWS = 10_000


@dataclass(frozen=True)
class Item:
    """One minicube with ink: where it comes from and its pixels per ink class."""

    number: str
    subset: str
    document: str
    pixels: tuple[int, ...]  # in the order of data.INK_CLASSES


@dataclass(frozen=True)
class Split:
    seed: int
    train: list[str]
    test: list[str]


def document_of(parent_cube: str) -> str:
    """``Province_05_back_reg`` -> ``Province_05``; ``Mock_up_29_reg_v2`` -> ``Mock_up_29``."""
    return re.sub(r"(_back)?(_reg(_v\d+)?)?$", "", parent_cube)


def load_items(root: Path) -> list[Item]:
    """All minicubes with at least one ink pixel; needs only the sheets and the labels."""
    info = data.read_info(root)
    items = []
    for member in data.load_index(root):
        if member.sensor != "VNIR":
            continue
        labels = data.read_labels(root, member.number, member.subset)
        pixels = tuple(int(np.isin(labels, c).sum()) for c in data.INK_CLASSES.values())
        if any(pixels):
            document = document_of(info[member.name]["parent cube"])
            items.append(Item(member.number, member.subset, document, pixels))
    return items


def choose_mockups(items: list[Item], sizes: dict[str, int], per_class: int = 2) -> list[str]:
    """The smallest minicubes holding each class of each mock-up, to limit the download."""
    chosen = set()
    mockups = [i for i in items if i.subset == "mock-up"]
    for document in {i.document for i in mockups}:
        for k in range(len(data.INK_CLASSES)):
            group = [i.number for i in mockups if i.document == document and i.pixels[k]]
            chosen.update(sorted(group, key=lambda n: (sizes[n], n))[:per_class])
    return sorted(chosen)


def _accepted(items: list[Item], test_documents: set[str]) -> bool:
    """Whether the test side has a fair share of each class, historical documents included."""
    pixels = np.array([i.pixels for i in items])
    in_test = np.array([i.document in test_documents for i in items])
    share = pixels[in_test].sum(axis=0) / pixels.sum(axis=0)
    if not ((share >= SHARE_RANGE[0]) & (share <= SHARE_RANGE[1])).all():
        return False
    historical = np.array([i.subset != "mock-up" for i in items])
    return all(pixels[historical & side].sum(axis=0).all() for side in (in_test, ~in_test))


def make_split(items: list[Item], seed: int) -> Split:
    """Draw 25% of the documents of each subset until the classes are fairly shared."""
    documents = defaultdict(set)
    for item in items:
        documents[item.subset].add(item.document)
    rng = np.random.default_rng(seed)
    for _ in range(MAX_DRAWS):
        test: set[str] = set()
        for subset in sorted(documents):
            names = sorted(documents[subset])
            count = max(1, round(TEST_FRACTION * len(names)))
            test.update(rng.choice(names, count, replace=False).tolist())
        if _accepted(items, test):
            return Split(
                seed,
                sorted(i.number for i in items if i.document not in test),
                sorted(i.number for i in items if i.document in test),
            )
    raise RuntimeError(f"seed {seed}: no acceptable split in {MAX_DRAWS} draws")


def check_split(split: Split, items: Iterable[Item]) -> None:
    """Raise if a document is on both sides, or if the split does not cover the items."""
    document = {i.number: i.document for i in items}
    if sorted(split.train + split.test) != sorted(document):
        raise ValueError("the split does not hold each minicube exactly once")
    shared = {document[n] for n in split.train} & {document[n] for n in split.test}
    if shared:
        raise ValueError(f"documents on both sides: {', '.join(sorted(shared))}")


def halve_test(split: Split, items: Iterable[Item], seed: int) -> tuple[Split, Split]:
    """Two splits that together test ``split.test``, each training on the other half too.

    The minicubes of each test document are shared between the halves, so most test
    documents are also seen in training. For checks only: it breaks the document rule.
    """
    document = {i.number: i.document for i in items}
    train, test = ([n for n in side if n in document] for side in (split.train, split.test))
    rng = np.random.default_rng(1000 + seed)
    halves: tuple[list[str], list[str]] = ([], [])
    for name in sorted({document[n] for n in test}):
        own = rng.permutation([n for n in test if document[n] == name]).tolist()
        first = int(rng.integers(2))
        for k, number in enumerate(own):
            halves[(first + k) % 2].append(number)
    a, b = (sorted(h) for h in halves)
    return Split(seed, sorted(train + b), a), Split(seed, sorted(train + a), b)


def make_minicube_split(items: list[Item], seed: int) -> Split:
    """Draw 25% of the minicubes of each subset, whatever their document. For checks only."""
    items = sorted(items, key=lambda i: i.number)
    pixels = np.array([i.pixels for i in items])
    rng = np.random.default_rng(1000 + seed)
    for _ in range(MAX_DRAWS):
        test: set[str] = set()
        for subset in sorted({i.subset for i in items}):
            own = [i.number for i in items if i.subset == subset]
            count = max(1, round(TEST_FRACTION * len(own)))
            test.update(rng.choice(own, count, replace=False).tolist())
        in_test = np.array([i.number in test for i in items])
        share = pixels[in_test].sum(axis=0) / pixels.sum(axis=0)
        if ((share >= SHARE_RANGE[0]) & (share <= SHARE_RANGE[1])).all():
            train = [i.number for i in items if i.number not in test]
            return Split(seed, train, sorted(test))
    raise RuntimeError(f"seed {seed}: no acceptable split in {MAX_DRAWS} draws")


def save_split(split: Split, folder: Path) -> Path:
    path = folder / f"seed{split.seed}.json"
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split.__dict__, indent=1) + "\n")
    return path


def load_split(path: Path) -> Split:
    return Split(**json.loads(path.read_text()))
