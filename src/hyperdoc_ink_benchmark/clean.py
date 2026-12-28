"""Cleaning of predicted ink maps.

The paper cleans its maps with a median filter. A median of class numbers can turn the
border of classes 0 and 2 into class 1, so each class is filtered on its own instead: the
strongest class in the window wins. Only ink pixels are counted and changed.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve

from . import data

NOT_INK = -1
WINDOW = 5  # set beforehand, not tuned on the test documents


def ink_positions(labels: np.ndarray) -> np.ndarray:
    """(row, column) of the ink pixels, in the order of ``classical.load_pixels``."""
    return np.concatenate([np.argwhere(np.isin(labels, c)) for c in data.INK_CLASSES.values()])


def to_map(labels: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Put one value per ink pixel back in the image; the rest is ``NOT_INK``."""
    positions = ink_positions(labels)
    if len(positions) != len(values):
        raise ValueError(f"{len(values)} values for {len(positions)} ink pixels")
    image = np.full(labels.shape, NOT_INK)
    image[positions[:, 0], positions[:, 1]] = values
    return image


def clean_map(image: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """Give each ink pixel the most frequent class around it; on a tie it is left as it is."""
    if window % 2 == 0:
        raise ValueError("the window must be odd")
    kernel = np.ones((window, window), dtype=int)
    votes = np.stack(
        [
            convolve((image == k).astype(int), kernel, mode="constant")
            for k in range(len(data.INK_CLASSES))
        ]
    )
    own = np.take_along_axis(votes, np.maximum(image, 0)[None], axis=0)[0]
    changed = (image != NOT_INK) & (votes.max(axis=0) > own)
    return np.where(changed, votes.argmax(axis=0), image)


def clean_predictions(
    label_images: dict[str, np.ndarray], number: np.ndarray, predicted: np.ndarray, window: int
) -> np.ndarray:
    """Clean flat predictions minicube by minicube, and return them in the same order."""
    cleaned = np.empty_like(predicted)
    for n in np.unique(number):
        keep = number == n
        labels = label_images[str(n)]
        image = clean_map(to_map(labels, predicted[keep]), window)
        rows, columns = ink_positions(labels).T
        cleaned[keep] = image[rows, columns]
    return cleaned
