import numpy as np
import pytest

from hyperdoc_ink_benchmark import clean


def test_a_lone_wrong_pixel_is_removed():
    image = np.zeros((9, 9), dtype=int)
    image[4, 4] = 2
    assert (clean.clean_map(image) == 0).all()


def test_no_third_class_appears_at_a_border():
    image = np.zeros((8, 8), dtype=int)
    image[:, 4:] = 2
    np.testing.assert_array_equal(clean.clean_map(image), image)


def test_only_ink_pixels_vote_and_change():
    image = np.full((7, 7), clean.NOT_INK)
    image[3, 1:4] = 1
    image[3, 4] = 0
    cleaned = clean.clean_map(image)
    assert (cleaned[3, 1:5] == 1).all()
    assert (cleaned == clean.NOT_INK).sum() == 45


def test_a_tie_leaves_the_pixel():
    image = np.full((5, 5), clean.NOT_INK)
    image[2, 2], image[2, 3] = 2, 0
    np.testing.assert_array_equal(clean.clean_map(image), image)


def test_the_window_must_be_odd():
    with pytest.raises(ValueError, match="odd"):
        clean.clean_map(np.zeros((3, 3), dtype=int), 4)


def test_predictions_go_to_their_pixels_and_back():
    labels = np.array([[2, 6, 11], [9, 2, 6], [20, 3, 4]])
    values = np.arange(7) % 3  # one per ink pixel, class by class, row by row
    image = clean.to_map(labels, values)
    np.testing.assert_array_equal(image, [[0, 2, -1], [2, 1, 0], [-1, 1, 0]])
    number = np.repeat(["00001", "00002"], 7)
    same = clean.clean_predictions(
        {"00001": labels, "00002": labels}, number, np.tile(values, 2), window=1
    )
    np.testing.assert_array_equal(same, np.tile(values, 2))
    with pytest.raises(ValueError, match="ink pixels"):
        clean.to_map(labels, values[:-1])
