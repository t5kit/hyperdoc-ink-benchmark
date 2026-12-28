import numpy as np
import torch

from hyperdoc_ink_benchmark import classical, cnn

CPU = torch.device("cpu")


def made_up_pixels(documents=10, per_class=40):
    rng = np.random.default_rng(0)
    wavelengths = np.arange(400.0, 1701, 5)
    y = np.tile(np.repeat(np.arange(3), per_class), documents)
    document = np.repeat([f"doc{d}" for d in range(documents)], 3 * per_class)
    centers = np.array([600.0, 1100.0, 1500.0])[y]
    x = np.exp(-(((wavelengths - centers[:, None]) / 200) ** 2))
    x = (x + 0.05 * rng.standard_normal(x.shape)).astype(np.float32)
    return classical.Pixels(x, y, document, document, document, wavelengths)


def test_hold_out_keeps_documents_whole():
    pixels = made_up_pixels()
    mask = cnn.hold_out(pixels, 0)
    assert 0 < mask.sum() < len(mask) / 2
    assert not set(pixels.document[mask]) & set(pixels.document[~mask])


def test_cnn_learns_separable_classes_and_repeats():
    pixels = made_up_pixels()
    unseen = np.isin(pixels.document, ["doc0", "doc1"])
    train, test = pixels.take(~unseen), pixels.take(unseen)
    model, history = cnn.fit(train, 0, CPU, max_epochs=3)
    assert len(history.macro_f1) == 3
    assert history.macro_f1[history.best_epoch] == max(history.macro_f1)
    assert not set(history.documents) & {"doc0", "doc1"}
    predicted = cnn.predict(model, test.x, CPU, chunk=50)
    assert (predicted == test.y).mean() > 0.95
    again, _ = cnn.fit(train, 0, CPU, max_epochs=3)
    np.testing.assert_array_equal(predicted, cnn.predict(again, test.x, CPU))


def test_init_changes_the_weights_but_not_the_held_out_documents():
    pixels = made_up_pixels(documents=6, per_class=10)
    first, a = cnn.fit(pixels, 0, CPU, max_epochs=1)
    default, _ = cnn.fit(pixels, 0, CPU, max_epochs=1, init=0)
    other, b = cnn.fit(pixels, 0, CPU, max_epochs=1, init=100)
    assert a.documents == b.documents
    assert torch.equal(first.net[-1].weight, default.net[-1].weight)
    assert not torch.equal(first.net[-1].weight, other.net[-1].weight)
