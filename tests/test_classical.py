import numpy as np
import pytest

from hyperdoc_ink_benchmark import classical, evaluate, splits


@pytest.fixture
def pixels():
    """Three separable classes of made-up spectra in twelve documents of uneven size."""
    rng = np.random.default_rng(0)
    wavelengths = np.arange(400.0, 1701, 50)
    y, document = [], []
    for d in range(12):
        for k in range(3):
            count = 10 if d % 2 else 60
            y += [k] * count
            document += [f"doc{d}"] * count
    y, document = np.array(y), np.array(document)
    centers = np.array([600.0, 1100.0, 1500.0])[y]
    x = np.exp(-(((wavelengths - centers[:, None]) / 200) ** 2))
    x += 0.05 * rng.standard_normal(x.shape)
    subset = np.where(np.char.str_len(document) == 5, "royal", "mock-up")
    return classical.Pixels(x.astype(np.float32), y, document, document, subset, wavelengths)


def test_subsample_uses_one_cap_per_document_and_class(pixels):
    part = classical.subsample(pixels, 1000, 0)
    pairs, counts = np.unique(np.char.add(part.document, part.y.astype(str)), return_counts=True)
    assert len(pairs) == 36
    assert set(counts) == {10, 45}  # 18 pairs hold only 10; the cap for the others is 45
    again = classical.subsample(pixels, 1000, 0)
    np.testing.assert_array_equal(part.x, again.x)
    assert len(classical.subsample(pixels, 10**6, 0).y) == len(pixels.y)


@pytest.mark.parametrize("name", ["SVM", "KNN", "LDA", "RF", "PLS-DA"])
def test_models_learn_separable_classes(pixels, name):
    held_out = np.isin(pixels.document, ["doc0", "doc1", "doc2"])
    train, test = pixels.take(~held_out), pixels.take(held_out)
    model, grid = classical.make_models(0, 1)[name]
    if name == "RF":
        model.set_params(n_estimators=20)
    if name == "KNN":
        grid = {"kneighborsclassifier__n_neighbors": [1, 5]}
    if name == "PLS-DA":
        grid = {"n_components": [2, 5]}
    model, chosen = classical.fit(model, grid, train, 0)
    assert set(chosen) == set(grid)
    assert (classical.predict(model, test.x, 2, chunk=50) == test.y).mean() > 0.95


def test_outside_overlap():
    wavelengths = np.array([895.0, 900.0, 950.0, 1000.0, 1005.0])
    assert classical.outside_overlap(wavelengths).tolist() == [True, False, False, False, True]


def test_scores_match_scikit_learn():
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    rng = np.random.default_rng(0)
    y, predicted = rng.integers(0, 3, (2, 500))
    matrix = evaluate.confusion(y, predicted)
    np.testing.assert_array_equal(matrix, confusion_matrix(y, predicted))
    result = evaluate.scores(matrix)
    assert result["accuracy"] == pytest.approx(accuracy_score(y, predicted))
    assert result["macro_f1"] == pytest.approx(f1_score(y, predicted, average="macro"))


def test_evaluate_run_separates_mockups_and_historical():
    run = {
        "y": np.array([0, 1, 2, 0]),
        "subset": np.array(["mock-up", "mock-up", "royal", "royal"]),
        "document": np.array(["a", "a", "b", "b"]),
        "pred_X": np.array([0, 1, 0, 0]),
    }
    by_scope, by_document = evaluate.evaluate_run(run, 0)
    assert {r["scope"]: r["accuracy"] for r in by_scope} == {
        "all": 0.75,
        "mock-up": 1.0,
        "historical": 0.5,
    }
    assert [(r["document"], r["accuracy"]) for r in by_document] == [("a", 1.0), ("b", 0.5)]
    assert by_document[1]["recall_NCC"] == 0


def test_choose_mockups_takes_the_smallest_per_class():
    items = [
        splits.Item("1", "mock-up", "a", (5, 0, 0)),
        splits.Item("2", "mock-up", "a", (5, 0, 0)),
        splits.Item("3", "mock-up", "a", (5, 0, 0)),
        splits.Item("4", "mock-up", "a", (0, 5, 0)),
        splits.Item("5", "royal", "b", (5, 0, 0)),
    ]
    sizes = {"1": 30, "2": 10, "3": 20, "4": 99, "5": 1}
    assert splits.choose_mockups(items, sizes) == ["2", "3", "4"]
