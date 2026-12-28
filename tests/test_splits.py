import pytest

from hyperdoc_ink_benchmark import splits


@pytest.fixture
def items():
    made = []
    for subset, count in (("mock-up", 16), ("genealogies", 12), ("royal", 12)):
        for d in range(count):
            for _ in range(2):
                number = f"{len(made) + 1:05}"
                made.append(splits.Item(number, subset, f"{subset}_{d}", (100, 90, 80)))
    return made


@pytest.mark.parametrize(
    ("parent", "document"),
    [
        ("Province_05_back_reg", "Province_05"),
        ("Province_05_reg", "Province_05"),
        ("Province_05", "Province_05"),
        ("Mock_up_29_reg_v2", "Mock_up_29"),
        ("Royal_14_reg", "Royal_14"),
    ],
)
def test_document_of(parent, document):
    assert splits.document_of(parent) == document


def test_no_document_is_on_both_sides(items):
    document = {i.number: i.document for i in items}
    for seed in range(5):
        split = splits.make_split(items, seed)
        splits.check_split(split, items)
        train, test = ({document[n] for n in side} for side in (split.train, split.test))
        assert not train & test
        assert len(test) == 4 + 3 + 3


def test_split_depends_only_on_the_seed(items):
    assert splits.make_split(items, 1) == splits.make_split(items[::-1], 1)
    assert splits.make_split(items, 1) != splits.make_split(items, 2)


def test_check_split_finds_a_leak_and_a_missing_minicube(items):
    split = splits.make_split(items, 0)
    moved = split.test[0]
    leak = splits.Split(0, split.train + [moved], split.test[1:])
    with pytest.raises(ValueError, match="both sides"):
        splits.check_split(leak, items)
    with pytest.raises(ValueError, match="exactly once"):
        splits.check_split(splits.Split(0, split.train, split.test[1:]), items)


def test_each_class_must_be_in_the_historical_test_documents(items):
    no_ncc = [
        splits.Item(i.number, i.subset, i.document, (*i.pixels[:2], 80 * (i.subset == "mock-up")))
        for i in items
    ]
    with pytest.raises(RuntimeError, match="no acceptable split"):
        splits.make_split(no_ncc, 0)


def test_save_and_load(items, tmp_path):
    split = splits.make_split(items, 3)
    assert splits.load_split(splits.save_split(split, tmp_path)) == split


def test_halves_test_the_same_minicubes_and_share_the_documents(items):
    document = {i.number: i.document for i in items}
    split = splits.make_split(items, 0)
    halves = splits.halve_test(split, items, 0)
    assert sorted(halves[0].test + halves[1].test) == sorted(split.test)
    for half in halves:
        assert not set(half.train) & set(half.test)
        assert {document[n] for n in half.test} <= {document[n] for n in half.train}


def test_minicube_split_ignores_documents(items):
    split = splits.make_minicube_split(items, 0)
    assert sorted(split.train + split.test) == sorted(i.number for i in items)
    assert len(split.test) == 8 + 6 + 6
    with pytest.raises(ValueError, match="both sides"):
        splits.check_split(split, items)
