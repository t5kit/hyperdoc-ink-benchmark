"""Tests on small made-up files; no network."""

import io
import json
import zipfile
from dataclasses import asdict, replace

import h5py
import numpy as np
import pytest
from PIL import Image

from hyperdoc_ink_benchmark import cli, data

NUMBER, SUBSET = "00296", "provincial"
LABEL_IMAGE = np.array([[2, 2, 13], [13, 13, 13]], dtype=np.uint8)  # height 2, width 3


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a test tried to use the network")

    monkeypatch.setattr(data.urllib.request, "urlopen", refuse)


def cube_bytes(wavelengths, seed):
    cube = np.random.default_rng(seed).random((2, 3, len(wavelengths)))
    means = [cube[LABEL_IMAGE == c].mean(axis=0) for c in (2, 13)]
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as f:
        f["DataCube"] = cube.transpose(2, 1, 0)  # as in HYPERDOC: bands, width, height
        f.attrs["wl"] = wavelengths
        f.attrs["GTLabels"] = np.array([["2", "13"], ["ink", "Linen"]], dtype=object)
        f.attrs["spectra_mean"] = np.array(means)
    return cube, buffer.getvalue()


@pytest.fixture
def archive():
    vnir, vnir_file = cube_bytes(np.arange(400, 1001, 5), 0)
    swir, swir_file = cube_bytes(np.arange(900, 1701, 5), 1)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("minicubes/desktop.ini", "x")
        z.writestr(f"minicubes/{NUMBER}-VNIR-{SUBSET}.h5", vnir_file)
        z.writestr(f"minicubes/{NUMBER}-SWIR-{SUBSET}.h5", swir_file)
    return buffer.getvalue(), {"VNIR": vnir, "SWIR": swir}


def ods_bytes(rows):
    ns = "urn:oasis:names:tc:opendocument:xmlns:table:1.0"
    body = "".join(f"<t:table-row>{row}</t:table-row>" for row in rows)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr("content.xml", f'<d xmlns:t="{ns}"><t:table>{body}</t:table></d>')
    return buffer.getvalue()


def cells(*texts):
    return "".join(f"<t:table-cell>{t}</t:table-cell>" for t in texts)


def test_range_file_lists_a_zip_without_reading_it_whole(archive):
    raw, _ = archive
    padded = b"\0" * 1_000_000 + raw  # a big archive with its directory at the end
    read = []

    def read_range(a, b):
        read.append(b - a)
        return padded[a:b]

    members = data.list_members(data.RangeFile(read_range, len(padded)))
    assert [m.name for m in members] == [f"{NUMBER}-{s}-{SUBSET}.h5" for s in ("SWIR", "VNIR")]
    assert [(m.number, m.sensor, m.subset) for m in members] == [
        (NUMBER, "SWIR", SUBSET),
        (NUMBER, "VNIR", SUBSET),
    ]
    assert sum(read) < 200_000


def test_extract_member_checks_the_crc(archive):
    raw, _ = archive
    member = data.list_members(io.BytesIO(raw))[0]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        expected = z.read(f"minicubes/{member.name}")
    assert data.extract_member(member, lambda a, b: raw[a:b]) == expected
    with pytest.raises(OSError, match="CRC"):
        data.extract_member(replace(member, crc=member.crc ^ 1), lambda a, b: raw[a:b])


def test_select_adds_zeros_and_rejects_unknown_numbers(archive):
    members = data.list_members(io.BytesIO(archive[0]))
    assert len(data.select(members, ["296"])) == 2
    with pytest.raises(ValueError, match="00999"):
        data.select(members, ["296", "999"])


def test_read_ods_expands_repeated_cells(tmp_path):
    empty = '<t:table-cell t:number-columns-repeated="{}"/>'
    rows = [cells("a") + empty.format(2) + cells("b") + empty.format(16000), empty.format(16000)]
    (tmp_path / "x.ods").write_bytes(ods_bytes(rows))
    assert data.read_ods(tmp_path / "x.ods") == [["a", "", "", "b"]]


def test_ink_classes_do_not_overlap_and_use_known_labels():
    codes = [c for group in data.INK_CLASSES.values() for c in group]
    assert len(codes) == len(set(codes))
    assert set(codes) < set(data.LABELS)
    assert 20 not in codes


@pytest.fixture
def root(tmp_path, archive, monkeypatch):
    """A data folder with the metadata in place, and minicubes.zip served from memory."""
    raw, _ = archive
    article = {"files": [{"name": "minicubes.zip", "download_url": "zip", "size": len(raw)}]}
    (tmp_path / "figshare_article.json").write_text(json.dumps(article))
    index = [asdict(m) for m in data.list_members(io.BytesIO(raw))]
    (tmp_path / "minicubes_index.json").write_text(json.dumps(index))
    (tmp_path / data.LABELS_ODS).write_bytes(b"")
    header = cells("minicube name", "parent cube", "substrate/support")
    rows = [cells(f"{NUMBER}-{s}-{SUBSET}.h5", "Province_06", "Paper") for s in data.SENSORS]
    (tmp_path / data.INFO_ODS).write_bytes(ods_bytes([header, *rows]))
    image = Image.fromarray(LABEL_IMAGE, mode="P")
    image.putpalette([0] * 768)
    png = io.BytesIO()
    image.save(png, "PNG")
    with zipfile.ZipFile(tmp_path / data.GT_ZIP, "w") as z:
        z.writestr(f"GT/{NUMBER}-{SUBSET}_GT.png", png.getvalue())
    monkeypatch.setattr(data, "http_get", lambda url, a, b: raw[a:b])
    return tmp_path


def test_fetch_and_read(root, archive):
    members = data.load_index(root)
    assert len(data.fetch_minicubes(root, members)) == 2
    assert data.fetch_minicubes(root, members) == []  # already there
    assert not list(root.rglob("*.part"))

    labels = data.read_labels(root, NUMBER, SUBSET)
    np.testing.assert_array_equal(labels, LABEL_IMAGE)
    for sensor, bands in (("VNIR", 121), ("SWIR", 161)):
        cube = data.read_cube(root / "minicubes" / f"{NUMBER}-{sensor}-{SUBSET}.h5")
        assert cube.data.shape == (2, 3, bands)
        np.testing.assert_array_equal(cube.data, archive[1][sensor])
        means = data.mean_spectra(cube, labels)
        recorded = cube.recorded_means()
        assert set(means) == set(recorded) == {2, 13}
        for code in means:
            np.testing.assert_allclose(means[code], recorded[code])
        with pytest.raises(ValueError, match="do not match"):
            data.mean_spectra(cube, labels.T)


def test_cli_fetch_and_inspect(root, capsys):
    cli.main(["--data", str(root), "fetch", "296"])
    cli.main(["--data", str(root), "inspect", "296", "--results", str(root / "out")])
    out = capsys.readouterr().out
    assert "fetched 2 files" in out
    assert "(2, 3, 161)" in out
    assert (root / "out" / "step1_spectra.png").stat().st_size > 0


def flat_cube(wavelengths, value):
    return data.Cube(np.full((2, 3, len(wavelengths)), value), wavelengths, {})


def test_fuse_takes_each_band_once_and_keeps_the_values():
    vnir = flat_cube(np.arange(400.0, 1001, 5), 0.5)
    swir = flat_cube(np.arange(900.0, 1701, 5), 0.6)
    cube, wl = data.fuse(vnir, swir)
    np.testing.assert_array_equal(wl, np.arange(400, 1701, 5))
    assert cube.shape == (2, 3, 261)
    assert (cube[..., wl < 950] == 0.5).all()
    assert (cube[..., wl >= 950] == 0.6).all()
    steps = data.join_steps(vnir, swir, LABEL_IMAGE)
    assert steps == pytest.approx({2: 0.2, 13: 0.2})


def test_fuse_rejects_cubes_of_different_size():
    vnir = flat_cube(np.arange(400.0, 1001, 5), 0.5)
    swir = flat_cube(np.arange(900.0, 1701, 5), 0.6)
    with pytest.raises(ValueError, match="differ"):
        data.fuse(vnir, data.Cube(swir.data[:1], swir.wavelengths, {}))


def test_cli_fuse_records_the_steps(root, capsys):
    cli.main(["--data", str(root), "fetch", "296"])
    cli.main(["--data", str(root), "fuse", "--results", str(root / "out")])
    assert "(2, 3, 261), 400-1700 nm" in capsys.readouterr().out
    lines = (root / "out" / "step2_join_steps.csv").read_text().splitlines()
    assert len(lines) == 3  # a header and two labels
    assert (root / "out" / "step2_fused.png").stat().st_size > 0
