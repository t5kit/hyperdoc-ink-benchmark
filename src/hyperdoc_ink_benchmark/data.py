"""List, fetch and read HYPERDOC files (Figshare 10.6084/m9.figshare.28319165, CC BY 4.0).

Single minicubes are fetched out of the 11.7 GB ``minicubes.zip`` with HTTP range requests:
the zip directory gives the position of each file, so the archive is never downloaded whole.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import h5py
import numpy as np

ARTICLE_URL = "https://api.figshare.com/v2/articles/28319165"
INFO_ODS = "HYPERDOC_dataset_info.ods"
LABELS_ODS = "Materials_label_and_colormap_assignation.ods"
GT_ZIP = "GT.zip"
METADATA_FILES = (INFO_ODS, LABELS_ODS, GT_ZIP)
SENSORS = ("VNIR", "SWIR")
SUBSETS = ("mock-up", "provincial", "royal", "genealogies")

# Ground-truth labels, from the label sheet of the dataset.
LABELS = {
    0: "Unknown substrate",
    2: "Metallo-gallate (pure)",
    3: "Metallo-gallate + carbon",
    4: "Metallo-gallate + sepia",
    5: "Metallo-gallate + earth",
    6: "Carbon (pure)",
    7: "Carbon + earth",
    8: "Carbon + sepia",
    9: "Sepia (pure)",
    10: "Pencil",
    11: "Parchment",
    12: "Cotton-linen",
    13: "Linen",
    17: "Hemp paper",
    18: "Cotton/Somerset paper",
    20: "Metallo-gallate + unknown",
    38: "Red earth pigment",
}

# Our reading of the three ink classes from the label names (not confirmed by the authors).
# Label 20 is left out because it is not known what the ink is mixed with.
INK_CLASSES = {
    "MGP": (2,),
    "CC": (3, 6, 7, 8),
    "NCC": (4, 5, 9),
}

JOIN_NM = 950.0  # VNIR below, SWIR from here on

_CUBE_NAME = re.compile(r"^(\d{5})-(VNIR|SWIR)-([a-z-]+)\.h5$")
_LOCAL_HEADER = 30  # fixed part of a zip local file header, in bytes


@dataclass(frozen=True)
class Member:
    """Position of one minicube file inside the remote zip."""

    name: str
    offset: int
    compressed: int
    size: int
    crc: int

    @property
    def number(self) -> str:
        return self.name[:5]

    @property
    def sensor(self) -> str:
        return _CUBE_NAME.match(self.name)[2]

    @property
    def subset(self) -> str:
        return _CUBE_NAME.match(self.name)[3]


# --- remote access -----------------------------------------------------------------------


def http_get(url: str, start: int | None = None, stop: int | None = None) -> bytes:
    """GET a URL, or only its bytes ``start`` (included) to ``stop`` (excluded)."""
    headers = {"User-Agent": "python-urllib"}
    if start is not None:
        headers["Range"] = f"bytes={start}-{stop - 1}"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=60) as response:
        if start is not None and response.status != 206:
            raise OSError("the server ignored the range request")
        return response.read()


class RangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file, enough for ``zipfile`` to list it."""

    def __init__(self, read_range: Callable[[int, int], bytes], size: int):
        self._read_range, self._size, self._pos = read_range, size, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self._size}[whence]
        self._pos = base + offset
        return self._pos

    def read(self, n: int = -1) -> bytes:
        stop = self._size if n < 0 else min(self._pos + n, self._size)
        if stop <= self._pos:
            return b""
        chunk = self._read_range(self._pos, stop)
        self._pos += len(chunk)
        return chunk


def list_members(file) -> list[Member]:
    """List the minicubes in a zip; other entries (such as ``desktop.ini``) are skipped."""
    members = []
    with zipfile.ZipFile(file) as archive:
        for info in archive.infolist():
            name = info.filename.rsplit("/", 1)[-1]
            if _CUBE_NAME.match(name):
                members.append(
                    Member(name, info.header_offset, info.compress_size, info.file_size, info.CRC)
                )
    return sorted(members, key=lambda m: m.name)


def extract_member(member: Member, read_range: Callable[[int, int], bytes]) -> bytes:
    """Read one deflated file out of a zip by byte range, and check its size and CRC-32."""
    # The name and extra fields before the data have a variable length; 1 KB is ample.
    slack = 1024
    raw = read_range(member.offset, member.offset + _LOCAL_HEADER + slack + member.compressed)
    if raw[:4] != b"PK\x03\x04":
        raise OSError(f"{member.name}: no zip entry at the expected position")
    start = _LOCAL_HEADER + int.from_bytes(raw[26:28], "little")
    start += int.from_bytes(raw[28:30], "little")
    data = zlib.decompress(raw[start : start + member.compressed], wbits=-15)
    if len(data) != member.size or zlib.crc32(data) != member.crc:
        raise OSError(f"{member.name}: size or CRC-32 does not match the zip directory")
    return data


def _save(path: Path, content: bytes) -> None:
    """Write through a temporary name, so an interrupted run leaves no half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_bytes(content)
    part.replace(path)


def _article_files(root: Path) -> dict[str, dict]:
    path = root / "figshare_article.json"
    if not path.exists():
        _save(path, http_get(ARTICLE_URL))
    return {f["name"]: f for f in json.loads(path.read_text())["files"]}


def fetch_metadata(root: Path) -> None:
    """Fetch the two sheets and the label images (0.7 MB), checking their MD5."""
    files = _article_files(root)
    for name in METADATA_FILES:
        if (root / name).exists():
            continue
        content = http_get(files[name]["download_url"])
        if hashlib.md5(content).hexdigest() != files[name]["computed_md5"]:
            raise OSError(f"{name}: MD5 does not match the Figshare record")
        _save(root / name, content)


def load_index(root: Path) -> list[Member]:
    """Index of the remote ``minicubes.zip``; read once, then kept in ``root``."""
    path = root / "minicubes_index.json"
    if not path.exists():
        remote = _article_files(root)["minicubes.zip"]
        url = remote["download_url"]
        view = RangeFile(lambda a, b: http_get(url, a, b), remote["size"])
        members = list_members(view)
        _save(path, json.dumps([asdict(m) for m in members]).encode())
    return [Member(**m) for m in json.loads(path.read_text())]


def select(members: Iterable[Member], numbers: Iterable[str]) -> list[Member]:
    """The VNIR and SWIR files of the given minicube numbers (``296`` or ``00296``)."""
    wanted = {str(n).zfill(5) for n in numbers}
    chosen = [m for m in members if m.number in wanted]
    missing = wanted - {m.number for m in chosen}
    if missing:
        raise ValueError(f"no such minicube: {', '.join(sorted(missing))}")
    return chosen


def fetch_minicubes(root: Path, members: Iterable[Member], workers: int = 4) -> list[Path]:
    """Fetch the given files into ``root/minicubes``; files already there are skipped."""
    folder = root / "minicubes"
    todo = [
        m
        for m in members
        if not ((folder / m.name).exists() and (folder / m.name).stat().st_size == m.size)
    ]
    if not todo:
        return []
    url = _article_files(root)["minicubes.zip"]["download_url"]

    def fetch(member: Member) -> Path:
        path = folder / member.name
        _save(path, extract_member(member, lambda a, b: http_get(url, a, b)))
        return path

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(fetch, todo))


# --- reading -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Cube:
    """One minicube of one sensor. ``data`` is (height, width, bands)."""

    data: np.ndarray
    wavelengths: np.ndarray
    attrs: dict

    def recorded_means(self) -> dict[int, np.ndarray]:
        """Mean spectrum per label, as recorded by the dataset authors in the file."""
        codes = [int(c) for c in np.atleast_2d(self.attrs["GTLabels"])[0]]
        means = np.atleast_2d(self.attrs["spectra_mean"])
        return dict(zip(codes, means, strict=True))


def read_cube(path: Path) -> Cube:
    """Read a minicube. On disk it is (bands, width, height); it is transposed here."""
    with h5py.File(path, "r") as f:
        data = f["DataCube"][()].transpose(2, 1, 0)
        attrs = dict(f.attrs)
    wavelengths = np.asarray(attrs["wl"], dtype=float).ravel()
    if len(wavelengths) != data.shape[2]:
        raise ValueError(f"{path}: {data.shape[2]} bands but {len(wavelengths)} wavelengths")
    return Cube(data, wavelengths, attrs)


def read_labels(root: Path, number: str, subset: str) -> np.ndarray:
    """Label image of a minicube, (height, width), with the codes of ``LABELS``."""
    from PIL import Image

    with zipfile.ZipFile(root / GT_ZIP) as archive:
        content = archive.read(f"GT/{number}-{subset}_GT.png")
    with Image.open(io.BytesIO(content)) as image:
        if image.mode != "P":  # the palette indices are the labels
            raise ValueError(f"{number}: expected a palette image, got mode {image.mode}")
        return np.array(image)


def mean_spectra(cube: Cube, labels: np.ndarray) -> dict[int, np.ndarray]:
    """Mean spectrum of the pixels of each label."""
    if labels.shape != cube.data.shape[:2]:
        raise ValueError(f"labels {labels.shape} do not match cube {cube.data.shape[:2]}")
    return {int(c): cube.data[labels == c].mean(axis=0) for c in np.unique(labels)}


def fuse(vnir: Cube, swir: Cube, join_nm: float = JOIN_NM) -> tuple[np.ndarray, np.ndarray]:
    """Join the two sensors: VNIR bands below ``join_nm``, SWIR bands from it on.

    The values are left as measured, so a step can remain at the join; see ``join_steps``.
    Returns the cube (height, width, bands) and its wavelengths.
    """
    if vnir.data.shape[:2] != swir.data.shape[:2]:
        raise ValueError(f"VNIR {vnir.data.shape[:2]} and SWIR {swir.data.shape[:2]} differ")
    low, high = vnir.wavelengths < join_nm, swir.wavelengths >= join_nm
    data = np.concatenate([vnir.data[..., low], swir.data[..., high]], axis=2)
    return data, np.concatenate([vnir.wavelengths[low], swir.wavelengths[high]])


def join_steps(
    vnir: Cube, swir: Cube, labels: np.ndarray, join_nm: float = JOIN_NM
) -> dict[int, float]:
    """Step at the join per label: mean SWIR over mean VNIR at ``join_nm``, minus 1."""
    v = mean_spectra(vnir, labels)
    s = mean_spectra(swir, labels)
    i, j = (int(np.flatnonzero(c.wavelengths == join_nm)[0]) for c in (vnir, swir))
    return {code: float(s[code][j] / v[code][i] - 1) for code in v}


_TABLE = "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}"


def read_ods(path: Path) -> list[list[str]]:
    """Rows of the first sheet of an .ods file, as text; empty rows are dropped."""
    with zipfile.ZipFile(path) as archive:
        table = next(ET.fromstring(archive.read("content.xml")).iter(f"{_TABLE}table"))
    rows = []
    for row in table.iter(f"{_TABLE}table-row"):
        cells: list[str] = []
        pending = 0  # empty cells, kept only if a filled one follows
        for cell in row:
            if cell.tag not in (f"{_TABLE}table-cell", f"{_TABLE}covered-table-cell"):
                continue
            repeat = int(cell.get(f"{_TABLE}number-columns-repeated", "1"))
            text = "".join(cell.itertext())
            if text:
                cells += [""] * pending + [text] * repeat
                pending = 0
            else:
                pending += repeat
        if cells:
            rows.append(cells)
    return rows


def read_info(root: Path) -> dict[str, dict[str, str]]:
    """The dataset sheet, by minicube file name.

    Its ``width`` and ``height`` are wrong for some minicubes; use the shape of the data.
    """
    header, *rows = read_ods(root / INFO_ODS)
    return {row[0]: dict(zip(header, row, strict=False)) for row in rows}
