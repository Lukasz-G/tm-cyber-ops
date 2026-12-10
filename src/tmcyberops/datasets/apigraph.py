"""APIGraph Android malware, Drebin features from Chen, Ding and Wagner (USENIX Security 2023).

    uv run python -m tmcyberops.datasets.apigraph download [--from-file drebin_features.zip]
    uv run python -m tmcyberops.datasets.apigraph prepare

`download` fetches the authors' archive from Google Drive (or copies a local copy), checks its SHA-256
and extracts the APIGraph part. `prepare` writes one `.tmx` matrix with an Arrow metadata sidecar per
month, one for the training pool, and `features.arrow`. Card: datasets/apigraph/DATASET_CARD.md.

The same archive holds a second dataset, AndroZoo 2019-2021 (datasets/androzoo.py). Both are read by
the `Drebin` class below; this module's functions are those of the APIGraph part.

Two properties of the source files:

* `y_train` holds family indices, not a binary flag: 0 is benign and every positive value is a malware
  family. Binary detection is `y > 0`; `y == 1` selects a single family.
* The training pool and the monthly test files differ only in name: `2012-01to2012-12_selected.npz`
  spans months, `2013-01_selected.npz` does not.

The archive stores malware family names as pickled object arrays. They are not read: arrays are read
with `allow_pickle=False`, so loading the archive cannot execute code. The feature matrices are read in
blocks of rows, so the 64-bit integers of a wide pool never sit in memory at once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa

from tmcyberops import tmx
from tmcyberops.paths import data_dir

DRIVE_FILE_ID = "1O0upEcTolGyyvasCPkZFY86FNclk29XO"
DRIVE_PAGE = f"https://drive.google.com/file/d/{DRIVE_FILE_ID}/view"
DRIVE_DIRECT = f"https://drive.usercontent.google.com/download?id={DRIVE_FILE_ID}&export=download&confirm=t"
ARCHIVE_NAME = "drebin_features.zip"
ARCHIVE_SHA256 = "827f36fc5affd58dd31b6393042d92cbe3bae012290a03b6fcccc6355266384d"

MONTH_RE = re.compile(r"^(\d{4})-(\d{2})_selected\.npz$")
POOL_RE = re.compile(r"^(\d{4})-(\d{2})to(\d{4})-(\d{2})_selected\.npz$")
BLOCK_ROWS = 2000


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def archive_path() -> Path:
    """The archive, shared by both datasets; it is kept in the APIGraph folder."""
    return data_dir() / "apigraph" / ARCHIVE_NAME


def fetch_archive(from_file: str | None = None) -> Path:
    archive = archive_path()
    archive.parent.mkdir(parents=True, exist_ok=True)
    if from_file:
        shutil.copyfile(from_file, archive)
    elif not archive.exists():
        print(f"fetching {DRIVE_PAGE}")
        with urllib.request.urlopen(DRIVE_DIRECT) as r, open(archive, "wb") as f:
            shutil.copyfileobj(r, f)
    digest = sha256(archive)
    if digest != ARCHIVE_SHA256:
        archive.unlink()
        raise RuntimeError(
            f"SHA-256 {digest} does not match {ARCHIVE_SHA256}. If Google Drive returned a page instead of "
            f"the file, download it by hand from {DRIVE_PAGE} and pass --from-file."
        )
    print(f"archive ok ({digest[:12]}...)")
    return archive


def _read_header(f) -> tuple[tuple[int, ...], bool, np.dtype]:
    version = np.lib.format.read_magic(f)
    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(f)
    if version == (2, 0):
        return np.lib.format.read_array_header_2_0(f)
    raise RuntimeError(f"unsupported .npy version {version}")


def _load_npz(path: Path, n_cols: int) -> tuple[np.ndarray, np.ndarray]:
    """Features as booleans and family indices, reading the feature matrix `BLOCK_ROWS` rows at a time."""
    with zipfile.ZipFile(path) as z:
        with z.open("y_train.npy") as f:
            fam = np.lib.format.read_array(f, allow_pickle=False).astype(np.int64)
        with z.open("X_train.npy") as f:
            shape, fortran, dtype = _read_header(f)
            if dtype.hasobject or fortran or len(shape) != 2:
                raise RuntimeError(f"{path.name}: X_train is not a C-ordered numeric matrix")
            n, width = shape
            if width != n_cols:
                raise RuntimeError(f"{path.name}: width {width}, expected {n_cols}")
            if n != len(fam):
                raise RuntimeError(f"{path.name}: {n} rows but {len(fam)} labels")
            X = np.empty((n, width), dtype=bool)
            for start in range(0, n, BLOCK_ROWS):
                rows = min(BLOCK_ROWS, n - start)
                buf = f.read(rows * width * dtype.itemsize)
                block = np.frombuffer(buf, dtype=dtype).reshape(rows, width)
                if block.min() < 0 or block.max() > 1:
                    raise RuntimeError(f"{path.name}: features are not binary")
                X[start : start + rows] = block
    return X, fam


class Drebin:
    """One Drebin-feature dataset of the archive: a training pool and one test file per month."""

    def __init__(self, name: str, subset: str, test_years: range):
        self.name, self.subset, self.test_years = name, subset, test_years

    def root(self) -> Path:
        return data_dir() / self.name

    def raw_dir(self) -> Path:
        return self.root() / "raw" / self.subset

    def tmx_dir(self) -> Path:
        return self.root() / "tmx"

    def download(self, from_file: str | None = None) -> Path:
        archive = fetch_archive(from_file)
        out = self.raw_dir()
        out.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as z:
            for m in z.namelist():
                if f"{self.subset}/" not in m or m.endswith("/"):
                    continue
                name = Path(m).name
                if not (MONTH_RE.match(name) or POOL_RE.match(name) or name.endswith("_features.json")):
                    continue
                with z.open(m) as src, open(out / name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
        print(f"extracted {self.subset} to {out}")
        return out

    def pool_file(self) -> Path:
        pools = [p for p in sorted(self.raw_dir().glob("*_selected.npz")) if POOL_RE.match(p.name)]
        if len(pools) != 1:
            raise RuntimeError(
                f"expected one training pool in {self.raw_dir()}, found {[p.name for p in pools]}"
            )
        return pools[0]

    def feature_names(self) -> list[str]:
        """Column names from the pool's `<pool>_selected_training_features.json`, a name -> index mapping."""
        path = self.pool_file().with_name(self.pool_file().stem + "_training_features.json")
        mapping = json.loads(path.read_text(encoding="utf-8"))
        names: list[str | None] = [None] * len(mapping)
        for name, idx in mapping.items():
            names[int(idx)] = name
        if any(n is None for n in names):
            raise RuntimeError(f"{path}: index mapping has gaps")
        return names  # type: ignore[return-value]

    def _write(self, X: np.ndarray, fam: np.ndarray, stem: str, year: int, month: int, split: str) -> int:
        n = len(fam)
        label = fam > 0
        tmx.write_tmx(self.tmx_dir() / f"{stem}.tmx", X)
        tmx.write_arrow(
            self.tmx_dir() / f"{stem}.meta.arrow",
            pa.table(
                {
                    "label": pa.array(label, type=pa.bool_()),
                    "year": pa.array(np.full(n, year, np.int16), type=pa.int16()),
                    "month": pa.array(np.full(n, month, np.int8), type=pa.int8()),
                    "split": pa.array([split] * n, type=pa.string()),
                    "family_index": pa.array(fam, type=pa.int32()),
                }
            ),
        )
        tmx.check_consistent(self.tmx_dir() / f"{stem}.tmx", self.tmx_dir() / f"{stem}.meta.arrow")
        return int(label.sum())

    def prepare(self) -> None:
        names = self.feature_names()
        self.tmx_dir().mkdir(parents=True, exist_ok=True)
        tmx.write_features(self.tmx_dir() / "features.arrow", names)
        pool = self.pool_file()
        X, fam = _load_npz(pool, len(names))
        mal = self._write(X, fam, "train", int(POOL_RE.match(pool.name).group(1)), 0, "train")
        print(f"width {len(names)}, density {100 * X.mean():.2f}% in the pool")
        print(f"train   {pool.name}: {len(fam):>7,} rows, {mal:>6,} malware ({100 * mal / len(fam):.1f}%)")
        del X
        for p in sorted(self.raw_dir().glob("*_selected.npz")):
            m = MONTH_RE.match(p.name)
            if not m:
                continue
            year, month = int(m.group(1)), int(m.group(2))
            X, fam = _load_npz(p, len(names))
            mal = self._write(X, fam, f"{year}-{month:02d}", year, month, "test")
            print(
                f"month   {year}-{month:02d}: {len(fam):>7,} rows, {mal:>6,} malware "
                f"({100 * mal / max(1, len(fam)):.1f}%)"
            )

    def load(self, stem: str) -> tuple[np.ndarray, np.ndarray]:
        X = tmx.read_tmx(self.tmx_dir() / f"{stem}.tmx")
        y = (
            tmx.read_arrow(self.tmx_dir() / f"{stem}.meta.arrow")
            .column("label")
            .to_numpy(zero_copy_only=False)
        )
        return X, y.astype(bool)

    def load_train(self) -> tuple[np.ndarray, np.ndarray]:
        return self.load("train")

    def load_year(self, year: int) -> tuple[np.ndarray, np.ndarray]:
        stems = [f"{year}-{m:02d}" for m in range(1, 13)]
        parts = [self.load(s) for s in stems if (self.tmx_dir() / f"{s}.tmx").exists()]
        if not parts:
            raise FileNotFoundError(f"no months for {year} in {self.tmx_dir()}")
        return np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts])

    def features(self) -> list[str]:
        return tmx.read_features(self.tmx_dir() / "features.arrow")

    def main(self, argv: list[str]) -> int:
        ap = argparse.ArgumentParser(prog=f"tmcyberops.datasets.{self.name}")
        sub = ap.add_subparsers(dest="cmd", required=True)
        d = sub.add_parser("download")
        d.add_argument("--from-file", help="a local copy of the archive; its SHA-256 is checked")
        sub.add_parser("prepare")
        a = ap.parse_args(argv)
        if a.cmd == "download":
            self.download(a.from_file)
        else:
            self.prepare()
        return 0


APIGRAPH = Drebin("apigraph", "gen_apigraph_drebin", range(2013, 2019))
SUBSET = APIGRAPH.subset
TEST_YEARS = APIGRAPH.test_years

root = APIGRAPH.root
raw_dir = APIGRAPH.raw_dir
tmx_dir = APIGRAPH.tmx_dir
download = APIGRAPH.download
feature_names = APIGRAPH.feature_names
prepare = APIGRAPH.prepare
load = APIGRAPH.load
load_train = APIGRAPH.load_train
load_year = APIGRAPH.load_year
features = APIGRAPH.features
main = APIGRAPH.main


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main(sys.argv[1:]))
