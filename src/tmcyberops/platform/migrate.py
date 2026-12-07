"""Move a replay written before the per-dataset layout into work/platform/apigraph/.

    uv run python -m tmcyberops.platform.migrate

Copies the state database, the models, the held-out rows and the per-month arrays (months/ becomes
periods/), checks every copied file byte for byte (SHA-256) and the database table by table (row
counts), and leaves the old files where they are. Nothing is copied if the target already has a state.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path

import duckdb

from tmcyberops.platform import config

FILES = ["state.duckdb", "base_holdout.npz"]
DIRS = {"models": "models", "months": "periods"}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pairs(old: Path, new: Path) -> list[tuple[Path, Path]]:
    out = [(old / f, new / f) for f in FILES if (old / f).exists()]
    for src, dst in DIRS.items():
        for p in sorted((old / src).rglob("*")):
            if p.is_file():
                out.append((p, new / dst / p.relative_to(old / src)))
    return out


def counts(db: Path) -> dict[str, int]:
    with duckdb.connect(str(db), read_only=True) as con:
        tables = [r[0] for r in con.execute("select table_name from information_schema.tables").fetchall()]
        return {t: con.execute(f'select count(*) from "{t}"').fetchone()[0] for t in sorted(tables)}


def migrate(old: Path | None = None, new: Path | None = None) -> dict:
    old = old or config.root()
    new = new or config.home("apigraph")
    if (new / "state.duckdb").exists():
        raise SystemExit(f"{new} already holds a state; nothing copied")
    if not (old / "state.duckdb").exists():
        raise SystemExit(f"no state in {old}; nothing to migrate")
    todo = pairs(old, new)
    for src, dst in todo:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    bad = [str(src) for src, dst in todo if sha(src) != sha(dst)]
    before, after = counts(old / "state.duckdb"), counts(new / "state.duckdb")
    report = dict(files=len(todo), bytes=sum(s.stat().st_size for s, _ in todo), mismatched=bad,
                  tables=before, tables_equal=before == after)  # fmt: skip
    if bad or before != after:
        raise SystemExit(f"copy check failed: {report}")
    return report


if __name__ == "__main__":
    r = migrate()
    print(f"copied {r['files']} files ({r['bytes'] / 1e6:.1f} MB) into {config.home('apigraph')}; "
          f"every file identical (SHA-256), tables equal: {r['tables']}")  # fmt: skip
    print("the old files are unchanged; delete them once the platform runs from the new place")
    sys.exit(0)
