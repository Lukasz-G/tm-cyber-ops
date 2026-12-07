"""Platform configuration (ops/platform.yaml), the dataset in use and the working directories.

The top level of platform.yaml holds the settings every dataset shares; `datasets:` holds each dataset's
overrides (merged key by key). Code that runs for one dataset sets it with `use(name)`; `load()`,
`home()` and the state database then refer to that dataset. Without `use`, the dataset is
TMCO_DATASET, else APIGraph.

A replay runs over periods: months ("2013-05") or quarters ("2023Q3"), as the dataset's config says.
The state's `month` columns hold the period.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date
from functools import cache
from pathlib import Path

import yaml

from tmcyberops.paths import REPO

MODEL_LABELS = {"fptm": "FPTM", "xgboost": "XGBoost", "logreg": "Logistic regression"}
ARM_LABELS = {"frozen": "frozen", "retrain": "retrain", "incremental": "incremental"}
DEFAULT = "apigraph"

_dataset: ContextVar[str | None] = ContextVar("tmco_dataset", default=None)


def config_path() -> Path:
    return Path(os.environ.get("TMCO_PLATFORM_CONFIG", REPO / "ops" / "platform.yaml"))


@cache
def _raw() -> dict:
    return yaml.safe_load(config_path().read_text(encoding="utf-8"))


def datasets() -> list[str]:
    """The datasets the platform replays, in the order of platform.yaml."""
    return list((_raw().get("datasets") or {DEFAULT: {}}).keys())


def dataset() -> str:
    return _dataset.get() or os.environ.get("TMCO_DATASET") or DEFAULT


@contextmanager
def use(name: str) -> Iterator[str]:
    """Run the enclosed code for dataset `name`."""
    if name not in datasets():
        raise KeyError(f"unknown dataset {name!r}; platform.yaml has {datasets()}")
    token = _dataset.set(name)
    try:
        yield name
    finally:
        _dataset.reset(token)


def select(name: str) -> None:
    """Set the dataset for the rest of this thread (the dashboard: one dataset per page run)."""
    if name not in datasets():
        raise KeyError(f"unknown dataset {name!r}")
    _dataset.set(name)


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = (
            _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
        )
    return out


@cache
def _load(name: str) -> dict:
    raw = _raw()
    shared = {k: v for k, v in raw.items() if k != "datasets"}
    cfg = _merge(shared, (raw.get("datasets") or {}).get(name) or {})
    cfg["dataset"] = name
    return cfg


def load(name: str | None = None) -> dict:
    return _load(name or dataset())


def root() -> Path:
    """The platform's working directory (not committed): one folder per dataset, Dagster's storage."""
    p = Path(os.environ.get("TMCO_PLATFORM_DIR", REPO / "work" / "platform"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def home(name: str | None = None) -> Path:
    """The dataset's models, per-period arrays and state database."""
    p = root() / (name or dataset())
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------- periods


def is_quarter(p: str) -> bool:
    return "Q" in p


def period_index(p: str) -> int:
    """Consecutive integers for consecutive periods."""
    if is_quarter(p):
        y, q = p.split("Q")
        return 4 * int(y) + int(q) - 1
    y, m = map(int, p.split("-"))
    return 12 * y + m - 1


def _from_index(i: int, quarter: bool) -> str:
    return f"{i // 4}Q{i % 4 + 1}" if quarter else f"{i // 12}-{i % 12 + 1:02d}"


def periods(cfg: dict | None = None) -> list[str]:
    """The replay's periods from `replay.first` to `replay.last` (or `first_month` / `last_month`)."""
    r = (cfg or load())["replay"]
    first, last = r.get("first") or r["first_month"], r.get("last") or r["last_month"]
    q = is_quarter(first)
    return [_from_index(i, q) for i in range(period_index(first), period_index(last) + 1)]


def previous_period(p: str) -> str:
    return _from_index(period_index(p) - 1, is_quarter(p))


def period_start(p: str) -> date:
    if is_quarter(p):
        y, q = p.split("Q")
        return date(int(y), 3 * int(q) - 2, 1)
    y, m = map(int, p.split("-"))
    return date(y, m, 1)


def period_name(p: str, short: bool = False) -> str:
    if is_quarter(p):
        y, q = p.split("Q")
        return f"Q{q} {y}"
    return period_start(p).strftime("%b %Y" if short else "%B %Y")


# the names the monthly replay was written with
months = periods
previous_month = previous_period


def pairs(cfg: dict | None = None) -> list[tuple[str, str]]:
    """Every (model, arm) the platform runs."""
    cfg = cfg or load()
    return [(m, a) for m in cfg["models"] for a in cfg["arms"]]
