"""What the replay reads from each dataset: the training pool, each period's rows and labels, and the
feature names in words.

    pool()            X, y of the training pool
    period(p)         X, y of the rows of period p
    ids(p)            row identifiers of period p, in the order of period(p) (None when rows have none)
    features()        feature names, in column order
    label(feature)    (category, words) for the dashboards and the summaries
"""

from __future__ import annotations

from functools import cache

import numpy as np

from tmcyberops.platform import config


class Drebin:
    """Drebin features of Android apps: a training pool and one file per month (datasets/apigraph.py reads
    both APIGraph, 2012 pool and 2013-2018, and AndroZoo, 2019 pool and 2020-2021)."""

    def __init__(self, name: str):
        self.name = name

    def _source(self):
        from importlib import import_module

        return import_module(f"tmcyberops.datasets.{self.name}")

    def pool(self):
        return self._source().load_train()

    def period(self, p: str):
        return self._source().load(p)

    def ids(self, p: str) -> list[str] | None:
        return None

    def features(self) -> list[str]:
        return self._source().features()

    def label(self, feature: str) -> tuple[str, str]:
        from tmcyberops.datasets.drebin_labels import label

        return label(feature)


KINDS = {"import": "Import", "call": "Call", "attr": "Attribute", "name": "Name", "str": "String"}


class Datadog:
    """Token features of PyPI packages (datasets/datadog): the pool is every package published before
    `train_end`; each quarter after it is one period."""

    def __init__(self, train_end: str):
        from tmcyberops.datasets import codefeatures

        X, rows, feats = codefeatures.load()
        self.X, self.feats = X, feats
        self.y = np.array([r["label"] for r in rows], bool)
        self.id = np.array([r["id"] for r in rows])
        after = np.array([r["date"] >= train_end for r in rows])
        self.quarter = np.array([r["quarter"] for r in rows])
        self.pool_rows = np.flatnonzero(~after)
        self.rows = {q: np.flatnonzero(after & (self.quarter == q)) for q in set(self.quarter[after])}

    def pool(self):
        return self.X[self.pool_rows], self.y[self.pool_rows]

    def period(self, p: str):
        i = self.rows.get(p, np.array([], int))
        return self.X[i], self.y[i]

    def ids(self, p: str) -> list[str]:
        return self.id[self.rows.get(p, np.array([], int))].tolist()

    def features(self) -> list[str]:
        return list(self.feats)

    def label(self, feature: str) -> tuple[str, str]:
        kind, _, rest = feature.partition(":")
        if kind == "str":
            return "String", f"a {rest} string"
        return KINDS.get(kind, kind or "Feature"), rest or feature


def get(name: str | None = None):
    """The adapter of a dataset (default: the one in use)."""
    return _get(name or config.dataset())


@cache
def _get(name: str):
    if name in ("apigraph", "androzoo"):
        return Drebin(name)
    if name == "datadog":
        return Datadog(config.load(name)["train_end"])
    raise KeyError(f"no data adapter for {name!r}")
