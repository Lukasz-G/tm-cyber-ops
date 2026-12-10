"""Drebin datasets (APIGraph, AndroZoo): the block reader of the archive's .npz files and the AndroZoo
platform settings."""

from __future__ import annotations

import numpy as np
import pytest

from tmcyberops.datasets import apigraph
from tmcyberops.platform import config, data


def write_npz(path, X, y):
    np.savez(path, X_train=X, y_train=y)
    return path


def test_block_reader_matches_np_load(tmp_path, monkeypatch):
    monkeypatch.setattr(apigraph, "BLOCK_ROWS", 3)  # several blocks and a short last one
    rng = np.random.default_rng(0)
    X = rng.integers(0, 2, size=(10, 7), dtype=np.int64)
    fam = np.array([0, 3, 0, 0, 1, 0, 0, 2, 0, 0])
    Xb, fb = apigraph._load_npz(write_npz(tmp_path / "m.npz", X, fam), 7)
    assert Xb.dtype == bool and np.array_equal(Xb, X.astype(bool))
    assert np.array_equal(fb, fam) and int((fb > 0).sum()) == 3


def test_block_reader_refuses_bad_files(tmp_path):
    X = np.zeros((4, 5), np.int64)
    X[2, 1] = 2
    with pytest.raises(RuntimeError, match="not binary"):
        apigraph._load_npz(write_npz(tmp_path / "a.npz", X, np.zeros(4, int)), 5)
    with pytest.raises(RuntimeError, match="width 5, expected 6"):
        apigraph._load_npz(write_npz(tmp_path / "b.npz", np.zeros((4, 5), np.int64), np.zeros(4, int)), 6)
    with pytest.raises(RuntimeError, match="4 rows but 3 labels"):
        apigraph._load_npz(write_npz(tmp_path / "c.npz", np.zeros((4, 5), np.int64), np.zeros(3, int)), 5)


def test_androzoo_replays_two_years_with_apigraph_settings():
    a, z = config.load("apigraph"), config.load("androzoo")
    months = config.periods(z)
    assert (months[0], months[-1], len(months)) == ("2020-01", "2021-12", 24)
    for key in ("models", "arms", "alerts", "drift", "sample", "incremental"):
        assert z[key] == a[key], key
    assert z["retrain"]["window_periods"] == a["retrain"]["window_periods"] == 12
    assert z["text"]["period"] == "month" and z["text"]["pool"] == "2019 pool"


def test_both_drebin_datasets_share_one_adapter():
    a, z = data.get("apigraph"), data.get("androzoo")
    assert type(a) is type(z) and (a.name, z.name) == ("apigraph", "androzoo")
    assert z.label("suspiciousapilist_android.content.context.getassets")[0] == "Calls sensitive API"
