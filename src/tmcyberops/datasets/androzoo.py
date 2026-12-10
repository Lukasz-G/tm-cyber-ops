"""AndroZoo Android apps 2019-2021, Drebin features from Chen, Ding and Wagner (USENIX Security 2023).

    uv run python -m tmcyberops.datasets.androzoo download [--from-file drebin_features.zip]
    uv run python -m tmcyberops.datasets.androzoo prepare

The second dataset of the APIGraph archive (datasets/apigraph.py, which reads both): the 2019 pool and
one test file per month of 2020 and 2021, 16,978 binary features. `download` reuses the archive in
data/apigraph/ when it is there. Card: datasets/androzoo/DATASET_CARD.md.
"""

from __future__ import annotations

import sys

from tmcyberops.datasets.apigraph import Drebin

ANDROZOO = Drebin("androzoo", "gen_androzoo_drebin", range(2020, 2022))
SUBSET = ANDROZOO.subset
TEST_YEARS = ANDROZOO.test_years

root = ANDROZOO.root
raw_dir = ANDROZOO.raw_dir
tmx_dir = ANDROZOO.tmx_dir
download = ANDROZOO.download
feature_names = ANDROZOO.feature_names
prepare = ANDROZOO.prepare
load = ANDROZOO.load
load_train = ANDROZOO.load_train
load_year = ANDROZOO.load_year
features = ANDROZOO.features
main = ANDROZOO.main


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main(sys.argv[1:]))
