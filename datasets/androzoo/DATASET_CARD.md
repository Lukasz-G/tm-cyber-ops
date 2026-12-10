# AndroZoo 2019-2021 (Drebin features)

## Source

Drebin feature vectors for Android apps sampled from AndroZoo, released by Yizheng Chen, Zhoujie Ding
and David Wagner with *Continuous Learning for Android Malware Detection* (USENIX Security 2023,
[arXiv:2302.04332](https://arxiv.org/abs/2302.04332)); code at
[github.com/wagner-group/active-learning](https://github.com/wagner-group/active-learning). It is the
second dataset in the same archive as APIGraph (datasets/apigraph/DATASET_CARD.md), hosted on
[Google Drive](https://drive.google.com/file/d/1O0upEcTolGyyvasCPkZFY86FNclk29XO/view).

AndroZoo itself is described by Allix, Bissyandé, Klein and Le Traon, *AndroZoo: Collecting Millions of
Android Apps for the Research Community* (MSR 2016).

## Licence

Neither the archive nor the active-learning repository states a licence or terms of use. This repository
does not redistribute the archive or any part of it: `tmcyberops.datasets.androzoo download` reuses the
archive that `tmcyberops.datasets.apigraph download` fetched and checked (SHA-256 below), or fetches it
itself. No app is downloaded. Cite Chen et al. and Allix et al. when using it.

## Content used

From `drebin_features.zip` (314,350,441 bytes, SHA-256
`827f36fc5affd58dd31b6393042d92cbe3bae012290a03b6fcccc6355266384d`), only `gen_androzoo_drebin`:

- `2019-01to2019-12_selected.npz`: the training pool, all of 2019.
- `YYYY-MM_selected.npz`: one test set per month, 2020-01 to 2021-12.
- `2019-01to2019-12_selected_training_features.json`: feature name -> column index, 16,978 binary
  Drebin features selected on the pool (the 2019-01to2019-06 file holds the same mapping).

## Preprocessing

`tmcyberops.datasets.androzoo prepare` writes one `.tmx` matrix (docs/matrix-format.md) and Arrow
metadata per file, plus `features.arrow`, with the same code as APIGraph. No feature is changed or
dropped.

- Label: `y_train` holds family indices; 0 is benign and every positive value is a malware family.
  `label = y_train > 0`.
- Family names and other object arrays are not read; arrays are read with `allow_pickle=False`, so
  loading the archive cannot execute code. The 64-bit feature matrices are read in blocks of 2,000 rows
  and stored as bits.
- Protocol: train on the 2019 pool, test on each later month, as the source publishes it. Results are
  reported per month or per test year, never pooled across years.

## Size

Width 16,978 features, 16,893 of them API calls (the `suspiciousapilist_` group). Counts from `prepare`:

| split | months | rows | malware | malware share | share of features present |
|---|---|---|---|---|---|
| train (2019 pool) | 12 | 45,489 | 4,542 | 10.0% | 39.3% |
| 2020 | 12 | 38,904 | 3,983 | 10.2% | 35.8% |
| 2021 | 12 | 15,661 | 1,676 | 10.7% | 24.8% |

Months hold 381 (2021-12) to 4,826 (2020-07) apps. Four months (2021-02, 2021-06, 2021-11, 2021-12) hold
fewer clean or malware apps than the platform's drift step draws per month (450 and 50); it explains
them in full and records their drift distance without a floor comparison. The share of the pool's features present in an app
falls from 39.3% to 24.8% by 2021: later apps use fewer of the API calls selected on 2019.

The 25 `.tmx` matrices and `features.arrow` that `prepare` writes are byte-identical to those
tm-cyber-lab built from the same archive; the label and family-index columns of the metadata are equal.
