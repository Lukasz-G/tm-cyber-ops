import numpy as np

from tmcyberops.models.logreg import LogRegDetector
from tmcyberops.platform import screening as sc

QUARTERS = ["2024Q1", "2024Q2", "2024Q3", "2024Q4", "2025Q1", "2025Q2"]
SETTINGS = sc.Settings(f1_drop=15, window=4, gap=2, fptm_epochs=1, xgboost_trees=1)


def shifted_data(pool=400, per_quarter=120, seed=0):
    """Labels follow feature 0 before 2024Q3 and feature 1 from then on, with 5% flipped."""
    rng = np.random.default_rng(seed)
    quarter = np.array([""] * pool + [q for q in QUARTERS for _ in range(per_quarter)])
    X = rng.integers(0, 2, (len(quarter), 12)).astype(np.int8)
    y = np.where(np.isin(quarter, ["", "2024Q1", "2024Q2"]), X[:, 0], X[:, 1]).astype(np.int8)
    flip = rng.random(len(y)) < 0.05
    y[flip] = 1 - y[flip]
    train = np.flatnonzero(quarter == "")
    held = sc._stratified(train, y, 0.1, rng)
    fit = np.setdiff1d(train, held)
    background = sc._stratified(fit, y, 20, rng)
    return X, y, quarter, fit, held, background


def run(tmp_path):
    X, y, quarter, fit, held, background = shifted_data()
    res = sc.run_arms(X, y, quarter, fit, held, background, lambda w: LogRegDetector(), SETTINGS, tmp_path)
    return res, X, y, quarter, fit, held


def test_each_quarter_is_scored_before_its_labels_are_learned(tmp_path):
    res, _, _, quarter, _, _ = run(tmp_path)
    for arm in sc.ARMS:
        o, versions = res["arms"][arm], res["versions"][arm]
        for i in np.flatnonzero(quarter != ""):
            v = versions[int(o["version"][i])]
            assert v.learned_to < QUARTERS.index(quarter[i]), (arm, i)
    assert len(res["versions"]["frozen"]) == 1
    inc = res["arms"]["incremental"]["version"]
    assert all((inc[quarter == q] == k).all() for k, q in enumerate(QUARTERS))  # one more quarter each time


def test_retrain_follows_the_alert_window_and_gap(tmp_path):
    res, _, _, quarter, fit, held = run(tmp_path)
    checks = res["checks"]
    # the last quarter has no later quarter to learn for
    assert [c["quarter"] for c in checks] == QUARTERS[:-1]
    proposed = [k for k, c in enumerate(checks) if c["action"].startswith("retrained")]
    assert proposed and all(checks[k]["alert"] for k in proposed)
    assert all(b - a >= SETTINGS.gap for a, b in zip(proposed, proposed[1:], strict=False))
    assert any(c["action"] == "alert; proposed recently" for c in checks)
    for v in res["versions"]["retrain"][1:]:
        k = v.learned_to
        window = QUARTERS[max(0, k + 1 - SETTINGS.window) : k + 1]
        size = sum(int((quarter == q).sum()) for q in window)
        if k + 1 < SETTINGS.window:
            assert v.learned.startswith(sc.POOL)
            size += len(fit) + len(held)
        else:
            assert not v.learned.startswith(sc.POOL)
        assert abs(v.n_fit - 0.9 * size) <= 1  # 10% of each class held out for the cut-off


def test_retrain_draws_are_the_platforms(tmp_path):
    from tmcyberops.platform import config, pipeline

    res, _, y, quarter, fit, held = run(tmp_path)
    pool = np.sort(np.concatenate([fit, held]))
    for v in res["versions"]["retrain"][1:]:
        k = v.learned_to
        window = QUARTERS[max(0, k + 1 - SETTINGS.window) : k + 1]
        rows = np.concatenate([np.flatnonzero(quarter == q) for q in window])
        if k + 1 < SETTINGS.window:
            rows = np.concatenate([pool, rows])
        _, fit_w, bg_w, _ = pipeline.split(config.load("datadog"), y[rows], config.period_index(QUARTERS[k]))
        assert v.n_fit == len(fit_w) and set(v.background) == set(rows[bg_w])  # the replay's draw


def test_learning_arms_recover_after_the_shift(tmp_path):
    res, _, y, quarter, _, _ = run(tmp_path)
    last = quarter == QUARTERS[-1]

    def last_f1(arm):
        o = res["arms"][arm]
        return sc.f1(y[last], o["margin"][last] >= o["cutoff"][last])

    assert last_f1("frozen") < 70
    assert last_f1("retrain") > 85 and last_f1("incremental") > last_f1("frozen")
