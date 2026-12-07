"""The per-dataset platform: periods, configuration, state per dataset, the clock's wait for a decision."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from tmcyberops.platform import config, llm, state


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("TMCO_PLATFORM_DIR", str(tmp_path))
    return tmp_path


def test_quarters_and_months():
    q = {"replay": {"first": "2023Q3", "last": "2024Q2"}}
    assert config.periods(q) == ["2023Q3", "2023Q4", "2024Q1", "2024Q2"]
    assert config.previous_period("2024Q1") == "2023Q4"
    assert config.period_start("2023Q3") == date(2023, 7, 1)
    assert config.period_name("2023Q3") == "Q3 2023"
    assert config.period_index("2024Q1") - config.period_index("2023Q4") == 1
    m = {"replay": {"first_month": "2013-11", "last_month": "2014-01"}}
    assert config.periods(m) == ["2013-11", "2013-12", "2014-01"]
    assert config.period_index("2014-01") == 12 * 2014  # unchanged from the monthly replay


def test_datasets_share_defaults_and_override_them():
    a, d = config.load("apigraph"), config.load("datadog")
    assert (a["dataset"], d["dataset"]) == ("apigraph", "datadog")
    assert a["retrain"]["window_periods"] == 12 and d["retrain"]["window_periods"] == 4
    assert d["retrain"]["approval_timeout_minutes"] == a["retrain"]["approval_timeout_minutes"]  # shared
    assert config.periods(d)[0] == "2023Q3" and config.periods(a)[0] == "2013-01"
    assert d["alerts"]["reference_drift_periods"] == 0 and d["sample"]["reference_floor_draws"] == 0


def test_each_dataset_has_its_own_state(home):
    assert config.home() == home / "apigraph"
    rid = state.init()
    with config.use("datadog"):
        assert config.home() == home / "datadog"
        assert not state.models_ready()
        assert state.init() != rid
        state.upsert("months", [{"month": "2023Q3", "ts": state.now()}])
    assert state.done_months() == set()  # back on APIGraph
    with config.use("datadog"):
        assert state.done_months() == {"2023Q3"}
    with pytest.raises(KeyError):
        with config.use("nope"):
            pass


def pending(ts):
    return dict(model="fptm", arm="retrain", version=1, trained_on="x", rows=1, cutoff=0.0, heldout_precision=0.0,
                heldout_recall=0.0, heldout_f1=0.0, heldout_f1_cutoff=0.0, reference_floor_p95=None,
                status="pending", proposed_month="2024Q1", decided_by=None, decided_ts=None, ts=ts)  # fmt: skip


def test_the_clock_waits_for_a_decision_until_the_timeout(home):
    from tmcyberops.platform.definitions import waiting_for_decision

    with config.use("datadog"):
        cfg = config.load()
        state.init()
        assert not waiting_for_decision(cfg)
        state.upsert("models", [pending(state.now())])
        assert waiting_for_decision(cfg)
        state.append("decisions", [dict(ts=state.now(), model="fptm", arm="retrain", version=1,
                                        decision="approve", decided_by="test")])  # fmt: skip
        assert not waiting_for_decision(cfg)  # decided: the next period may start
        state.execute("delete from decisions")
        old = state.now() - timedelta(minutes=cfg["retrain"]["approval_timeout_minutes"] + 1)
        state.upsert("models", [pending(old)])
        assert not waiting_for_decision(cfg)  # timed out: the next period promotes it


def test_a_decision_lands_in_its_dataset(home):
    import dagster as dg

    from tmcyberops.platform.definitions import record_decision

    for name in ("apigraph", "datadog"):
        with config.use(name):
            state.init()
    cfg = dict(dataset="datadog", model="xgboost", version=2, decision="reject", decided_by="test")
    record_decision(dg.build_op_context(op_config=cfg))
    with config.use("datadog"):
        assert len(state.query("select * from decisions where model = 'xgboost'")) == 1
    assert not len(state.query("select * from decisions"))


def test_summary_instructions_follow_the_dataset():
    ctx = llm.context(config.load("datadog"))
    text = llm.system(4, ctx)
    assert "one quarter of a replay of malicious PyPI package screening" in text
    assert "frozen since before 2023-07" in text and "learning every quarter" in text
    assert llm.prompt("2024Q1", "facts", ctx).startswith("Quarter 2024Q1.")
    assert llm.system(4) == llm.system(4, llm.context(config.load("apigraph")))  # APIGraph wording unchanged
