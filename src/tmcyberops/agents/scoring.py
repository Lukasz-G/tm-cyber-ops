"""Scores of agent verdicts: every verdict at period t is judged on period t+1 once that period is done.

The replay knows what came next, so agents are measured like detectors. A verdict about a model version
that was no longer in use at t+1 (a retrain version replaced, a candidate rejected) is judged on that
version's own margins for t+1, computed once and kept next to the period's other arrays.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tmcyberops.agents import ops, panel, triage
from tmcyberops.models import precision_recall_f1
from tmcyberops.platform import config, data, pipeline, state

ROLES = {m.ROLE: m for m in (triage, panel, ops)}


def f1_of(cfg: dict):
    """f1(model, arm, version, month) -> (F1 at the version's held-out cut-off, version) or None; version
    None means the version the arm used in that period."""

    def f1(model: str, arm: str, version: int | None, month: str):
        m = state.query(
            "select version, f1 from metrics where month = ? and model = ? and arm = ? and rule = 'held-out'",
            [month, model, arm],
        )
        if not len(m):
            return None
        used = int(m["version"][0])
        if version is None or version == used:
            return float(m["f1"][0]), used
        if version == 0:  # version 0 is the pool's model, which the frozen arm keeps
            return f1(model, "frozen", None, month)
        rec = state.query(
            "select cutoff from models where model = ? and arm = ? and version = ?", [model, arm, version]
        )
        if not len(rec):
            return None
        path = pipeline.month_dir(month) / f"{model}-{arm}-v{version}.margin.npy"
        if not path.exists():
            X = data.get().period(month)[0]
            det = pipeline.load_detector(model, cfg, pipeline.model_dir(model, arm, version))
            np.save(path, det.margin(X))
        margin = np.load(path)
        return float(
            precision_recall_f1(pipeline.labels(month), margin >= float(rec["cutoff"][0]))[2]
        ), version

    return f1


def score(cfg: dict) -> dict:
    """Fill outcome and score of every verdict whose next period is done; {role: verdicts scored}."""
    todo = state.query("select * from agent_verdicts where scored_ts is null")
    if not len(todo):
        return {}
    done = state.done_months()
    periods = config.periods(cfg)
    h = int((cfg.get("agents") or {}).get("horizon_periods", 1))
    f1 = f1_of(cfg)
    out: dict[str, int] = {}
    for _, v in todo.iterrows():
        i = periods.index(v["month"]) if v["month"] in periods else -1
        if i < 0 or i + h >= len(periods) or periods[i + h] not in done:
            continue
        mod = ROLES.get(v["role"])
        if mod is None:
            continue
        got = mod.outcome(cfg, v, periods[i + h], f1)
        if got is None:
            continue
        text, s = got
        state.execute(
            "update agent_verdicts set outcome = ?, score = ?, scored_ts = ? "
            "where month = ? and role = ? and runner = ? and case_id = ?",
            [text, s, state.now(), v["month"], v["role"], v["runner"], v["case_id"]],
        )
        out[v["role"]] = out.get(v["role"], 0) + 1
    return out


def table() -> pd.DataFrame:
    """Per role and runner: cases, scored, right share, LLM calls, input and output tokens, cost."""
    v = state.query(
        "select role, runner, count(*) as cases, count(score) as scored, avg(score) as right_share "
        "from agent_verdicts group by role, runner"
    )
    c = state.query(
        "select role, runner, count(*) filter (where input_tokens > 0) as calls, sum(input_tokens) as input_tokens, "
        "sum(output_tokens) as output_tokens, sum(cost_usd) as cost_usd from agent_calls group by role, runner"
    )
    if not len(v):
        return v
    return (
        v.merge(c, on=["role", "runner"], how="left").sort_values(["role", "runner"]).reset_index(drop=True)
    )
