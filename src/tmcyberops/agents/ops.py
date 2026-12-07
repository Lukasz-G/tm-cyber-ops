"""Ops agent: what went wrong in the platform during a period, and the fix to propose.

Checks are code: events n8n did not receive, summaries the number check rejected or whose model call
failed, agent calls that failed, failed Dagster runs of the period. Known failure signatures are diagnosed
by rule (runner `signatures`, no tokens); only failures no signature explains go to a model, in one call
per period. The agent proposes; a person applies the fix. Scored on the next period: the same check
passes there.
"""

from __future__ import annotations

import re

import pandas as pd

from tmcyberops.agents import audit
from tmcyberops.platform import state

ROLE = "ops"
SIGNATURES = [
    (r"FileNotFoundError|CLI not found", "the configured LLM command line is missing (an editor update moves it)",
     "point CLAUDE_CLI to the newest CLI or unset it for the fallback, then re-draft the period's texts"),
    (r"n8n not reached", "n8n is down or its workflow is inactive",
     "start n8n (tmco-up) and activate the workflow; re-send the period's events"),
    (r"lock|Cannot open file|being used by another process", "another process held the state database",
     "re-execute the period"),
    (r"Timeout|timed out", "a model call timed out", "re-draft; raise the model's timeout_s if it recurs"),
    (r"numbers not in the facts|(lines|words) \(at most|not a JSON object|missing cases|unknown cases|not one of"
     r"|contradicts its numbers|not allowed|missing text|not an object",
     "a model's answer failed the auditor twice", "none: the template or the rule baselines stand"),
]  # fmt: skip
FIELDS = {"cause", "fix"}
SYSTEM = (
    "You diagnose failures of a replay platform (Dagster, n8n, DuckDB, LLM calls). For each failure id "
    "give the likely cause and one fix a person can apply. Use only the facts. Answer with JSON only: "
    '{{"<id>": {{"cause": "at most {words} words", "fix": "at most {words} words"}}}}'
)


def checks(month: str, instance=None, job: str | None = None) -> list[dict]:
    """The period's failures as cases: kind (n8n, summary, agent, run) and the error text."""
    out = []
    ev = state.query(
        "select model, arm, kind, delivery from events where month = ? and delivery like 'n8n not reached%'",
        [month],
    )
    for _, r in ev.iterrows():
        out.append(
            dict(kind="n8n", model=r["model"], arm=r["arm"], error=f"{r['kind']} event: {r['delivery']}")
        )
    sm = state.query(
        "select author, text from summaries where month = ? and text like '[not shown:%'", [month]
    )
    for _, r in sm.iterrows():
        reason = re.match(r"\[not shown: (.*?)\]", r["text"])
        out.append(
            dict(
                kind="summary",
                model=None,
                arm=None,
                error=f"{r['author']}: {reason.group(1) if reason else ''}",
            )
        )
    ac = state.query(
        "select role, runner, audit from agent_calls where month = ? and audit is not null and role != ?",
        [month, ROLE],
    )
    for _, r in ac.iterrows():
        out.append(
            dict(kind="agent", model=None, arm=None, error=f"{r['role']} ({r['runner']}): {r['audit']}")
        )
    if instance is not None and job:
        out += failed_runs(instance, job, month)
    for i, c in enumerate(out, 1):
        c |= dict(case_id=f"o{i}", version=None, error=str(c["error"])[:300])
    return out


def failed_runs(instance, job: str, month: str) -> list[dict]:
    import dagster as dg

    runs = instance.get_runs(
        filters=dg.RunsFilter(
            job_name=job, statuses=[dg.DagsterRunStatus.FAILURE], tags={"dagster/partition": month}
        ),  # fmt: skip
        limit=5,
    )
    out = []
    for r in runs:
        for rec in instance.all_logs(r.run_id, of_type=dg.DagsterEventType.STEP_FAILURE):
            err = rec.dagster_event.step_failure_data.error
            msg = (
                f"run {r.run_id[:8]} step {rec.step_key}: {err.cls_name}: {err.message}"
                if err
                else rec.step_key
            )
            out.append(dict(kind="run", model=None, arm=None, error=msg))
    return out


def diagnose(c: dict) -> tuple[str, str] | None:
    for pattern, cause, fix in SIGNATURES:
        if re.search(pattern, c["error"], re.I):
            return cause, fix
    return None


def signatures(cfg: dict, month: str, c: dict) -> dict:
    d = diagnose(c)
    if d is None:
        return dict(verdict="unknown", cause=None, text="no known signature")
    return dict(verdict="propose", cause=d[0], text=d[1])


RULES = {"signatures": signatures}


def cases(cfg: dict, month: str, instance=None, job: str | None = None) -> list[dict]:
    return checks(month, instance, job)


def for_model(cs: list[dict]) -> list[dict]:
    """Only failures no signature explains go to a model."""
    return [c for c in cs if diagnose(c) is None]


def facts(cfg: dict, month: str, cs: list[dict]) -> tuple[str, list[str]]:
    lines = [f"{cfg['text']['label']}, {cfg['text']['period']} {month}. Failures:"]
    lines += [f"{c['case_id']} {c['kind']}: {c['error']}" for c in cs]
    return "\n".join(lines), []


def words(cfg: dict) -> int:
    return int(cfg["agents"]["roles"][ROLE].get("words", 25))


def system(cfg: dict) -> str:
    return SYSTEM.format(words=words(cfg))


def validate(cfg: dict, cs: list[dict], fact_text: str):
    ids = [c["case_id"] for c in cs]
    return lambda answer: audit.check(answer, ids, {}, ["cause", "fix"], words(cfg), fact_text)


def verdicts(cs: list[dict], answer: dict) -> list[dict]:
    return [
        c | dict(verdict="propose", cause=answer[c["case_id"]]["cause"], text=answer[c["case_id"]]["fix"])
        for c in cs
    ]


def outcome(cfg: dict, v: pd.Series, nxt: str, f1_of) -> tuple[str, float] | None:
    """Held if the same kind of check passes in the next period."""
    again = [c for c in checks(nxt) if c["kind"] == v["kind"]]
    return (f"recurred in {nxt}" if again else f"held in {nxt}"), float(not again)
