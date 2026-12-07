"""Agents on the replay platform: rules first, a language model once per role and period, every verdict scored.

    supervisor  routes a period's cases, keeps the budget, writes the brief (code)
    guard       injection guard for attacker-written fields (code)
    audit       checks every model answer before it is stored or shown (code)
    runtime     the model call (LangGraph over LiteLLM or the Claude CLI), budget, storage
    triage      alert triage            panel   retrain panel            ops   platform failures
    scoring     verdicts judged on the next period
    tools       read-only views of the replay state, also served over MCP (mcp_server)

The Dagster period job runs `step_agents` after the summary and `step_scores` after that.
"""

from __future__ import annotations


def enabled(cfg: dict) -> bool:
    return bool((cfg.get("agents") or {}).get("run_with_replay"))


def step_agents(cfg: dict, month: str, instance=None) -> dict:
    """The period's agents; an error is reported in the metadata and never fails the period."""
    if not enabled(cfg):
        return {"agents": "off (agents.run_with_replay)"}
    from tmcyberops.agents import supervisor

    try:
        return supervisor.run_period(cfg, month, instance=instance)
    except Exception as e:
        return {"agents failed": f"{type(e).__name__}: {e}"[:300]}


def step_scores(cfg: dict, month: str) -> dict:
    """Outcomes and scores of earlier verdicts whose next period is now done."""
    if not enabled(cfg):
        return {"agent scores": "off"}
    from tmcyberops.agents import scoring

    try:
        return {f"{role} scored": n for role, n in scoring.score(cfg).items()} or {"scored": 0}
    except Exception as e:
        return {"agent scores failed": f"{type(e).__name__}: {e}"[:300]}
