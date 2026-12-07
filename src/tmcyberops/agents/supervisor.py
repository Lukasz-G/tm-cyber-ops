"""Supervisor: routes a period's cases to the roles, keeps the budget, writes the period brief. All code.

Order: retrain panel (a person is waiting on its case), alert triage, ops. For every role the rule
baselines run first (no tokens); then, if the role has a model and that model's budget for the period
allows, one call covers all of the role's cases. The brief is assembled from the verdicts, not written
by a model.
"""

from __future__ import annotations

import copy
from collections import Counter

from tmcyberops.agents import ops, panel, runtime, triage
from tmcyberops.platform import state

ROLES = [panel, triage, ops]


def with_model(cfg: dict, model: str | None) -> dict:
    """The configuration with every role on `model` (to compare models on the same cases)."""
    if not model:
        return cfg
    cfg = copy.deepcopy(cfg)
    for conf in cfg["agents"]["roles"].values():
        conf["model"] = model
    return cfg


def has_llm_call(month: str, role: str, runner: str) -> bool:
    df = state.query(
        "select 1 from agent_calls where month = ? and role = ? and runner = ? and input_tokens > 0 limit 1",
        [month, role, runner],
    )
    return bool(len(df))


def run_role(
    cfg: dict, month: str, mod, budgets: dict, use_llm: bool = True, instance=None, job=None
) -> dict:
    """Rule baselines and (budget permitting) one model call for one role; what was done."""
    cs = mod.cases(cfg, month, instance, job) if mod is ops else mod.cases(cfg, month)
    if not cs:
        return {}
    out = {"cases": len(cs)}
    for runner, rule in mod.RULES.items():
        runtime.store(month, mod.ROLE, runner, [c | rule(cfg, month, c) for c in cs])
    ask = ops.for_model(cs) if mod is ops else cs
    name, _ = runtime.model_for(cfg, mod.ROLE)
    if not use_llm or not ask or name is None or has_llm_call(month, mod.ROLE, name):
        return out
    if name not in budgets:
        budgets[name] = runtime.Budget(cfg, month, name)
    fact_text, flags = mod.facts(cfg, month, ask)
    system = mod.system(cfg)
    name, call, seconds, why_not = runtime.ask(
        cfg, mod.ROLE, month, system, fact_text, mod.validate(cfg, ask, fact_text), budgets[name]
    )
    if call is None:
        out["model"] = why_not
        return out
    reasons = call.get("reasons") or []
    verdicts = [] if reasons else mod.verdicts(ask, call["answer"])
    runtime.store(
        month, mod.ROLE, name, verdicts, facts=fact_text, output=call.get("text", ""), usage=call.get("usage"),
        seconds=seconds, attempts=call.get("attempts", 0), reasons=reasons, flags=flags,
        retry_reasons=call.get("first_reasons") if call.get("attempts", 0) > 1 else None,
    )  # fmt: skip
    u = call.get("usage") or {}
    out |= {"model": name, "rejected": "; ".join(reasons)[:200] or None,
            "input tokens": u.get("input_tokens"), "output tokens": u.get("output_tokens")}  # fmt: skip
    return out


def pick(cfg: dict, role, v):
    """The verdicts that speak for a role: its configured model's, else its first rule's (verdicts stored by
    a model that is no longer configured, such as a comparison run, do not speak)."""
    r = v[v["role"] == role.ROLE]
    name, _ = runtime.model_for(cfg, role.ROLE)
    if name is not None and (r["runner"] == name).any():
        return r[r["runner"] == name]
    return r[r["runner"] == next(iter(role.RULES))]


def brief(cfg: dict, month: str) -> str:
    """One line per role from the stored verdicts."""
    v = state.query("select role, runner, model, verdict, text from agent_verdicts where month = ?", [month])
    if not len(v):
        return "No alerts, candidates or failures."
    parts = []
    for mod in ROLES:
        use = pick(cfg, mod, v)
        if not len(use):
            continue
        counts = Counter(use["verdict"])
        parts.append(
            f"{mod.ROLE} ({use['runner'].iloc[0]}): "
            + ", ".join(f"{n} {k}" for k, n in sorted(counts.items()))
        )
    return "; ".join(parts) + "."


def run_period(
    cfg: dict, month: str, use_llm: bool = True, force: bool = False, instance=None, model: str | None = None
) -> dict:
    """All roles for one period, then the brief. `force`: ask the role models again where they were asked;
    `model`: every role on this model instead of its configured one."""
    cfg = with_model(cfg, model)
    if force:
        for mod in ROLES:
            name, _ = runtime.model_for(cfg, mod.ROLE)
            state.execute(
                "delete from agent_calls where month = ? and role = ? and runner = ? and input_tokens > 0",
                [month, mod.ROLE, name],
            )
        state.execute(
            "delete from agent_verdicts where month = ? and call_id not in (select call_id from agent_calls)",
            [month],
        )
    budgets: dict = {}
    job = f"{cfg['dataset']}_{cfg['text']['period']}"
    out = {}
    for mod in ROLES:
        for k, val in run_role(cfg, month, mod, budgets, use_llm, instance, job).items():
            out[f"{mod.ROLE} {k}"] = val
    text = brief(cfg, month)
    runtime.store(month, "supervisor", "rules", [], output=text)
    out["brief"] = text
    return out


def reaudit(cfg: dict) -> list[str]:
    """Check stored rejected answers again with today's auditor (no model call). An answer that passes now
    gets its verdicts; one that still fails keeps its reasons. Returns the periods and roles that passed."""
    from tmcyberops.agents import audit

    rejected = state.query(
        "select call_id, month, role, runner, facts, output from agent_calls "
        "where input_tokens > 0 and audit is not null and audit not like 'call failed%' and role in (?, ?)",
        [panel.ROLE, triage.ROLE],
    )
    passed = []
    for _, r in rejected.iterrows():
        mod = panel if r["role"] == panel.ROLE else triage
        cs = mod.cases(cfg, r["month"])
        answer = audit.parse(r["output"])
        if mod.validate(cfg, cs, r["facts"])(answer):
            continue
        rows = [
            dict(
                month=r["month"],
                role=r["role"],
                runner=r["runner"],
                case_id=v["case_id"],
                call_id=r["call_id"],
                model=v.get("model"),
                arm=v.get("arm"),
                version=v.get("version"),
                kind=v.get("kind"),
                verdict=v.get("verdict"),
                cause=v.get("cause"),
                text=v.get("text"),
                outcome=None,
                score=None,
                scored_ts=None,
            )  # fmt: skip
            for v in mod.verdicts(cs, answer)
        ]
        state.execute(
            "delete from agent_verdicts where month = ? and role = ? and runner = ?",
            [r["month"], r["role"], r["runner"]],
        )
        state.append("agent_verdicts", rows)
        state.execute(
            "update agent_calls set audit = null, cases = ? where call_id = ?", [len(rows), r["call_id"]]
        )
        passed.append(f"{r['month']} {r['role']} {r['runner']}")
    return passed


def panel_case(cfg: dict, month: str) -> dict[str, str]:
    """{model: case text} for the period's retrain candidates, for the n8n approval form. Runs the panel
    now (the learn step calls this before it sends the proposals); empty on any error."""
    try:
        run_role(cfg, month, panel, {})
        v = state.query(
            "select role, runner, model, verdict, text from agent_verdicts where month = ? and role = 'panel'",
            [month],
        )
        use = pick(cfg, panel, v)
    except Exception:  # the proposal goes out without a case rather than not at all
        return {}
    return {r["model"]: panel.case_text(r, r["runner"]) for _, r in use.iterrows()}
