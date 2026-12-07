"""Agent runtime: one language-model call per role and period, audited, retried once, stored with its cost.

A call is a small LangGraph graph: draft -> audit -> (draft again with the auditor's reasons, once) -> end.
Models are names from ops/platform.yaml `llm.models` (LiteLLM, or the Claude CLI until keys are set);
which one a role uses is `agents.roles.<role>.model`. A per-period budget (calls and input tokens) is
checked before a call; a role over budget runs its rule baselines only.

Everything lands in the dataset's state: `agent_calls` (one row per call or rule run: tokens, cost,
seconds, attempts, the auditor's reasons, the guard's flags, the facts and the raw answer) and
`agent_verdicts` (one row per case: verdict, cause, text; outcome and score filled in later).
"""

from __future__ import annotations

import os
import time
import uuid
from collections.abc import Callable
from typing import TypedDict

from tmcyberops.agents import audit
from tmcyberops.paths import REPO
from tmcyberops.platform import llm, state

OVERHEAD_TOKENS = 1000  # input a call costs before its prompt (the Claude CLI adds about 925 cached tokens)
CHARS_PER_TOKEN = 3.5


def estimate(system: str, prompt: str) -> int:
    return OVERHEAD_TOKENS + int((len(system) + len(prompt)) / CHARS_PER_TOKEN)


def model_for(cfg: dict, role: str) -> tuple[str | None, dict | None]:
    """(name, spec) of the role's model, or (None, None) when none is configured or its key is missing."""
    try:
        from dotenv import load_dotenv

        load_dotenv(REPO / ".env")
    except ImportError:
        pass
    conf = ((cfg.get("agents") or {}).get("roles") or {}).get(role) or {}
    name = conf.get("model")
    spec = ((cfg.get("llm") or {}).get("models") or {}).get(name or "")
    if not spec or not os.environ.get(spec.get("key_env", ""), ""):
        return None, None
    if conf.get("effort"):  # reasoning effort: most of a short answer's output tokens are thinking
        spec = spec | {"effort": conf["effort"]}
    return name, spec


class Budget:
    """Calls and input tokens a model has left for a dataset's period (its calls already stored count)."""

    def __init__(self, cfg: dict, month: str, runner: str | None = None):
        b = (cfg.get("agents") or {}).get("budget") or {}
        used = state.query(
            "select count(*) as n, coalesce(sum(input_tokens), 0) as t from agent_calls "
            "where month = ? and input_tokens > 0 and (? is null or runner = ?)",
            [month, runner, runner],
        )
        self.calls = int(b.get("calls", 3)) - (int(used["n"][0]) if len(used) else 0)
        self.tokens = int(b.get("input_tokens", 30000)) - (int(used["t"][0]) if len(used) else 0)

    def allows(self, system: str, prompt: str) -> bool:
        """Room for the call and its one retry."""
        return self.calls > 0 and 2 * estimate(system, prompt) <= self.tokens

    def spend(self, usage: dict) -> None:
        self.calls -= 1
        self.tokens -= int(usage.get("input_tokens", 0))


class Call(TypedDict, total=False):
    spec: dict
    system: str
    prompt: str
    validate: Callable[[dict | None], list[str]]
    text: str
    answer: dict | None
    reasons: list[str]
    first_reasons: list[str]
    attempts: int
    usage: dict


def _draft(s: Call) -> dict:
    prompt = s["prompt"]
    if s.get("reasons"):
        prompt += (
            "\n\nYour previous answer was rejected: " + "; ".join(s["reasons"][:6]) + ". Answer again, "
            "JSON only, numbers copied exactly from the facts."
        )
    used = dict(s.get("usage") or {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0})
    try:
        text, u = llm.complete_with_usage(s["spec"], s["system"], prompt)
    except Exception as e:  # a provider error must not fail the period
        return {"text": "", "attempts": s.get("attempts", 0) + 1, "usage": used,
                "reasons": [f"call failed: {type(e).__name__}: {e}"[:300]], "answer": None}  # fmt: skip
    for k in used:
        used[k] += u.get(k, 0)
    return {"text": text, "attempts": s.get("attempts", 0) + 1, "usage": used}


def _audit(s: Call) -> dict:
    if s.get("reasons") and s["reasons"][0].startswith("call failed") and not s.get("text"):
        return {}
    answer = audit.parse(s["text"])
    reasons = s["validate"](answer)
    if s["attempts"] == 1:  # kept: a retry doubles a call's tokens, so its causes are worth fixing
        return {"answer": answer, "reasons": reasons, "first_reasons": reasons}
    return {"answer": answer, "reasons": reasons}


def _again(s: Call) -> str:
    failed = s.get("reasons") and not s["reasons"][0].startswith("call failed")
    return "draft" if failed and s["attempts"] < 2 else "end"


def run(spec: dict, system: str, prompt: str, validate: Callable[[dict | None], list[str]]) -> Call:
    """Draft, audit, and draft once more if the auditor rejects; the final state of the call."""
    from langgraph.graph import END, START, StateGraph

    g = StateGraph(Call)
    g.add_node("draft", _draft)
    g.add_node("audit", _audit)
    g.add_edge(START, "draft")
    g.add_edge("draft", "audit")
    g.add_conditional_edges("audit", _again, {"draft": "draft", "end": END})
    start = {
        "spec": spec,
        "system": system,
        "prompt": prompt,
        "validate": validate,
        "attempts": 0,
        "reasons": [],
    }
    return g.compile().invoke(start)


def store(
    month: str,
    role: str,
    runner: str,
    verdicts: list[dict],
    *,
    facts: str = "",
    output: str = "",
    usage: dict | None = None,
    seconds: float = 0.0,
    attempts: int = 0,
    reasons: list[str] | None = None,
    flags: list[str] | None = None,
    retry_reasons: list[str] | None = None,
) -> str:
    """Replace the role's stored call and verdicts of this runner and period; return the call id."""
    call_id = uuid.uuid4().hex[:12]
    u = usage or {}
    state.execute(
        "delete from agent_calls where month = ? and role = ? and runner = ?", [month, role, runner]
    )
    state.execute(
        "delete from agent_verdicts where month = ? and role = ? and runner = ?", [month, role, runner]
    )
    state.append(
        "agent_calls",
        [
            dict(
                call_id=call_id,
                ts=state.now(),
                month=month,
                role=role,
                runner=runner,
                cases=len(verdicts),
                input_tokens=int(u.get("input_tokens", 0)),
                output_tokens=int(u.get("output_tokens", 0)),
                cost_usd=float(u.get("cost_usd", 0.0)),
                seconds=round(seconds, 2),
                attempts=attempts,
                retry_reasons="; ".join(retry_reasons or [])[:1000] or None,
                audit="; ".join(reasons or []) or None,
                guard="; ".join(flags or []) or None,
                facts=facts,
                output=output,
            )  # fmt: skip
        ],
    )
    rows = []
    for v in verdicts:
        row = dict(month=month, role=role, runner=runner, case_id=v["case_id"], call_id=call_id,
                   model=v.get("model"), arm=v.get("arm"), version=v.get("version"), kind=v.get("kind"),
                   verdict=v.get("verdict"), cause=v.get("cause"), text=v.get("text"), outcome=None,
                   score=None, scored_ts=None)  # fmt: skip
        rows.append(row)
    state.append("agent_verdicts", rows)
    return call_id


def ask(
    cfg: dict,
    role: str,
    month: str,
    system: str,
    prompt: str,
    validate: Callable[[dict | None], list[str]],
    budget: Budget,
) -> tuple[str | None, Call | None, float, str]:
    """(model name, final call state, seconds, why not asked). The model is asked only if the role has
    one and the budget allows the call."""
    name, spec = model_for(cfg, role)
    if spec is None:
        return None, None, 0.0, "no model configured"
    if not budget.allows(system, prompt):
        return None, None, 0.0, "over budget"
    t0 = time.perf_counter()
    out = run(spec, system, prompt, validate)
    budget.spend(out.get("usage") or {})
    return name, out, time.perf_counter() - t0, ""
