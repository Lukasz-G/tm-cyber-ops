"""Alert triage: for each alert a period raises, the likely cause and an action (escalate, watch, close).

One model call per period covers all of its alerts. Two rule baselines get the same cases at no token
cost: `always-escalate` (today's platform: every alert goes to a person) and `by-arm` (versions that never
learn are escalated, the learning ones watched). All three are scored on the next period: an alert is
confirmed if the alerted version is still below its line there (drift: still above its floor).
"""

from __future__ import annotations

import pandas as pd

from tmcyberops.agents import audit, tools
from tmcyberops.platform import config
from tmcyberops.platform.config import ARM_LABELS, MODEL_LABELS

ROLE = "triage"
KINDS = ("f1", "drift")
CAUSES = {"new_campaign", "model_decay", "noise", "small_period", "label_lag", "data_problem"}
ACTIONS = {"escalate", "watch", "close"}
SYSTEM = (
    "You triage alerts of a malware-detection replay. An f1 alert: a detector version's F1 fell below its "
    "alert line; a drift alert: its attribution set moved past its noise floor. For each alert id give the "
    "likely cause and an action. Causes: new_campaign (many versions fall together, learning ones too), "
    "model_decay (this version falls, others hold), noise (barely past the line), small_period (few "
    "malicious samples), label_lag, data_problem. Actions: escalate (act now), watch (check next {period}), "
    "close (no action). Judge every detector by the same standard. Use only the facts; copy numbers "
    "exactly, add none, never round. Answer with JSON only: "
    '{{"<id>": {{"cause": "...", "action": "...", "why": "at most {words} words"}}}}'
)


def name(model: str, arm: str, v: int | None = None) -> str:
    return f"{MODEL_LABELS[model]} {ARM_LABELS[arm]}" + ("" if v is None else f" v{v}")


def cases(cfg: dict, month: str) -> list[dict]:
    ev = tools.events(month, KINDS)
    now = tools.cells(month)
    out = []
    for i, (_, e) in enumerate(ev.iterrows(), 1):
        row = now[(now["model"] == e["model"]) & (now["arm"] == e["arm"])]
        v = int(row["version"].iloc[0]) if len(row) else 0
        out.append(dict(case_id=f"a{i}", model=e["model"], arm=e["arm"], version=v, kind=e["kind"]))
    return out


def facts(cfg: dict, month: str, cs: list[dict]) -> tuple[str, list[str]]:
    """The period in a few compact lines: every version's F1 now and before with its line, the period's
    size against earlier ones, drift of alerted versions, features new in their top 100."""
    t = cfg["text"]
    period, prev = t["period"], config.previous_period(month)
    now, before = tools.cells(month), tools.cells(prev)
    rows, mal = tools.size(month)
    earlier = tools.sizes(month)
    lines = [
        f"{t['label']}, {period} {month}. Alert line: F1 at the held-out cut-off "
        f"{cfg['alerts']['f1_drop_points']} points below the version's held-out F1.",
        f"{period.capitalize()} size: {rows} {t['items']}, {mal} malicious"
        + (
            f"; earlier {period}s {earlier['rows'].min()} to {earlier['rows'].max()} {t['items']}, "
            f"{earlier['malware'].min()} to {earlier['malware'].max()} malicious."
            if len(earlier)
            else f"; first {period} of the replay."
        ),
        f"F1 now / previous {period} / line, every version (* = alert now):",
    ]
    alerted = {(c["model"], c["arm"]) for c in cs}
    below_now = below_prev = 0
    for _, r in now.iterrows():
        m, a, v = r["model"], r["arm"], int(r["version"])
        ln = tools.line(cfg, m, a, v)
        p = before[(before["model"] == m) & (before["arm"] == a)]
        f_prev = f"{p['f1'].iloc[0]:.1f}" if len(p) else "none"
        below_now += r["f1"] < ln
        if len(p):
            below_prev += p["f1"].iloc[0] < tools.line(cfg, m, a, int(p["version"].iloc[0]))
        star = " *" if (m, a) in alerted else ""
        lines.append(f"{name(m, a, v)}: {r['f1']:.1f} / {f_prev} / {ln:.1f}{star}")
    lines.append(f"Below their line: {below_now} of {len(now)} now, {below_prev} of {len(before)} before.")
    flags = []
    for c in cs:
        d = tools.drift(month, c["model"], c["arm"])
        if c["kind"] == "drift" and d:
            p = tools.drift(prev, c["model"], c["arm"])
            before_text = f", previous {period} {p['distance']:.3f}" if p else ""
            lines.append(
                f"{name(c['model'], c['arm'])} drift distance {d['distance']:.3f}{before_text}, "
                f"floor {d['floor_p95']:.3f}."
            )
    for m, a in sorted(alerted):
        words, f = tools.features(month, m, a, "entered", 3)
        flags += f
        if words:
            lines.append(f"New in the top 100 of {name(m, a)}: {'; '.join(words)}.")
    lines.append(
        "Alerts: " + "; ".join(f"{c['case_id']} {name(c['model'], c['arm'])} {c['kind']}" for c in cs)
    )
    return "\n".join(lines), flags


def system(cfg: dict) -> str:
    return SYSTEM.format(period=cfg["text"]["period"], words=words(cfg))


def words(cfg: dict) -> int:
    return int(cfg["agents"]["roles"][ROLE].get("words", 20))


def validate(cfg: dict, cs: list[dict], fact_text: str):
    ids = [c["case_id"] for c in cs]
    return lambda answer: audit.check(
        answer, ids, {"cause": CAUSES, "action": ACTIONS}, ["why"], words(cfg), fact_text
    )


def verdicts(cs: list[dict], answer: dict) -> list[dict]:
    return [
        c
        | dict(
            verdict=answer[c["case_id"]]["action"],
            cause=answer[c["case_id"]]["cause"],
            text=answer[c["case_id"]]["why"],
        )  # fmt: skip
        for c in cs
    ]


def always_escalate(cfg: dict, month: str, c: dict) -> dict:
    return dict(verdict="escalate", cause=None, text="every alert goes to a person")


def by_arm(cfg: dict, month: str, c: dict) -> dict:
    learns = c["arm"] == "incremental"
    return dict(
        verdict="watch" if learns else "escalate",
        cause=None,
        text="learns every period" if learns else "does not learn by itself",
    )


RULES = {"always-escalate": always_escalate, "by-arm": by_arm}


def outcome(cfg: dict, v: pd.Series, nxt: str, f1_of) -> tuple[str, float] | None:
    """(outcome, score) of one verdict, judged on the next period `nxt`."""
    if v["kind"] == "drift":
        d = tools.drift(nxt, v["model"], v["arm"])
        if not d or d.get("above") is None:
            return None
        persisted = bool(d["above"])
        text = f"drift {d['distance']:.3f} vs floor {d['floor_p95']:.3f} in {nxt}"
    else:
        # the alerted version (the learning arm moves on by design: its version in use)
        ver = None if v["arm"] == "incremental" else int(v["version"])
        got = f1_of(v["model"], v["arm"], ver, nxt)
        if got is None:
            return None
        f1, used = got
        ln = tools.line(cfg, v["model"], v["arm"], used)
        persisted = f1 < ln
        text = f"F1 {f1:.1f} vs line {ln:.1f} in {nxt}"
    right = (v["verdict"] == "escalate") == persisted
    return ("persisted: " if persisted else "cleared: ") + text, float(right)
