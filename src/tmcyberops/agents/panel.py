"""Retrain panel: the case for and against each retrain candidate of a period, and a recommendation.

One model call per period weighs all of its candidates (the case for, the case against, approve or
reject); the case goes into the n8n approval form, and the person (or the timeout) still decides. Rule
baselines at no token cost: `always-approve` (what the timeout does today) and `held-out` (approve when the
candidate's held-out F1 is at least the F1 of the version in use in the period it was proposed). All are
scored on the next period: was the candidate's F1 at least that of the version it would replace?
"""

from __future__ import annotations

import pandas as pd

from tmcyberops.agents import audit, tools
from tmcyberops.platform import state
from tmcyberops.platform.config import MODEL_LABELS

ROLE = "panel"
RECOMMEND = {"approve", "reject"}
SYSTEM = (
    "You weigh retrain candidates of a malware-detection replay for the person who approves them. A "
    "candidate is trained from scratch on recent labelled {period}s and replaces the retrain version in "
    "use. For each candidate id give the strongest case for it, the strongest case against it, and a "
    "recommendation. Judge every detector by the same standard. Use only the facts; copy numbers exactly, "
    "add none, never round. Answer with JSON only: "
    '{{"<id>": {{"for": "at most {words} words", "against": "at most {words} words", '
    '"recommend": "approve|reject"}}}}'
)


def cases(cfg: dict, month: str) -> list[dict]:
    ev = tools.events(month, ("retrain proposed",))
    now = tools.cells(month)
    out = []
    for i, (_, e) in enumerate(ev.iterrows(), 1):
        cand = state.query(
            "select version from models where model = ? and arm = 'retrain' and proposed_month = ? "
            "order by version desc limit 1",
            [e["model"], month],
        )
        if not len(cand):
            continue
        row = now[(now["model"] == e["model"]) & (now["arm"] == "retrain")]
        out.append(
            dict(
                case_id=f"c{i}",
                model=e["model"],
                arm="retrain",
                version=int(cand["version"][0]),
                kind="candidate",
                in_use=int(row["version"].iloc[0]) if len(row) else 0,
            )  # fmt: skip
        )
    return out


def facts(cfg: dict, month: str, cs: list[dict]) -> tuple[str, list[str]]:
    t = cfg["text"]
    period = t["period"]
    rows, mal = tools.size(month)
    lines = [
        f"{t['label']}, {period} {month} ({rows} {t['items']}, {mal} malicious). A candidate replaces the "
        "retrain version in use once approved, or by itself after the approval timeout."
    ]
    for c in cs:
        m = c["model"]
        cand, cur = tools.version(m, "retrain", c["version"]), tools.version(m, "retrain", c["in_use"])
        lines.append(
            f"{c['case_id']} {MODEL_LABELS[m]}: candidate v{c['version']} trained on {cand['trained_on']}, "
            f"{int(cand['rows'])} rows, held-out F1 {cand['heldout_f1_cutoff']:.1f}. In use: v{c['in_use']} "
            f"trained on {cur['trained_on']}, held-out F1 {cur['heldout_f1_cutoff']:.1f}, alert line "
            f"{tools.line(cfg, m, 'retrain', c['in_use']):.1f}."
        )
        h = {a: tools.history(m, a, month, 3) for a in ("retrain", "frozen", "incremental")}
        months = ", ".join(h["retrain"]["month"])
        series = "; ".join(_series(h[a], a, c["in_use"]) for a in h if len(h[a]))
        lines.append(f"   F1 in {months}: {series}.")
    return "\n".join(lines), []


def _series(h: pd.DataFrame, arm: str, in_use: int) -> str:
    """One arm's F1 over the last periods. The retrain arm is labelled by the version in use, so that it is
    not read as the candidate; a value from an earlier version carries that version."""
    if arm != "retrain":
        return f"{arm} {', '.join(f'{x:.1f}' for x in h['f1'])}"
    pairs = zip(h["f1"], h["version"], strict=True)
    vals = [f"{x:.1f}" + ("" if int(v) == in_use else f" (v{int(v)})") for x, v in pairs]
    return f"in use v{in_use} {', '.join(vals)}"


def words(cfg: dict) -> int:
    return int(cfg["agents"]["roles"][ROLE].get("words", 20))


def system(cfg: dict) -> str:
    return SYSTEM.format(period=cfg["text"]["period"], words=words(cfg))


def validate(cfg: dict, cs: list[dict], fact_text: str):
    ids = [c["case_id"] for c in cs]
    return lambda answer: audit.check(
        answer, ids, {"recommend": RECOMMEND}, ["for", "against"], words(cfg), fact_text
    )


def verdicts(cs: list[dict], answer: dict) -> list[dict]:
    out = []
    for c in cs:
        a = answer[c["case_id"]]
        out.append(
            c | dict(verdict=a["recommend"], cause=None, text=f"For: {a['for']} Against: {a['against']}")
        )
    return out


def always_approve(cfg: dict, month: str, c: dict) -> dict:
    return dict(verdict="approve", cause=None, text="the timeout approves")


def held_out(cfg: dict, month: str, c: dict) -> dict:
    cand = tools.version(c["model"], "retrain", c["version"])["heldout_f1_cutoff"]
    now = tools.cells(month)
    cur = now[(now["model"] == c["model"]) & (now["arm"] == "retrain")]["f1"].iloc[0]
    ok = cand >= cur
    return dict(verdict="approve" if ok else "reject", cause=None,
                text=f"candidate held-out {cand:.1f} vs in use {cur:.1f} this period")  # fmt: skip


# The first rule speaks for the panel when no model is configured: held-out, whose case carries numbers
# (on both finished replays it was right as often as always-approve).
RULES = {"held-out": held_out, "always-approve": always_approve}


def case_text(v: dict, runner: str) -> str:
    """The panel's case as it goes into the n8n approval form."""
    return f"Panel ({runner}): {v['verdict']}. {v['text']}"


def outcome(cfg: dict, v: pd.Series, nxt: str, f1_of) -> tuple[str, float] | None:
    cand = f1_of(v["model"], "retrain", int(v["version"]), nxt)
    cur = f1_of(v["model"], "retrain", _in_use(v), nxt)
    if cand is None or cur is None:
        return None
    better = cand[0] >= cur[0]
    right = (v["verdict"] == "approve") == better
    return f"candidate {cand[0]:.1f} vs in use {cur[0]:.1f} in {nxt}", float(right)


def _in_use(v: pd.Series) -> int:
    """The version in use when the candidate was proposed (the arm's version in that period's metrics)."""
    df = state.query(
        "select version from metrics where month = ? and model = ? and arm = 'retrain' and rule = 'held-out'",
        [v["month"], v["model"]],
    )
    return int(df["version"][0]) if len(df) else 0
