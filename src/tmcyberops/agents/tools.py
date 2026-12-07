"""Read-only views of a dataset's replay state: what agents (and the MCP server) may look at.

Every function reads the dataset in use (config.use) and nothing after the period it is asked about, so an
agent at period t knows what the platform knew at the end of t. Feature names pass the injection guard.
"""

from __future__ import annotations

import pandas as pd

from tmcyberops.agents import guard
from tmcyberops.platform import config, data, state


def before(month: str) -> list[str]:
    """Finished periods up to and including `month`, in order."""
    done = sorted(state.done_months() | {month}, key=config.period_index)
    return [p for p in done if config.period_index(p) <= config.period_index(month)]


def cells(month: str) -> pd.DataFrame:
    """Every version's numbers at the held-out cut-off: model, arm, version, f1, precision, recall, rows, malware."""
    return state.query(
        "select model, arm, version, f1, precision, recall, rows, malware, flagged_pct from metrics "
        "where month = ? and rule = 'held-out' order by model, arm",
        [month],
    )


def history(model: str, arm: str, month: str, n: int) -> pd.DataFrame:
    """The last n periods up to `month` of one arm: month, version, f1."""
    df = state.query(
        "select month, version, f1 from metrics where model = ? and arm = ? and rule = 'held-out'",
        [model, arm],
    )
    if not len(df):
        return df
    df = df[df["month"].map(config.period_index) <= config.period_index(month)]
    return df.sort_values("month", key=lambda s: s.map(config.period_index)).tail(n).reset_index(drop=True)


def size(month: str) -> tuple[int, int]:
    """(rows, malicious rows) of a period."""
    df = state.query("select rows, malware from metrics where month = ? limit 1", [month])
    return (int(df["rows"][0]), int(df["malware"][0])) if len(df) else (0, 0)


def sizes(month: str) -> pd.DataFrame:
    """rows and malware of every period before `month`."""
    df = state.query("select distinct month, rows, malware from metrics")
    return df[df["month"].map(config.period_index) < config.period_index(month)]


def version(model: str, arm: str, v: int) -> dict:
    df = state.query(
        "select version, trained_on, rows, cutoff, heldout_f1_cutoff, status, proposed_month from models "
        "where model = ? and arm = ? and version = ?",
        [model, arm, int(v)],
    )
    return df.iloc[0].to_dict() if len(df) else {}


def line(cfg: dict, model: str, arm: str, v: int) -> float:
    """The F1 alert line of a version: its held-out F1 minus `alerts.f1_drop_points`."""
    return float(version(model, arm, v)["heldout_f1_cutoff"]) - float(cfg["alerts"]["f1_drop_points"])


def events(month: str, kinds: tuple[str, ...] | None = None) -> pd.DataFrame:
    df = state.query(
        "select ts, model, arm, kind, message, delivery from events where month = ? order by ts", [month]
    )
    return df[df["kind"].isin(kinds)].reset_index(drop=True) if kinds and len(df) else df


def drift(month: str, model: str, arm: str) -> dict:
    df = state.query(
        "select distance, floor_p95, above from drift where month = ? and model = ? and arm = ? "
        "and versus = 'reference'",
        [month, model, arm],
    )
    return df.iloc[0].to_dict() if len(df) else {}


def features(
    month: str, model: str, arm: str, kind: str = "entered", n: int = 3
) -> tuple[list[str], list[str]]:
    """The first n features of a kind (top, entered, left) as guarded words, and the guard's flags."""
    df = state.query(
        "select feature from features where month = ? and model = ? and arm = ? and kind = ? "
        "order by position limit ?",
        [month, model, arm, kind, n],
    )
    labels = {}
    for i, f in enumerate(df["feature"] if len(df) else []):
        category, words = data.get().label(f)
        labels[f"{model}/{arm}/{kind}{i + 1}"] = f"{words} ({category.lower()})"
    clean, flags = guard.screen(labels)
    return list(clean.values()), flags
