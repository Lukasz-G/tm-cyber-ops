"""Streamlit dashboard of the replays, one dataset at a time (the picker at the top).

Overview: status, a decision if one is waiting, the whole replay as a heatmap, detection, learning
gain and drift per model (one line per learning arm), and the events on a timeline. Period report: the
month or quarter in brief (by language models when configured) and what the model looks at. Agents:
their record next to the rule baselines (right share, tokens, cost) and their verdicts of the period.
Started by `tmco-up`; refreshes itself.

Playback, for recordings: http://localhost:8501/?playback=2 shows the finished periods again from the
first one, one more every 2 seconds; `&dataset=datadog` picks the dataset. Nothing is recomputed; the
stored results are revealed in order. `?dataset=datadog&period=2026Q1` opens a period.
"""

from __future__ import annotations

import html
import re
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from tmcyberops.platform import config, data, state
from tmcyberops.platform.config import MODEL_LABELS

PLANNED = {
    "bodmas": "BODMAS · Windows programs",
    "anoshift": "AnoShift · network traffic",
    "phreshphish": "PhreshPhish · web pages",
    "beth": "BETH · host events",
}
DATASETS = {name: config.load(name)["text"]["label"] for name in config.datasets()} | PLANNED


def use_dataset(name: str) -> None:
    """Point every helper below at one dataset: its config, periods and wording."""
    global CFG, MONTHS, MODELS, ARMS, TEXT, ARM_TEXT, ARM_SHORT, QUARTERS
    config.select(name)
    CFG = config.load(name)
    MONTHS = config.periods(CFG)
    MODELS, ARMS, TEXT = CFG["models"], CFG["arms"], CFG["text"]
    QUARTERS = config.is_quarter(MONTHS[0])
    p = TEXT["period"]
    ARM_TEXT = {
        "frozen": f"Frozen ({TEXT['pool_short']})",
        "retrain": "Retrained on approval",
        "incremental": f"Learns every {p}",
    }
    ARM_SHORT = {"frozen": "frozen", "retrain": "retrained", "incremental": f"learning every {p}"}


def feature_label(feature: str) -> tuple[str, str]:
    return data.get(CFG["dataset"]).label(feature)


def has_floor(drift: pd.DataFrame) -> bool:
    """The dataset's drift has a noise floor (APIGraph); without one (Datadog) the distance has no alarm."""
    return bool(len(drift)) and bool(drift["floor_p95"].notna().any())


use_dataset(config.datasets()[0])
ARM_BUTTON = {"frozen": "Frozen", "retrain": "Retrained", "incremental": "Learning"}
# Categorical slots 1-3 of the validated reference palette; an arm keeps its colour everywhere.
ARM_COLORS = {
    "light": {"frozen": "#2a78d6", "retrain": "#eb6834", "incremental": "#1baf7a"},
    "dark": {"frozen": "#3987e5", "retrain": "#d95926", "incremental": "#199e70"},
}
# Sequential blue ramp of the same palette; on the dark surface low values recede into the background.
RAMP = ["#0d366b", "#104281", "#184f95", "#1c5cab", "#256abf", "#2a78d6", "#3987e5", "#5598e7", "#6da7ec",
        "#86b6ef", "#9ec5f4", "#b7d3f6", "#cde2fb"]  # fmt: skip
STATUS = {"warning": "#fab219", "serious": "#ec835a", "good": "#0ca30c"}
MUTED = {"light": "#52514e", "dark": "#9aa7bd"}
GRID = {"light": "rgba(11,11,11,0.07)", "dark": "rgba(154,167,189,0.13)"}
CSS = """<style>
.legend {display:flex; gap:1.6rem; flex-wrap:wrap; margin:0.2rem 0 0.4rem 0; font-size:0.92rem}
.legend span.sw {display:inline-block; width:22px; height:0; border-top:3px solid; border-radius:2px;
                 vertical-align:middle; margin-right:0.45rem}
.feed p {margin:0.15rem 0}
.feed h6 {margin:0.9rem 0 0.2rem 0; font-size:0.95rem}
.muted {opacity:0.7}
.tile {padding:0.7rem 0.9rem; border-radius:10px; background:rgba(127,156,199,0.10)}
.tile .t {font-size:0.82rem; opacity:0.75}
.tile .v {font-size:1.8rem; font-weight:600; line-height:1.25}
.tile .s {font-size:0.82rem; opacity:0.75}
</style>"""

st.set_page_config(page_title="Replay monitor", layout="wide", initial_sidebar_state="collapsed")
st.markdown(CSS, unsafe_allow_html=True)
try:
    PLAY = max(0.1, float(st.query_params.get("playback", "0"))) if st.query_params.get("playback") else 0.0
except ValueError:
    PLAY = 0.0
if PLAY:  # the "running" indicator would blink on every playback step
    st.markdown('<style>[data-testid="stStatusWidget"]{visibility:hidden}</style>', unsafe_allow_html=True)


# ---------------------------------------------------------------- small helpers


def theme() -> str:
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


def month_name(m: str, short: bool = False) -> str:
    """A period in words: "May 2013" or "Q3 2023"."""
    return config.period_name(m, short)


def ts(m) -> pd.Series | pd.Timestamp:
    """The first day of a period (or of each period in a Series), for the time axes."""
    if isinstance(m, pd.Series):
        return pd.to_datetime(m.map(config.period_start))
    return pd.Timestamp(config.period_start(m))


def name(model: str) -> str:
    """Model name inside a sentence."""
    return "logistic regression" if model == "logreg" else MODEL_LABELS[model]


def and_list(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def period_text(trained_on: str) -> str:
    """'2012 pool + 2013-01..2013-02' -> '2012 + Jan 2013 to Feb 2013'; quarters as 'Q3 2023'."""
    out = trained_on.replace(TEXT["pool"], TEXT["pool_short"])
    for a, b in re.findall(r"(\d{4}(?:-\d{2}|Q\d))\.\.(\d{4}(?:-\d{2}|Q\d))", out):
        out = out.replace(f"{a}..{b}", f"{month_name(a, True)} to {month_name(b, True)}")
    return out


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def tile(col, title: str, value: str, sub: str = "") -> None:
    col.markdown(
        f'<div class="tile"><div class="t">{title}</div><div class="v">{value}</div>'
        f'<div class="s">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def legend(pal: dict) -> None:
    items = "".join(
        f'<span><span class="sw" style="border-color:{pal[a]}"></span>{ARM_TEXT[a]}</span>' for a in ARMS
    )
    st.markdown(f'<div class="legend">{items}</div>', unsafe_allow_html=True)


def show(fig: go.Figure, key: str | None = None) -> None:
    """A stable key lets a redraw update the chart in place instead of re-creating it."""
    st.plotly_chart(fig, config={"displayModeBar": False}, width="stretch", theme="streamlit", key=key)


def base_layout(fig: go.Figure, height: int, t: str) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=4, r=4, t=28, b=4),
        hovermode="x unified",
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_yaxes(gridcolor=GRID[t], zeroline=False)
    return fig


def axis_end(last: str) -> int:
    """The x axis grows with the replay (at least a year, three months beyond the last finished one);
    in playback it spans the whole replay, so the lines grow from left to right."""
    return len(MONTHS) - 1 if PLAY else min(len(MONTHS) - 1, max(MONTHS.index(last) + 3, 11))


def x_axis(fig: go.Figure, last: str) -> None:
    end = axis_end(last)
    if QUARTERS:  # one tick per quarter, named as such
        shown = MONTHS[: end + 1]
        fig.update_xaxes(
            range=[ts(MONTHS[0]) - pd.Timedelta(days=20), ts(MONTHS[end]) + pd.Timedelta(days=20)],
            tickvals=[ts(p) for p in shown],
            ticktext=[month_name(p, True) for p in shown],
            tickangle=-45,
            showgrid=False,
        )
        return
    short = end < 24
    fig.update_xaxes(
        range=[ts(MONTHS[0]), ts(MONTHS[end])],
        dtick="M3" if short else "M12",
        tickformat="%b %Y" if short else "%Y",
        showgrid=False,
    )


# ---------------------------------------------------------------- charts


def arm_rows(df: pd.DataFrame, model: str, arm: str) -> pd.DataFrame:
    """The rows of one line. The retrained arm equals the frozen one until a retrained model is in use,
    so its line starts there, joined to the frozen line in the month before."""
    g = df[(df["model"] == model) & (df["arm"] == arm)].sort_values("month")
    if arm != "retrain":
        return g
    newer = g[g["version"] > 0]
    if not len(newer):
        return g.iloc[0:0]
    first = newer["month"].iloc[0]
    i = MONTHS.index(first)
    before = (
        df[(df["model"] == model) & (df["arm"] == "frozen") & (df["month"] == MONTHS[i - 1])] if i else None
    )
    return pd.concat([before, g[g["month"] >= first]]) if before is not None else g[g["month"] >= first]


def model_panels() -> go.Figure:
    return make_subplots(
        rows=1,
        cols=len(MODELS),
        shared_yaxes=True,
        horizontal_spacing=0.035,
        subplot_titles=[MODEL_LABELS[m] for m in MODELS],
    )


def lines_chart(
    df, col, pal, t, y_title, hover, sel, last, y_range=None, line_at=None, line_text="", marks=None
):
    """One panel per model, one line per arm, shared y axis."""
    fig = model_panels()
    for c, model in enumerate(MODELS, 1):
        for arm in sorted(ARMS, key=lambda a: a == "frozen"):  # frozen drawn last, on top
            g = arm_rows(df, model, arm)
            fig.add_trace(
                go.Scatter(
                    x=ts(g["month"]),
                    y=g[col],
                    mode="lines",
                    line=dict(color=pal[arm], width=2.2),
                    hovertemplate=f"{ARM_TEXT[arm]}: %{{y:{hover}}}<extra></extra>",
                ),
                row=1,
                col=c,
            )
        if marks is not None and len(marks[marks["model"] == model]):
            g = marks[marks["model"] == model]
            fig.add_trace(
                go.Scatter(
                    x=ts(g["month"]),
                    y=g[col],
                    mode="markers",
                    marker=dict(
                        symbol="diamond", size=12, color=pal["retrain"], line=dict(width=2, color="white")
                    ),
                    hovertemplate="retrained model in use<extra></extra>",
                ),
                row=1,
                col=c,
            )
        if line_at is not None:
            fig.add_hline(y=line_at, line=dict(color=MUTED[t], width=1), row=1, col=c)
        fig.add_vline(x=ts(sel), line=dict(color=MUTED[t], width=1, dash="dot"), row=1, col=c)
    if line_at is not None and line_text:
        n = len(MODELS)
        fig.add_annotation(
            x=ts(MONTHS[axis_end(last)]),
            y=line_at,
            xref=f"x{n}",
            yref=f"y{n}",
            text=line_text,
            showarrow=False,
            xanchor="right",
            yanchor="bottom",
            font=dict(size=11, color=MUTED[t]),
        )
    base_layout(fig, 270, t)
    x_axis(fig, last)
    fig.update_yaxes(range=y_range)
    fig.update_yaxes(title_text=y_title, row=1, col=1)
    return fig


def gain_chart(metrics: pd.DataFrame, pal: dict, t: str, sel: str, last: str) -> go.Figure:
    """F1 of each learning arm minus F1 of the frozen model, month by month, as shaded areas."""
    fig = model_panels()
    for c, model in enumerate(MODELS, 1):
        frozen = metrics[(metrics["model"] == model) & (metrics["arm"] == "frozen")].set_index("month")["f1"]
        for arm in [a for a in ARMS if a != "frozen"]:
            g = arm_rows(metrics, model, arm).set_index("month")
            if not len(g):
                continue
            gain = (g["f1"] - frozen.reindex(g.index)).fillna(0.0)
            fig.add_trace(
                go.Scatter(
                    x=ts(pd.Series(gain.index)),
                    y=gain.values,
                    mode="lines",
                    fill="tozeroy",
                    line=dict(color=pal[arm], width=1.8),
                    fillcolor=rgba(pal[arm], 0.22),
                    hovertemplate=f"{ARM_TEXT[arm]}: %{{y:+.1f}} F1<extra></extra>",
                ),
                row=1,
                col=c,
            )
        fig.add_hline(y=0, line=dict(color=MUTED[t], width=1), row=1, col=c)
        fig.add_vline(x=ts(sel), line=dict(color=MUTED[t], width=1, dash="dot"), row=1, col=c)
    base_layout(fig, 230, t)
    x_axis(fig, last)
    fig.update_yaxes(title_text="F1 vs frozen", row=1, col=1)
    return fig


def heatmap(metrics: pd.DataFrame, t: str) -> go.Figure:
    """Every version x every month of the replay; empty cells are months still to come."""
    rows = [(m, a) for m in MODELS for a in ARMS]
    labels = [f"{MODEL_LABELS[m]} · {ARM_BUTTON[a].lower()}" for m, a in rows]
    z = np.full((len(rows), len(MONTHS)), np.nan)
    piv = metrics.pivot_table(index=["model", "arm"], columns="month", values="f1")
    for i, key in enumerate(rows):
        if key in piv.index:
            for m, v in piv.loc[key].items():
                z[i, MONTHS.index(m)] = v
    ramp = RAMP if t == "dark" else RAMP[::-1]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=[ts(m) for m in MONTHS],
            y=labels,
            colorscale=[[i / (len(ramp) - 1), c] for i, c in enumerate(ramp)],
            zmin=50,
            zmax=100,
            xgap=1,
            ygap=3,
            customdata=[[month_name(m, True) for m in MONTHS]] * len(rows),
            hovertemplate="%{y}<br>%{customdata}: F1 %{z:.1f}<extra></extra>",
            colorbar=dict(title=dict(text="F1", side="top"), thickness=10, len=0.9, outlinewidth=0),
        )
    )
    fig.update_layout(
        height=300,
        margin=dict(l=4, r=4, t=8, b=4),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_yaxes(autorange="reversed", showgrid=False)
    if QUARTERS:
        fig.update_xaxes(tickvals=[ts(m) for m in MONTHS], ticktext=[month_name(m, True) for m in MONTHS],
                         tickangle=-45, showgrid=False)  # fmt: skip
    else:
        fig.update_xaxes(dtick="M12", tickformat="%Y", showgrid=False)
    return fig


EVENT_STYLE = {
    "drift": ("triangle-up", "warning", "drift alert"),
    "f1": ("triangle-down", "serious", "detection alert"),
    "retrain proposed": ("diamond-open", "retrain", "retrain proposed"),
    "retrain promoted": ("diamond", "retrain", "retrained model in use"),
    "retrain rejected": ("x-thin-open", "muted", "rejected"),
    "drift cleared": ("circle-open", "muted", "alert cleared"),
    "f1 cleared": ("circle-open", "muted", "alert cleared"),
}


def timeline(events: pd.DataFrame, pal: dict, t: str, last: str) -> go.Figure:
    fig = go.Figure()
    color = {
        "warning": STATUS["warning"],
        "serious": STATUS["serious"],
        "retrain": pal["retrain"],
        "muted": MUTED[t],
    }
    shown = set()
    for kind, (symbol, col, text) in EVENT_STYLE.items():
        e = events[events["kind"] == kind]
        if not len(e):
            continue
        fig.add_trace(
            go.Scatter(
                x=ts(e["month"]),
                y=[MODELS.index(m) for m in e["model"]],
                mode="markers",
                name=text,
                showlegend=text not in shown,
                legendgroup=text,
                marker=dict(symbol=symbol, size=13, color=color[col], line=dict(width=1.5, color=color[col])),
                customdata=np.stack([e["arm"].map(ARM_SHORT), e["model"].map(MODEL_LABELS)], axis=-1),
                hovertemplate=f"{text} · %{{customdata[1]}}, %{{customdata[0]}}<extra></extra>",
            )
        )
        shown.add(text)
    fig.update_layout(
        height=250 if QUARTERS else 210,  # quarter names are angled and need room above the legend
        margin=dict(l=4, r=4, t=8, b=4),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="top", y=-0.5 if QUARTERS else -0.25, x=0),
        hovermode="closest",
    )
    rows = len(MODELS)
    fig.update_yaxes(
        tickvals=list(range(rows)),
        ticktext=[MODEL_LABELS[m] for m in MODELS],
        range=[rows - 0.5, -0.5],
        gridcolor=GRID[t],
        zeroline=False,
    )
    x_axis(fig, last)
    return fig


def slope_chart(f: pd.DataFrame, pal: dict, t: str, sel: str, arm: str) -> go.Figure:
    """Rank in the training data against rank this month, for the features that moved most."""
    fig = go.Figure()
    up = f[f["kind"] == "entered"].head(4)
    down = f[f["kind"] == "left"].head(4)
    x = ["training data", month_name(sel, True)]
    for rows, colr, width in ((down, MUTED[t], 1.5), (up, pal[arm], 2.5)):
        for _, r in rows.iterrows():
            _, text = feature_label(r["feature"])
            short = text if len(text) <= 26 else text[:25].rstrip() + "…"
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=[r["reference_rank"], r["rank"]],
                    mode="lines+markers+text",
                    line=dict(color=colr, width=width),
                    marker=dict(size=8, color=colr),
                    text=["", html.escape(short)],
                    textposition="middle right",
                    textfont=dict(size=11),
                    cliponaxis=False,
                    hovertemplate=f"{html.escape(text)}: rank %{{y}}<extra></extra>",
                )
            )
    fig.update_layout(
        height=300,
        margin=dict(l=4, r=175, t=8, b=4),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    ticks = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
    fig.update_yaxes(
        type="log",
        autorange="reversed",
        tickvals=ticks,
        ticktext=[str(v) for v in ticks],
        title_text="rank (1 = most weight)",
        gridcolor=GRID[t],
    )
    fig.update_xaxes(showgrid=False)
    return fig


# ---------------------------------------------------------------- text


def brief(month: str, metrics: pd.DataFrame, drift: pd.DataFrame) -> list[str]:
    """The month in a few sentences, from the numbers (used when no language model is configured)."""
    m = metrics[metrics["month"] == month]
    if not len(m):
        return []
    best = m.loc[m["f1"].idxmax()]
    out = [f"**Best detection:** {name(best['model'])}, {ARM_SHORT[best['arm']]} (F1 {best['f1']:.1f})."]
    gains = []
    for model in MODELS:
        g = m[m["model"] == model].set_index("arm")["f1"]
        if "frozen" in g and len(g) > 1:
            other = g.drop("frozen")
            gains.append((other.max() - g["frozen"], model, other.idxmax(), other.max(), g["frozen"]))
    if gains:
        d, model, arm, val, base = max(gains)
        if d >= 1:
            out.append(
                f"**Learning helps most for {name(model)}:** {ARM_SHORT[arm]} {val:.1f}, frozen {base:.1f}."
            )
        else:
            out.append(
                "**Learning makes little difference so far:** every arm is within 1 F1 point of frozen."
            )
    d = drift[(drift["month"] == month) & (drift["arm"] == "frozen")]
    if len(d) and not has_floor(d):
        out.append("**Drift:** shown as a distance only; this dataset has no noise floor, so no drift alarm.")
    elif len(d):
        above = [name(x) for x in d[d["above"]]["model"]]
        below = [name(x) for x in d[~d["above"]]["model"]]
        if above:
            verb = "is" if len(above) == 1 else "are"
            tail = f"; {and_list(below)} {'is' if len(below) == 1 else 'are'} not" if below else ""
            out.append(f"**Drift:** the frozen {and_list(above)} {verb} above the noise floor{tail}.")
        else:
            out.append("**Drift:** no frozen model is above its noise floor.")
    return out


def event_sentence(r: pd.Series) -> tuple[str, str]:
    """(icon, sentence) for one event."""
    model = MODEL_LABELS.get(r["model"], r["model"])
    arm, msg, kind = ARM_SHORT.get(r["arm"], r["arm"]), r["message"], r["kind"]
    v = re.search(r"\bv(\d+)\b", msg)
    ver = f" v{v.group(1)}" if v else ""
    if kind == "drift":
        n = CFG["alerts"]["reference_drift_periods"]
        return (
            "⚠️",
            f"{model} ({arm}) drifts: its features moved beyond the noise floor {n} {TEXT['period']}s running.",
        )
    if kind == "drift cleared":
        return "↩️", f"{model} ({arm}) is back within its noise floor."
    if kind == "f1":
        f = re.search(r"F1 (\d+\.\d)", msg)
        return "⚠️", f"{model} ({arm}) detection fell to F1 {f.group(1) if f else '?'}, below its alert line."
    if kind == "f1 cleared":
        return "↩️", f"{model} ({arm}) detection recovered."
    if kind == "retrain proposed":
        t = re.search(r"trained on (.+?) \(", msg)
        period = period_text(t.group(1)) if t else f"recent {TEXT['period']}s"
        return "⏳", f"New {model} model{ver}, trained on {period}, waits for approval."
    if kind == "retrain promoted":
        how = "approved in n8n" if "n8n" in msg else "approved automatically after the timeout"
        return "✅", f"The retrained {model}{ver} is now in use ({how})."
    if kind == "retrain rejected":
        return "✖️", f"{model}{ver} was rejected; the current model stays."
    return "•", msg


def feature_block(f: pd.DataFrame) -> str:
    def items(kind: str, n: int, ranks: bool) -> str:
        out = []
        for _, r in f[f["kind"] == kind].head(n).iterrows():
            cat, text = feature_label(r["feature"])
            rk = f" <span class='muted'>· rank {r['reference_rank']} → {r['rank']}</span>" if ranks else ""
            raw = html.escape(r["feature"], quote=True)
            out.append(
                f"<p title='{raw}'><b>{html.escape(text)}</b> <span class='muted'>· {cat}</span>{rk}</p>"
            )
        return "".join(out) or "<p class='muted'>none</p>"

    return (
        "<div class='feed'>"
        f"<h6>Carry most of the malware score now</h6>{items('top', 5, False)}"
        f"<h6>Gained weight since the training data</h6>{items('entered', 4, True)}"
        f"<h6>Lost weight</h6>{items('left', 4, True)}"
        "</div>"
    )


# ---------------------------------------------------------------- page


def decision_cards(models: pd.DataFrame, events: pd.DataFrame) -> None:
    for _, r in models[models["status"] == "pending"].iterrows():
        ev = events[(events["kind"] == "retrain proposed") & (events["model"] == r["model"])]
        link = ev["link"].iloc[0] if len(ev) else None
        with st.container(border=True):
            a, b = st.columns([5, 1], vertical_alignment="center")
            a.markdown(
                f"⏳ **Decision needed.** A new {name(r['model'])} model is ready, trained on "
                f"{period_text(r['trained_on'])} (F1 {r['heldout_f1_cutoff']:.1f} on its held-out {TEXT['items']}). It replaces "
                f"the retrained {name(r['model'])} when you approve, or by itself after "
                f"{CFG['retrain']['approval_timeout_minutes']} minutes."
            )
            if isinstance(link, str) and link:
                b.link_button("Approve or reject", link, type="primary")
            else:
                b.caption("n8n not reachable")


def playback(done: list[str]) -> list[str]:
    """The finished months revealed so far: one until the first page is drawn, then one more every PLAY
    seconds (the page redraws at most twice a second, so a short PLAY reveals several per redraw)."""
    start = st.session_state.get("play_start")
    if start is None:
        return done[:1]
    return done[: max(1, min(len(done), 1 + int((time.time() - start) / PLAY)))]


ROLE_TEXT = {
    "triage": ("Alert triage", "escalate, watch or close each new alert; right if the alert held (or cleared) next"),
    "panel": ("Retrain panel", "approve or reject each candidate; right if the candidate beat the version in use next"),
    "ops": ("Ops", "diagnose platform failures; right if the failure did not recur next"),
}  # fmt: skip
RULE_RUNNERS = {"always-escalate", "by-arm", "always-approve", "held-out", "signatures"}


def agents_view(sel: str) -> None:
    """Agents: their record over the replay (right share, tokens, cost) next to the rule baselines, and
    their verdicts for the selected period."""
    period = TEXT["period"]
    try:
        v = read("select * from agent_verdicts")
        c = read("select * from agent_calls")
    except Exception:  # a replay state from before the agents
        v = c = pd.DataFrame()
    if not len(v):
        st.info(
            "No agent verdicts yet: they appear after each period (Dagster asset `agents`), or run "
            f"`uv run python -m tmcyberops.agents run --dataset {CFG['dataset']}`."
        )
        return
    st.subheader("Agents and their rule baselines")
    st.caption(
        f"Each {period}, rules decide at no token cost. A language model is asked only where a role has one "
        f"(`agents.roles`; by default ops, for failures no known signature explains) or for comparison, with "
        f"all of the {period}'s cases of a role in one call. Every verdict is judged on the next {period}."
    )
    calls = c[c["input_tokens"] > 0]
    total = calls[["input_tokens", "output_tokens", "cost_usd"]].sum()
    t1, t2, t3, t4 = st.columns(4)
    tile(t1, "Model calls", f"{len(calls)}", f"over {v['month'].nunique()} {period}s with cases")
    tile(t2, "Input tokens", f"{int(total['input_tokens']):,}", "all calls, retries included")
    tile(t3, "Output tokens", f"{int(total['output_tokens']):,}", "thinking included")
    tile(t4, "Cost", f"${total['cost_usd']:.2f}", "list price of the calls")
    for role, (title, rule_text) in ROLE_TEXT.items():
        r = v[v["role"] == role]
        if not len(r):
            continue
        g = r.groupby("runner").agg(
            cases=("case_id", "size"), scored=("score", "count"), right=("score", "mean")
        )
        k = c[c["role"] == role].groupby("runner").agg(
            calls=("input_tokens", lambda s: int((s > 0).sum())), tokens=("input_tokens", "sum"),
            out=("output_tokens", "sum"), cost=("cost_usd", "sum"),
        )  # fmt: skip
        g = g.join(k).reset_index()
        g["kind"] = np.where(g["runner"].isin(RULE_RUNNERS), "rule", "model")
        g["right"] = 100 * g["right"]
        g["per call"] = np.where(g["calls"] > 0, g["cost"] / g["calls"].clip(lower=1), np.nan)
        g["right"] = g["right"].where(g["scored"] > 0)
        st.markdown(f"**{title}**: {rule_text}.")
        st.dataframe(
            g[["runner", "kind", "cases", "scored", "right", "calls", "tokens", "out", "cost", "per call"]],
            hide_index=True, width="stretch",
            column_config={
                "right": st.column_config.ProgressColumn("right %", format="%.0f", min_value=0, max_value=100),
                "tokens": st.column_config.NumberColumn("input tokens", format="%d"),
                "out": st.column_config.NumberColumn("output tokens", format="%d"),
                "cost": st.column_config.NumberColumn("cost $", format="%.3f"),
                "per call": st.column_config.NumberColumn("$ per call", format="%.4f"),
            },
        )  # fmt: skip

    st.subheader(f"This {period}: {month_name(sel)}")
    brief = c[(c["month"] == sel) & (c["role"] == "supervisor")]
    if len(brief):
        st.markdown(f"**Brief.** {brief['output'].iloc[0]}")
    now = v[v["month"] == sel].copy()
    if not len(now):
        st.caption(f"No alerts, retrain candidates or failures in this {period}.")
        return
    now["version"] = now.apply(
        lambda r: f"{MODEL_LABELS.get(r['model'], r['model'] or '')} {r['arm'] or ''} v{int(r['version'])}"
        if pd.notna(r["version"]) else r["kind"], axis=1,
    )  # fmt: skip
    last = sel == MONTHS[-1]
    now["right"] = (
        now["score"].map({1.0: "yes", 0.0: "no"}).fillna(f"no next {period}" if last else "pending")
    )
    show_cols = ["role", "case_id", "version", "runner", "verdict", "cause", "text", "outcome", "right"]
    shown = (
        now.sort_values(["role", "case_id", "runner"])[show_cols]
        .astype(object)
        .where(lambda d: d.notna(), "")
    )
    st.dataframe(shown, hide_index=True, width="stretch")
    with st.expander("What the models were given and answered (for checking)"):
        for _, r in c[(c["month"] == sel) & (c["input_tokens"] > 0)].iterrows():
            st.markdown(
                f"**{r['role']} · {r['runner']}**: {int(r['input_tokens'])} input, {int(r['output_tokens'])} "
                f"output tokens, ${r['cost_usd']:.4f}, {r['seconds']:.0f} s, {int(r['attempts'])} attempt(s)"
                + (f"; auditor: {r['audit']}" if isinstance(r["audit"], str) and r["audit"] else "")
                + (f"; guard: {r['guard']}" if isinstance(r["guard"], str) and r["guard"] else "")
            )
            st.code(r["facts"], language=None, wrap_lines=True)
            st.code(r["output"], language="json", wrap_lines=True)


def read(sql: str, params: list | None = None) -> pd.DataFrame:
    """A query; in playback the result is kept for the session. Playback shows finished months only,
    and a running replay holds the database for seconds at a time, which would stall the playback."""
    if not PLAY:
        return state.query(sql, params)
    cache = st.session_state.setdefault("play_cache", {})
    key = (CFG["dataset"], sql, tuple(params or ()))
    if key not in cache:
        cache[key] = state.query(sql, params)
    return cache[key].copy()


@st.fragment(run_every=max(0.5, PLAY) if PLAY else 15)
def page() -> None:
    t = theme()
    pal = ARM_COLORS[t]
    head, pick = st.columns([3, 2], vertical_alignment="bottom")
    head.title("Replay monitor")
    if "dataset" not in st.session_state and st.query_params.get("dataset") in config.datasets():
        st.session_state["dataset"] = st.query_params["dataset"]
    dataset = pick.selectbox("Dataset", list(DATASETS), format_func=DATASETS.get, key="dataset")
    if dataset not in config.datasets():
        st.info(
            f"{DATASETS[dataset]} is not connected yet. Its data adapter comes first; the dashboard then "
            "shows it with the same charts."
        )
        return
    use_dataset(dataset)
    period, items = TEXT["period"], TEXT["items"]
    st.caption(TEXT["caption"])
    if not state.db_path().exists() or not state.models_ready():
        st.info(
            f"Waiting for this replay: start the platform with `uv run tmco-up` and switch on "
            f"`{dataset}_replay_clock` in Dagster (Automation); the models on the {TEXT['pool']} train first."
        )
        return
    finished = sorted(read("select month from months")["month"], key=config.period_index)
    if not finished:
        st.info(f"The models on the {TEXT['pool']} are ready; the first {period} is running.")
        return
    done = playback(finished) if PLAY else finished
    rule = st.session_state.get("rule") or "held-out"
    # only finished months: a month still running (or stopped half-way) has partial rows
    metrics = read(
        "select * from metrics where rule = ? and month in (select month from months) order by month", [rule]
    )
    drift = read(
        "select * from drift where versus = 'reference' and month in (select month from months) order by month"
    )
    floor = has_floor(drift)
    drift["ratio"] = drift["distance"] / drift["floor_p95"] if floor else drift["distance"]
    models = read("select * from models")
    events = read("select * from events order by ts desc")
    latest = done[-1]
    f1_range = ratio_range = None
    if PLAY:  # fixed y axes over all finished months, so the lines do not rescale while they grow
        f1_range = [max(0.0, 10 * (metrics["f1"].min() // 10)), 100.5]
        ratio_range = [0, 1.05 * drift["ratio"].max()]
        metrics = metrics[metrics["month"] <= latest]
        drift = drift[drift["month"] <= latest]
        events = events[events["month"] <= latest]
        models = models[(models["status"] != "pending") | (models["proposed_month"] <= latest)]
        running = len(done) < len(finished)
    else:
        last_ts = read("select max(ts) as ts from months")["ts"][0]
        running = last_ts is not None and (state.now() - last_ts).total_seconds() < 600

    c1, c2, c3, c4 = st.columns(4)
    tile(
        c1,
        "Replay " + ("finished" if len(done) == len(MONTHS) else "running" if running else "paused"),
        month_name(latest),
        f"{period} {len(done)} of {len(MONTHS)}",
    )
    m_last = metrics[metrics["month"] == latest]
    if len(m_last):
        b = m_last.loc[m_last["f1"].idxmax()]
        tile(
            c2,
            f"Best detection this {period}",
            f"F1 {b['f1']:.1f}",
            f"{MODEL_LABELS[b['model']]}, {ARM_SHORT[b['arm']]}",
        )
    d_last = drift[drift["month"] == latest]
    if floor:
        above = int(d_last["above"].fillna(False).astype(bool).sum())
        tile(c3, "Drifting", f"{above} of {len(d_last)}", "versions above their noise floor")
    else:
        tile(c3, "Drift", "no floor", "distance shown, no drift alarm")
    pending = models[models["status"] == "pending"]
    tile(
        c4,
        "Your decisions",
        f"{len(pending)} waiting" if len(pending) else "none",
        "retrained models to approve",
    )
    decision_cards(models, events)

    st.write("")
    left, right = st.columns([5, 2], vertical_alignment="bottom")
    if PLAY:  # a progress bar: a slider re-created every step makes the page jump to the top
        sel = latest
        left.progress(len(done) / len(MONTHS), text=f"{period.capitalize()}: {month_name(latest)}")
    else:  # a new key for every new period: the slider jumps to the newest one when it arrives
        start = st.query_params.get("period")  # ?period=2026Q1 opens that period
        sel = left.select_slider(
            period.capitalize(), options=done, value=start if start in done else done[-1],
            format_func=month_name, key=f"{dataset}-month-{len(done)}",
        )  # fmt: skip
    right.segmented_control(
        "Cut-off",
        ["held-out", "default"],
        default="held-out",
        key="rule",
        format_func=lambda r: "held-out max-F1" if r == "held-out" else "score > 0",
        help="Where the score is cut into malware / clean: the cut-off with the best F1 on held-out "
        f"training {items}, or the default rule (score above 0).",
    )

    overview, report, agents_tab = st.tabs(
        ["Overview", f"{period.capitalize()} report · {month_name(sel)}", f"Agents · {month_name(sel)}"]
    )
    with agents_tab:
        agents_view(sel)
    with overview:
        st.subheader("The whole replay at a glance")
        show(heatmap(metrics, t), f"heatmap-{dataset}")
        st.caption(
            f"F1 of every version in every {period}; brighter is better. Empty cells: {period}s still to come."
        )

        legend(pal)
        st.subheader("Detection: how well each version finds malware")
        promoted = models[(models["arm"] == "retrain") & (models["version"] > 0)]
        promoted = promoted[promoted["status"].isin(["active", "retired"])]
        marks = None
        if len(promoted):
            firsts = metrics[metrics["arm"] == "retrain"].merge(
                promoted[["model", "version"]], on=["model", "version"]
            )
            marks = firsts.sort_values("month").groupby(["model", "version"]).head(1)
        show(lines_chart(metrics, "f1", pal, t, "F1 (%)", ".1f", sel, latest, f1_range, marks=marks), "f1")
        st.caption(f"F1 of the malware class each {period}. Diamonds: a retrained model goes into use.")

        st.subheader("Learning gain: what updating buys over the frozen model")
        show(gain_chart(metrics, pal, t, sel, latest), "gain")
        st.caption("F1 points above (or below) the frozen model of the same detector.")

        st.subheader(f"Drift: does each version still see the {items} as in its training data?")
        if floor:
            fig = lines_chart(drift, "ratio", pal, t, "drift ÷ noise floor", ".2f", sel, latest,
                              ratio_range or [0, None], 1.0, "noise floor")  # fmt: skip
            note = (
                "Above 1: the features that carry the model's score changed more than sampling noise explains "
                f"(top 100 features of 500 {items}, against the same number of {items} from the training data)."
            )
        else:
            fig = lines_chart(
                drift, "ratio", pal, t, "distance from reference", ".3f", sel, latest, ratio_range or [0, 1]
            )
            note = (
                f"Distance (0 to 1) between the top 100 features of the {period}'s {items} and of the held-out "
                f"training {items}. No noise floor: the {period}s differ too much in size for one, so this "
                "distance raises no alarm; only F1 does."
            )
        show(fig, "drift")
        st.caption(note)

        st.subheader("Events")
        if len(events):
            show(timeline(events, pal, t, latest), "events")
            for _, r in events.head(6).iterrows():
                icon, text = event_sentence(r)
                st.markdown(f"{icon} **{month_name(r['month'], True)}** · {text}")
        else:
            st.caption("Nothing yet: alerts, proposals and approvals appear here.")

    with report:
        a, b = st.columns(2, gap="large")
        with a:
            st.subheader("In brief")
            llm = read(
                "select author, text from summaries where month = ? and model = 'all' order by author", [sel]
            )
            if len(llm):
                for tab, (_, r) in zip(st.tabs(llm["author"].tolist()), llm.iterrows(), strict=True):
                    rejected = re.match(r"\[not shown: (.*?)\] ", r["text"])
                    if rejected:  # the draft failed the check: say so and fall back to the template
                        tab.caption(
                            f"{r['author']}'s draft was rejected ({rejected.group(1)}); the template:"
                        )
                        for line in brief(sel, metrics, drift):
                            tab.markdown(f"- {line}")
                        continue
                    for line in [x for x in r["text"].splitlines() if x.strip()]:
                        tab.markdown(line)
                    tab.caption(
                        f"Written by {r['author']} from this {period}'s numbers; numbers checked against them."
                    )
            else:
                for line in brief(sel, metrics, drift):
                    st.markdown(f"- {line}")
            for _, r in events[events["month"] == sel].iterrows():
                icon, text = event_sentence(r)
                st.markdown(f"{icon} {text}")
        with b:
            st.subheader("What the model looks at")
            fm = st.segmented_control(
                "Model", MODELS, default=MODELS[0], key="fmodel", format_func=MODEL_LABELS.get
            )
            fa = st.segmented_control(
                "Version", ARMS, default="frozen", key="farm", format_func=ARM_BUTTON.get
            )
            f = read(
                "select kind, position, feature, rank, reference_rank from features "
                "where month = ? and model = ? and arm = ? order by kind, position",
                [sel, fm or MODELS[0], fa or "frozen"],
            )
            if len(f):
                show(slope_chart(f, pal, t, sel, fa or "frozen"))
                st.caption(
                    "Rank of the features that moved most: coloured = gained weight, grey = lost weight."
                )
            st.markdown(feature_block(f), unsafe_allow_html=True)

        with st.expander("Data tables (for checking)"):
            st.dataframe(models, hide_index=True, width="stretch")
            st.dataframe(metrics[metrics["month"] == sel], hide_index=True, width="stretch")
            st.dataframe(events, hide_index=True, width="stretch")


page()
if PLAY:  # the playback clock starts once the first page is drawn
    st.session_state.setdefault("play_start", time.time())
