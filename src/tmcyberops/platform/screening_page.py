"""Package screening page: which lines of a package made each detector call it malicious or benign.

    uv run streamlit run src/tmcyberops/platform/screening_page.py --server.port 8502

Reads the Datadog replay on the platform (the quarters it has finished, with the verdicts and model
versions it used, approvals included) once it has started, else the batch build
(`python -m tmcyberops.platform.screening build`); `?source=batch` forces the batch build. Source code
is read from the archives in memory each time a package is shown, never unpacked or run; URLs, IP
addresses, e-mail addresses and long encoded strings are masked before display. `?package=<id>` opens
one package.
"""

from __future__ import annotations

import html
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from tmcyberops.datasets import codefeatures, datadog
from tmcyberops.platform.screening import ARMS, LABELS, MODELS, from_batch, from_replay, replay_done

SHORT = {"fptm": "FPTM", "xgboost": "XGBoost", "logreg": "LR"}
SHOWN = ("fptm", "xgboost")  # side by side; logistic regression appears in the verdict row
MAX_LINE = 150
WINDOW = 34
# the replay dashboard's palette (dashboard.py): dark navy theme, one colour per arm, muted text
ARM_COLORS = {
    "light": {"frozen": "#2a78d6", "retrain": "#eb6834", "incremental": "#1baf7a"},
    "dark": {"frozen": "#3987e5", "retrain": "#d95926", "incremental": "#199e70"},
}
ARM_TEXT = {
    "frozen": "trained before {end}, never updated",
    "retrain": "trained again on the last four quarters when its F1 falls 15 points below its held-out F1",
    "incremental": "learns each quarter's packages after scoring them",
}
MUTED = {"light": "#52514e", "dark": "#9aa7bd"}
GRID = {"light": "rgba(11,11,11,0.07)", "dark": "rgba(154,167,189,0.13)"}
TOWARDS_MALICIOUS, TOWARDS_BENIGN = (229, 72, 77), (57, 135, 229)

st.set_page_config(page_title="Package screening", layout="wide", initial_sidebar_state="collapsed")
st.markdown(
    """<style>
    .tile {padding:0.7rem 0.9rem; border-radius:10px; background:rgba(127,156,199,0.10)}
    .tile .t {font-size:0.82rem; opacity:0.75}
    .tile .v {font-size:1.8rem; font-weight:600; line-height:1.25}
    .tile .s {font-size:0.82rem; opacity:0.75}
    .code {font-family: ui-monospace, Consolas, monospace; font-size: 12.5px; line-height: 1.45;
           border-radius: 10px; background: rgba(127,156,199,0.06); overflow-x: auto; padding: 6px 0;}
    .code .l {white-space: pre; padding: 0 10px;}
    .code .n {display: inline-block; width: 3.2em; opacity: 0.5; user-select: none;}
    .verdict {padding:0.55rem 0.9rem; border-radius:10px; background:rgba(127,156,199,0.10)}
    .verdict small {opacity:0.75}
    .mal {color: #ef6b6f; font-weight: 600;} .ben {color: #5598e7; font-weight: 600;}
    </style>""",
    unsafe_allow_html=True,
)


def theme() -> str:
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


def tile(col, title: str, value: str, sub: str = "") -> None:
    col.markdown(
        f'<div class="tile"><div class="t">{title}</div><div class="v">{value}</div>'
        f'<div class="s">{sub}</div></div>',
        unsafe_allow_html=True,
    )


@st.cache_resource(max_entries=3)  # read-only and shared; a new finished quarter is a new key
def load(source: str, done: int):
    s = from_replay() if source == "replay" else from_batch()
    return (s["rows"], pd.DataFrame(s["metrics"]), s["meta"], s["explained"], s["features"], s["versions"],
            s["phi"])  # fmt: skip


@st.cache_data
def occurrence_index() -> dict[str, int]:
    return codefeatures.occurrence_index()


@st.cache_data(max_entries=256)
def occurrence(pid: str) -> dict:
    return codefeatures.occurrence(pid, occurrence_index())


@st.cache_data(max_entries=64)
def source(pid: str, row_json: str) -> dict[str, str]:
    files = datadog.python_files(json.loads(row_json))
    return {k: files[k] for k in sorted(files)}


def verdict(row: dict, model: str, arm: str) -> tuple[bool, bool]:
    called = row[f"{model}_{arm}_cutoff"]
    return called, called == bool(row["label"])


def version(row: dict, model: str, arm: str) -> dict:
    return versions[model][arm][str(row[f"{model}_{arm}_version"])]


def word(mal: bool) -> str:
    return '<span class="mal">malicious</span>' if mal else '<span class="ben">benign</span>'


def code_html(text: str, heat: dict, top: float, lines: range) -> str:
    out = []
    src = text.splitlines()
    for ln in lines:
        if ln < 1 or ln > len(src):
            continue
        t = codefeatures.mask(src[ln - 1])
        t = t if len(t) <= MAX_LINE else t[:MAX_LINE] + " …"
        h = heat.get(ln, 0.0)
        a = min(0.85, abs(h) / top) if top > 0 else 0.0
        r, g, b = TOWARDS_MALICIOUS if h > 0 else TOWARDS_BENIGN
        bg = f"rgba({r},{g},{b},{a:.2f})"
        out.append(
            f'<div class="l" style="background:{bg}"><span class="n">{ln}</span>{html.escape(t)}</div>'
        )
    return '<div class="code">' + "".join(out) + "</div>"


done = replay_done()
results = "batch" if st.query_params.get("source") == "batch" or not done else "replay"
rows, metrics, meta, explained, feats, versions, phi = load(results, done)
by_id = {r["id"]: r for r in rows}
row_of = {pid: i for i, pid in enumerate(explained)}
test = [by_id[p] for p in explained]
quarters = sorted({r["quarter"] for r in test})
end = meta["train_end"][:7]

st.title("Package screening")
if results == "replay":
    origin = (
        f"Results of the platform's replay, {meta['done']} of {meta['periods']} quarters done: the verdicts and "
        "model versions it used, each retrain approved in n8n or after its approval timeout."
    )
else:
    origin = "Results of the batch build: every retrain approved at once."
st.caption(
    "Malicious PyPI packages from Datadog's dataset and random PyPI packages from the same quarters, "
    f"matched in size. FPTM, XGBoost and logistic regression are trained on packages published before {end} "
    "and score every later package, quarter by quarter, in three arms: frozen, retrain and incremental. "
    f"{origin} Source is read from the archives in memory and never run; URLs, IP addresses, e-mail "
    "addresses and encoded strings are masked."
)
n_mal = sum(r["label"] for r in test)
retrains = {m: sum(k != "0" for k in versions[m]["retrain"]) for m in MODELS}
c = st.columns(5)
tile(c[0], "Training packages", f"{meta['fit'] + meta['held']:,}", "published before " + end)
tile(c[1], "Screened after", f"{len(test):,}", f"{n_mal:,} malicious, {len(test) - n_mal:,} benign")
tile(c[2], "Quarters", str(len(quarters)), f"{quarters[0]} to {quarters[-1]}")
tile(c[3], "Features", f"{len(feats):,}", "imports, calls, names, string classes")
tile(c[4], "Retrains", str(sum(retrains.values())), ", ".join(f"{SHORT[m]} {retrains[m]}" for m in MODELS))
st.write("")

tab_screen, tab_quarters = st.tabs(["Screen a package", "Detection per quarter"])

with tab_quarters:
    from plotly.subplots import make_subplots

    t = theme()
    m = metrics[(metrics["rule"] == "cutoff") & (metrics["period"].isin(quarters))]
    fig = make_subplots(rows=1, cols=len(MODELS), shared_yaxes=True, horizontal_spacing=0.035,
                        subplot_titles=[LABELS[x] for x in MODELS])  # fmt: skip
    for k, model in enumerate(MODELS, 1):
        new_version = {v["first_scored"] for k, v in versions[model]["retrain"].items() if k != "0"}
        for arm in ARMS:
            d = m[(m["model"] == model) & (m["arm"] == arm)]
            marks = [10 if arm == "retrain" and p in new_version else 6 for p in d["period"]]
            fig.add_trace(
                go.Scatter(
                    x=d["period"], y=d["f1"], mode="lines+markers", name=arm, legendgroup=arm, showlegend=k == 1,
                    line=dict(color=ARM_COLORS[t][arm], width=2.2),
                    marker=dict(size=marks, symbol=["diamond" if s > 6 else "circle" for s in marks]),
                    customdata=np.c_[d["malicious"], d["benign"], d["precision"], d["recall"]],
                    hovertemplate=f"{arm}: F1 %{{y:.1f}} (P %{{customdata[2]:.1f}}, R %{{customdata[3]:.1f}}; "
                    "%{customdata[0]} malicious, %{customdata[1]} benign)<extra></extra>",
                ),
                row=1, col=k,
            )  # fmt: skip
    fig.update_layout(height=330, margin=dict(l=4, r=4, t=28, b=4), hovermode="x unified",
                      legend=dict(orientation="h", y=-0.32, x=0, font=dict(color=MUTED[t])),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")  # fmt: skip
    fig.update_yaxes(gridcolor=GRID[t], zeroline=False, range=[0, 101])
    fig.update_yaxes(title_text="F1 (%)", row=1, col=1)
    fig.update_xaxes(tickangle=-45, tickfont=dict(size=10, color=MUTED[t]))
    st.plotly_chart(fig, config={"displayModeBar": False}, width="stretch", theme="streamlit", key="f1q")
    st.caption(
        "F1 of the malicious class per quarter of publication, at the max-F1 cut-off of the model version that "
        "scored the quarter (chosen on 10% of its training packages held out). "
        + "; ".join(f"{a}: {ARM_TEXT[a].format(end=end)}" for a in ARMS)
        + ". A diamond marks the first quarter scored by a retrained version. Every quarter is scored before its "
        "labels are learned. Quarters differ in size (hover for counts); 2023Q3 to 2024Q1 hold few malicious packages."
    )
    table = m.pivot_table(index="period", columns=["model", "arm"], values="f1")
    table = table[[(mo, a) for mo in MODELS for a in ARMS]].round(1)
    table.columns = [f"{SHORT[mo]} {a}" for mo, a in table.columns]
    st.dataframe(table, width="stretch", height=35 * (len(table) + 1) + 3)

with tab_screen:
    want = st.query_params.get("package")
    left, arm_col, mid, right = st.columns([1, 1, 1, 2])
    default_q = by_id[want]["quarter"] if want in by_id else quarters[-1]
    q = left.selectbox("Quarter", quarters, index=quarters.index(default_q))
    arm = arm_col.selectbox("Arm", ARMS, help="; ".join(f"{a}: {ARM_TEXT[a].format(end=end)}" for a in ARMS))
    kind = mid.selectbox(
        "Show", ["all", "malicious", "benign", "the models disagree", "missed or false alarm"]
    )
    pool = [r for r in test if r["quarter"] == q]
    if kind == "malicious":
        pool = [r for r in pool if r["label"]]
    elif kind == "benign":
        pool = [r for r in pool if not r["label"]]
    elif kind == "the models disagree":
        pool = [r for r in pool if len({r[f"{m}_{arm}_cutoff"] for m in MODELS}) > 1]
    elif kind == "missed or false alarm":
        pool = [r for r in pool if any(not verdict(r, m, arm)[1] for m in SHOWN)]
    if not pool:
        st.info("No package of this kind in this quarter.")
        st.stop()

    def label(r: dict) -> str:
        calls = " ".join(f"{SHORT[m]} {'✓' if verdict(r, m, arm)[1] else '✗'}" for m in SHOWN)
        return f"{r['name']} {r['version']}  ·  {'malicious' if r['label'] else 'benign'}  ·  {calls}"

    ids = [r["id"] for r in pool]
    pick = right.selectbox("Package", ids, index=ids.index(want) if want in ids else 0,
                           format_func=lambda i: label(by_id[i]))  # fmt: skip
    row = by_id[pick]
    i = row_of[pick]
    occ = occurrence(pick)
    files = source(pick, json.dumps(row))
    names = occ["files"]

    truth = "malicious (Datadog)" if row["label"] else "benign (random PyPI package)"
    st.markdown(
        f"**{html.escape(row['name'])} {html.escape(row['version'])}**, published {row['date']}, "
        f"{len(names)} Python file{'s' if len(names) != 1 else ''}; label: {truth}"
    )
    vc = st.columns(len(MODELS))
    for col, model in zip(vc, MODELS, strict=True):
        called, right_call = verdict(row, model, arm)
        v = version(row, model, arm)
        learned = f"v{v['version']}, learned {v['learned']}" if arm != "frozen" else f"learned {v['learned']}"
        col.markdown(
            f'<div class="verdict">{LABELS[model]} ({arm}): {word(called)} {"✓" if right_call else "✗"}<br>'
            f"<small>margin {row[f'{model}_{arm}_margin']:.3g}, cut-off {v['cutoff']:.3g}; "
            f"{html.escape(learned)}</small></div>",
            unsafe_allow_html=True,
        )

    heats = {}
    for model in SHOWN:
        heat, absent = codefeatures.line_heat(phi[model, arm][i], occ["occ"], len(names))
        heats[model] = (heat, absent)
    weight = [sum(abs(v) for m in SHOWN for v in heats[m][0][fi].values()) for fi in range(len(names))]
    order = sorted(range(len(names)), key=lambda fi: -weight[fi])
    if not names:
        st.info("No Python file in this package.")
        st.stop()
    fc, wc = st.columns([3, 1])
    fi = fc.selectbox("File (most attributed first)", order, format_func=lambda k: names[k])
    whole = wc.toggle("Whole file", value=False)
    text = files.get(names[fi], "")
    n_lines = len(text.splitlines())
    both = {
        ln: abs(heats["fptm"][0][fi].get(ln, 0)) + abs(heats["xgboost"][0][fi].get(ln, 0))
        for ln in range(1, n_lines + 1)
    }
    hot = max(both, key=both.get) if both else 1
    start = max(1, hot - WINDOW // 3)
    lines = range(1, min(n_lines, 3000) + 1) if whole else range(start, start + WINDOW)

    cols = st.columns(2)
    for col, model in zip(cols, SHOWN, strict=True):
        heat, absent = heats[model]
        top = max((abs(v) for f in heat for v in f.values()), default=0.0)
        col.markdown(
            f"**{LABELS[model]}** ({arm}): {word(verdict(row, model, arm)[0])}", unsafe_allow_html=True
        )
        col.markdown(code_html(text, heat[fi], top, lines), unsafe_allow_html=True)
        present = sorted(((feats[int(c)], float(phi[model, arm][i][int(c)]), v) for c, v in occ["occ"].items()),
                         key=lambda t: -abs(t[1]))[:8]  # fmt: skip
        table = pd.DataFrame(
            [
                dict(
                    feature=f,
                    attribution=round(a, 3),
                    where=", ".join(sorted({f"{names[fl].rsplit('/', 1)[-1]}:{ln}" for fl, ln in v})[:3])
                    + (" …" if len(v) > 3 else ""),
                )
                for f, a, v in present
            ]  # fmt: skip
        )
        col.dataframe(table, hide_index=True, width="stretch")
        col.caption(f"Features absent from this package contribute {absent:+.3g} in total.")
    st.caption(
        "Red lines push towards malicious, blue towards benign; the stronger the colour, the larger the push "
        "(scaled per model). A line's value is the sum of the attributions of the features on it: each feature's "
        "attribution (FPTM exact Shapley values in closed form; XGBoost interventional TreeSHAP; 100 training "
        "packages of the model version as background) is split equally over its occurrences, so every use of a "
        "feature counts the same. Each package is explained by the version of the chosen arm that scored it."
    )
