"""Package screening on Datadog's malicious PyPI packages and a matched benign set.

    uv run python -m tmcyberops.platform.screening build [--cores 4]

The three detectors of the platform, with the platform's settings, are trained on the packages
published before 2023-07 and score every later package, quarter by quarter, in three arms that follow
the platform's rules (ops/platform.yaml) with quarters in place of months:

- frozen: the model trained before 2023-07, never updated;
- retrain: when F1 at the current version's cut-off falls `f1_drop_points` below its held-out F1, a
  new model is trained from scratch on the last `window_periods` quarters (plus the packages before
  2023-07 while fewer quarters exist), 10% held out (stratified) for its cut-off. It is approved at
  once: a batch build has no reviewer. Proposals are at least `repropose_periods` quarters apart;
- incremental: after each quarter the current model learns that quarter's packages (FPTM more
  epochs, XGBoost more trees, logistic regression refitted around its weights); its cut-off is chosen
  again on the held-out training packages.

A quarter's labels are used only after the quarter is scored. Each detector is judged per quarter at
two rules: its own default (margin > 0) and the max-F1 cut-off of the version that scored the
quarter. Every package after the training period is explained by that version (FPTM exact Shapley
values in closed form, XGBoost interventional TreeSHAP, logistic regression exactly) against that
version's 100 background packages (stratified; the incremental arm keeps the frozen background). The
page (screening_page.py) draws those attributions over the code.

Output in work/platform/datadog/batch/: packages.json (one row per package; per model and arm its margin,
verdicts and version), metrics.json (per period, model, arm and rule), versions.json (each model
version: what it learned, cut-off, held-out F1), checks.json (the retrain arm's F1 check after each
quarter), phi-<model>-<arm>.npy (one row per explained package, in the order of explained.json),
meta.json (split, background, threshold rules, settings).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tmcyberops.datasets import codefeatures
from tmcyberops.models.base import f1, max_f1_cutoff, precision_recall_f1
from tmcyberops.models.logreg import LogRegDetector
from tmcyberops.models.tm import TsetlinDetector
from tmcyberops.models.xgb import XGBoostDetector
from tmcyberops.platform import config, pipeline

TRAIN_END = "2023-07-01"
MODELS = ("fptm", "xgboost", "logreg")
ARMS = ("frozen", "retrain", "incremental")
LABELS = {"fptm": "FPTM", "xgboost": "XGBoost", "logreg": "Logistic regression"}
POOL = f"packages before {TRAIN_END[:7]}"
HELD = "held-out (training period)"


def out_dir() -> Path:
    """The batch build's outputs (the replay of the same data lives one level up, in the dataset's home)."""
    p = config.home("datadog") / "batch"
    p.mkdir(parents=True, exist_ok=True)
    return p


def below_normal_priority() -> None:
    """Run this process, and every process it starts (Julia, TreeSHAP workers), below normal priority."""
    if sys.platform == "win32":
        import ctypes

        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)  # BELOW_NORMAL_PRIORITY_CLASS
    else:
        os.nice(10)


def _stratified(idx: np.ndarray, y: np.ndarray, share: float | int, rng: np.random.Generator) -> np.ndarray:
    """A stratified draw from idx: a share of each class, or (int) that many rows in the class ratio."""
    pick = []
    total = len(idx)
    for c in (0, 1):
        cls = idx[y[idx] == c]
        k = round(share * len(cls)) if isinstance(share, float) else round(share * len(cls) / total)
        pick.append(rng.choice(cls, size=max(1, k), replace=False))
    return np.sort(np.concatenate(pick))


def detector(model: str, cfg: dict, workdir: Path, cores: int):
    if model == "fptm":
        return TsetlinDetector(seed=cfg["fptm_seed"], workdir=workdir)
    if model == "xgboost":
        return XGBoostDetector(n_jobs=cores, shap_jobs=cores)
    return LogRegDetector()


@dataclass
class Settings:
    f1_drop: float  # retrain alert: F1 this many points below the version's held-out F1
    window: int  # quarters a retrained model learns
    gap: int  # quarters between two retrain proposals at least
    fptm_epochs: int
    xgboost_trees: int

    @classmethod
    def from_config(cls, cfg: dict) -> Settings:
        r, inc = cfg["retrain"], cfg["incremental"]
        return cls(cfg["alerts"]["f1_drop_points"], r["window_periods"], r["repropose_periods"],
                   inc["fptm_epochs"], inc["xgboost_trees"])  # fmt: skip


@dataclass
class Version:
    number: int
    det: object | None
    cutoff: float
    heldout_f1: float
    background: np.ndarray
    learned: str
    n_fit: int
    n_malicious: int
    learned_to: int  # index of the newest quarter whose labels it learned; -1: the training period only

    def record(self, quarters: list[str], ids: list[str]) -> dict:
        return dict(version=self.number, learned=self.learned, packages=self.n_fit, malicious=self.n_malicious,
                    cutoff=self.cutoff, heldout_f1=self.heldout_f1,
                    learned_to=quarters[self.learned_to] if self.learned_to >= 0 else None,
                    first_scored=quarters[self.learned_to + 1] if self.learned_to + 1 < len(quarters) else None,
                    background=[ids[i] for i in self.background])  # fmt: skip


def _learn_more(det, X: np.ndarray, y: np.ndarray, q: str, s: Settings, workdir: Path):
    if isinstance(det, TsetlinDetector):  # the replay's training-order seed for this quarter
        return det.update(
            X, y, epochs=s.fptm_epochs, workdir=workdir, rng_offset=pipeline.incremental_offset(q)
        )
    if isinstance(det, XGBoostDetector):
        return det.update(X, y, trees=s.xgboost_trees)
    return det.update(X, y)


def run_arms(
    X: np.ndarray,
    y: np.ndarray,
    quarter: np.ndarray,
    fit: np.ndarray,
    held: np.ndarray,
    background: np.ndarray,
    make: Callable[[Path], object],
    s: Settings,
    root: Path,
    cfg: dict | None = None,
    log: Callable[[str], None] = lambda m: None,
) -> dict:
    """The three arms of one detector over the test quarters.

    `quarter` holds each row's test quarter, "" for rows of the training period; `fit` and `held` are
    training-period rows; `make(workdir)` returns an untrained detector. Each quarter is first scored
    and explained by every arm's current version; only then do the learning arms see its labels. A
    retrain candidate's held-out rows and background are drawn as the platform's replay draws them
    (pipeline.split with the quarter's index, `cfg` sample settings; default: the Datadog config).
    Returns per arm the per-row margin, cut-off and version (NaN / -1 where an arm did not score), the
    attributions of the test rows in row order, the versions, and the retrain arm's checks.
    """
    cfg = cfg or config.load("datadog")
    n = len(y)
    quarters = sorted(set(quarter) - {""})
    test = np.flatnonzero(quarter != "")
    pos = np.full(n, -1)
    pos[test] = np.arange(len(test))
    pool = np.sort(np.concatenate([fit, held]))
    in_q = {q: np.flatnonzero(quarter == q) for q in quarters}

    t = time.time()
    det = make(root / "frozen-v0").fit(X[fit], y[fit])
    frozen_margin = det.margin(X)
    cut = max_f1_cutoff(y[held], frozen_margin[held])
    base = Version(0, det, cut, f1(y[held], frozen_margin[held] >= cut), background, POOL, len(fit),
                   int(y[fit].sum()), -1)  # fmt: skip
    frozen_phi = det.attribute(X[test], X[background])
    log(f"frozen: cut-off {cut:.4g}, held-out F1 {base.heldout_f1:.1f}, {time.time() - t:.0f} s")

    out = {arm: dict(margin=np.full(n, np.nan), cutoff=np.full(n, np.nan), version=np.full(n, -1, np.int32),
                     phi=np.zeros_like(frozen_phi)) for arm in ARMS}  # fmt: skip
    out["frozen"].update(
        margin=frozen_margin, cutoff=np.full(n, cut), version=np.zeros(n, np.int32), phi=frozen_phi
    )
    versions = {arm: [base] for arm in ARMS}
    current = {"retrain": base, "incremental": base}
    checks, last_proposal = [], None

    for k, q in enumerate(quarters):
        idx = in_q[q]
        t = time.time()
        for arm, v in current.items():
            if v is base:
                m, p = frozen_margin[idx], frozen_phi[pos[idx]]
            else:
                m, p = v.det.margin(X[idx]), v.det.attribute(X[idx], X[v.background])
            o = out[arm]
            o["margin"][idx], o["cutoff"][idx], o["version"][idx], o["phi"][pos[idx]] = (
                m,
                v.cutoff,
                v.number,
                p,
            )
        if k == len(quarters) - 1:
            log(f"{q}: scored ({len(idx)} packages, {time.time() - t:.0f} s)")
            break  # no later quarter to score

        # the labels of q arrive
        v = current["retrain"]
        score = f1(y[idx], out["retrain"]["margin"][idx] >= v.cutoff)
        line = v.heldout_f1 - s.f1_drop
        alert = score < line
        action = "none"
        if alert and last_proposal is not None and k - last_proposal < s.gap:
            action = "alert; proposed recently"
        elif alert:
            window = quarters[max(0, k + 1 - s.window) : k + 1]
            rows = np.concatenate([in_q[w] for w in window])
            learned = f"{window[0]}..{window[-1]}" if len(window) > 1 else window[0]
            if k + 1 < s.window:
                rows, learned = np.concatenate([pool, rows]), f"{POOL} + {learned}"
            hold_w, fit_w, bg_w, _ = pipeline.split(cfg, y[rows], config.period_index(q))
            h, fr, bg = rows[hold_w], rows[fit_w], rows[bg_w]
            number = len(versions["retrain"])
            det = make(root / f"retrain-v{number}").fit(X[fr], y[fr])
            mh = det.margin(X[h])
            c = max_f1_cutoff(y[h], mh)
            new = Version(number, det, c, f1(y[h], mh >= c), bg, learned, len(fr), int(y[fr].sum()), k)
            if v is not base:
                v.det = None  # superseded: free the model
            versions["retrain"].append(new)
            current["retrain"], last_proposal = new, k
            action = f"retrained: v{number} on {learned}"
        checks.append(
            dict(quarter=q, version=v.number, f1=score, line=line, alert=bool(alert), action=action)
        )

        v = current["incremental"]
        number = len(versions["incremental"])
        det = _learn_more(v.det, X[idx], y[idx], q, s, root / f"incremental-v{number}")
        mh = det.margin(X[held])
        c = max_f1_cutoff(y[held], mh)
        learned = f"{POOL}, then {quarters[0]}..{q}" if k else f"{POOL}, then {q}"
        new = Version(number, det, c, f1(y[held], mh >= c), background, learned, v.n_fit + len(idx),
                      v.n_malicious + int(y[idx].sum()), k)  # fmt: skip
        if v is not base:
            v.det = None
        versions["incremental"].append(new)
        current["incremental"] = new
        log(f"{q}: scored ({len(idx)} packages), retrain check F1 {score:.1f} vs {line:.1f}: {action}; "
            f"incremental v{number}, {time.time() - t:.0f} s")  # fmt: skip
    return dict(arms=out, versions=versions, checks=checks, quarters=quarters)


def build(seed: int = 0, cores: int = 4) -> None:
    below_normal_priority()
    os.environ["TMCO_JULIA_THREADS"] = str(cores)
    cfg = config.load("datadog")  # the settings of the Datadog replay: same rules
    s = Settings.from_config(cfg)
    X, rows, feats = codefeatures.load()
    ids = [r["id"] for r in rows]
    y = np.array([r["label"] for r in rows], np.int8)
    train = np.flatnonzero([r["date"] < TRAIN_END for r in rows])
    test = np.flatnonzero([r["date"] >= TRAIN_END for r in rows])
    hold_t, fit_t, bg_t, _ = pipeline.split(cfg, y[train], seed)  # the replay's set-up draws seed 0
    held, fit, background = train[hold_t], train[fit_t], train[bg_t]
    quarter = np.array([r["quarter"] if r["date"] >= TRAIN_END else "" for r in rows])
    print(f"train {len(fit)} (+{len(held)} held out), test {len(test)}, features {len(feats)}, "
          f"{cores} cores", flush=True)  # fmt: skip

    d = out_dir()
    before = d / "packages.json"
    old = {r["id"]: r for r in json.loads(before.read_text(encoding="utf-8"))} if before.exists() else {}
    meta = dict(train_end=TRAIN_END, fit=len(fit), held=len(held), test=len(test), seed=seed, cores=cores,
                background=[ids[i] for i in background], settings=s.__dict__, cutoff={}, rule={}, seconds={},
                frozen_vs_previous_build={})  # fmt: skip
    versions, checks, metrics = {}, {}, []
    for model in MODELS:
        t0 = time.time()
        res = run_arms(X, y, quarter, fit, held, background, lambda w, m=model: detector(m, cfg, w, cores), s,
                       d / "models" / model, cfg, log=lambda msg, m=model: print(f"  {m} {msg}", flush=True))  # fmt: skip
        for arm in ARMS:
            o = res["arms"][arm]
            for i in np.flatnonzero(~np.isnan(o["margin"])):
                m, r = float(o["margin"][i]), rows[i]
                r[f"{model}_{arm}_margin"] = m
                r[f"{model}_{arm}_default"] = m > 0
                r[f"{model}_{arm}_cutoff"] = m >= float(o["cutoff"][i])
                r[f"{model}_{arm}_version"] = int(o["version"][i])
            np.save(d / f"phi-{model}-{arm}.npy", o["phi"].astype(np.float32))
        versions[model] = {
            arm: [v.record(res["quarters"], ids) for v in vs] for arm, vs in res["versions"].items()
        }
        checks[model] = res["checks"]
        base = res["versions"]["frozen"][0]
        meta["cutoff"][model], meta["rule"][model] = base.cutoff, base.det.threshold_rule
        if old and f"{model}_margin" in next(iter(old.values())):
            diff = max(abs(r[f"{model}_frozen_margin"] - old[r["id"]][f"{model}_margin"]) for r in rows)
            meta["frozen_vs_previous_build"][model] = diff
            print(
                f"  {model}: frozen margins differ from the previous build by at most {diff:.3g}", flush=True
            )
        meta["seconds"][model] = round(time.time() - t0, 1)
        print(f"  {model}: {meta['seconds'][model]} s", flush=True)

    for i in held:
        rows[i]["split"] = "held-out"
    for i in fit:
        rows[i]["split"] = "fit"
    for i in test:
        rows[i]["split"] = "test"
    groups = {HELD: held}
    for q in sorted(set(quarter) - {""}):
        groups[q] = np.flatnonzero(quarter == q)
    for name, idx in groups.items():
        for model in MODELS:
            for arm in ("frozen",) if name == HELD else ARMS:  # the learning arms start after training
                for rule in ("default", "cutoff"):
                    pred = np.array([rows[i][f"{model}_{arm}_{rule}"] for i in idx], bool)
                    p, r_, f = precision_recall_f1(y[idx].astype(bool), pred)
                    metrics.append(dict(period=name, model=model, arm=arm, rule=rule, precision=p, recall=r_, f1=f,
                                        malicious=int(y[idx].sum()), benign=int(len(idx) - y[idx].sum())))  # fmt: skip
    for old_phi in d.glob("phi-*.npy"):
        if old_phi.stem.count("-") == 1:  # phi-<model>.npy of the frozen-only build
            old_phi.unlink()
    (d / "packages.json").write_text(json.dumps(rows, indent=0), encoding="utf-8")
    (d / "metrics.json").write_text(json.dumps(metrics, indent=0), encoding="utf-8")
    (d / "versions.json").write_text(json.dumps(versions, indent=1), encoding="utf-8")
    (d / "checks.json").write_text(json.dumps(checks, indent=1), encoding="utf-8")
    (d / "explained.json").write_text(json.dumps([ids[i] for i in test]), encoding="utf-8")
    (d / "features.json").write_text(json.dumps(feats), encoding="utf-8")
    (d / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"{'period':28s} " + " ".join(f"{m[:4]}/{a[:4]:4s}" for m in MODELS for a in ARMS))
    for name in groups:
        cells = []
        for m in MODELS:
            for a in ARMS:
                f = [
                    x["f1"]
                    for x in metrics
                    if (x["period"], x["model"], x["arm"], x["rule"]) == (name, m, a, "cutoff")
                ]
                cells.append(f"{f[0]:9.1f}" if f else " " * 9)
        print(f"{name:28s} " + " ".join(cells))
    print("done:", d)


# ---------------------------------------------------------------- what the page shows

RULES = {"held-out": "cutoff", "default": "default"}  # the replay's rule names -> the page's


def replay_done() -> int:
    """Quarters the Datadog replay has finished (0 when it has not started)."""
    from tmcyberops.platform import state

    with config.use("datadog"):
        return len(state.done_months()) if state.db_path().exists() else 0


def from_batch() -> dict:
    """The batch build, in the shape the page reads; versions keyed by their number."""
    d = out_dir()
    read = lambda name: json.loads((d / name).read_text(encoding="utf-8"))  # noqa: E731
    versions = {m: {a: {str(v["version"]): v for v in vs} for a, vs in arms.items()}
                for m, arms in read("versions.json").items()}  # fmt: skip
    return dict(
        source="batch", rows=read("packages.json"), metrics=read("metrics.json"), meta=read("meta.json"),
        explained=read("explained.json"), features=read("features.json"), versions=versions,
        phi={(m, a): np.load(d / f"phi-{m}-{a}.npy", mmap_mode="r") for m in MODELS for a in ARMS},
    )  # fmt: skip


def from_replay() -> dict | None:
    """The Datadog replay's finished quarters in the same shape: each package's margin, verdicts and
    version per model and arm, the versions that scored a quarter, per-quarter metrics and the
    per-package attributions written by the drift step. None before the first quarter is done."""
    import pandas as pd

    from tmcyberops.platform import state

    with config.use("datadog"):
        if not replay_done():
            return None
        cfg = config.load()
        done = sorted(state.done_months(), key=config.period_index)
        _, rows, feats = codefeatures.load()
        by_id = {r["id"]: r for r in rows}
        held = np.load(config.home() / "base_holdout.npz")["y"]
        models = state.query("select * from models")
        metrics = state.query("select * from metrics where month in (select month from months)")
        cut = metrics[metrics["rule"] == "held-out"].set_index(["month", "model", "arm"])
        explained, phi = [], {(m, a): [] for m in cfg["models"] for a in cfg["arms"]}
        for q in done:
            d = config.home() / "periods" / q
            ids = json.loads((d / "ids.json").read_text(encoding="utf-8"))
            explained += ids
            for m, a in phi:
                c = cut.loc[(q, m, a)]
                margin = np.load(d / f"{m}-{a}.margin.npy")
                for pid, mg in zip(ids, margin, strict=True):
                    r = by_id[pid]
                    r[f"{m}_{a}_margin"], r[f"{m}_{a}_version"] = float(mg), int(c["version"])
                    r[f"{m}_{a}_default"], r[f"{m}_{a}_cutoff"] = bool(mg > 0), bool(mg >= c["cutoff"])
                phi[m, a].append(np.load(d / f"{m}-{a}.phi.npy"))
        used = metrics[metrics["rule"] == "held-out"].sort_values(
            "month", key=lambda s: s.map(config.period_index)
        )
        firsts = used.groupby(["model", "arm", "version"])["month"].first()
        versions = {m: {a: {} for a in cfg["arms"]} for m in cfg["models"]}
        for _, v in models.iterrows():
            key = (v["model"], v["arm"], int(v["version"]))
            if key in firsts.index:
                versions[key[0]][key[1]][str(key[2])] = dict(
                    version=key[2], learned=v["trained_on"], cutoff=float(v["cutoff"]),
                    heldout_f1=float(v["heldout_f1_cutoff"]), first_scored=firsts[key],
                    decided_by=v["decided_by"], status=v["status"],
                )  # fmt: skip
        table = pd.DataFrame(dict(
            period=metrics["month"], model=metrics["model"], arm=metrics["arm"], rule=metrics["rule"].map(RULES),
            precision=metrics["precision"], recall=metrics["recall"], f1=metrics["f1"],
            malicious=metrics["malware"], benign=metrics["rows"] - metrics["malware"],
        ))  # fmt: skip
        base = models[(models["version"] == 0)].iloc[0]
        meta = dict(train_end=cfg["train_end"], fit=int(base["rows"]), held=len(held), done=len(done),
                    periods=len(config.periods(cfg)))  # fmt: skip
        return dict(
            source="replay", rows=rows, metrics=table.to_dict("records"), meta=meta, explained=explained,
            features=feats, versions=versions, phi={k: np.vstack(v) for k, v in phi.items()},
        )  # fmt: skip


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["build"])
    ap.add_argument(
        "--cores", type=int, default=4, help="Julia threads, XGBoost threads and TreeSHAP processes"
    )
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    build(seed=a.seed, cores=a.cores)
