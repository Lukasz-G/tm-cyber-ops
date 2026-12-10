# tm-cyber-ops

[![tests](https://github.com/Lukasz-G/tm-cyber-ops/actions/workflows/tests.yml/badge.svg)](https://github.com/Lukasz-G/tm-cyber-ops/actions/workflows/tests.yml)

A monitoring platform for malware detectors, built on two methods from
[tm-cyber-lab](https://github.com/Lukasz-G/tm-cyber-lab):

- exact Shapley attributions for Fuzzy-Pattern Tsetlin machines, computed in closed form;
- attribution drift that raises an alert only when it exceeds a noise floor, the distance expected
  between random samples of the same data.

The platform replays a dataset period by period, as if its data arrived over time. Three datasets run on
it. Android apps from APIGraph (2012-2018) and from AndroZoo (2019-2021) are replayed month by month.
Malicious PyPI packages from
Datadog's dataset, against random PyPI packages of the same quarters (2022-2026), are replayed quarter
by quarter. Three detectors (a Tsetlin machine, XGBoost and logistic regression) score each period, are
evaluated when the period's labels arrive, and learn in three ways side by side. A dashboard shows each
replay as it runs. A retrained model replaces the current one once a person approves it in n8n, or
after a timeout. Language models can summarise each period, and three agent roles give verdicts on
alerts, retrain candidates and platform failures. A second page draws each detector's attributions over
the code of a package.

**Agents against a free rule.** In the three replays, Claude Sonnet and Claude Haiku were asked whether
to escalate each alert and whether to approve each retrained model. Every answer was checked against
what happened in the next period and compared with a rule that costs nothing: always escalate, always
approve. The rule was right more often than the model in ten of the twelve comparisons, and as often in
the other two. When a model disagreed with the rule, it was right in 26 of 131 cases on APIGraph and
Datadog, and in 9 of 58 on AndroZoo, where we wrote down the expected outcome before the run. Retraining
helped in most periods of these replays, so always approving was right for 79 to 96% of the candidates.
Details, the wrong answers and the costs: [Agents](#agents).

**Status:** work in progress. The APIGraph, AndroZoo and Datadog replays run end to end on one
platform, each with its own replay clock, state and approvals. Four further datasets are planned (see
[Datasets](#datasets)). The methods and their evidence are in tm-cyber-lab; every result here is a
scoped demonstration (dataset, period, size).

![The dashboard replaying APIGraph month by month](docs/media/dashboard.gif)

The dashboard in playback mode over the full APIGraph replay, January 2013 to December 2018; the picker
at the top switches to Datadog. It shows F1 per detector and version at the max-F1 cut-off chosen on
held-out 2012 apps, the gain from updating, attribution drift against its noise floor and the events,
then the report of December 2018 and the Agents tab.

## One period of a replay

```mermaid
flowchart LR
    data[("one period<br/>APIGraph, AndroZoo: a month of apps<br/>Datadog: a quarter of packages")] --> scores
    subgraph dagster["Dagster: one run per period"]
        scores["scores<br/>3 detectors x 3 arms"] --> detection["detection<br/>precision, recall, F1"]
        detection --> drift["drift<br/>top-100 attributions<br/>vs noise floor"]
        drift --> alert["alert"]
        alert --> learn["learn<br/>incremental and retrain arms"]
        learn --> summary["summary<br/>template + LLM"]
        summary --> agents["agents<br/>rules; an LLM for unknown failures"]
    end
    agents --> state[("DuckDB state<br/>per dataset")]
    state --> dashboard["Streamlit dashboard"]
    learn -- "retrain proposed<br/>+ the retrain panel's case" --> n8n["n8n approval form"]
    n8n -- "approve / reject" --> decision["Dagster job: decision"]
    decision --> state
```

| step | what it does |
|---|---|
| scores | applies pending approval decisions, then scores the period's rows with every detector and arm |
| detection | the labels arrive: precision, recall and F1 at the default rule (margin > 0) and at the max-F1 cut-off chosen on held-out training rows |
| drift | attributions of the period's explained rows; the set of the 100 features with the largest mean absolute attribution is compared with the same set on held-out training rows (Jaccard distance). On APIGraph and AndroZoo the noise floor is the 95th percentile of that distance between 1,200 random draws of held-out rows |
| alert | raised when the distance stays above its floor for two periods (APIGraph and AndroZoo), or when F1 at the held-out cut-off falls 15 points below its held-out value |
| learn | the incremental arm learns the period; the retrain arm proposes a candidate while its alert is active, with the retrain panel's case |
| summary | a template text per detector and arm, and a summary of the period from each configured language model; every number in a model's draft must occur in the facts it was given |
| agents | alert triage and the ops check (the retrain panel runs in the learn step): rules decide, and a language model is asked only for failures that no known signature explains, or for comparison; every verdict is scored on the next period (see [Agents](#agents)) |

The three datasets differ in these settings:

| | APIGraph | AndroZoo | Datadog |
|---|---|---|---|
| rows | Android apps, Drebin features | Android apps, Drebin features | PyPI packages, token features of their Python files |
| training pool | apps from 2012 | apps from 2019 | packages published before July 2023 |
| replay | month by month, January 2013 to December 2018 | month by month, January 2020 to December 2021 | quarter by quarter, 2023Q3 to 2026Q2 |
| retrain window | last 12 months | last 12 months | last 4 quarters |
| retrain proposals | at least 6 months apart | at least 6 months apart | at least 2 quarters apart |
| retrain approval | in n8n, or after a 5-minute timeout | after a 1-minute timeout; nobody answers the forms in this replay | in n8n, or after a 5-minute timeout |
| explained rows per period | 500 apps (450 goodware, 50 malware) | 500 apps as for APIGraph; the four months with fewer apps (2021-02, 2021-06, 2021-11, 2021-12) are explained in full | every package, for the code view |
| drift alert | distance from the training data above its noise floor two months running | as for APIGraph, except in those four months: their distance is shown without a floor comparison | none: quarters hold 18 to 922 packages, too uneven for one floor; the distance is shown |

## Detectors and learning arms

| | frozen | retrain | incremental |
|---|---|---|---|
| what happens after a period | nothing: the model trained on the training pool | on an alert, a candidate is trained on the labelled periods of the retrain window (with the training pool while fewer exist) and proposed; it replaces the model once approved in n8n, or after a timeout | the model learns the period's labelled rows |
| Tsetlin machine (FPTM) | | retrained from scratch | 5 more epochs from the saved automata |
| XGBoost | | retrained from scratch | 100 more boosting rounds |
| logistic regression | | retrained from scratch | refit with the L2 penalty centred on the previous weights |

The three detectors are trained on the same splits, with the same threshold rule and the same
noise-floor protocol, and all three are reported. Attributions are exact for the Tsetlin machine
(closed form) and for logistic regression; XGBoost uses interventional TreeSHAP against a stated
background of 100 training rows.

F1 on the dashboard, in the Datadog table below and in the F1 alerts is taken at the max-F1 cut-off
chosen on held-out training rows. On two Android corpora (APIGraph and LAMDA), tm-cyber-lab found that
this rule favours the Tsetlin machine: its cut-off carries over to later periods with a smaller loss of
F1 than the cut-offs of gradient-boosted trees. With a cut-off that matches the predicted positive rate,
the trees' gap to the best possible cut-off falls from 18.97 to 1.78 F1 (LightGBM on LAMDA), and they
have the higher mean F1 on both corpora
([calibration-check](https://github.com/Lukasz-G/tm-cyber-lab/tree/277531a21dd4eae4a585756935b53063f72d48b3/research/calibration-check),
[threshold-bias](https://github.com/Lukasz-G/tm-cyber-lab/tree/277531a21dd4eae4a585756935b53063f72d48b3/research/threshold-bias)).
In the [apigraph-drift-reference](demos/apigraph-drift-reference/) demonstration, the frozen models'
mean monthly F1 in 2016 is 63.2 (FPTM) and 49.5 (XGBoost) at the held-out cut-off, and 58.8 and 62.5 at
the default rule (margin > 0). The replays have not been scored with a rate-matched cut-off, so a higher
F1 for FPTM than for XGBoost here does not show better detection.

## Package screening

![Package screening: attributions drawn over the code of a malicious and a benign package](docs/media/screening.gif)

Malicious packages from [Datadog's dataset](https://github.com/DataDog/malicious-software-packages-dataset)
and random PyPI packages published in the same quarters, matched in size
([dataset card](datasets/datadog/DATASET_CARD.md)). The three detectors learn from the tokens of each
package's Python files (modules imported, names and calls, classes of string literals) on the packages
published before July 2023, and score every later package. The page draws each detector's attributions
over the code: a line is red when its features push the package towards malicious, blue when they push
towards benign. FPTM attributions are exact (closed form); XGBoost uses interventional TreeSHAP; both
against the same 100 training packages, and each feature's attribution is split equally over its
occurrences. The source is read in memory from the published archives and never run; URLs, IP addresses,
e-mail addresses, names and encoded strings are masked before display.

The GIF shows aiopbotocore 0.1.0 (named like aiobotocore), whose install hook downloads a file and starts
it, then py-chromedriver-autoinstaller 1.0.0, a benign package that also calls PowerShell: that line is
red, the rest of the package is not, and all three detectors call it benign.

The page shows the platform's three arms on the Datadog quarters. The frozen model is never updated. The
retrain arm trains a new model from scratch on the last four quarters when F1 falls 15 points below the
current model's held-out F1, at most once every two quarters. In the batch build behind the table below,
every retrain is approved at once; on the platform a person approves it in n8n, or the timeout does. The
incremental arm learns each quarter's packages. Every quarter is scored, and explained, by the model
version current at its start; its labels are learned only afterwards. The 1,000 features are chosen
once, on the packages before July 2023, and are the same for every arm and version.

F1 of the malicious class per quarter of publication, at the max-F1 cut-off of the model version that
scored the quarter, chosen on 10% of that version's training packages held out (the incremental arm
chooses it again on the original held-out packages):

| period | malicious / benign | FPTM frozen | FPTM retrain | FPTM incremental | XGBoost frozen | XGBoost retrain | XGBoost incremental | LR frozen | LR retrain | LR incremental |
|---|---|---|---|---|---|---|---|---|---|---|
| held-out training packages (2022Q4-2023Q2) | 139 / 273 | 97.8 | | | 98.2 | | | 96.7 | | |
| 2023Q3 | 8 / 16 | 85.7 | 85.7 | 85.7 | 85.7 | 85.7 | 85.7 | 85.7 | 85.7 | 85.7 |
| 2023Q4 | 6 / 12 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2024Q1 | 25 / 51 | 81.0 | 80.0 | 87.5 | 77.3 | 80.0 | 77.3 | 83.7 | 82.6 | 83.7 |
| 2024Q2 | 72 / 145 | 88.4 | 89.1 | 87.0 | 84.4 | 83.8 | 83.2 | 91.7 | 89.9 | 93.3 |
| 2024Q3 | 108 / 215 | 77.8 | 77.6 | 86.4 | 69.7 | 74.6 | 81.4 | 85.4 | 81.3 | 90.9 |
| 2024Q4 | 317 / 605 | 95.6 | 95.7 | 96.6 | 92.1 | 97.0 | 96.4 | 95.7 | 96.0 | 96.6 |
| 2025Q1 | 66 / 134 | 48.3 | 73.9 | 74.3 | 77.5 | 78.3 | 76.8 | 57.4 | 74.8 | 75.4 |
| 2025Q2 | 128 / 240 | 75.8 | 88.2 | 87.9 | 68.1 | 88.2 | 85.2 | 87.7 | 87.2 | 78.3 |
| 2025Q3 | 48 / 100 | 84.3 | 76.9 | 85.7 | 76.4 | 73.7 | 84.3 | 90.9 | 88.4 | 92.1 |
| 2025Q4 | 72 / 139 | 73.7 | 76.8 | 80.0 | 67.8 | 70.3 | 76.0 | 73.5 | 71.9 | 85.0 |
| 2026Q1 | 117 / 217 | 40.8 | 70.5 | 72.0 | 45.8 | 52.8 | 69.1 | 47.8 | 47.4 | 67.0 |
| 2026Q2 | 97 / 179 | 52.2 | 75.5 | 72.7 | 33.1 | 64.4 | 54.0 | 52.6 | 62.9 | 84.9 |

The frozen detectors decay as new campaigns appear. The incremental arm has a higher F1 than its frozen
model in 9 (FPTM), 7 (XGBoost) and 8 (LR) of the 12 quarters, and a lower one in 1, 2 and 1. Retraining
helps less: higher in 7, 8 and 3 quarters, lower in 3, 2 and 7. After the first retrain, a retrained model
learns only the last four quarters, 571 to 1,496 packages against 3,710 for the frozen model. The first
retrain of every detector was set off by 2023Q4, whose 6 malicious packages none of them found. FPTM has a
higher F1 than XGBoost in 8 (frozen), 6 (retrain) and 9 (incremental) of the 12 quarters, XGBoost a higher
one in 2, 2 and 1; these counts are taken at the held-out cut-off (see the caveat under
[Detectors and learning arms](#detectors-and-learning-arms)). Logistic regression in the incremental arm has the highest F1, or shares it, in 7 of the
12 quarters; in 2 of them all nine models tie. Most packages were found by one rule set (GuardDog), so
these numbers describe this set, not PyPI malware in general (see the card's known biases).

The same quarters run on the platform as a Dagster replay, each retrain approved after its 5-minute
timeout. The replay and this table draw the same held-out packages, backgrounds and training orders, and
their F1 agrees in all 108 quarter, detector and arm cells.

## Agents

Three agent roles read the replay state and give verdicts; none of them can change it:

- alert triage escalates, watches or closes each new alert;
- a retrain panel argues for and against each retrain candidate, and its case goes into the approval
  form;
- an ops check diagnoses platform failures.

Each role has two rule baselines (one for the ops check), which cost no tokens. A language model, where
a role has one, receives all of a period's cases for that role in one call, at low reasoning effort.
Its answer is checked by code before it is stored. Every verdict, from a rule or a model, is scored on
the next period. A triage verdict is right if an escalated alert is still below its line one period
later, or a watched or closed one has cleared. A panel verdict is right if an approved candidate's F1 is
at least that of the version it replaces, or a rejected one's is lower. Details:
[docs/platform.md](docs/platform.md#agents).

![The dashboard's Agents tab on Datadog, 2026Q1: each role's record next to its rule baselines, the quarter's verdicts, and what the models were given and answered](docs/media/agents.gif)

We ran the three finished replays with Claude Sonnet and Claude Haiku: APIGraph (72 months), Datadog
(12 quarters) and AndroZoo (24 months). AndroZoo ran after the change to the panel's facts described
below. The table gives the share of verdicts that were right; the number of scored verdicts is in
brackets.

| role | replay | Sonnet | Haiku | rule: always act | rule: second baseline |
|---|---|---|---|---|---|
| retrain panel | APIGraph | 53.8 (26) | 42.9 (28) | 96.4 (28), always approve | 96.4 (28), held-out F1 |
| retrain panel | Datadog | 21.4 (14) | 28.6 (14) | 78.6 (14), always approve | 78.6 (14), held-out F1 |
| retrain panel | AndroZoo | 54.5 (11) | 16.7 (12) | 91.7 (12), always approve | 91.7 (12), held-out F1 |
| alert triage | APIGraph | 29.1 (55) | 38.6 (57) | 68.4 (57), always escalate | 64.9 (57), by arm |
| alert triage | Datadog | 53.6 (28) | 48.6 (37) | 48.6 (37), always escalate | 51.4 (37), by arm |
| alert triage | AndroZoo | 35.6 (73) | 53.4 (73) | 63.0 (73), always escalate | 65.8 (73), by arm |

On APIGraph and Datadog, in six of the eight comparisons a model was right less often than the rule
that always acts. The other two, Datadog triage, are ties on the same cases. Haiku escalated all 37
alerts, as the rule does. On the 28 alerts Sonnet triaged, always escalating is also right in 53.6%;
Sonnet escalated 26 of them. Over both roles and both datasets, the models disagreed with the rule that
always acts 131 times and were right in 26.

Approving every candidate was right for 27 of 28 APIGraph candidates and 11 of 14 Datadog candidates:
that many scored at least as well in the next period as the version they would have replaced. Haiku
rejected 18 of 29 APIGraph candidates and 14 of 15 Datadog candidates; Sonnet rejected 12 of 27 and
11 of 15. In APIGraph triage both models answered "watch" to most alerts (Sonnet 44 of 56, Haiku 33 of
58), while 68.4% of the alerts persisted into the next month.

The panel's facts listed the F1 of the version in use under the label "retrain", next to the candidate.
After reading the models' wrong answers, we labelled that series "in use" with its version and asked
both models once more on APIGraph and Datadog. On the same candidates, Sonnet was right 16 times out of
40 (17 before the change) and Haiku 11 times out of 42 (16 before); always approving was right 74 times
out of 82. Of the 52 wrong rejections after the change, 40 gave as their first reason that the
candidate's held-out F1 was not above that of the version in use. Another 10 gave as their first reason
that the candidate had no F1 on a replayed period, which no candidate can have before it is used. The
table above shows the first run. The facts have not been changed since.

Before the AndroZoo replay started, we wrote down five predictions:

1. always approving is right at least as often as each model;
2. on the panel, each model is right in fewer than half of the cases where it rejects;
3. always escalating is right at least as often as each model;
4. in both roles, each model is right in fewer than half of the cases where it disagrees with the rule
   that always acts;
5. in at least 60% of the wrong rejections, the first reason is one of the two above.

All five held. The models disagreed with the rule that always acts 58 times and were right in 9 of
them: on the panel 0 of 4 (Sonnet) and 0 of 9 (Haiku), in triage 5 of 30 and 4 of 15. In 12 of the 13
wrong rejections the first reason was one of the two above.

The two kinds of alert gave different results in AndroZoo triage. On the 42 F1 alerts, always escalating
was right 17 times, Haiku 17 times and Sonnet 14 times. On the 31 drift alerts, always escalating was
right 29 times, Haiku 22 times and Sonnet 12 times. The drift distance of every detector and arm was
above its noise floor in 16 to 20 of the 20 months that have a floor comparison, so a drift alert
almost always persisted into the next month. The drift cases measure that persistence; they do not show
whether the drift mattered for detection (see
[apigraph-drift-reference](demos/apigraph-drift-reference/) for the calibration of the alarm).

Since these results, triage and the panel run on their first rule by default: always escalate, and
held-out F1, whose case goes into the approval form. A model is asked only for comparison. The ops
check keeps Claude Haiku for failures that no known signature explains.

In the first run on APIGraph and Datadog, the 76 Sonnet calls used 177,276 input and 71,394 output
tokens ($1.45 at list price), and the 74 Haiku calls 126,877 and 104,442 ($0.10). On AndroZoo, the 28
Sonnet calls used 72,727 input and 34,394 output tokens ($0.65), and the 29 Haiku calls 54,305 and
52,520 ($0.05). A model's verdicts are missing for a period when its answer failed the check twice:
Sonnet's answers often ran over the 20-word limit or quoted numbers not in its facts.

## Demonstrations

Each demonstration has a run script whose header states the question, scope, arms and pass criterion,
written before the run. Failures stay in the table. Full rows: [demos/INDEX.md](demos/INDEX.md).

| demonstration | question | verdict |
|---|---|---|
| [apigraph-repro](demos/apigraph-repro/) | do the detectors reproduce tm-cyber-lab's per-year F1 on APIGraph, and do the attributions sum to the margin? | PASS under an amended XGBoost tolerance; FAIL under the original |
| [apigraph-drift-floor](demos/apigraph-drift-floor/) | does month-to-month attribution drift of fixed models stay inside a same-month noise floor? | PASS |
| [apigraph-drift-reference](demos/apigraph-drift-reference/) | is the drift alarm calibrated at a fixed class mix, and how far does each month move from the training year? | FAIL: the control alerts at the expected rate for 5 of 12 models only |

## Datasets

Features only, with one exception: for the Datadog packages the Python source is read in memory from
the published encrypted archives, to compute token features and draw the attributions over the code; it
is never unpacked, installed or run. Each dataset is fetched from its publisher by a download script and
is never redistributed here. Each has a card in `datasets/<name>/DATASET_CARD.md`.

| dataset | task | status |
|---|---|---|
| APIGraph (Drebin features, Chen et al. 2023) | Android malware detection, 2012-2018 | on the platform |
| AndroZoo (Drebin features, Chen et al. 2023; same archive as APIGraph) | Android malware detection, 2019-2021 | on the platform |
| Datadog malicious software packages (PyPI), with a matched benign set | malicious package detection from source code, 2022-2026 | on the platform and the screening page |
| BODMAS | Windows PE malware detection, 2019-2020 | next |
| AnoShift (Kyoto-2006+) | network intrusion detection, 2006-2015 | planned |
| PhreshPhish | phishing web pages | planned |
| BETH | host process-event anomalies | planned |

## Running the platform

Requires [uv](https://docs.astral.sh/uv/), Julia 1.11, and Docker for n8n (optional).

```
uv sync
julia --project=julia -e "using Pkg; Pkg.instantiate()"
uv run tmco-up                    # Dagster, both pages and n8n; continues the stopped replays
uv run tmco-up --reset datadog    # starts that dataset's replay anew
```

The APIGraph replay clock starts switched on; switch on `androzoo_replay_clock` or
`datadog_replay_clock` in Dagster (Automation) for the other two. Package data (set `GITHUB_TOKEN` for
a fast download of Datadog's samples):

```
uv run python -m tmcyberops.datasets.datadog download   # malicious PyPI packages, pinned commit
uv run python -m tmcyberops.datasets.datadog benign     # matched random PyPI packages
uv run python -m tmcyberops.datasets.datadog prepare    # token features
uv run python -m tmcyberops.platform.screening build    # optional: the same arms as one batch (4 cores)
```

| service | address |
|---|---|
| dashboard (picker: APIGraph, AndroZoo, Datadog) | http://localhost:8501 |
| package screening | http://localhost:8502 |
| Dagster | http://localhost:3000 |
| n8n | http://localhost:5678 |

The APIGraph features are fetched and prepared by
`uv run python -m tmcyberops.datasets.apigraph download` and `... prepare` (see
[the dataset card](datasets/apigraph/DATASET_CARD.md)); the AndroZoo features by the same commands with
`tmcyberops.datasets.androzoo`, which reuse the APIGraph archive
([card](datasets/androzoo/DATASET_CARD.md)). The AndroZoo replay took about 14 hours on 4 cores, most of
it for the XGBoost retrains on 16,978 features. Language-model summaries are optional: list
the models in `ops/platform.yaml` and put their keys in an untracked `.env`. The layer is provider-agnostic
(LangGraph with LiteLLM). The agents run with every period; `uv run python -m tmcyberops.agents run
--dataset <name>` runs them on a finished replay. Details: [docs/platform.md](docs/platform.md).

## Roadmap

1. More datasets on the platform: BODMAS, then AnoShift; npm packages next to PyPI.
2. More agent roles, each scored against a rule baseline: a cut-off advisor and questions about a
   period next; drift and package explanations after BODMAS.
3. A comparison of language models (Claude, Kimi, Qwen) on the same period summaries.
4. The Tsetlin machine served to agents as an MCP tool.

## Implementation notes

The Tsetlin machine is `TMCore` from [tm-lab](https://github.com/Lukasz-G/tm-lab), pinned to a commit in
`julia/Project.toml`. Python writes binarised feature matrices in the `.tmx` format
([docs/matrix-format.md](docs/matrix-format.md)) and Julia reads them. Tests: `uv run pytest`. GitHub
Actions runs ruff and the tests, with Julia, on every push; no test needs a dataset download.

## Licence

MIT. Dataset licences are given on each dataset card.
