# The monitoring platform

Each dataset is replayed period by period: APIGraph month by month, 2013-01 to 2018-12; Datadog's PyPI
packages quarter by quarter, 2023Q3 to 2026Q2. FPTM, XGBoost and logistic regression run in three
learning arms each. Dagster runs the periods, a Streamlit dashboard shows the results as they arrive,
n8n carries alerts and approvals, and language models can summarise each period.

```
uv run tmco-up                    # start everything, or continue the stopped replays
uv run tmco-up --reset datadog    # start that dataset's replay anew
```

| service | address | what it shows |
|---|---|---|
| dashboard | http://localhost:8501 | per dataset (picker at the top): F1 per period, drift from the reference, features entering and leaving the top 100, summaries, alerts, approvals, model versions, agents' verdicts and their cost |
| package screening | http://localhost:8502 | Datadog: each package's verdicts and the attributions drawn over its code, from the replay (or the batch build before the replay starts) |
| Dagster | http://localhost:3000 | per dataset: the set-up run, one run per period, the replay clock (sensor `<dataset>_replay_clock`) |
| n8n | http://localhost:5678 | the alert flow and its approval forms (Docker; create the local owner account on first visit to edit the flow) |

Set `TMCO_DATA` when the datasets are not under `data/` (see each `datasets/<name>/DATASET_CARD.md`).
Configuration lives in `ops/platform.yaml`: the top level holds what every dataset shares, `datasets:`
each dataset's overrides. Each dataset's state, models and per-period arrays live in
`work/platform/<dataset>/`, Dagster's run storage in `work/platform/dagster_home/`. The first dataset's
replay clock starts switched on, the others switched off (Dagster, Automation). Dagster runs below
normal priority, with `cores` threads for the models.

## Datasets

| | APIGraph | Datadog |
|---|---|---|
| rows | Android apps, Drebin features | PyPI packages, token features of their Python files |
| training pool | 2012 | packages published before 2023-07 |
| period | month | quarter (months hold too few packages) |
| retrain window | last 12 months | last 4 quarters |
| proposals at least | 6 months apart | 2 quarters apart |
| explained rows per period | 500 (450 clean, 50 malware) | every package (the code view needs them) |
| drift alert | distance above its floor 2 months running | none: quarters hold 18 to 922 packages, too uneven for one floor; the distance is shown |

## One period

| step | what it does |
|---|---|
| scores | applies approval decisions, then computes the margin of every model and arm on the period's rows |
| detection | the period's labels arrive: precision, recall and F1 at the default rule (margin > 0) and at the max-F1 cut-off chosen on the model's held-out rows |
| drift | attributions of the period's explained rows against the model's background; distance of their top-100 feature set from the model's reference rows and from the previous period |
| alert | an alert is raised when the distance from the reference stays above its floor (where the dataset has one), or when F1 at the held-out cut-off falls 15 points below its held-out value; raised alerts go to n8n |
| learn | the incremental arm learns the period; the retrain arm proposes a candidate while its alert is active, with the retrain panel's case |
| summary | one template text per model and arm, and one summary of the period per configured language model |
| agents | rule baselines for alert triage and ops (the retrain panel ran in the learn step), then one model call per role that has a model |
| agent_scores | outcome and score of earlier verdicts whose next period is now done |

The replay clock starts the next period once the previous one has finished (at most every
`replay.interval_seconds`) and no retrain candidate waits for a decision: a proposal holds the replay
until it is approved or rejected, or until `retrain.approval_timeout_minutes` pass. Every decision
therefore applies from the next period on. Pause a clock in Dagster to stop its replay. A failed
period stops the replay until it is re-executed from the Dagster UI. Runs of all datasets share one
queue: a clock waits while any run is in progress.

## Learning arms

| arm | after period t |
|---|---|
| frozen | nothing: the model trained on the training pool |
| retrain | while the arm's alert is active, a candidate is trained from scratch on the last labelled periods of the window (with the training pool while fewer exist) and proposed; n8n sends an approval form, and the candidate replaces the current model when approved, or by itself after `retrain.approval_timeout_minutes` |
| incremental | FPTM trains 5 more epochs from its saved automata on the period's rows; XGBoost adds 100 boosting rounds on them; logistic regression is refitted on them with the L2 penalty centred on its previous weights |

A retrained model gets its own held-out rows (10% of its training rows, stratified), cut-off, background
and reference (with its own floor where the dataset has one). An incremental model keeps the pool's
held-out rows: its cut-off is chosen again on them and its reference rows are explained again, while the
reference floor stays the pool model's.

## Drift: what the lines mean

The reference distance compares the period's top-100 set with that of held-out rows from the model's
training data. On APIGraph its floor is the 95th percentile of the same distance for 1,200 draws of
other held-out rows, so a month above the floor differs from the training data more than 500-row
samples of the training data differ among themselves. The distance from the previous period has no
calibrated floor: in [demos/apigraph-drift-reference](../demos/apigraph-drift-reference/) the
month-to-month alarm at k=100 did not reach a stable false-alarm rate. Datadog has no floor at all.

## Language models

Summaries come from a LangGraph graph with one node per configured model. A model given as
`<provider>/<model>` is called through LiteLLM, so any provider LiteLLM supports can be used; a model
given as `claude-cli/<model>` runs the Claude Code CLI headless, so a Claude subscription can stand in
until API keys are set. List the models in `llm.summarise_with` and put keys (or `CLAUDE_CLI`, the path
to the CLI) in `tm-cyber-ops/.env` (ignored by git), for example `ANTHROPIC_API_KEY=...`. The
instructions name the dataset, its period and its training pool (`text` in platform.yaml). Each draft is
checked before it is shown: at most `llm.max_lines` lines, and every number in it must occur in the
facts the model received. Without keys the dashboard shows the template summaries only.

## Approvals

The n8n flow (`ops/n8n/tmco-alerts.json`, installed by `tmco-up`) acknowledges every alert. For a
retrain proposal it answers with the link of an approval form, which the dashboard shows next to the
candidate. The form carries the retrain panel's case (see Agents). Submitting the form launches the
Dagster job `decision` with the dataset, model and version, which records the answer; the next period
applies it.

## Agents

Agents read the replay state and give verdicts; they change nothing. Rules come first, and a language
model is asked once per role and period, with all of that period's cases in one call. Every verdict is
stored with its token count and cost, and is judged on the next period. Rule baselines get the same
cases and are judged the same way, so a model's verdicts can be compared with rules that cost no tokens.

| role | cases | the model's verdict | rule baselines | right when, on the next period |
|---|---|---|---|---|
| alert triage | new F1 and drift alerts | cause, and escalate, watch or close | `always-escalate` (every alert goes to a person); `by-arm` (versions that never learn are escalated, learning ones watched) | escalated and the alerted version is still below its line (drift: above its floor), or not escalated and it cleared |
| retrain panel | retrain candidates | case for, case against, approve or reject | `held-out` (approve when the candidate's held-out F1 is at least the F1 of the version in use in the proposal period); `always-approve` (what the timeout does) | approved and the candidate's F1 is at least the replaced version's, or rejected and it is lower |
| ops | events n8n did not receive, rejected or failed summaries, failed agent calls, failed Dagster runs | cause and fix, only for failures no known signature explains | `signatures` (known failures, diagnosed by pattern) | the same check passes |

What is code, not a model:

* **Supervisor**: routes the period's cases, keeps each model's budget per period
  (`agents.budget`: calls and input tokens; a role over budget runs its rules only) and writes the
  period's brief from the verdicts.
* **Injection guard**: names, identifiers and metadata written by a package's author reach a model
  only as checked short fields. Addresses are masked; instruction-like text is withheld, and the
  withholding is recorded with the call. No package source text goes to a model.
* **Auditor**: an answer must be JSON with one entry per case and allowed values. Each text must
  stay within its word limit, use only numbers present in the facts given, and state no direction its
  numbers contradict. Rounding words, "malware indicator" and addresses are refused. A rejected
  answer is asked for once more with the reasons, then stored as rejected.

The facts are compact tables: every version's F1 now and in the previous period, with its alert line;
the period's size against earlier ones; features new in the top 100 of the alerted versions; the
candidates' training data and held-out F1; the retrain arm's F1 is labelled with the version in use, so
that it is not read as the candidate's. Each role's model and reasoning effort are set in
`agents.roles` (`effort: low`, because thinking is most of a short answer's output tokens). By default
alert triage and the retrain panel have no model: their first rule decides (`always-escalate`;
`held-out`, whose case goes into the approval form), and `--model` asks a model on the same cases for
comparison. Ops keeps Claude Haiku for failures that no known signature explains.
The retrain panel runs inside the learn step, before the proposal goes to n8n. The other roles run in
the Dagster asset `agents` after the summary. `agent_scores` then scores the verdicts of earlier
periods.

```
uv run python -m tmcyberops.agents run --dataset datadog          # every finished period
uv run python -m tmcyberops.agents run --dataset datadog --model "Claude Haiku"   # a model, same cases
uv run python -m tmcyberops.agents score --dataset datadog
uv run python -m tmcyberops.agents report
uv run python -m tmcyberops.agents mcp                            # the read-only tools over MCP (stdio)
```

The dashboard's Agents tab shows each role's record next to its rule baselines (share right, calls,
tokens, cost) and the period's verdicts, with the facts and answers of its model calls.

`reaudit` checks stored rejected answers again with the current auditor, without a model call. A model
that corrects itself and writes a second JSON object is taken at its last object.

Results on the three finished replays (Claude Sonnet and Claude Haiku, low effort) are in the README.
On all three replays the rule that always acts (approve every candidate, escalate every alert) was right
at least as often as either model, so rules decide triage and the panel by default.
