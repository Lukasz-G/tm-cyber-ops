"""Dagster definitions: per dataset, the set-up on its training pool, the period pipeline and a replay clock.

    dagster dev -m tmcyberops.platform.definitions        (started by `tmco-up`)

Every dataset in ops/platform.yaml gets assets under its own key prefix (`apigraph/scores`,
`datadog/scores`, ...), a set-up job, a period job partitioned by its months or quarters, and a replay
clock (a sensor). A period's run executes eight assets in order: scores -> detection and drift -> alert ->
learn -> summary -> agents -> agent_scores. The clock starts the next period once the previous one has finished and no retrain
candidate waits for a decision (at most the approval timeout); pause a clock in the Dagster UI to stop
that replay. A failed period stops its replay until it is re-executed. The first dataset's clock starts
switched on, the others switched off.
"""

from __future__ import annotations

import dagster as dg

from tmcyberops import agents
from tmcyberops.platform import config, pipeline, state

ACTIVE = [
    dg.DagsterRunStatus.QUEUED,
    dg.DagsterRunStatus.NOT_STARTED,
    dg.DagsterRunStatus.STARTING,
    dg.DagsterRunStatus.STARTED,
]
STEPS = [
    ("scores", ["setup"], pipeline.step_scores,
     "Apply approval decisions, then margins of every model and arm on the period's rows."),
    ("detection", ["scores"], pipeline.step_detection,
     "Precision, recall and F1 at the default rule and the held-out cut-off."),
    ("drift", ["scores"], pipeline.step_drift,
     "Attributions of the period's explained rows; top-100 distance from the reference and the previous period."),
    ("alert", ["detection", "drift"], pipeline.step_alert, "Raise or clear alerts; send raised ones to n8n."),
    ("learn", ["alert"], pipeline.step_learn,
     "Incremental arm learns the period; retrain arm proposes a candidate while its alert is active."),
    ("summary", ["learn"], pipeline.step_summary, "A short text per model and arm; marks the period done."),
    ("agents", ["summary"], agents.step_agents,
     "Agents: rule baselines and one model call per role (triage, retrain panel, ops) within the budget."),
    ("agent_scores", ["agents"], agents.step_scores, "Scores of earlier agent verdicts on this period."),
]  # fmt: skip


def waiting_for_decision(cfg: dict) -> bool:
    """A retrain candidate waits for the n8n form and its timeout has not passed."""
    pending = state.query("select model, arm, version, ts from models where status = 'pending'")
    timeout = 60 * float(cfg["retrain"]["approval_timeout_minutes"])
    for _, r in pending.iterrows():
        decided = state.query(
            "select 1 from decisions where model = ? and arm = ? and version = ?",
            [r["model"], r["arm"], int(r["version"])],
        )
        if not len(decided) and (state.now() - r["ts"]).total_seconds() <= timeout:
            return True
    return False


def dataset_definitions(ds: str, first: bool):
    cfg = config.load(ds)
    periods = config.periods(cfg)
    parts = dg.StaticPartitionsDefinition(periods)
    word = cfg["text"]["period"]

    @dg.asset(name="setup", key_prefix=[ds], group_name=f"{ds}_setup",
              description=f"Train every model on the {cfg['text']['pool']}; held-out cut-off and drift reference.")  # fmt: skip
    def setup() -> dg.MaterializeResult:
        with config.use(ds):
            state.init()
            rows = pipeline.bootstrap(config.load())
        meta = {
            f"{r['model']} held-out F1": round(r["heldout_f1"], 1) for r in rows if r["arm"] == cfg["arms"][0]
        }
        return dg.MaterializeResult(metadata=meta)

    def period_asset(name: str, deps: list, fn, description: str):
        @dg.asset(name=name, key_prefix=[ds], partitions_def=parts, group_name=f"{ds}_{word}",
                  deps=[dg.AssetKey([ds, d]) for d in deps], description=description)  # fmt: skip
        def _asset(context) -> dg.MaterializeResult:
            with config.use(ds):
                c = config.load()
                pipeline.limit_cores(c)
                extra = {"instance": context.instance} if fn is agents.step_agents else {}
                out = fn(c, context.partition_key, **extra)
            return dg.MaterializeResult(metadata={k: v for k, v in out.items() if v is not None})

        return _asset

    assets = [setup] + [period_asset(n, d, f, desc) for n, d, f, desc in STEPS]
    setup_job = dg.define_asset_job(f"{ds}_setup", selection=dg.AssetSelection.groups(f"{ds}_setup"),
                                    executor_def=dg.in_process_executor)  # fmt: skip
    period_job = dg.define_asset_job(f"{ds}_{word}", selection=dg.AssetSelection.groups(f"{ds}_{word}"),
                                     executor_def=dg.in_process_executor)  # fmt: skip

    @dg.sensor(
        name=f"{ds}_replay_clock",
        jobs=[setup_job, period_job],
        minimum_interval_seconds=int(cfg["replay"]["interval_seconds"]),
        default_status=dg.DefaultSensorStatus.RUNNING if first else dg.DefaultSensorStatus.STOPPED,
        description=f"Replay clock of {cfg['text']['label']}: one {word} at a time, in order.",
    )
    def clock(context):
        active = context.instance.get_runs(filters=dg.RunsFilter(statuses=ACTIVE))
        if active:
            return dg.SkipReason(f"run {active[0].run_id[:8]} in progress")
        with config.use(ds):
            rid = state.init()
            if not state.models_ready():
                return dg.RunRequest(run_key=f"{rid}-setup", job_name=setup_job.name)
            if waiting_for_decision(cfg):
                return dg.SkipReason("a retrain candidate waits for a decision")
            done = state.done_months()
        todo = [p for p in periods if p not in done]
        if not todo:
            return dg.SkipReason("replay finished")
        return dg.RunRequest(run_key=f"{rid}-{todo[0]}", job_name=period_job.name, partition_key=todo[0])

    return assets, [setup_job, period_job], [clock]


@dg.op(
    config_schema={
        "dataset": dg.Field(str, default_value=config.DEFAULT),
        "model": str,
        "arm": dg.Field(str, default_value="retrain"),
        "version": int,
        "decision": str,
        "decided_by": dg.Field(str, default_value="n8n form"),
    }
)
def record_decision(context) -> None:
    c = dict(context.op_config)
    with config.use(c.pop("dataset")):
        pipeline.record_decision(**c)


@dg.job(description="Record an approval decision on a retrain candidate (launched by n8n).")
def decision():
    record_decision()


ASSETS, JOBS, SENSORS = [], [decision], []
for i, name in enumerate(config.datasets()):
    a, j, s = dataset_definitions(name, first=i == 0)
    ASSETS += a
    JOBS += j
    SENSORS += s

defs = dg.Definitions(assets=ASSETS, jobs=JOBS, sensors=SENSORS)
