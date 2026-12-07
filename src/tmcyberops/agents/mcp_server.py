"""MCP server `tmco-tools`: the agents' read-only views of the replays, for any MCP client (stdio).

    uv run python -m tmcyberops.agents mcp

Every tool reads one dataset's state through a read-only connection; none can change it. Feature names
pass the injection guard first.
"""

from __future__ import annotations

import math

import pandas as pd
from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from tmcyberops.agents import tools
from tmcyberops.platform import config, state

READ = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)
server = MCPServer(
    "tmco-tools",
    instructions="Read-only views of the tm-cyber-ops replays (APIGraph by month, Datadog by quarter): "
    "metrics, events, model versions, features, agent verdicts. Numbers are as stored; nothing can be changed.",
)


def rows(df: pd.DataFrame) -> list[dict]:
    out = []
    for r in df.to_dict(orient="records"):
        clean = {}
        for k, v in r.items():
            if isinstance(v, float):
                v = None if math.isnan(v) else round(v, 3)
            elif hasattr(v, "isoformat"):
                v = v.isoformat()
            elif hasattr(v, "item"):
                v = v.item()
            clean[k] = v
        out.append(clean)
    return out


@server.tool(annotations=READ)
def datasets() -> list[str]:
    """The datasets on the platform."""
    return config.datasets()


@server.tool(annotations=READ)
def periods(dataset: str) -> list[str]:
    """The finished periods (months or quarters) of a dataset's replay, in order."""
    with config.use(dataset):
        return sorted(state.done_months(), key=config.period_index)


@server.tool(annotations=READ)
def metrics(dataset: str, period: str) -> list[dict]:
    """F1, precision, recall at the held-out cut-off of every detector version in a period."""
    with config.use(dataset):
        return rows(tools.cells(period))


@server.tool(annotations=READ)
def events(dataset: str, period: str) -> list[dict]:
    """Alerts, retrain proposals and promotions of a period."""
    with config.use(dataset):
        return rows(tools.events(period))


@server.tool(annotations=READ)
def versions(dataset: str, model: str, arm: str) -> list[dict]:
    """Every version of a detector arm: training data, rows, held-out F1, status."""
    with config.use(dataset):
        return rows(
            state.query(
                "select version, trained_on, rows, cutoff, heldout_f1_cutoff, status, proposed_month, decided_by "
                "from models where model = ? and arm = ? order by version",
                [model, arm],
            )
        )


@server.tool(annotations=READ)
def features(dataset: str, period: str, model: str, arm: str, kind: str = "top", n: int = 10) -> list[str]:
    """Features that carried a version's malware score in a period (kind: top, entered, left)."""
    with config.use(dataset):
        return tools.features(period, model, arm, kind, min(int(n), 20))[0]


@server.tool(annotations=READ)
def agent_verdicts(dataset: str, period: str) -> list[dict]:
    """What the agents and their rule baselines said in a period, with outcome and score once known."""
    with config.use(dataset):
        return rows(
            state.query(
                "select role, runner, case_id, model, arm, version, kind, verdict, cause, text, outcome, score "
                "from agent_verdicts where month = ? order by role, case_id, runner",
                [period],
            )
        )


def main() -> None:
    server.run("stdio")
