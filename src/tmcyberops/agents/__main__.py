"""Agents from the command line: run them over a finished replay, score them, report, serve the tools.

    uv run python -m tmcyberops.agents run --dataset datadog            every finished period
    uv run python -m tmcyberops.agents run --dataset datadog --period 2026Q1 --force
    uv run python -m tmcyberops.agents run --dataset apigraph --rules-only
    uv run python -m tmcyberops.agents run --dataset datadog --model "Claude Haiku"   compare models
    uv run python -m tmcyberops.agents score --dataset datadog
    uv run python -m tmcyberops.agents reaudit --dataset datadog       rejected answers, today's auditor
    uv run python -m tmcyberops.agents report
    uv run python -m tmcyberops.agents mcp                              MCP server on stdio

Scoring may load replaced model versions to score them on the next period: it runs at the platform's
core limit and below-normal priority.
"""

from __future__ import annotations

import argparse
import sys
import time

from tmcyberops.platform import config, pipeline, state


def below_normal() -> None:
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)


def run(args) -> None:
    from tmcyberops.agents import supervisor

    with config.use(args.dataset):
        cfg = config.load()
        state.init()
        todo = args.period or sorted(state.done_months(), key=config.period_index)
        totals = {"input tokens": 0, "output tokens": 0}
        for month in todo:
            t0 = time.perf_counter()
            out = supervisor.run_period(
                cfg, month, use_llm=not args.rules_only, force=args.force, model=args.model
            )
            for k in totals:
                totals[k] += sum(int(v or 0) for key, v in out.items() if key.endswith(k))
            took = time.perf_counter() - t0
            print(f"{month} ({took:.0f} s): {out.get('brief')}", flush=True)
            for key, v in out.items():
                if key != "brief" and v is not None and not key.endswith("cases"):
                    print(f"    {key}: {v}", flush=True)
        print(f"{args.dataset}: {len(todo)} periods, {totals}", flush=True)


def score(args) -> None:
    from tmcyberops.agents import scoring

    below_normal()
    with config.use(args.dataset):
        cfg = config.load()
        pipeline.limit_cores(cfg)
        print(args.dataset, scoring.score(cfg), flush=True)


def reaudit(args) -> None:
    from tmcyberops.agents import supervisor

    with config.use(args.dataset):
        passed = supervisor.reaudit(config.load())
    print(f"{args.dataset}: {len(passed)} rejected answers pass now")
    for p in passed:
        print(f"    {p}")


def report(args) -> None:
    from tmcyberops.agents import scoring

    for ds in [args.dataset] if args.dataset else config.datasets():
        with config.use(ds):
            t = scoring.table()
        print(f"\n{ds}")
        print(t.to_string(index=False, float_format=lambda x: f"{x:.3f}") if len(t) else "  no verdicts")


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m tmcyberops.agents")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--dataset", required=True, choices=config.datasets())
    r.add_argument("--period", nargs="*", help="periods (default: every finished one)")
    r.add_argument("--rules-only", action="store_true", help="rule baselines only, no model calls")
    r.add_argument("--force", action="store_true", help="ask the models again where they were asked")
    r.add_argument("--model", help="every role on this model (a name from llm.models), to compare models")
    s = sub.add_parser("score")
    s.add_argument("--dataset", required=True, choices=config.datasets())
    ra = sub.add_parser("reaudit", help="check stored rejected answers again with today's auditor")
    ra.add_argument("--dataset", required=True, choices=config.datasets())
    rep = sub.add_parser("report")
    rep.add_argument("--dataset", choices=config.datasets())
    sub.add_parser("mcp")
    args = p.parse_args()
    if args.cmd == "mcp":
        from tmcyberops.agents import mcp_server

        mcp_server.main()
    else:
        {"run": run, "score": score, "reaudit": reaudit, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
