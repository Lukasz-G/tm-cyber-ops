"""Period summaries written by language models, provider-agnostic.

A LangGraph graph fans the period's facts out to every configured model. A model is a name in
ops/platform.yaml (`llm.models`) with a transport:

* `<provider>/<model>`: called through LiteLLM, with its key in an environment variable from the local,
  untracked `.env` (any provider LiteLLM supports: Anthropic, Moonshot, DashScope, ...);
* `claude-cli/<model>`: the Claude Code CLI run headless, so a Claude subscription can stand in until
  API keys are set (CLAUDE_CLI in `.env` is the path to the executable).

Without any configured model the platform keeps the template summary. Each draft is checked before it
is stored: at most `max_lines` lines, and every number in it must occur in the facts the model was
given. A draft that fails the check is asked for once more with the reason; if that fails too, it is
stored with the reason, not shown as a summary.
"""

from __future__ import annotations

import json
import operator
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Annotated, TypedDict

from tmcyberops.paths import REPO

# LiteLLM's bundled price table; it would otherwise fetch one from GitHub at import
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

SYSTEM = (
    "You summarise one {period} of a replay of {subject} for a security analyst. "
    "Write at most {max_lines} short sentences of plain prose, one per line, no headings, no bullet "
    "symbols, no bold. Give the gist, not a list of numbers: at most five numbers in total. "
    "Use only the facts given; copy numbers exactly as written and add no others. Never round, "
    "approximate or bucket a number: no decades such as 'the high eighties', no 'about' or 'roughly' "
    "before a number; to describe a group, quote its exact lowest and highest numbers or use words "
    "only. Compare the three "
    "versions of each detector (frozen since {pool_short}, retrained on approval, learning every {period}) and the "
    "detectors (FPTM, XGBoost, logistic regression); say what changed and what matters. When you name "
    "features, say they contributed most to the model's malware score; never call them malware indicators."
)
NUMBER = re.compile(r"\d+(?:\.\d+)?")


APIGRAPH = dict(period="month", subject="Android malware detection", pool_short="2012")


def context(cfg: dict) -> dict:
    """The dataset's wording for the instructions (platform.yaml `text`)."""
    t = cfg.get("text") or {}
    return {k: t.get(k, v) for k, v in APIGRAPH.items()}


def system(max_lines: int | str, ctx: dict | None = None) -> str:
    return SYSTEM.format(max_lines=max_lines, **(ctx or APIGRAPH))


def prompt(month: str, facts: str, ctx: dict | None = None) -> str:
    return f"{(ctx or APIGRAPH)['period'].capitalize()} {month}.\n\n{facts}"


def given(month: str, facts: str, ctx: dict | None = None) -> str:
    """Everything the model was told: the instructions (which name the training period) and the facts."""
    return system("{max_lines}", ctx) + "\n" + prompt(month, facts, ctx)


class Summaries(TypedDict):
    month: str
    facts: str
    ctx: dict
    drafts: Annotated[dict, operator.or_]


def available(cfg: dict) -> dict[str, dict]:
    """The configured models whose key (or CLI path) is set, after reading the untracked .env."""
    try:
        from dotenv import load_dotenv

        load_dotenv(REPO / ".env")
    except ImportError:
        pass
    llm = cfg.get("llm") or {}
    use = llm.get("summarise_with") or []
    models = llm.get("models") or {}
    return {n: models[n] for n in use if n in models and os.environ.get(models[n].get("key_env", ""), "")}


def check(text: str, facts: str, max_lines: int) -> str | None:
    """None if the draft passes, else the reason it fails."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return "empty"
    if len(lines) > max_lines:
        return f"{len(lines)} lines (at most {max_lines})"
    known = set(NUMBER.findall(facts))
    unknown = sorted(set(NUMBER.findall(text)) - known)
    if unknown:
        return "numbers not in the facts: " + ", ".join(unknown[:5])
    return None


def cli_path() -> str:
    """CLAUDE_CLI if that file exists; else `claude` on the PATH; else the newest CLI that a VS Code
    extension update left in a new versioned folder."""
    configured = os.environ.get("CLAUDE_CLI", "")
    if configured and os.path.exists(configured):
        return configured
    found = shutil.which("claude")
    if found:
        return found
    ext = Path.home() / ".vscode" / "extensions"
    binaries = sorted(
        ext.glob("anthropic.claude-code-*/resources/native-binary/claude*"), key=os.path.getmtime
    )
    if binaries:
        return str(binaries[-1])
    raise FileNotFoundError(f"Claude CLI not found (CLAUDE_CLI={configured!r})")


def claude_cli(
    model: str, system: str, prompt: str, timeout: float, effort: str | None = None
) -> tuple[str, dict]:
    """One answer from the Claude Code CLI, headless, with no tools and no project settings, and its
    token use (input counts cached and newly cached tokens too: the CLI adds its own system text).
    `effort` (low, medium, high) bounds the model's thinking, which is most of a short answer's output."""
    cmd = [
        cli_path(), "-p", "--model", model, "--system-prompt", system, "--tools", "",
        "--setting-sources", "", "--strict-mcp-config", "--no-session-persistence",
        "--disable-slash-commands", "--output-format", "json",
    ]  # fmt: skip
    if effort:
        cmd += ["--effort", effort]
    r = subprocess.run(
        cmd, input=prompt, capture_output=True, text=True, encoding="utf-8", errors="replace",
        cwd=tempfile.gettempdir(), timeout=timeout,
    )  # fmt: skip
    out = json.loads(r.stdout or "{}")
    if r.returncode != 0 or out.get("is_error"):
        raise RuntimeError(f"claude CLI failed: {(out.get('result') or r.stderr)[-300:]}")
    u = out.get("usage") or {}
    usage = dict(
        input_tokens=int(u.get("input_tokens", 0))
        + int(u.get("cache_creation_input_tokens", 0))
        + int(u.get("cache_read_input_tokens", 0)),
        output_tokens=int(u.get("output_tokens", 0)),
        cost_usd=float(out.get("total_cost_usd") or 0.0),
    )
    return out.get("result", ""), usage


def complete_with_usage(spec: dict, system: str, prompt: str) -> tuple[str, dict]:
    """The model's answer and {input_tokens, output_tokens, cost_usd}."""
    timeout = float(spec.get("timeout_s", 60))
    transport, _, model = spec["litellm"].partition("/")
    if transport == "claude-cli":
        return claude_cli(model, system, prompt, timeout, spec.get("effort"))
    import litellm

    extra = {"reasoning_effort": spec["effort"], "drop_params": True} if spec.get("effort") else {}
    resp = litellm.completion(
        model=spec["litellm"],
        messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        max_tokens=int(spec.get("max_tokens", 400)),
        timeout=timeout,
        **extra,
    )
    try:
        cost = float(litellm.completion_cost(completion_response=resp))
    except Exception:  # a model missing from LiteLLM's price table
        cost = 0.0
    u = resp.usage
    usage = dict(input_tokens=int(u.prompt_tokens), output_tokens=int(u.completion_tokens), cost_usd=cost)
    return resp.choices[0].message.content or "", usage


def complete(spec: dict, system: str, prompt: str) -> str:
    return complete_with_usage(spec, system, prompt)[0]


def retry_prompt(month: str, facts: str, reason: str, ctx: dict | None = None) -> str:
    return (
        f"{prompt(month, facts, ctx)}\n\nYour previous draft was rejected ({reason}). Write it again: copy "
        "every number exactly from the facts above, and use words where you would round."
    )


def draft(spec: dict, month: str, facts: str, max_lines: int, ctx: dict | None = None) -> dict:
    """{"text", "rejected"}; a draft that fails the check is asked for once more, with the reason.
    The check is always against what the first prompt gave (the reason's numbers are not facts)."""
    instructions, known = system(max_lines, ctx), given(month, facts, ctx)
    try:
        text = complete(spec, instructions, prompt(month, facts, ctx)).strip()
        reason = check(text, known, max_lines)
        if reason:
            text = complete(spec, instructions, retry_prompt(month, facts, reason, ctx)).strip()
    except Exception as e:  # a provider error must not fail the month
        return {"text": "", "rejected": f"call failed: {type(e).__name__}: {e}"[:300]}
    return {"text": text, "rejected": check(text, known, max_lines)}


def _node(name: str, spec: dict, max_lines: int):
    def run(s: Summaries) -> dict:
        return {"drafts": {name: draft(spec, s["month"], s["facts"], max_lines, s["ctx"])}}

    return run


def summarise(cfg: dict, month: str, facts: str) -> dict[str, dict]:
    """{model name: {"text", "rejected"}} for every available model; {} when none is configured."""
    models = available(cfg)
    if not models:
        return {}
    from langgraph.graph import END, START, StateGraph

    max_lines = int((cfg.get("llm") or {}).get("max_lines", 4))
    g = StateGraph(Summaries)
    for name, spec in models.items():
        g.add_node(name, _node(name, spec, max_lines))
        g.add_edge(START, name)
        g.add_edge(name, END)
    out = g.compile().invoke({"month": month, "facts": facts, "ctx": context(cfg), "drafts": {}})
    return out["drafts"]
