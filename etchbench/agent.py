"""Claude Agent SDK runner: Opus 5.5 tunes the etch recipe through one in-process MCP tool.

    run_agent ──► query(USER or "Continue.", options) ──► Claude Code CLI ──► Opus 5.5
                                                               │ tool_use
    EtchTool.__call__  ◄── mcp__etch__run_etch_process ◄───────┘
      gate (sync) → objective (sync) → runlog.append(records)

Every SDK message is appended to <run_id>.messages.jsonl, and the summary is always written,
so a rate-limited run resumes from its session_id on the next invocation.
"""
import asyncio
import json
import math
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from claude_agent_sdk import (AssistantMessage, ClaudeAgentOptions, CLIConnectionError,
                              ProcessError, RateLimitEvent, ResultMessage, SystemMessage,
                              TextBlock, ToolResultBlock, ToolUseBlock, UserMessage,
                              create_sdk_mcp_server, query, tool)

from etchbench import runlog, sim
from etchbench.runlog import RunPaths, RunSpec
from etchbench.sim import EvalResult, Spec
from etchbench.space import KNOBS

MODEL = "claude-opus-5-5"
TOOL_NAME = "run_etch_process"
ALLOWED_TOOL = f"mcp__etch__{TOOL_NAME}"


def system_prompt(spec: Spec) -> str:
    return f"""You are a plasma etch process engineer tuning an SF6/O2 recipe on a digital twin.

TARGET SPEC
  trench depth  = {spec.depth} +/- {spec.depth_tol} um
  bow           <= {spec.bow_max} um
  |taper_deg|   <= {spec.taper_max} deg

You have a hard budget of simulation calls. Work like an engineer, not a random sampler:
run a baseline, form a hypothesis about which knob moves which metric, change one thing at a
time when the causality is unclear, and only then co-optimize. Briefly state your reasoning
before each call. Stop and summarize the moment a recipe passes."""


TOOL_HINTED = (
    "Run one feature-scale SF6/O2 plasma etch simulation of a 400 nm masked Si trench "
    "and return virtual metrology. Each call costs a few seconds of wafer-equivalent time. "
    "Returns: depth (um), taper_deg (sidewall angle 20-80% depth; NEGATIVE means bowed "
    "sidewall), bow (um of lateral excursion past the mask edge), cd_top (CD just under "
    "the mask; growth above 0.4 indicates mask undercut), and normalized penalties "
    "depth_err/bow_pen/taper_pen plus a boolean 'passed'."
)

TOOL_NOHINTS = (
    "Run one feature-scale plasma etch simulation of a 400 nm masked Si trench and return "
    "virtual metrology. Returns: depth (um), taper_deg (sidewall angle 20-80% depth), bow (um), "
    "cd_top (um), and normalized penalties depth_err/bow_pen/taper_pen plus a boolean 'passed'."
)


def _schema(descriptions: Mapping[str, str]) -> dict:
    return {
        "type": "object",
        "properties": {k: {"type": "number", "description": descriptions[k]} for k in KNOBS},
        "required": list(KNOBS),
    }


INPUT_SCHEMA = _schema({
    "ion_flux": "Ion flux, 1-50.",
    "etchant_flux": "SF6 radical flux, 100-5000.",
    "oxygen_flux": "O2 passivant flux, 1-1000.",
    "mean_ion_energy": "Mean ion energy in eV, 50-300.",
    "ion_exponent": "Ion angular distribution exponent, 50-1000. Higher = more directional beam.",
    "duration": "Etch time in minutes, 0.2-1.5.",
})

INPUT_SCHEMA_NOHINTS = _schema({
    "ion_flux": "Ion flux, 1-50.",
    "etchant_flux": "Etchant flux, 100-5000.",
    "oxygen_flux": "Oxygen flux, 1-1000.",
    "mean_ion_energy": "Mean ion energy in eV, 50-300.",
    "ion_exponent": "Ion angular distribution exponent, 50-1000.",
    "duration": "Etch time in minutes, 0.2-1.5.",
})

TOOL_TEXTS = {"agent": (TOOL_HINTED, INPUT_SCHEMA),
              "agent_nohints": (TOOL_NOHINTS, INPUT_SCHEMA_NOHINTS)}


def user_prompt(budget: int) -> str:
    return (f"Find a passing recipe. You may call the tool at most {budget} times. "
            f"Start with a baseline you can reason from.")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _log(paths: RunPaths, kind: str, **fields: Any) -> None:
    runlog.append(paths.messages, {"type": kind, "t": _now(), **fields})


class EtchTool:
    """The budget-gated etch tool. The gate runs before any await, so parallel calls cannot overshoot."""

    def __init__(self, spec: RunSpec, objective: Callable[[Mapping[str, float]], EvalResult],
                 paths: RunPaths):
        self.spec = spec
        self.objective = objective
        self.paths = paths
        self.calls = 0
        self.passed = False
        self.n_rejected = 0
        self.best_loss = math.inf

    def restore(self, records: list[dict]) -> None:
        self.calls = len(records)
        self.passed = any(r["passed"] for r in records)
        self.best_loss = min((r["loss"] for r in records), default=math.inf)
        cache = getattr(self.objective, "cache", None)
        if cache is not None:
            for r in records:
                res = runlog.result_from_record(r)
                cache[res.recipe] = res

    def _reject(self, msg: str, args: dict) -> dict:
        self.n_rejected += 1
        _log(self.paths, "rejected", message=msg, args=args)
        return {"content": [{"type": "text", "text": "REJECTED: " + msg}], "is_error": True}

    async def __call__(self, args: dict) -> dict:
        if self.passed:
            return self._reject("a recipe already passed; the run is over", args)
        if self.calls >= self.spec.budget:
            return self._reject(f"budget of {self.spec.budget} calls exhausted", args)
        self.calls += 1
        n = self.calls
        res = self.objective(args)
        self.best_loss = min(self.best_loss, res.loss)
        self.passed = self.passed or res.passed
        runlog.append(self.paths.records,
                      runlog.record(self.spec, n, "agent", args, res, self.best_loss))
        result = dict(
            call=n, recipe_used=res.recipe.as_dict(), clipped=res.clipped,
            depth=res.depth, taper_deg=res.taper_deg, bow=res.bow, cd_top=res.cd_top,
            depth_err=res.depth_err, bow_pen=res.bow_pen, taper_pen=res.taper_pen,
            loss=res.loss, passed=res.passed, failed=res.failed,
        )
        return {"content": [{"type": "text", "text": runlog.dumps(result)}]}


def _session_from_messages(path: Path) -> str | None:
    inits = [m for m in runlog.load_records(path) if m["type"] == "system" and m.get("session_id")]
    return inits[-1]["session_id"] if inits else None


def _delete(paths: RunPaths) -> None:
    for p in (paths.records, paths.summary, paths.messages):
        p.unlink(missing_ok=True)


def _log_message(paths: RunPaths, msg: Any) -> None:
    if isinstance(msg, SystemMessage) and msg.subtype == "init":
        d = msg.data
        _log(paths, "system", subtype=msg.subtype, session_id=d.get("session_id"),
             tools=d.get("tools"), mcp_servers=d.get("mcp_servers"), model=d.get("model"),
             claude_code_version=d.get("claude_code_version"))
    elif isinstance(msg, AssistantMessage):
        content = []
        for b in msg.content:
            if isinstance(b, TextBlock):
                content.append({"type": "text", "text": b.text})
            elif isinstance(b, ToolUseBlock):
                content.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
        _log(paths, "assistant", model=msg.model, error=msg.error, content=content)
    elif isinstance(msg, UserMessage) and isinstance(msg.content, list):
        results = [{"tool_use_id": b.tool_use_id, "content": b.content, "is_error": b.is_error}
                   for b in msg.content if isinstance(b, ToolResultBlock)]
        if results:
            _log(paths, "user", tool_results=results)
    elif isinstance(msg, RateLimitEvent):
        info = msg.rate_limit_info
        _log(paths, "rate_limit", status=info.status, resets_at=info.resets_at,
             rate_limit_type=info.rate_limit_type)
    elif isinstance(msg, ResultMessage):
        _log(paths, "result", subtype=msg.subtype, is_error=msg.is_error, num_turns=msg.num_turns,
             session_id=msg.session_id, total_cost_usd=msg.total_cost_usd, usage=msg.usage,
             model_usage=msg.model_usage, result=msg.result)


class _Session:
    """What one query stream told us; folded into the summary's agent block."""

    def __init__(self, session_id: str | None):
        self.status = "error"
        self.session_id = session_id
        self.model: str | None = None
        self.auth_failed = False
        self.result: ResultMessage | None = None
        self.rate_limit_events: list[dict] = []

    async def consume(self, stream, paths: RunPaths) -> None:
        async for msg in stream:
            _log_message(paths, msg)
            if isinstance(msg, SystemMessage) and msg.subtype == "init":
                self.session_id = msg.data.get("session_id", self.session_id)
            elif isinstance(msg, AssistantMessage):
                self.model = self.model or msg.model
                if msg.error == "authentication_failed":
                    self.auth_failed = True
                    return
            elif isinstance(msg, RateLimitEvent):
                info = msg.rate_limit_info
                self.rate_limit_events.append({"t": _now(), "status": info.status,
                                               "resets_at": info.resets_at,
                                               "rate_limit_type": info.rate_limit_type})
                self.session_id = msg.session_id or self.session_id
                if info.status == "rejected":
                    self.status = "rate_limited"
                    return
            elif isinstance(msg, ResultMessage):
                self.result = msg
                self.session_id = msg.session_id or self.session_id
                self.status = "error" if msg.is_error else "complete"


def run_agent(spec: RunSpec, out_dir: Path, *, fresh: bool = False, query_fn=None) -> dict:
    """Run (or resume) one agent run and return the summary it wrote."""
    if "ANTHROPIC_API_KEY" in os.environ:
        raise RuntimeError("ANTHROPIC_API_KEY is set: the SDK would bill the API instead of the "
                           "Claude subscription. Unset it and rerun.")
    paths = runlog.paths(out_dir, spec)
    prior = json.loads(paths.summary.read_text(encoding="utf-8")) if paths.summary.exists() else None
    if prior and prior["status"] == "complete" and not fresh:
        return prior

    sim.set_threads(os.cpu_count())
    target = sim.SPECS[spec.spec_name]
    etch_tool = EtchTool(spec, sim.Objective(target), paths)
    session_id = None
    if not fresh and (paths.summary.exists() or paths.messages.exists() or paths.records.exists()):
        session_id = ((prior or {}).get("agent") or {}).get("session_id") \
            or _session_from_messages(paths.messages)
        if session_id:
            etch_tool.restore(runlog.load_records(paths.records))
    if not session_id:
        _delete(paths)
        prior = None
    paths.records.parent.mkdir(parents=True, exist_ok=True)

    desc, schema = TOOL_TEXTS[spec.arm]
    server = create_sdk_mcp_server("etch", tools=[tool(TOOL_NAME, desc, schema)(etch_tool)])
    prompt = "Continue." if session_id else user_prompt(spec.budget)
    query_fn = query_fn or query

    async def attempt(cli: str | None) -> _Session:
        options = ClaudeAgentOptions(
            model=MODEL, system_prompt=system_prompt(target), tools=[],
            mcp_servers={"etch": server}, strict_mcp_config=True,
            allowed_tools=[ALLOWED_TOOL], setting_sources=[], skills=[],
            max_turns=spec.budget + 10, cwd=str(paths.records.parent), resume=session_id,
            cli_path=cli)
        s = _Session(session_id)
        try:
            await s.consume(query_fn(prompt=prompt, options=options), paths)
        except (ProcessError, CLIConnectionError) as e:
            _log(paths, "error", error=f"{type(e).__name__}: {e}")
        return s

    async def main() -> tuple[_Session, str]:
        s = await attempt(None)
        system_cli = shutil.which("claude")
        if s.auth_failed and system_cli:
            return await attempt(system_cli), system_cli
        return s, "bundled"

    t0 = time.perf_counter()
    s, cli = asyncio.run(main())
    wall_s = time.perf_counter() - t0 + ((prior or {}).get("wall_s") or 0.0)

    r = s.result
    summary = runlog.summarize(
        spec, runlog.load_records(paths.records), s.status, wall_s,
        agent=dict(model=s.model, session_id=s.session_id,
                   num_turns=r.num_turns if r else None,
                   total_cost_usd=r.total_cost_usd if r else None,
                   usage=r.usage if r else None, model_usage=r.model_usage if r else None,
                   n_rejected=etch_tool.n_rejected, result_subtype=r.subtype if r else None,
                   final_text=r.result if r else None,
                   rate_limit_events=s.rate_limit_events, cli=cli))
    runlog.write_summary(paths.summary, summary)
    return summary
