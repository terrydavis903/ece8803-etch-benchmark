import asyncio
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
from claude_agent_sdk import (AssistantMessage, RateLimitEvent, RateLimitInfo, ResultMessage,
                              SystemMessage, TextBlock, ToolResultBlock, ToolUseBlock,
                              UserMessage)

from etchbench import agent, runlog
from etchbench.runlog import RunSpec
from etchbench.sim import SPECS
from etchbench.space import clip_round

SESSION = "sess-123"
BASELINE = dict(ion_flux=10.0, etchant_flux=1000.0, oxygen_flux=100.0,
                mean_ion_energy=100.0, ion_exponent=300.0, duration=1.0)


@dataclass(frozen=True)
class FakeResult:
    recipe: object
    clipped: bool
    passed: bool
    loss: float
    seed: int | None = 1
    cached: bool = False
    depth: float = 1.0
    bow: float = 0.01
    taper_deg: float = 0.5
    cd_top: float = math.nan
    depth_err: float = 10.0
    bow_pen: float = 0.0
    taper_pen: float = 0.0
    failed: bool = False
    profile: np.ndarray = field(default_factory=lambda: np.zeros((2, 2)))
    sim_s: float = 0.0


class FakeObjective:
    """Passes iff duration > 1.4; no ViennaPS."""

    def __init__(self, spec=SPECS["main"]):
        self.spec = spec
        self.cache = {}

    def __call__(self, raw):
        recipe, clipped = clip_round(raw)
        passed = recipe.duration > 1.4
        return FakeResult(recipe=recipe, clipped=clipped, passed=passed,
                          loss=0.5 if passed else 5.0)


def recipe(duration: float) -> dict:
    return {**BASELINE, "duration": duration}


def make_tool(tmp_path: Path, budget: int) -> agent.EtchTool:
    spec = RunSpec("agent", 0, budget=budget)
    return agent.EtchTool(spec, FakeObjective(), runlog.paths(tmp_path, spec))


def is_rejected(out: dict) -> bool:
    return out.get("is_error") is True and out["content"][0]["text"].startswith("REJECTED: ")


def test_concurrent_calls_never_overshoot_budget(tmp_path):
    etch = make_tool(tmp_path, budget=50)

    async def burst():
        return await asyncio.gather(*(etch(recipe(1.0)) for _ in range(60)))

    outs = asyncio.run(burst())
    records = runlog.load_records(etch.paths.records)
    assert len(records) == 50
    assert [r["call"] for r in records] == list(range(1, 51))
    assert sum(map(is_rejected, outs)) == 10
    assert etch.n_rejected == 10
    rejected = [m for m in runlog.load_records(etch.paths.messages) if m["type"] == "rejected"]
    assert len(rejected) == 10


def test_tool_result_fields(tmp_path):
    etch = make_tool(tmp_path, budget=5)
    out = asyncio.run(etch(recipe(2.0)))
    result = json.loads(out["content"][0]["text"])
    assert list(result) == ["call", "recipe_used", "clipped", "depth", "taper_deg", "bow",
                            "cd_top", "depth_err", "bow_pen", "taper_pen", "loss", "passed",
                            "failed"]
    assert result["recipe_used"]["duration"] == 1.5 and result["clipped"] is True
    assert result["cd_top"] is None


def test_calls_after_pass_are_rejected(tmp_path):
    etch = make_tool(tmp_path, budget=10)
    assert not is_rejected(asyncio.run(etch(recipe(1.5))))
    assert etch.passed
    assert is_rejected(asyncio.run(etch(recipe(1.0))))
    assert len(runlog.load_records(etch.paths.records)) == 1


def test_restore_continues_numbering(tmp_path):
    first = make_tool(tmp_path, budget=50)
    for _ in range(7):
        asyncio.run(first(recipe(1.0)))
    records = runlog.load_records(first.paths.records)

    etch = make_tool(tmp_path, budget=50)
    etch.restore(records)
    assert etch.calls == 7 and not etch.passed and etch.best_loss == 5.0
    assert len(etch.objective.cache) == 1
    asyncio.run(etch(recipe(1.0)))
    assert runlog.load_records(etch.paths.records)[-1]["call"] == 8


def test_refuses_with_api_key(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        agent.run_agent(RunSpec("agent", 0, budget=3), tmp_path, query_fn=lambda **_: None)


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(agent.sim, "set_threads", lambda n: None)
    monkeypatch.setattr(agent.sim, "Objective", FakeObjective)


def init_message() -> SystemMessage:
    return SystemMessage(subtype="init", data={"type": "system", "subtype": "init",
                                               "session_id": SESSION,
                                               "tools": [agent.ALLOWED_TOOL],
                                               "mcp_servers": [{"name": "etch",
                                                                "status": "connected"}]})


def success_message() -> ResultMessage:
    return ResultMessage(subtype="success", duration_ms=1, duration_api_ms=1, is_error=False,
                         num_turns=2, session_id=SESSION, total_cost_usd=0.01,
                         usage={"input_tokens": 1}, result="done")


def fake_query(*messages, seen: list | None = None):
    async def query_fn(*, prompt, options):
        if seen is not None:
            seen.append((prompt, options))
        for m in messages:
            yield m
    return query_fn


def test_run_agent_complete(tmp_path, offline):
    seen = []
    spec = RunSpec("agent", 0, budget=3)
    turn = AssistantMessage(content=[TextBlock("baseline"),
                                     ToolUseBlock("tu1", agent.ALLOWED_TOOL, BASELINE)],
                            model="claude-opus-5-5")
    tool_result = UserMessage(content=[ToolResultBlock("tu1", "{}", None)])
    summary = agent.run_agent(spec, tmp_path, query_fn=fake_query(
        init_message(), turn, tool_result, success_message(), seen=seen))
    assert summary["status"] == "complete"
    assert summary["agent"]["session_id"] == SESSION
    assert summary["agent"]["num_turns"] == 2 and summary["agent"]["cli"] == "bundled"
    assert summary["agent"]["model"] == "claude-opus-5-5"
    logged = runlog.load_records(runlog.paths(tmp_path, spec).messages)
    assert [m["type"] for m in logged] == ["system", "assistant", "user", "result"]
    assert logged[1]["content"][1]["input"] == BASELINE
    assert logged[2]["tool_results"][0]["tool_use_id"] == "tu1"
    prompt, options = seen[0]
    assert prompt == agent.user_prompt(3) and options.resume is None
    assert options.tools == [] and options.allowed_tools == [agent.ALLOWED_TOOL]
    assert options.strict_mcp_config and options.setting_sources == []
    assert json.loads(runlog.paths(tmp_path, spec).summary.read_text())["status"] == "complete"
    # A complete run is returned as-is without calling the model again.
    assert agent.run_agent(spec, tmp_path, query_fn=None) == summary


def test_rate_limit_then_resume(tmp_path, offline):
    spec = RunSpec("agent", 0, budget=3)
    limited = RateLimitEvent(rate_limit_info=RateLimitInfo(status="rejected", resets_at=123,
                                                           rate_limit_type="five_hour"),
                             uuid="u1", session_id=SESSION)
    summary = agent.run_agent(spec, tmp_path,
                              query_fn=fake_query(init_message(), limited, success_message()))
    assert summary["status"] == "rate_limited"
    assert summary["agent"]["session_id"] == SESSION
    assert summary["agent"]["rate_limit_events"][0]["status"] == "rejected"

    seen = []
    summary = agent.run_agent(spec, tmp_path, query_fn=fake_query(success_message(), seen=seen))
    prompt, options = seen[0]
    assert prompt == "Continue." and options.resume == SESSION
    assert summary["status"] == "complete"


def test_nohints_texts_drop_hints_only():
    assert set(agent.INPUT_SCHEMA_NOHINTS["properties"]) == set(agent.INPUT_SCHEMA["properties"])
    for text in ("NEGATIVE", "undercut", "wafer", "SF6", "directional"):
        assert text not in agent.TOOL_NOHINTS + json.dumps(agent.INPUT_SCHEMA_NOHINTS)


@pytest.mark.llm
def test_real_agent_smoke(tmp_path):
    summary = agent.run_agent(RunSpec("agent", 0, budget=3), tmp_path, fresh=True)
    assert summary["status"] == "complete", summary
    assert 1 <= summary["n_calls"] <= 3
    assert summary["agent"]["model"].startswith("claude-opus-5-5")
    messages = runlog.load_records(
        runlog.paths(tmp_path, RunSpec("agent", 0, budget=3)).messages)
    init = next(m for m in messages if m["type"] == "system" and m["subtype"] == "init")
    assert init["tools"] == [agent.ALLOWED_TOOL]


def test_corner_spec_reaches_prompt_objective_and_paths(tmp_path, offline):
    seen = []
    spec = RunSpec("agent", 0, budget=3, spec_name="shallow")
    summary = agent.run_agent(spec, tmp_path, query_fn=fake_query(init_message(), success_message(), seen=seen))
    _, options = seen[0]
    assert "trench depth  = 0.8 +/- 0.05 um" in options.system_prompt
    assert summary["spec"] == "shallow"
    assert (tmp_path / "corner/shallow/runs/agent/agent-r00.summary.json").exists()
    assert agent.system_prompt(SPECS["main"]).count("1.5 +/- 0.05 um") == 1
