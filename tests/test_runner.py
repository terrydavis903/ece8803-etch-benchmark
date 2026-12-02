import functools
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import etchbench
from etchbench import runlog, runner
from etchbench.runlog import RunSpec
from etchbench.sim import SPECS, EvalResult, score
from etchbench.space import clip_round

RECORD_KEYS = {"run_id", "arm", "repeat", "call", "source", "proposed", "recipe", "clipped", "seed",
               "cached", "depth_um", "bow_um", "taper_deg", "cd_top_um", "depth_err", "bow_pen",
               "taper_pen", "loss", "passed", "failed", "best_loss", "profile", "sim_s", "t"}
SUMMARY_KEYS = {"run_id", "arm", "repeat", "seed", "budget", "status", "n_calls", "first_pass_call",
                "best_loss", "best_recipe", "pass_recipe", "n_failed", "n_clipped", "n_cache_hits",
                "wall_s", "versions"}


class FakeObjective:
    """Scripted depths per call, flat sidewalls: under the main spec loss = |depth - 1.5| / 0.05."""

    def __init__(self, spec=SPECS["main"], depths=(2.0, 1.7, 1.9, 1.5)):
        self.spec = spec
        self.depths = iter(depths)

    def __call__(self, raw) -> EvalResult:
        recipe, clipped = clip_round(raw)
        m = dict(depth=next(self.depths, 2.0), bow=0.0, taper_deg=0.0, cd_top=0.4)
        return EvalResult(recipe=recipe, clipped=clipped, seed=0, cached=False, **m, **score(m, self.spec),
                          profile=np.zeros((3, 2)), sim_s=0.0)


class InlinePool:
    def __init__(self, max_workers, initializer, initargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def map(self, fn, items):
        return map(fn, items)


def test_run_optimizer_writes_records_and_summary(tmp_path):
    spec = RunSpec("random", 0, budget=10)
    summary = runner.run_optimizer(spec, tmp_path, objective_factory=FakeObjective)
    records = runlog.load_records(runlog.paths(tmp_path, spec).records)

    assert [r["call"] for r in records] == [1, 2, 3, 4]
    assert all(set(r) == RECORD_KEYS for r in records)
    assert all(r["source"] == "random" for r in records)
    assert [r["best_loss"] for r in records] == list(np.minimum.accumulate([r["loss"] for r in records]))
    assert [r["passed"] for r in records] == [False, False, False, True]

    on_disk = json.loads(runlog.paths(tmp_path, spec).summary.read_text(encoding="utf-8"))
    assert on_disk == summary
    assert SUMMARY_KEYS <= set(summary)
    assert summary["status"] == "complete"
    assert summary["n_calls"] == 4
    assert summary["first_pass_call"] == 4
    assert summary["best_loss"] == 0.0
    assert summary["pass_recipe"] == records[-1]["recipe"]


def test_run_optimizer_censored_at_budget(tmp_path):
    spec = RunSpec("random", 1, budget=3)
    summary = runner.run_optimizer(spec, tmp_path, objective_factory=FakeObjective)
    assert summary["n_calls"] == 3
    assert summary["first_pass_call"] is None
    assert summary["best_loss"] == score(dict(depth=1.7, bow=0.0, taper_deg=0.0), SPECS["main"])["loss"]


def test_corner_spec_writes_under_corner_dir(tmp_path):
    spec = RunSpec("random", 0, budget=4, spec_name="shallow")
    summary = runner.run_optimizer(spec, tmp_path, objective_factory=FakeObjective)
    assert runlog.paths(tmp_path, spec).summary == tmp_path / "corner/shallow/runs/random/random-r00.summary.json"
    assert runlog.paths(tmp_path, spec).summary.exists()
    assert not (tmp_path / "runs").exists()
    assert summary["spec"] == "shallow"
    assert summary["first_pass_call"] is None  # depth 1.5 passes main, not shallow (0.80 um)
    assert runlog.paths(tmp_path, RunSpec("random", 0)).summary == tmp_path / "runs/random/random-r00.summary.json"


def test_bo_con_takes_the_run_spec():
    opt = runner.make_optimizer(RunSpec("bo_con", 0, spec_name="shallow"), Path("."))
    assert opt.spec == SPECS["shallow"]


def test_run_matrix_skips_completed_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runner, "ProcessPoolExecutor", InlinePool)
    monkeypatch.setattr(runner, "run_optimizer",
                        functools.partial(runner.run_optimizer, objective_factory=FakeObjective))

    assert runner.run_matrix("random", range(3), 10, tmp_path, workers=1) == 0
    assert capsys.readouterr().out.count("done random-r") == 3

    assert runner.run_matrix("random", range(3), 10, tmp_path, workers=1) == 0
    out = capsys.readouterr().out
    assert out.splitlines() == [f"skip random-r{r:02d}" for r in range(3)]


def test_run_matrix_redoes_partial_run(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ProcessPoolExecutor", InlinePool)
    monkeypatch.setattr(runner, "run_optimizer",
                        functools.partial(runner.run_optimizer, objective_factory=FakeObjective))
    spec = RunSpec("random", 0, budget=10)
    partial = runlog.paths(tmp_path, spec)
    runlog.append(partial.records, {"stale": True})
    runlog.write_summary(partial.summary, {"status": "error"})

    runner.run_matrix("random", [0], 10, tmp_path, workers=1)
    records = runlog.load_records(partial.records)
    assert [r["call"] for r in records] == [1, 2, 3, 4]


def test_bo_warm_waits_for_agent_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runner, "ProcessPoolExecutor", InlinePool)
    assert runner.run_matrix("bo_warm", [0], 10, tmp_path, workers=1) == 0
    assert capsys.readouterr().out.strip() == "skip bo_warm-r00 (agent run incomplete)"


def test_agent_rate_limit_stops_the_loop(tmp_path, monkeypatch, capsys):
    calls = []

    def run_agent(spec, out_dir, *, fresh=False):
        calls.append(spec.repeat)
        status = "rate_limited" if spec.repeat == 1 else "complete"
        return dict(status=status, n_calls=5, first_pass_call=None,
                    agent=dict(rate_limit_events=[{"resets_at": 1764540000}] if status != "complete" else []))

    fake = SimpleNamespace(run_agent=run_agent)
    monkeypatch.setitem(sys.modules, "etchbench.agent", fake)
    monkeypatch.setattr(etchbench, "agent", fake, raising=False)

    assert runner.run_matrix("agent", range(3), 50, tmp_path) == 3
    assert calls == [0, 1]
    assert "stop agent-r01: status=rate_limited resets_at=[1764540000]" in capsys.readouterr().out


def _write_agent_run(out_dir, n_records: int) -> list[dict]:
    spec = RunSpec("agent", 0)
    obj = FakeObjective(depths=(2.0,) * (n_records - 1) + (1.5,))
    records = []
    for call in range(1, n_records + 1):
        raw = {"ion_flux": call, "etchant_flux": 1000, "oxygen_flux": 100,
               "mean_ion_energy": 100, "ion_exponent": 100, "duration": 1.0}
        rec = runlog.record(spec, call, "agent", raw, obj(raw), 0.0)
        runlog.append(runlog.paths(out_dir, spec).records, rec)
        records.append(rec)
    return records


def test_bo_warm_starts_from_agent_records(tmp_path):
    records = _write_agent_run(tmp_path, n_records=3)
    opt = runner.make_optimizer(RunSpec("bo_warm", 0), tmp_path)
    assert opt.n_init == 3
    obj, asked = FakeObjective(depths=(2.0,) * 3), []
    for _ in range(3):
        raw = opt.ask()
        assert opt.source == "init"
        opt.tell(obj(raw))
        asked.append(raw)
    assert asked == [r["recipe"] for r in records]


def test_bo_warm_takes_at_most_five(tmp_path):
    records = _write_agent_run(tmp_path, n_records=8)
    opt = runner.make_optimizer(RunSpec("bo_warm", 0), tmp_path)
    assert opt.initial == [r["recipe"] for r in records[:5]]


def test_non_agent_modules_do_not_import_the_sdk():
    code = ("import sys, etchbench.runner, etchbench.robust, etchbench.__main__; "
            "print('claude_agent_sdk' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "False"
