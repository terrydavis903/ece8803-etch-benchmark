"""Run matrix: one optimizer run per (arm, repeat), a process pool for the non-agent arms, resume."""
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Iterable

import torch

from etchbench import runlog, sim
from etchbench.optimizers import BOConstrained, BOScalar, Optimizer, RandomSearch
from etchbench.runlog import RunSpec

AGENT_ARMS = ("agent", "agent_nohints")
WARM_START = 5


def _agent_twin(spec: RunSpec) -> RunSpec:
    """The agent run whose first recipes warm-start this bo_warm run."""
    return RunSpec("agent", spec.repeat, spec_name=spec.spec_name)


def make_optimizer(spec: RunSpec, out_dir: Path) -> Optimizer:
    if spec.arm == "random":
        return RandomSearch(spec.seed)
    if spec.arm == "bo_scalar":
        return BOScalar(spec.seed)
    if spec.arm == "bo_con":
        return BOConstrained(spec.seed, spec=sim.SPECS[spec.spec_name])
    if spec.arm == "bo_warm":
        agent_records = runlog.load_records(runlog.paths(out_dir, _agent_twin(spec)).records)
        return BOConstrained(spec.seed, initial=[rec["recipe"] for rec in agent_records[:WARM_START]],
                             spec=sim.SPECS[spec.spec_name])
    raise ValueError(f"no optimizer for arm {spec.arm!r}")


def run_optimizer(spec: RunSpec, out_dir: Path,
                  objective_factory: Callable[[sim.Spec], sim.Objective] = sim.Objective) -> dict:
    """Run one non-agent run from scratch: ask, evaluate, tell, log, stop at the first pass."""
    paths = runlog.paths(out_dir, spec)
    paths.records.unlink(missing_ok=True)
    paths.summary.unlink(missing_ok=True)
    t0 = time.perf_counter()
    opt = make_optimizer(spec, out_dir)
    obj = objective_factory(sim.SPECS[spec.spec_name])
    records: list[dict] = []
    best_loss = float("inf")
    for call in range(1, spec.budget + 1):
        raw = opt.ask()
        res = obj(raw)
        opt.tell(res)
        best_loss = min(best_loss, res.loss)
        rec = runlog.record(spec, call, opt.source, raw, res, best_loss)
        runlog.append(paths.records, rec)
        records.append(rec)
        if res.passed:
            break
    summary = runlog.summarize(spec, records, "complete", time.perf_counter() - t0)
    runlog.write_summary(paths.summary, summary)
    return summary


def _init_worker(threads: int) -> None:
    sim.set_threads(threads)
    torch.set_num_threads(threads)


def _run_one(args: tuple[RunSpec, Path]) -> str:
    spec, out_dir = args
    s = run_optimizer(spec, out_dir)
    return f"done {spec.run_id}: n_calls={s['n_calls']} first_pass_call={s['first_pass_call']} best_loss={s['best_loss']}"


def _is_complete(out_dir: Path, spec: RunSpec) -> bool:
    path = runlog.paths(out_dir, spec).summary
    return path.exists() and json.loads(path.read_text(encoding="utf-8"))["status"] == "complete"


def _run_agents(specs: list[RunSpec], out_dir: Path, fresh: bool) -> int:
    from etchbench import agent

    for spec in specs:
        if not fresh and _is_complete(out_dir, spec):
            print(f"skip {spec.run_id}")
            continue
        summary = agent.run_agent(spec, out_dir, fresh=fresh)
        if summary["status"] != "complete":
            resets = [e["resets_at"] for e in (summary.get("agent") or {}).get("rate_limit_events", [])]
            print(f"stop {spec.run_id}: status={summary['status']} resets_at={resets}")
            return 3
        print(f"done {spec.run_id}: n_calls={summary['n_calls']} first_pass_call={summary['first_pass_call']}")
    return 0


def run_matrix(arm: str, repeats: Iterable[int], budget: int, out_dir: Path,
               workers: int = 8, threads: int = 4, fresh: bool = False, spec_name: str = "main") -> int:
    """Run every repeat of one arm; return a process exit code (0 ok, 3 agent rate limited or error)."""
    out_dir = Path(out_dir)
    specs = [RunSpec(arm, r, budget, spec_name) for r in repeats]
    if arm in AGENT_ARMS:
        return _run_agents(specs, out_dir, fresh)

    todo = []
    for spec in specs:
        if not fresh and _is_complete(out_dir, spec):
            print(f"skip {spec.run_id}")
        elif arm == "bo_warm" and not _is_complete(out_dir, _agent_twin(spec)):
            print(f"skip {spec.run_id} (agent run incomplete)")
        else:
            todo.append((spec, out_dir))
    if todo:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(threads,)) as pool:
            for line in pool.map(_run_one, todo):
                print(line)
    return 0
