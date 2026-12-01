"""Robust re-evaluation (plan §2): each first-pass recipe re-simulated with n fresh random seeds."""
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from etchbench import runlog, sim
from etchbench.runner import _init_worker
from etchbench.space import Recipe


def _evaluate_one(task: tuple[str, str, int, dict]) -> dict:
    run_id, arm, k, recipe = task
    res = sim.evaluate(Recipe.from_dict(recipe), seed=None)
    return dict(run_id=run_id, arm=arm, k=k, recipe=res.recipe.as_dict(),
                depth_um=res.depth, bow_um=res.bow, taper_deg=res.taper_deg, cd_top_um=res.cd_top,
                loss=res.loss, passed=res.passed, failed=res.failed)


def _lines_per_run(path: Path) -> Counter:
    return Counter(rec["run_id"] for rec in runlog.load_records(path))


def robust_arm(arm: str, out_dir: Path, n: int = 20, workers: int = 8, threads: int = 4) -> Path:
    """Write out_dir/robust/<arm>.jsonl: n uncached, randomly seeded evaluations per passing run."""
    out = Path(out_dir) / "robust" / f"{arm}.jsonl"
    runs = [s for s in runlog.load_summaries(out_dir, arm)
            if s["status"] == "complete" and s["first_pass_call"] is not None]
    if not runs:
        print(f"skip robust {arm} (no passing runs)")
        return out
    if out.exists() and _lines_per_run(out) == Counter({s["run_id"]: n for s in runs}):
        print(f"skip robust {arm} (already {n} per run)")
        return out

    tasks = [(s["run_id"], arm, k, s["pass_recipe"]) for s in runs for k in range(n)]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(threads,)) as pool:
        lines = list(pool.map(_evaluate_one, tasks))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text("".join(runlog.dumps(line) + "\n" for line in lines), encoding="utf-8")
    os.replace(tmp, out)
    print(f"robust {arm}: {len(runs)} runs x {n} seeds, pass rate {sum(line['passed'] for line in lines) / len(lines):.2f}")
    return out
