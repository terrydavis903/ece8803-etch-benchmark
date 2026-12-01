import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from etchbench import analysis, runlog
from etchbench.space import BOUNDS, KNOBS

B = 50


def summary(arm: str, repeat: int, first_pass: int | None, budget: int = B, status: str = "complete") -> dict:
    return dict(run_id=f"{arm}-r{repeat:02d}", arm=arm, repeat=repeat, seed=repeat, budget=budget, status=status,
                n_calls=first_pass or budget, first_pass_call=first_pass, best_loss=0.5, best_recipe=None,
                pass_recipe=None, n_failed=1, n_clipped=2, n_cache_hits=0, wall_s=1.0, versions={})


def runs_frame(spec: dict[str, list[int | None]]) -> pd.DataFrame:
    return pd.DataFrame([summary(arm, i, fp) for arm, fps in spec.items() for i, fp in enumerate(fps)])


def test_wilson_hand_value():
    lo, hi = analysis.wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3) and hi == pytest.approx(0.7634, abs=1e-3)


def test_censoring_at_budget():
    runs = pd.DataFrame([summary("bo_con", 0, 7), summary("bo_con", 1, None), summary("bo_con", 2, None, budget=20)])
    time, event = analysis.first_pass_times(runs, "bo_con")
    assert time.tolist() == [7, 50, 20] and event.tolist() == [True, False, False]
    assert analysis.pass_by(runs, "bo_con", 6) == (0, 3)
    assert analysis.pass_by(runs, "bo_con", 7) == (1, 3)
    assert analysis.pass_by(runs, "bo_con", 50) == (1, 3)


def test_all_none_and_mixed_arms():
    runs = runs_frame({"agent": [3, 5, 8, 10], "random": [None] * 4, "bo_con": [5, 20, None, 40]})
    assert analysis.pass_by(runs, "agent", 12) == (4, 4)
    assert analysis.pass_by(runs, "random", 50) == (0, 4)
    assert analysis.pass_by(runs, "bo_con", 12) == (1, 4)
    assert analysis.pass_by(runs, "bo_con", 50) == (3, 4)
    assert analysis.wilson(4, 4)[1] == 1.0 and analysis.wilson(0, 4)[0] == 0.0
    assert analysis.fisher(runs, "agent", "random", 12) == pytest.approx(1 / 35)
    assert analysis.logrank_p(runs, "agent", "random") < 0.05
    assert np.isnan(analysis.logrank_p(runs, "random", "random"))
    med, lo, hi = analysis.median_first_pass_ci(runs, "random")
    assert med == lo == hi == B + 1


def test_median_ci_contains_true_median():
    runs = runs_frame({"bo_con": list(range(1, 31))})
    med, lo, hi = analysis.median_first_pass_ci(runs, "bo_con")
    assert med == 15.5 and lo <= 15.5 <= hi and lo < hi


def write_run(out, arm: str, repeat: int, first_pass: int | None, budget: int = B) -> None:
    spec = runlog.RunSpec(arm, repeat, budget)
    rng = np.random.default_rng(repeat)
    n_calls = first_pass or budget
    best = np.inf
    for call in range(1, n_calls + 1):
        passed = call == first_pass
        loss = 0.4 if passed else float(rng.uniform(1, 20))
        best = min(best, loss)
        recipe = {k: float(rng.uniform(*BOUNDS[k])) for k in KNOBS}
        depth = 1.5 if passed else 1.0
        profile = [[-0.2, 0.0], [-0.2, -depth], [0.2, -depth], [0.2, 0.0]]
        runlog.append(runlog.paths(out, spec).records, dict(
            run_id=spec.run_id, arm=arm, repeat=repeat, call=call, recipe=recipe, loss=loss, best_loss=best,
            passed=passed, failed=False, clipped=False, profile=profile))
    runlog.write_summary(runlog.paths(out, spec).summary, summary(arm, repeat, first_pass, budget))


def test_make_all_on_partial_tree(tmp_path):
    out = tmp_path / "results"
    for i, fp in enumerate([None, 30, None]):
        write_run(out, "random", i, fp)
    for i, fp in enumerate([9, 14, None]):
        write_run(out, "bo_con", i, fp)
    runlog.write_summary(out / "runs" / "bo_con" / "bo_con-r03.summary.json", summary("bo_con", 3, None, status="error"))
    for run_id, p in (("bo_con-r00", 0.9), ("bo_con-r01", 0.5)):
        for k in range(20):
            runlog.append(out / "robust" / "bo_con.jsonl", dict(run_id=run_id, arm="bo_con", k=k, passed=k < 20 * p))

    with pytest.warns(UserWarning, match="bo_con-r03"):
        written = analysis.make_all(out, tmp_path / "draft")
    names = sorted(p.relative_to(tmp_path / "draft").as_posix() for p in written)
    print("\n".join(names))

    figures = ["best_so_far", "failure_modes", "final_profiles", "km_pass_fraction", "trajectories"]
    tables = ["failures", "fisher", "logrank", "pass_rates", "robust"]
    assert names == sorted([f"figures/{f}.{e}" for f in figures for e in ("pdf", "png")] +
                           [f"tables/{t}.csv" for t in tables])
    assert all(p.stat().st_size > 0 for p in written)

    rates = pd.read_csv(tmp_path / "draft" / "tables" / "pass_rates.csv").set_index("arm")
    assert list(rates.index) == ["random", "bo_con"]
    assert rates.loc["bo_con", "N"] == 3 and rates.loc["bo_con", "pass12"] == pytest.approx(1 / 3)
    assert rates.loc["random", "pass50"] == pytest.approx(1 / 3) and rates.loc["random", "pass12"] == 0
    robust = pd.read_csv(tmp_path / "draft" / "tables" / "robust.csv").set_index("arm")
    assert robust.loc["bo_con", "runs"] == 2 and robust.loc["bo_con", "frac_robust"] == 0.5
    assert len(pd.read_csv(tmp_path / "draft" / "tables" / "fisher.csv")) == 2


def test_make_all_on_empty_tree(tmp_path):
    assert analysis.make_all(tmp_path / "missing", tmp_path / "draft") == []


def test_agent_arms_produce_ablation_and_usage(tmp_path):
    out = tmp_path / "results"
    for arm, fps in (("agent", [4, 11]), ("agent_nohints", [None, 25])):
        for i, fp in enumerate(fps):
            write_run(out, arm, i, fp)
            spec = runlog.RunSpec(arm, i)
            s = summary(arm, i, fp)
            s["agent"] = dict(num_turns=12 + i, total_cost_usd=0.5, n_rejected=i,
                              usage=dict(input_tokens=100, output_tokens=2000, cache_creation_input_tokens=5000,
                                         cache_read_input_tokens=40000))
            runlog.write_summary(runlog.paths(out, spec).summary, s)
    names = {p.name for p in analysis.make_all(out, tmp_path / "draft")}
    assert {"h3_ablation.png", "agent_usage.pdf", "agent_usage.csv", "trajectories.png"} <= names
    usage = pd.read_csv(tmp_path / "draft" / "tables" / "agent_usage.csv")
    assert usage["num_turns"].tolist() == [12, 13, 12, 13]
    failures = pd.read_csv(tmp_path / "draft" / "tables" / "failures.csv").set_index("arm")
    assert failures.loc["agent_nohints", "rejected"] == 1
