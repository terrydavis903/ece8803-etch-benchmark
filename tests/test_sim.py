import json
import math
import subprocess
import sys

import numpy as np
import pytest

from etchbench import runlog
from etchbench.sim import (NAN_PENALTY, SPECS, TRENCH_W, EvalResult, Spec, evaluate, metrics, recipe_seed,
                           score, set_threads, simulate)
from etchbench.space import clip_round

MID = {"ion_flux": 12.0, "etchant_flux": 1800.0, "oxygen_flux": 100.0,
       "mean_ion_energy": 100.0, "ion_exponent": 200.0, "duration": 0.6}
MAIN = SPECS["main"]


def trench(wall_x):
    """Closed trench polyline: left wall, flat bottom at y=-1, right wall at x=wall_x(y)."""
    ys = np.linspace(-0.0, -1.0, 51)
    right = np.column_stack([[wall_x(y) for y in ys], ys])
    left = right[::-1] * [-1, 1]
    return np.vstack([left, right[::-1]])


def test_metrics_straight_wall():
    m = metrics(trench(lambda y: TRENCH_W / 2))
    assert m["depth"] == 1.0
    assert m["taper_deg"] == 0.0
    assert m["bow"] == 0.0
    assert m["cd_top"] == pytest.approx(TRENCH_W)


def test_metrics_bulged_wall():
    m = metrics(trench(lambda y: TRENCH_W / 2 + 0.05 * math.sin(math.pi * -y)))
    assert m["bow"] == pytest.approx(0.05, abs=1e-4)
    assert m["taper_deg"] == 0.0


def test_metrics_shallow_profile_is_nan():
    m = metrics(trench(lambda y: TRENCH_W / 2) * [1, 0.03])
    assert math.isnan(m["bow"]) and math.isnan(m["taper_deg"])


def test_score_nan_terms():
    s = score(dict(depth=1.5, bow=float("nan"), taper_deg=float("nan"), cd_top=float("nan")), MAIN)
    assert s["bow_pen"] == NAN_PENALTY and s["taper_pen"] == NAN_PENALTY
    assert s["loss"] == 2 * NAN_PENALTY
    assert s["failed"] is True and s["passed"] is False
    s = score(dict(depth=float("nan"), bow=float("nan"), taper_deg=float("nan"), cd_top=float("nan")), MAIN)
    assert s["loss"] == 3 * NAN_PENALTY and s["failed"] is True


def test_score_notebook_values():
    s = score(dict(depth=1.7441, bow=0.0847, taper_deg=-2.357, cd_top=0.4187), MAIN)
    assert s == dict(loss=9.474, depth_err=4.88, bow_pen=3.23, taper_pen=1.36, passed=False, failed=False)
    s = score(dict(depth=1.52, bow=0.01, taper_deg=-0.5, cd_top=0.4), MAIN)
    assert s["passed"] is True and s["failed"] is False


def test_main_spec_values():
    assert MAIN == Spec(depth=1.50, depth_tol=0.05, bow_max=0.020, taper_max=1.0)


def test_score_follows_the_spec():
    m = dict(depth=0.82, bow=0.01, taper_deg=-0.5, cd_top=0.4)
    assert score(m, SPECS["shallow"])["passed"] is True
    assert score(m, MAIN) == dict(loss=13.6, depth_err=13.6, bow_pen=0.0, taper_pen=0.0,
                                  passed=False, failed=False)
    loose = Spec(depth=1.5, depth_tol=0.05, bow_max=0.02, taper_max=3.0)
    tapered = dict(depth=1.5, bow=0.01, taper_deg=2.0, cd_top=0.4)
    assert score(tapered, loose)["passed"] is True and score(tapered, MAIN)["taper_pen"] == 1.0


def test_infeasible_spec_is_out_of_reach():
    # The deepest trench found in the knob bounds is 9.40 um (all-max drive, low O2, broad beam).
    assert SPECS["infeasible"].depth - SPECS["infeasible"].depth_tol > 9.40


def test_recipe_seed_stable_across_processes():
    r, _ = clip_round(MID)
    code = ("from etchbench.space import clip_round; from etchbench.sim import recipe_seed; "
            f"print(recipe_seed(clip_round({MID!r})[0]))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert int(out.stdout.strip()) == recipe_seed(r)
    assert 0 <= recipe_seed(r) < 2**31


def test_seeded_simulation_is_deterministic():
    # Bit-identical only with one thread; across thread layouts results differ by ~1e-16 (plan §0).
    set_threads(1)
    r, _ = clip_round(MID)
    a = simulate(r, seed=7, grid=0.12, rays=50)
    b = simulate(r, seed=7, grid=0.12, rays=50)
    assert a.shape[0] > 0
    assert np.array_equal(a, b)


def test_dumps_nan_is_null():
    assert json.loads(runlog.dumps({"x": float("nan"), "y": np.float64("inf"), "z": np.arange(2)})) == \
        {"x": None, "y": None, "z": [0, 1]}


def test_record_round_trip():
    r, _ = clip_round(MID)
    res = evaluate(r, seed=3, grid=0.12, rays=50)
    nan_res = EvalResult(recipe=r, clipped=True, seed=5, cached=True, depth=0.07, bow=math.nan,
                         taper_deg=math.nan, cd_top=math.nan, depth_err=28.6, bow_pen=10.0,
                         taper_pen=10.0, loss=48.6, passed=False, failed=True,
                         profile=np.empty((0, 2)), sim_s=0.1)
    spec = runlog.RunSpec("random", 3)
    for original in (res, nan_res):
        rec = json.loads(runlog.dumps(runlog.record(spec, 1, "random", MID, original, original.loss)))
        back = runlog.result_from_record(rec)
        for field in ("recipe", "clipped", "seed", "cached", "depth_err", "bow_pen", "taper_pen",
                      "loss", "passed", "failed", "sim_s"):
            assert getattr(back, field) == getattr(original, field)
        for field in ("depth", "bow", "taper_deg", "cd_top"):
            assert getattr(back, field) == pytest.approx(getattr(original, field), nan_ok=True)
        assert np.allclose(back.profile, np.round(original.profile, 4))
        assert back.profile.shape == original.profile.shape
