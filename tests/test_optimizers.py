import math

import numpy as np
import pytest

from etchbench.optimizers import BOConstrained, BOScalar, RandomSearch
from etchbench.sim import EvalResult, score
from etchbench.space import BOUNDS, KNOBS, clip_round, to_unit


def fake_eval(raw, fail: bool = False) -> EvalResult:
    """Cheap analytic stand-in for the simulator: smooth outcomes of the unit vector."""
    recipe, clipped = clip_round(raw)
    u = to_unit(recipe)
    m = dict(depth=1.0 + u[5] + 0.3 * u[0], bow=0.05 * u[3], taper_deg=2.0 * (u[2] - 0.5), cd_top=0.4)
    if fail:
        m.update(bow=math.nan, taper_deg=math.nan, cd_top=math.nan)
    return EvalResult(recipe=recipe, clipped=clipped, seed=0, cached=False, **m, **score(m),
                      profile=np.empty((0, 2)), sim_s=0.0)


def in_bounds(raw) -> bool:
    return set(raw) == set(KNOBS) and all(BOUNDS[k][0] <= raw[k] <= BOUNDS[k][1] for k in KNOBS)


def drive(opt, n: int, fail_at: frozenset[int] = frozenset()) -> list[tuple[str, dict]]:
    asked = []
    for i in range(n):
        raw = opt.ask()
        asked.append((opt.source, raw))
        opt.tell(fake_eval(raw, fail=i in fail_at))
    return asked


def test_random_search_is_seeded_and_in_bounds():
    a, b = drive(RandomSearch(seed=3), 5), drive(RandomSearch(seed=3), 5)
    assert a == b
    assert all(src == "random" and in_bounds(raw) for src, raw in a)


@pytest.mark.parametrize("cls", [BOScalar, BOConstrained])
def test_bo_sobol_then_acq(cls):
    opt = cls(seed=0)
    init = drive(opt, 8)
    assert [src for src, _ in init] == ["sobol"] * 8
    assert init == drive(cls(seed=0), 8)
    assert init != drive(cls(seed=1), 8)
    raw = opt.ask()
    assert opt.source == "acq" and in_bounds(raw)


def test_warm_start_replays_initial_first():
    initial = [{k: lo for k, (lo, _) in BOUNDS.items()},
               {k: hi for k, (_, hi) in BOUNDS.items()},
               {k: math.sqrt(lo * hi) for k, (lo, hi) in BOUNDS.items()}]
    opt = BOConstrained(seed=0, initial=initial)
    asked = drive(opt, 3)
    assert asked == [("init", r) for r in initial]
    raw = opt.ask()
    assert opt.source == "acq" and in_bounds(raw)


def test_failed_results_are_imputed_finite():
    scalar = BOScalar(seed=0)
    asked = drive(scalar, 8, fail_at=frozenset({0, 4}))
    assert scalar.Y[0][0] == fake_eval(asked[0][1], fail=True).loss
    assert scalar.Y[4][0] == max(scalar.Y[i][0] for i in (1, 2, 3))
    assert in_bounds(scalar.ask()) and scalar.source == "acq"

    con = BOConstrained(seed=0)
    drive(con, 8, fail_at=frozenset({0, 4}))
    assert math.isnan(con.Y[0][1]) and math.isnan(con.Y[0][2])
    assert con.Y[4][1] == max(con.Y[i][1] for i in (1, 2, 3))
    assert abs(con.Y[4][2]) == max(abs(con.Y[i][2]) for i in (1, 2, 3))
    assert all(math.isfinite(v) for row in con.Y[1:] for v in row)
    assert in_bounds(con.ask()) and con.source == "acq"
