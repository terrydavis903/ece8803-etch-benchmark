import math

import numpy as np
import pytest

from etchbench.space import BOUNDS, KNOBS, Recipe, clip_round, from_unit, to_unit

MID = {"ion_flux": 12.0, "etchant_flux": 1800.0, "oxygen_flux": 100.0,
       "mean_ion_energy": 100.0, "ion_exponent": 200.0, "duration": 0.6}


def test_unit_round_trip():
    rng = np.random.default_rng(0)
    for u in rng.random((200, 6)):
        r = from_unit(u)
        assert np.allclose(to_unit(r), u, atol=1e-5)
        assert from_unit(to_unit(r)) == r


def test_unit_bounds_map_to_corners():
    lo = Recipe.from_dict({k: BOUNDS[k][0] for k in KNOBS})
    hi = Recipe.from_dict({k: BOUNDS[k][1] for k in KNOBS})
    assert np.allclose(to_unit(lo), 0.0)
    assert np.allclose(to_unit(hi), 1.0)


def test_log_knobs_are_log_spaced():
    u = np.full(6, 0.5)
    r = from_unit(u)
    assert r.ion_flux == pytest.approx(math.sqrt(1.0 * 50.0), rel=1e-5)
    assert r.mean_ion_energy == pytest.approx(175.0)
    assert r.duration == pytest.approx(0.85)


def test_clip_flag_only_when_out_of_bounds():
    assert clip_round(MID)[1] is False
    assert clip_round({k: BOUNDS[k][0] for k in KNOBS})[1] is False
    r, clipped = clip_round({**MID, "duration": 2.0})
    assert clipped is True and r.duration == 1.5
    r, clipped = clip_round({**MID, "ion_flux": 0.5})
    assert clipped is True and r.ion_flux == 1.0


def test_six_significant_figures():
    r, _ = clip_round({**MID, "etchant_flux": 1234.56789, "duration": 0.123456789 + 0.5})
    assert r.etchant_flux == 1234.57
    assert r.duration == 0.623457


def test_idempotent():
    rng = np.random.default_rng(1)
    for _ in range(100):
        raw = {k: rng.uniform(lo * 0.5, hi * 1.5) for k, (lo, hi) in BOUNDS.items()}
        r, _ = clip_round(raw)
        r2, clipped2 = clip_round(r.as_dict())
        assert r2 == r and clipped2 is False


def test_bad_input_raises():
    with pytest.raises(KeyError):
        clip_round({k: v for k, v in MID.items() if k != "duration"})
    with pytest.raises(ValueError):
        clip_round({**MID, "ion_flux": float("nan")})
    with pytest.raises(ValueError):
        clip_round({**MID, "duration": float("inf")})
