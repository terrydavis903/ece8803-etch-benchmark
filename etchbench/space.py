"""The six-knob SF6/O2 recipe space: bounds, canonical form and the [0,1]^6 transform."""
import math
from dataclasses import asdict, dataclass
from typing import Mapping

import numpy as np

KNOBS = ("ion_flux", "etchant_flux", "oxygen_flux", "mean_ion_energy", "ion_exponent", "duration")
BOUNDS = {
    "ion_flux": (1.0, 50.0),
    "etchant_flux": (100.0, 5000.0),
    "oxygen_flux": (1.0, 1000.0),
    "mean_ion_energy": (50.0, 300.0),
    "ion_exponent": (50.0, 1000.0),
    "duration": (0.2, 1.5),
}
LOG_KNOBS = frozenset({"ion_flux", "etchant_flux", "oxygen_flux", "ion_exponent"})


@dataclass(frozen=True)
class Recipe:
    ion_flux: float
    etchant_flux: float
    oxygen_flux: float
    mean_ion_energy: float
    ion_exponent: float
    duration: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, float]) -> "Recipe":
        return cls(**{k: float(d[k]) for k in KNOBS})


def clip_round(raw: Mapping[str, float]) -> tuple[Recipe, bool]:
    """Clip each knob to BOUNDS, then round to 6 significant figures. Returns (recipe, any_clipped)."""
    values, clipped = {}, False
    for k in KNOBS:
        v = float(raw[k])
        if not math.isfinite(v):
            raise ValueError(f"{k} is not finite: {v}")
        lo, hi = BOUNDS[k]
        c = min(max(v, lo), hi)
        clipped |= c != v
        values[k] = float(f"{c:.6g}")
    return Recipe(**values), clipped


def _scale(k: str) -> tuple[float, float]:
    lo, hi = BOUNDS[k]
    return (math.log10(lo), math.log10(hi)) if k in LOG_KNOBS else (lo, hi)


def to_unit(r: Recipe) -> np.ndarray:
    """Map a recipe to [0,1]^6: log10 for LOG_KNOBS, linear otherwise."""
    u = np.empty(len(KNOBS))
    for i, k in enumerate(KNOBS):
        v = getattr(r, k)
        lo, hi = _scale(k)
        u[i] = ((math.log10(v) if k in LOG_KNOBS else v) - lo) / (hi - lo)
    return u


def from_unit(u: np.ndarray) -> Recipe:
    """Inverse of to_unit, returned in canonical (clipped, rounded) form."""
    raw = {}
    for k, ui in zip(KNOBS, np.asarray(u, dtype=float), strict=True):
        lo, hi = _scale(k)
        x = lo + float(ui) * (hi - lo)
        raw[k] = 10.0**x if k in LOG_KNOBS else x
    return clip_round(raw)[0]
