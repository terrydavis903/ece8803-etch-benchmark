"""ViennaPS SF6/O2 trench etch, ported faithfully from the Module 4 notebook, plus a per-run objective."""
import hashlib
import json
import math
import time
from dataclasses import dataclass, replace
from typing import Mapping

import numpy as np
import viennals as vls
import viennaps as vps

from etchbench.space import Recipe, clip_round

vps.setDimension(2)
vps.Logger.setLogLevel(vps.LogLevel.ERROR)
vps.Length.setUnit("um")
vps.Time.setUnit("min")

TRENCH_W, MASK_H, XEXT = 0.4, 0.4, 1.0  # um

NAN_PENALTY = 10.0


@dataclass(frozen=True)
class Spec:
    """Pass criteria: |depth - depth| <= depth_tol (um), bow <= bow_max (um), |taper| <= taper_max (deg)."""
    depth: float
    depth_tol: float
    bow_max: float
    taper_max: float


SPECS: dict[str, Spec] = {
    "main": Spec(depth=1.50, depth_tol=0.05, bow_max=0.020, taper_max=1.0),
    # Corner cases: a feasible target far from the main one, and a depth no recipe in BOUNDS reaches
    # (the deepest corner, max ion/etchant/energy/duration with low O2, etches 9.40 um).
    "shallow": Spec(depth=0.80, depth_tol=0.05, bow_max=0.020, taper_max=1.0),
    "infeasible": Spec(depth=12.0, depth_tol=0.05, bow_max=0.020, taper_max=1.0),
}


def set_threads(n: int) -> None:
    vps.setNumThreads(n)


def ordered_profile(ls):
    # Level set -> ordered (N,2) polyline of the surface.
    mesh = vls.Mesh()
    vls.ToSurfaceMesh(ls, mesh).apply()
    nodes = np.array(mesh.getNodes())[:, :2]
    lines = np.array(mesh.getLines())
    nxt = {a: b for a, b in lines}
    targets = set(nxt.values())
    start = next((a for a in nxt if a not in targets), lines[0][0])
    order, cur, seen = [], start, set()
    while cur is not None and cur not in seen:
        seen.add(cur); order.append(cur); cur = nxt.get(cur)
    return nodes[order]


def simulate(recipe: Recipe, seed: int | None, grid: float = 0.06, rays: int = 250) -> np.ndarray:
    """Run one SF6/O2 trench etch and return the (N,2) surface profile in um."""
    d = vps.Domain(gridDelta=grid, xExtent=XEXT,
                   boundary=vps.BoundaryType.REFLECTIVE_BOUNDARY)
    vps.MakeTrench(d, trenchWidth=TRENCH_W, trenchDepth=0.0, maskHeight=MASK_H).apply()
    model = vps.SF6O2Etching(ionFlux=recipe.ion_flux, etchantFlux=recipe.etchant_flux,
                             oxygenFlux=recipe.oxygen_flux, meanIonEnergy=recipe.mean_ion_energy,
                             sigmaIonEnergy=10.0, ionExponent=recipe.ion_exponent)
    p = vps.Process(d, model, recipe.duration)
    rp = vps.RayTracingParameters(); rp.raysPerPoint = rays
    if seed is not None:
        # Brief defect 6: fixed ray-tracing seed makes the objective a deterministic f(x).
        rp.useRandomSeeds = False
        rp.rngSeed = seed
    p.setParameters(rp)
    p.apply()
    return ordered_profile(d.getLevelSets()[-1])


def metrics(prof):
    x, y = prof[:, 0], prof[:, 1]
    depth = float(-y.min())
    side = prof[(y < -0.02) & (x > 0)]          # right sidewall, below Si surface
    if len(side) < 3 or depth < 0.05:
        return dict(depth=depth, taper_deg=float("nan"),
                    bow=float("nan"), cd_top=float("nan"))
    def half_width(frac):
        i = np.argmin(np.abs(side[:, 1] + frac * depth))
        return float(side[i, 0])
    x20, x80 = half_width(0.2), half_width(0.8)
    return dict(
        depth      = round(depth, 4),
        taper_deg  = round(float(np.degrees(np.arctan2(x20 - x80, 0.6 * depth))), 3),
        bow        = round(float(side[:, 0].max() - TRENCH_W / 2), 4),
        cd_top     = round(2 * half_width(0.05), 4),
    )


def recipe_seed(r: Recipe) -> int:
    """Process-stable ray-tracing seed for a recipe (builtin hash() is salted per process)."""
    digest = hashlib.sha256(json.dumps(r.as_dict(), sort_keys=True).encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def score(m: dict, spec: Spec) -> dict:
    # Brief defect 4: max(0, nan) == 0 hid failures, so each NaN term scores NAN_PENALTY instead.
    depth, bow, taper = m["depth"], m["bow"], m["taper_deg"]
    failed = any(math.isnan(v) for v in (depth, bow, taper))
    d = NAN_PENALTY if math.isnan(depth) else abs(depth - spec.depth) / spec.depth_tol
    b = NAN_PENALTY if math.isnan(bow) else max(0.0, bow - spec.bow_max) / spec.bow_max
    t = (NAN_PENALTY if math.isnan(taper)
         else max(0.0, abs(taper) - spec.taper_max) / spec.taper_max)
    return dict(loss=round(float(d + b + t), 3),
                depth_err=round(float(d), 2), bow_pen=round(float(b), 2),
                taper_pen=round(float(t), 2),
                passed=bool(not failed and d <= 1.0 and b == 0.0 and t == 0.0),
                failed=failed)


@dataclass(frozen=True)
class EvalResult:
    recipe: Recipe
    clipped: bool
    seed: int | None
    cached: bool
    depth: float       # um
    bow: float         # um
    taper_deg: float   # deg
    cd_top: float      # um
    depth_err: float
    bow_pen: float
    taper_pen: float
    loss: float
    passed: bool
    failed: bool
    profile: np.ndarray
    sim_s: float


_NAN_METRICS = dict(depth=math.nan, taper_deg=math.nan, bow=math.nan, cd_top=math.nan)


def evaluate(r: Recipe, seed: int | None, spec: Spec = SPECS["main"],
             grid: float = 0.06, rays: int = 250) -> EvalResult:
    """Simulate, measure and score one recipe, uncached. seed=None uses ViennaPS random seeds."""
    t0 = time.perf_counter()
    try:
        prof = simulate(r, seed, grid, rays)
        m = metrics(prof) if len(prof) else _NAN_METRICS
    except Exception:
        prof, m = np.empty((0, 2)), _NAN_METRICS
    sim_s = time.perf_counter() - t0
    return EvalResult(recipe=r, clipped=False, seed=seed, cached=False,
                      depth=m["depth"], bow=m["bow"], taper_deg=m["taper_deg"], cd_top=m["cd_top"],
                      **score(m, spec), profile=prof, sim_s=sim_s)


class Objective:
    """The benchmark objective for one run. A fresh instance means a fresh cache (brief defects 1, 2)."""

    def __init__(self, spec: Spec = SPECS["main"], grid: float = 0.06, rays: int = 250):
        self.spec = spec
        self.grid = grid
        self.rays = rays
        self.cache: dict[Recipe, EvalResult] = {}

    def __call__(self, raw: Mapping[str, float]) -> EvalResult:
        # Brief defect 7: the result carries the clipped recipe, not the raw proposal.
        recipe, clipped = clip_round(raw)
        hit = self.cache.get(recipe)
        if hit is not None:
            return replace(hit, cached=True, clipped=clipped)
        res = replace(evaluate(recipe, recipe_seed(recipe), self.spec, self.grid, self.rays), clipped=clipped)
        self.cache[recipe] = res
        return res
