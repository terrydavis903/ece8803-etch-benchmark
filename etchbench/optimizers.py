"""Ask/tell optimizers on the [0,1]^6 recipe cube: random search, BO on the scalar loss, constrained BO."""
import math
from typing import Mapping, Protocol, Sequence

import numpy as np
import torch
from botorch.acquisition.analytic import (AnalyticAcquisitionFunction, LogExpectedImprovement,
                                          LogProbabilityOfFeasibility)
from botorch.fit import fit_gpytorch_mll
from botorch.models import ModelListGP, SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from botorch.optim import optimize_acqf
from botorch.utils.sampling import draw_sobol_samples
from gpytorch.mlls import ExactMarginalLogLikelihood

from etchbench.sim import SPECS, EvalResult, Spec
from etchbench.space import KNOBS, from_unit, to_unit

DTYPE = torch.double
UNIT_BOUNDS = torch.stack([torch.zeros(len(KNOBS), dtype=DTYPE), torch.ones(len(KNOBS), dtype=DTYPE)])


def spec_constraints(spec: Spec) -> dict[int, tuple[float | None, float]]:
    """The spec as constraints on the outcomes (0 depth, 1 bow, 2 taper_deg); two-sided bounds are native."""
    return {0: (spec.depth - spec.depth_tol, spec.depth + spec.depth_tol),
            1: (None, spec.bow_max),
            2: (-spec.taper_max, spec.taper_max)}


def violation(spec: Spec, j: int, v: float) -> float:
    """How far outcome j sits from the spec's centre; the NaN policy's "worst" value maximizes it."""
    return (abs(v - spec.depth), v, abs(v))[j]


class Optimizer(Protocol):
    source: str  # label of the last ask(): "random" | "sobol" | "init" | "acq"

    def ask(self) -> dict[str, float]: ...

    def tell(self, res: EvalResult) -> None: ...


class RandomSearch:
    """Uniform in the unit cube, so log-uniform on the LOG_KNOBS (design §8.1)."""

    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)
        self.source = "random"

    def ask(self) -> dict[str, float]:
        return from_unit(self.rng.random(len(KNOBS))).as_dict()

    def tell(self, res: EvalResult) -> None:
        pass


def _fit_gp(x: torch.Tensor, y: torch.Tensor) -> SingleTaskGP:
    gp = SingleTaskGP(x, y.unsqueeze(-1), outcome_transform=Standardize(m=1))
    fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
    return gp


class _BO:
    """Initial design (Sobol, or the warm-start recipes), then one acquisition step per ask.

    Subclasses store one row of training outcomes per tell() in self.Y and build the acquisition.
    """

    def __init__(self, seed: int, n_init: int = 8, initial: Sequence[Mapping[str, float]] = ()):
        torch.manual_seed(seed)
        self.initial = [{k: float(r[k]) for k in KNOBS} for r in initial]
        self.n_init = len(self.initial) or n_init
        self.sobol = (None if self.initial
                      else draw_sobol_samples(bounds=UNIT_BOUNDS, n=n_init, q=1, seed=seed).squeeze(1))
        self.X: list[np.ndarray] = []
        self.Y: list[list[float]] = []
        self.source = ""

    def ask(self) -> dict[str, float]:
        i = len(self.X)
        if i < self.n_init:
            if self.initial:
                self.source = "init"
                return dict(self.initial[i])
            self.source = "sobol"
            return from_unit(self.sobol[i].numpy()).as_dict()
        self.source = "acq"
        cand, _ = optimize_acqf(self._acquisition(), bounds=UNIT_BOUNDS, q=1, num_restarts=10, raw_samples=512)
        return from_unit(cand.squeeze(0).detach().numpy()).as_dict()

    def tell(self, res: EvalResult) -> None:
        # The clipped recipe is what was simulated (brief defect 7).
        self.X.append(to_unit(res.recipe))
        self.Y.append(self._outcomes(res))

    def _outcomes(self, res: EvalResult) -> list[float]:
        raise NotImplementedError

    def _acquisition(self) -> AnalyticAcquisitionFunction:
        raise NotImplementedError


class BOScalar(_BO):
    """GP on −log1p(loss), maximized with LogExpectedImprovement.

    The spec enters only through the loss the Objective already computed, so none is stored here.
    """

    def __init__(self, seed: int, n_init: int = 8):
        super().__init__(seed, n_init)
        self.ok_losses: list[float] = []

    def _outcomes(self, res: EvalResult) -> list[float]:
        # Plan §2 NaN policy: a failed point takes the worst non-failed loss seen so far,
        # else its own loss, which already carries the NaN penalties.
        if not res.failed:
            self.ok_losses.append(res.loss)
            return [res.loss]
        return [max(self.ok_losses, default=res.loss)]

    def _acquisition(self) -> LogExpectedImprovement:
        x = torch.tensor(np.array(self.X), dtype=DTYPE)
        y = -torch.log1p(torch.tensor([row[0] for row in self.Y], dtype=DTYPE))
        return LogExpectedImprovement(_fit_gp(x, y), best_f=y.max())


class BOConstrained(_BO):
    """ModelListGP on (depth, bow, taper_deg), maximizing LogProbabilityOfFeasibility of the spec."""

    def __init__(self, seed: int, n_init: int = 8, initial: Sequence[Mapping[str, float]] = (),
                 spec: Spec = SPECS["main"]):
        super().__init__(seed, n_init, initial)
        self.spec = spec

    def _outcomes(self, res: EvalResult) -> list[float]:
        # Plan §2 NaN policy: impute the worst finite value seen so far per outcome; with none yet,
        # keep NaN so _acquisition leaves the point out of that outcome's training set.
        row = []
        for j, v in enumerate((res.depth, res.bow, res.taper_deg)):
            if math.isnan(v):
                seen = [y[j] for y in self.Y if not math.isnan(y[j])]
                v = max(seen, key=lambda y: violation(self.spec, j, y), default=math.nan)
            row.append(v)
        return row

    def _acquisition(self) -> LogProbabilityOfFeasibility:
        x = torch.tensor(np.array(self.X), dtype=DTYPE)
        y = torch.tensor(self.Y, dtype=DTYPE)
        gps = []
        for j in range(y.shape[1]):
            keep = ~torch.isnan(y[:, j])
            gps.append(_fit_gp(x[keep], y[keep, j]))
        return LogProbabilityOfFeasibility(ModelListGP(*gps), constraints=spec_constraints(self.spec))
