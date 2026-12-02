"""Run specs and on-disk run logs: one JSONL record per budget-consuming call plus a summary per run."""
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Mapping

import numpy as np

from etchbench.sim import EvalResult
from etchbench.space import KNOBS, Recipe

ARMS = ("random", "bo_scalar", "bo_con", "bo_warm", "agent", "agent_nohints")


@dataclass(frozen=True)
class RunSpec:
    arm: str
    repeat: int
    budget: int = 50
    spec_name: str = "main"  # key of sim.SPECS

    @property
    def run_id(self) -> str:
        return f"{self.arm}-r{self.repeat:02d}"

    @property
    def seed(self) -> int:
        return self.repeat


@dataclass(frozen=True)
class RunPaths:
    records: Path
    summary: Path
    messages: Path


def spec_dir(out_dir: Path, spec_name: str) -> Path:
    """The main spec owns out_dir; each corner-case spec gets out_dir/corner/<name>."""
    return Path(out_dir) if spec_name == "main" else Path(out_dir) / "corner" / spec_name


def paths(out_dir: Path, spec: RunSpec) -> RunPaths:
    base = spec_dir(out_dir, spec.spec_name) / "runs" / spec.arm / spec.run_id
    return RunPaths(records=base.with_name(base.name + ".jsonl"),
                    summary=base.with_name(base.name + ".summary.json"),
                    messages=base.with_name(base.name + ".messages.jsonl"))


def _plain(obj):
    if isinstance(obj, Mapping):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def dumps(obj) -> str:
    """JSON with NaN/inf as null (brief defect 4: json.dumps(nan) is not valid JSON)."""
    return json.dumps(_plain(obj), allow_nan=False)


def _nan_to_none(v: float) -> float | None:
    return None if math.isnan(v) else v


def _none_to_nan(v: float | None) -> float:
    return math.nan if v is None else float(v)


def record(spec: RunSpec, call: int, source: str, raw: Mapping[str, float],
           res: EvalResult, best_loss: float) -> dict:
    return dict(
        run_id=spec.run_id, arm=spec.arm, repeat=spec.repeat, call=call, source=source,
        proposed={k: float(raw[k]) for k in KNOBS},
        recipe=res.recipe.as_dict(),
        clipped=res.clipped, seed=res.seed, cached=res.cached,
        depth_um=_nan_to_none(res.depth), bow_um=_nan_to_none(res.bow),
        taper_deg=_nan_to_none(res.taper_deg), cd_top_um=_nan_to_none(res.cd_top),
        depth_err=res.depth_err, bow_pen=res.bow_pen, taper_pen=res.taper_pen, loss=res.loss,
        passed=res.passed, failed=res.failed, best_loss=best_loss,
        profile=np.round(res.profile, 4).tolist(),
        sim_s=res.sim_s,
        t=datetime.now(timezone.utc).isoformat(),
    )


def result_from_record(rec: dict) -> EvalResult:
    return EvalResult(
        recipe=Recipe.from_dict(rec["recipe"]), clipped=rec["clipped"], seed=rec["seed"],
        cached=rec["cached"],
        depth=_none_to_nan(rec["depth_um"]), bow=_none_to_nan(rec["bow_um"]),
        taper_deg=_none_to_nan(rec["taper_deg"]), cd_top=_none_to_nan(rec["cd_top_um"]),
        depth_err=rec["depth_err"], bow_pen=rec["bow_pen"], taper_pen=rec["taper_pen"],
        loss=rec["loss"], passed=rec["passed"], failed=rec["failed"],
        profile=np.array(rec["profile"], dtype=float).reshape(-1, 2), sim_s=rec["sim_s"],
    )


def append(path: Path, obj: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(dumps(obj) + "\n")
        f.flush()


def load_records(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def summarize(spec: RunSpec, records: list[dict], status: str, wall_s: float, **extra) -> dict:
    best = min(records, key=lambda r: r["loss"], default=None)
    first_pass = next((r for r in records if r["passed"]), None)
    return dict(
        run_id=spec.run_id, arm=spec.arm, repeat=spec.repeat, seed=spec.seed, budget=spec.budget,
        spec=spec.spec_name, status=status, n_calls=len(records),
        first_pass_call=first_pass["call"] if first_pass else None,
        best_loss=best["loss"] if best else None,
        best_recipe=best["recipe"] if best else None,
        pass_recipe=first_pass["recipe"] if first_pass else None,
        n_failed=sum(r["failed"] for r in records),
        n_clipped=sum(r["clipped"] for r in records),
        n_cache_hits=sum(r["cached"] for r in records),
        wall_s=wall_s, versions=versions(), **extra,
    )


def write_summary(path: Path, summary: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(dumps(summary), encoding="utf-8")
    os.replace(tmp, path)


def load_summaries(out_dir: Path, arm: str | None = None) -> list[dict]:
    pattern = f"{arm or '*'}/*.summary.json"
    return [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((Path(out_dir) / "runs").glob(pattern))]


def versions() -> dict:
    def version(dist: str) -> str:
        try:
            return metadata.version(dist)
        except metadata.PackageNotFoundError:
            return "-"
    return {"viennaps": version("viennaps"), "botorch": version("botorch"),
            "sdk": version("claude-agent-sdk")}
