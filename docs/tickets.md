# Tickets — etch-recipe benchmark (Advisor I)

Source of truth: `docs/brief.md` (contract), `docs/plan.md` (science, locked), `docs/design.md` (architecture, locked).
This file turns design §7's work packages into worker tickets. Where the design was under-specified or had a defect, the ticket pins a decision, and the decision is listed under **Design issues** at the end.

## Wave schedule

| Wave | Tickets (parallel within a wave) | Gate to start |
|---|---|---|
| W1 | I-1-1 | — |
| W2 | I-2-1, I-3-1, I-5-1 | I-1-1 accepted |
| W3 | I-4-1 | I-1-1 and I-2-1 accepted. Only I-3-1's pinned `run_agent` signature is needed, not its code |
| W4 | I-E-1, I-E-2 (in parallel; E2 runs its agent runs serially) | I-E-1 needs I-2-1 and I-4-1. I-E-2 needs I-3-1 and I-4-1 |
| W5 | I-7-1 (may start once I-E-1 is done, overlapping E2), I-6-1, I-8-1 (both after I-E-2) | see depends_on |

## File ownership (disjoint)

| Ticket | Owns (create/modify) |
|---|---|
| I-1-1 | `pyproject.toml`, `.gitignore`, `etchbench/__init__.py`, `etchbench/space.py`, `etchbench/sim.py`, `etchbench/runlog.py`, `tests/test_space.py`, `tests/test_sim.py`, `.venv/` (not committed) |
| I-2-1 | `etchbench/optimizers.py`, `tests/test_optimizers.py` |
| I-3-1 | `etchbench/agent.py`, `tests/test_agent_tool.py`, `results/smoke/**` |
| I-4-1 | `etchbench/runner.py`, `etchbench/robust.py`, `etchbench/__main__.py`, `tests/test_runner.py` |
| I-5-1 | `etchbench/analysis.py`, `tests/test_analysis.py` |
| I-E-1 | `results/runs/random/**`, `results/runs/bo_scalar/**`, `results/runs/bo_con/**`, `results/robust/random.jsonl`, `results/robust/bo_scalar.jsonl`, `results/robust/bo_con.jsonl`, `results/logs/e1_wallclock.json` |
| I-E-2 | `results/runs/agent/**`, `results/runs/agent_nohints/**`, `results/runs/bo_warm/**`, `results/robust/agent.jsonl`, `results/robust/agent_nohints.jsonl`, `results/robust/bo_warm.jsonl`, `results/logs/e2_wallclock.json`, `results/figures/**`, `results/tables/**` |
| I-6-1 | `notebooks/walkthrough.ipynb` |
| I-7-1 | `app/app.py`, `app/README.md`, `app/requirements.txt`, `app/packages.txt`, `app/deploy.py` |
| I-8-1 | `README.md`, `report/main.tex`, `report/refs.bib`, `report/main.pdf` (only if built), `slides/build_deck.py`, `slides/deck.pptx` |

No path appears under two tickets. `results/figures/**` and `results/tables/**` belong to I-E-2 only. I-E-1 writes draft figures to `%TEMP%`.

Every worker prompt carries its own venv, style, no-commit and report rules, so each one stands alone.

---

TICKET id: I-1-1
domain: core
severity: P0
title: Pinned venv, package skeleton, recipe space, faithful simulator wrapper, run-log I/O
depends_on: —
files: pyproject.toml, .gitignore, etchbench/__init__.py, etchbench/space.py, etchbench/sim.py, etchbench/runlog.py, tests/test_space.py, tests/test_sim.py, .venv/ (local only, gitignored)
worker_prompt: |
  You are a worker implementing one ticket in the repo C:\Users\choue\Desktop\ece8803-etch-benchmark
  (a benchmark of a Claude agent vs Bayesian optimization on a ViennaPS plasma-etch simulator,
  for a Georgia Tech course project). You have not seen any earlier conversation. Everything you
  need is here or in the docs named below.

  READ FIRST: docs/brief.md (whole file, especially "The physical problem" and "Known defects"),
  docs/plan.md §0 and §2, docs/design.md §1, §2.1, §2.2, §2.3, §4 and §6.
  Source notebook (read-only): C:\Users\choue\Desktop\khan-lab-website\AI4Semi\notebooks\Module 4 Agentic AI as a Process Engineer\agentic_etch_lab_ECE8803_AI4_2.ipynb.
  It is JSON. Read code cells with python and PYTHONIOENCODING=utf-8 (the Windows console is cp1252).
  The cells you port are cell 3 (setup), cell 5 (ordered_profile, etch), cell 7 (metrics), cell 9 (TARGET), cell 12 (BOUNDS, score).
  Never edit anything under C:\Users\choue\Desktop\khan-lab-website. Never open cookies_storage.txt,
  session_storage.txt or docs/cookies.txt.txt anywhere.

  FILES YOU OWN (create/modify only these): pyproject.toml, .gitignore, etchbench/__init__.py,
  etchbench/space.py, etchbench/sim.py, etchbench/runlog.py, tests/test_space.py, tests/test_sim.py,
  and the local .venv/. Do not create or touch any other file.

  STEP 1 · VENV (you create it; every later ticket reuses it)
  - `py -3.14 -m venv .venv` in the repo root. If any pinned package below fails to install or
    import on 3.14, delete .venv, recreate it with `py -3.13 -m venv .venv`, and say so in your report.
  - pyproject.toml: setuptools build, package `etchbench` only, requires-python >=3.13,
    exact pins (design §1):
      deps: viennaps==4.6.2 viennals==5.8.5 numpy==2.5.5 scipy==1.18.1 pandas==2.3.3
            matplotlib==3.11.2 torch==2.15.0 botorch==0.18.1 gpytorch==1.15.2
      [agent]: claude-agent-sdk==0.2.189
      [dev]: pytest==9.2.0 nbconvert==7.17.2 nbclient==0.11.0 ipykernel==7.4.0 python-pptx==1.0.2 gradio==6.32.0
    viennals MUST be 5.8.5 (5.9.0 and 5.10.0 fail to import, see plan §0).
    pytest config: testpaths=["tests"], markers = ["llm: makes a real Claude call (never run by default)"],
    addopts = "-m 'not llm'" so a bare `pytest` can never call the LLM.
  - Install: `.\.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[agent,dev]"`.
    Never pip-install into a global interpreter.
  - .gitignore: .venv/ __pycache__/ .pytest_cache/ tools/ *.egg-info/ report/*.aux report/*.log report/*.bbl report/*.blg report/*.out
  - etchbench/__init__.py is EMPTY (importing etchbench must not import claude_agent_sdk or torch).

  STEP 2 · etchbench/space.py (design §2.1). Implement exactly:
  ```python
  KNOBS = ("ion_flux","etchant_flux","oxygen_flux","mean_ion_energy","ion_exponent","duration")
  BOUNDS = {"ion_flux":(1.0,50.0), "etchant_flux":(100.0,5000.0), "oxygen_flux":(1.0,1000.0),
            "mean_ion_energy":(50.0,300.0), "ion_exponent":(50.0,1000.0), "duration":(0.2,1.5)}
  LOG_KNOBS = frozenset({"ion_flux","etchant_flux","oxygen_flux","ion_exponent"})
  @dataclass(frozen=True)
  class Recipe:            # six floats, fields in KNOBS order
      def as_dict(self) -> dict[str, float]
      @classmethod
      def from_dict(cls, d: Mapping[str, float]) -> "Recipe"
  def clip_round(raw: Mapping[str, float]) -> tuple[Recipe, bool]   # clip to BOUNDS, then round to 6 significant figures; bool = any knob was clipped
  def to_unit(r: Recipe) -> np.ndarray     # shape (6,), in [0,1]; log10 for LOG_KNOBS, linear otherwise
  def from_unit(u: np.ndarray) -> Recipe   # inverse of to_unit, then clip_round (canonical form)
  ```
  clip_round must be idempotent. A missing knob in `raw` raises KeyError. Non-finite values raise ValueError.

  STEP 3 · etchbench/sim.py (design §2.2). Port the notebook FAITHFULLY:
  - Module import: `vps.setDimension(2)`, `vps.Logger.setLogLevel(vps.LogLevel.ERROR)`,
    `vps.Length.setUnit("um")`, `vps.Time.setUnit("min")`. Constants TRENCH_W=0.4, MASK_H=0.4, XEXT=1.0.
  - `def set_threads(n: int) -> None` wraps vps.setNumThreads.
  - `ordered_profile(ls)` verbatim from cell 5.
  - `def simulate(recipe: Recipe, seed: int | None, grid: float = 0.06, rays: int = 250) -> np.ndarray`:
    the notebook `etch` body (REFLECTIVE_BOUNDARY, MakeTrench(trenchWidth=0.4, trenchDepth=0.0, maskHeight=0.4),
    SF6O2Etching(..., sigmaIonEnergy=10.0, ...)). With seed set: `rp.useRandomSeeds = False; rp.rngSeed = seed`.
    With seed None: leave the ViennaPS default (random seeds).
  - `metrics(prof)` verbatim from cell 7, INCLUDING its rounding (depth 4 dp, taper 3 dp, bow 4 dp, cd_top 4 dp)
    and its NaN branch (len(side)<3 or depth<0.05).
  - Spec and score:
  ```python
  TARGET = dict(depth=1.50, depth_tol=0.05, bow_max=0.020, taper_max=1.0)
  NAN_PENALTY = 10.0
  def recipe_seed(r: Recipe) -> int   # int.from_bytes(sha256(json.dumps(r.as_dict(), sort_keys=True).encode()).digest()[:4], "big") & 0x7FFFFFFF ; NEVER builtin hash()
  def score(m: dict) -> dict
      # notebook formula and rounding (loss 3 dp, depth_err/bow_pen/taper_pen 2 dp, `passed` computed on the UNROUNDED terms as in the notebook),
      # except: each term whose input is NaN (depth, bow or taper_deg) becomes NAN_PENALTY (fixes brief defect 4: max(0, nan) == 0).
      # returns dict(loss, depth_err, bow_pen, taper_pen, passed, failed); failed = any of depth/bow/taper_deg is NaN; passed is False when failed.
  @dataclass(frozen=True)
  class EvalResult:
      recipe: Recipe; clipped: bool; seed: int | None; cached: bool
      depth: float; bow: float; taper_deg: float; cd_top: float      # µm, µm, deg, µm; NaN allowed
      depth_err: float; bow_pen: float; taper_pen: float; loss: float; passed: bool; failed: bool
      profile: np.ndarray; sim_s: float
  class Objective:                        # one instance per run = fresh cache (fixes defects 1 and 2)
      def __init__(self, grid: float = 0.06, rays: int = 250)
      cache: dict[Recipe, EvalResult]      # public; agent resume may pre-fill it
      def __call__(self, raw: Mapping[str, float]) -> EvalResult
          # clip_round -> recipe_seed -> cache lookup (hit: same result with cached=True; it still counts as a call for the caller)
          # -> simulate -> metrics -> score. Logged/returned recipe is the CLIPPED one (fixes defect 7).
  def evaluate(r: Recipe, seed: int | None, grid: float = 0.06, rays: int = 250) -> EvalResult   # uncached; seed=None => random seeds (robust re-check)
  ```
    A ViennaPS exception or an empty profile yields depth/bow/taper/cd_top = NaN, failed=True, profile of shape (0,2).
    It never raises into the caller. Bad input to clip_round (missing knob, non-finite) is the only thing that raises.

  STEP 4 · etchbench/runlog.py (design §2.3). RunSpec lives HERE (not in runner.py) so agent.py and
  runner.py can be built in parallel without importing each other. Implement:
  ```python
  ARMS = ("random","bo_scalar","bo_con","bo_warm","agent","agent_nohints")
  @dataclass(frozen=True)
  class RunSpec:
      arm: str; repeat: int; budget: int = 50
      @property
      def run_id(self) -> str: ...      # f"{arm}-r{repeat:02d}"
      @property
      def seed(self) -> int: ...        # == repeat
  @dataclass(frozen=True)
  class RunPaths: records: Path; summary: Path; messages: Path
  def paths(out_dir: Path, spec: RunSpec) -> RunPaths      # out_dir/runs/<arm>/<run_id>.jsonl | .summary.json | .messages.jsonl
  def dumps(obj) -> str            # json.dumps with NaN/±inf -> null, numpy scalars/arrays -> python, allow_nan=False (always valid JSON)
  def record(spec: RunSpec, call: int, source: str, raw: Mapping[str, float], res: EvalResult, best_loss: float) -> dict
      # exact §2.3 keys: run_id, arm, repeat, call, source, proposed{6}, recipe{6}, clipped, seed, cached,
      # depth_um, bow_um, taper_deg, cd_top_um, depth_err, bow_pen, taper_pen, loss, passed, failed,
      # best_loss, profile ([[x,y],...] rounded to 4 dp), sim_s, t (ISO-8601 UTC)
  def result_from_record(rec: dict) -> EvalResult           # inverse of record() (null -> NaN), used for resume
  def append(path: Path, obj: dict) -> None                  # one dumps() line, mkdir parents, flush
  def load_records(path: Path) -> list[dict]                 # [] if missing
  def summarize(spec: RunSpec, records: list[dict], status: str, wall_s: float, **extra) -> dict
      # §2.3 summary keys: run_id, arm, repeat, seed, budget, status, n_calls, first_pass_call (None if none),
      # best_loss, best_recipe, pass_recipe, n_failed, n_clipped, n_cache_hits, wall_s, versions; plus **extra (e.g. agent={...})
  def write_summary(path: Path, summary: dict) -> None       # atomic: write <path>.tmp then os.replace
  def load_summaries(out_dir: Path, arm: str | None = None) -> list[dict]   # reads out_dir/runs/*/*.summary.json
  def versions() -> dict                                     # {"viennaps":..., "botorch":..., "sdk":...} via importlib.metadata, "-" if absent
  ```
  runlog must not import torch or claude_agent_sdk.

  STEP 5 · tests (pytest, fast, no network):
  - tests/test_space.py: to_unit/from_unit round trip on random points; log knobs are log10-spaced
    (u=0.5 on ion_flux gives sqrt(1*50)); clip flag true only when out of bounds; 6-sig-fig rounding; idempotence.
  - tests/test_sim.py: metrics on hand-built synthetic polylines (straight wall => taper 0, bow 0;
    bulged wall => known bow); score NaN handling gives 10 per NaN term and failed=True, passed=False;
    `recipe_seed` identical in a subprocess (`subprocess.run([sys.executable, "-c", ...])`);
    seeded determinism: `simulate(r, seed=7, grid=0.12, rays=50)` twice gives identical arrays;
    `runlog.dumps({"x": float("nan")})` parses with json.loads and gives None; record -> dumps -> loads -> result_from_record round trip.

  STYLE: simple, idiomatic Python; type hints; no dead code; no commented-out code; no breadcrumb
  comments ("moved", "was", "changed"). Comments only where the physics or a fix needs explaining
  (cite the brief defect number). No plotting in this ticket.

  VERIFY (run from the repo root and paste the outputs):
  1. `.\.venv\Scripts\python.exe --version`
  2. `.\.venv\Scripts\python.exe -c "import viennaps, botorch, claude_agent_sdk, gradio; print('ok')"`
  3. `.\.venv\Scripts\python.exe -m pip freeze | Select-String "viennaps|viennals|torch|botorch|gpytorch|claude-agent-sdk|gradio|numpy"`
  4. `.\.venv\Scripts\python.exe -m pytest -q`
  5. Regression anchor vs the notebook's saved outputs (made on macOS, 1 thread, unseeded, so expect
     noise of about 0.01 µm depth): run Objective() on {ion_flux 12, etchant_flux 1800, mean_ion_energy 100,
     ion_exponent 200} with (a) oxygen_flux 10, duration 0.6 and (b) oxygen_flux 300, duration 0.6. The notebook printed
     (a) depth 1.534, taper -1.584, bow 0.1432 and (b) depth 1.3237, taper -0.368, bow 0.0275. Print yours.
     Pass if |Δdepth| ≤ 0.04, |Δbow| ≤ 0.01 and |Δtaper| ≤ 0.5. If it fails, STOP and report the numbers. Do NOT change the physics to force a match.
  6. `.\.venv\Scripts\python.exe -c "import sys, etchbench; print('claude_agent_sdk' in sys.modules, 'torch' in sys.modules)"` must print `False False`.

  Do not git commit or push. Do not install anything outside .venv.
  REPORT: list of files changed; each acceptance item with PASS/FAIL and a short excerpt of command
  output; the Python version the venv ended up on; anything in design.md you had to interpret.
acceptance:
  - `.\.venv\Scripts\python.exe -c "import viennaps, botorch, claude_agent_sdk, gradio"` exits 0
  - pip freeze shows viennaps==4.6.2, viennals==5.8.5, torch==2.15.0+cpu, botorch==0.18.1, claude-agent-sdk==0.2.189, gradio==6.32.0
  - `.\.venv\Scripts\python.exe -m pytest -q` passes (test_space, test_sim) and selects no `llm` tests
  - Regression anchor within tolerance (|Δdepth| ≤ 0.04 µm, |Δbow| ≤ 0.01 µm, |Δtaper| ≤ 0.5°) for both notebook recipes, or the worker stopped and reported
  - NaN terms score 10 each, failed=True, passed=False; `runlog.dumps` output always parses as JSON
  - `import etchbench` loads neither claude_agent_sdk nor torch

---

TICKET id: I-2-1
domain: optimizers
severity: P0
title: RandomSearch, BO-scalar (LogEI) and BO-constrained (LogPoF, warm start) behind ask/tell
depends_on: I-1-1
files: etchbench/optimizers.py, tests/test_optimizers.py
worker_prompt: |
  You are a worker implementing one ticket in C:\Users\choue\Desktop\ece8803-etch-benchmark
  (agent vs Bayesian optimization benchmark on a ViennaPS etch simulator). You have not seen any
  earlier conversation.

  READ FIRST: docs/brief.md; docs/plan.md §2 ("BO settings", "NaN policy", "Warm start");
  docs/design.md §2.1, §2.2, §2.4, §8 notes 1–2. Read etchbench/space.py and etchbench/sim.py (already built) for the interfaces you consume.

  FILES YOU OWN: etchbench/optimizers.py, tests/test_optimizers.py. Do not modify anything else.
  If you think space.py or sim.py needs a change, stop and report it instead of editing.

  VENV: use only C:\Users\choue\Desktop\ece8803-etch-benchmark\.venv (already created with pinned
  versions: torch 2.15.0+cpu, botorch 0.18.1, gpytorch 1.15.2). Never pip install anything; if
  something is missing, stop and report.

  IMPLEMENT (design §2.4), all in the [0,1]^6 unit cube from space.to_unit/from_unit (no Normalize; design §8.2):
  ```python
  class Optimizer(Protocol):
      source: str                                   # label of the LAST ask(): "random" | "sobol" | "init" | "acq"
      def ask(self) -> dict[str, float]             # raw proposal (Recipe.as_dict() of from_unit(u))
      def tell(self, raw: Mapping[str, float], res: EvalResult) -> None
  class RandomSearch:   def __init__(self, seed: int)                      # rng = np.random.default_rng(seed); from_unit(rng.random(6)); source "random"
  class BOScalar:       def __init__(self, seed: int, n_init: int = 8)
  class BOConstrained:  def __init__(self, seed: int, n_init: int = 8, initial: Sequence[Mapping[str, float]] = ())
  ```
  Shared details:
  - Constructor calls torch.manual_seed(seed). Use torch.double throughout.
  - Initial design: `draw_sobol_samples(bounds=unit_bounds, n=n_init, q=1, seed=seed).squeeze(1)`, source "sobol".
    BOConstrained with `initial` non-empty: ask() returns those recipes first, in order, source "init",
    and n_init = len(initial) (no Sobol points). This is the warm start (plan §2 H4).
  - After the initial design: fit, then
    `optimize_acqf(acq, bounds=unit_bounds, q=1, num_restarts=10, raw_samples=512)`, source "acq".
  - tell() appends to_unit(res.recipe) (the CLIPPED recipe) with the outcome(s).
  - BOScalar: SingleTaskGP(train_X, Y, outcome_transform=Standardize(m=1)) on Y = −log1p(loss);
    fit_gpytorch_mll(ExactMarginalLogLikelihood); acquisition `LogExpectedImprovement(model, best_f=Y.max())`.
    NaN policy (plan §2): for a failed result, use the worst (largest) loss among non-failed results
    seen so far; if none exist yet, use the failed result's own loss (which already carries the NaN penalties).
  - BOConstrained: ModelListGP of three SingleTaskGP(Standardize(m=1)) on depth, bow and taper_deg;
    `LogProbabilityOfFeasibility(model, constraints={0: (1.45, 1.55), 1: (None, 0.02), 2: (-1.0, 1.0)})`
    (signature verified on botorch 0.18.1: `(model, constraints: dict[int, tuple[float|None, float|None]])`).
    NaN policy: per outcome, impute the worst finite value seen so far (depth: value farthest from 1.50;
    bow: max; taper: value with the largest |taper|, sign kept). If an outcome has no finite value yet,
    leave that point out of that outcome's training set (each SingleTaskGP in the ModelListGP has its own data).
  - The run loop (in runner.py, not yours) stops at the first pass, so no post-feasible acquisition is needed (design §8.3: YAGNI).

  TESTS (tests/test_optimizers.py, fast, NO ViennaPS calls; build fake EvalResult objects with a cheap analytic function of the unit vector):
  - RandomSearch(seed=3) gives the same 5 proposals twice; all inside BOUNDS.
  - BOScalar and BOConstrained: after 8 Sobol asks and tells, ask() returns a recipe inside BOUNDS with source "acq"; same seed => same first 8 proposals.
  - BOConstrained(initial=[r1, r2, r3]) returns r1, r2, r3 first (source "init"), then "acq".
  - Failed results (NaN bow/taper) do not crash either BO, and the imputed training values are finite.

  STYLE: simple, idiomatic; type hints; no dead code; no breadcrumb comments; no plotting.

  VERIFY (paste outputs):
  1. `.\.venv\Scripts\python.exe -m pytest -q tests/test_optimizers.py`
  2. `.\.venv\Scripts\python.exe -m pytest -q` (whole suite still green)
  3. Real-sim timing check, budget 15, inline script run with `-c` (do not create a file): set
     `sim.set_threads(8)`, then loop `for call in 1..15: raw=opt.ask(); res=obj(raw); opt.tell(raw,res); if res.passed: break`
     with BOConstrained(seed=0) and a fresh sim.Objective(). Print each call's (source, loss, passed) and the total wall time.
     It must finish in under 60 s.
  4. Same check with BOScalar(seed=0); print the wall time.

  Do not git commit or push.
  REPORT: files changed; acceptance PASS/FAIL with output excerpts (include the per-call table from check 3); any botorch warnings you saw.
acceptance:
  - `.\.venv\Scripts\python.exe -m pytest -q tests/test_optimizers.py` passes
  - Full `pytest -q` passes
  - bo_con loop with budget 15 on the real simulator finishes in < 60 s with every proposal inside BOUNDS
  - Same seed gives identical Sobol proposals; warm start replays `initial` first with source "init"

---

TICKET id: I-3-1
domain: agent
severity: P0
title: Claude Agent SDK runner with in-process MCP etch tool, in-tool budget gate, resume, one real smoke
depends_on: I-1-1
files: etchbench/agent.py, tests/test_agent_tool.py, results/smoke/**
worker_prompt: |
  You are a worker implementing one ticket in C:\Users\choue\Desktop\ece8803-etch-benchmark
  (benchmarking a Claude Opus 5.5 agent against Bayesian optimization on a ViennaPS etch simulator).
  You have not seen any earlier conversation.

  READ FIRST: docs/brief.md (especially "Known defects" 1, 3, 4, 7, 8 and "Locked decisions: Agent");
  docs/plan.md §2 and §7 (last two rows); docs/design.md §2.2, §2.3 and ALL of §3.
  Source notebook (read-only) for verbatim texts: C:\Users\choue\Desktop\khan-lab-website\AI4Semi\notebooks\Module 4 Agentic AI as a Process Engineer\agentic_etch_lab_ECE8803_AI4_2.ipynb,
  cell 15 (ETCH_TOOL, SYSTEM) and cell 18 (user prompt). Parse the JSON with python and PYTHONIOENCODING=utf-8.
  Read etchbench/sim.py and etchbench/runlog.py (already built) for EvalResult, Objective, RunSpec, paths, record, summarize, append, write_summary, result_from_record, dumps.

  FILES YOU OWN: etchbench/agent.py, tests/test_agent_tool.py, and the directory results/smoke/.
  Do not modify anything else (no edits to sim.py/runlog.py; report needed changes instead).

  VENV: only C:\Users\choue\Desktop\ece8803-etch-benchmark\.venv (claude-agent-sdk 0.2.189 installed).
  Never pip install. AUTH: the agent runs on the student's Claude Code subscription (OAuth login of
  the Claude Code CLI). ANTHROPIC_API_KEY must NOT be set; run_agent must refuse to start if it is in
  os.environ (raise RuntimeError with a clear message), because the SDK forwards the environment and would bill the API.

  IMPLEMENT etchbench/agent.py (design §3):
  - Texts: SYSTEM = notebook SYSTEM verbatim, formatted from sim.TARGET. USER(budget) =
    f"Find a passing recipe. You may call the tool at most {budget} times. Start with a baseline you can reason from."
    INPUT_SCHEMA = notebook input_schema verbatim (dict). TOOL_HINTED = notebook ETCH_TOOL description verbatim.
    TOOL_NOHINTS and its schema exactly as design §3 specifies (same tool name, knob names, units and ranges;
    causal/interpretive clauses removed). Arm "agent" uses the hinted texts; arm "agent_nohints" uses the no-hints texts.
  - EtchTool, a plain class usable without the SDK:
  ```python
  class EtchTool:
      def __init__(self, spec: RunSpec, objective: Callable[[Mapping[str, float]], EvalResult], paths: RunPaths)
      calls: int; passed: bool; n_rejected: int; best_loss: float
      def restore(self, records: list[dict]) -> None   # calls=len, passed=any passed, best_loss=min loss; pre-fills objective.cache via runlog.result_from_record when the objective has .cache
      async def __call__(self, args: dict) -> dict
  ```
    Gate, executed synchronously BEFORE any await (fixes brief defect 3):
    ```
    if self.passed:                 return reject("a recipe already passed; the run is over")
    if self.calls >= spec.budget:   return reject(f"budget of {spec.budget} calls exhausted")
    self.calls += 1; n = self.calls
    res = objective(args)           # synchronous; blocking the event loop is intended
    runlog.append(paths.records, runlog.record(spec, n, "agent", args, res, best_loss))
    ```
    Success returns {"content":[{"type":"text","text": runlog.dumps(result)}]} where result has exactly:
    call, recipe_used{6}, clipped, depth, taper_deg, bow, cd_top, depth_err, bow_pen, taper_pen, loss, passed, failed (NaN -> null).
    No calls_remaining field. reject(msg) returns {"content":[{"type":"text","text":"REJECTED: "+msg}],"is_error":True},
    increments n_rejected, appends a {"type":"rejected", ...} line to paths.messages, and never consumes budget.
  - SDK wiring, exactly as design §3 (verified on 0.2.189; `tool(name, description, input_schema)` and
    `create_sdk_mcp_server(name, version, tools)`; ClaudeAgentOptions has tools, skills, setting_sources,
    strict_mcp_config, allowed_tools, max_turns, resume, cli_path, cwd):
  ```python
  server  = create_sdk_mcp_server("etch", tools=[tool("run_etch_process", desc, schema)(etch_tool)])
  options = ClaudeAgentOptions(model="claude-opus-5-5", system_prompt=SYSTEM, tools=[],
      mcp_servers={"etch": server}, strict_mcp_config=True,
      allowed_tools=["mcp__etch__run_etch_process"], setting_sources=[], skills=[],
      max_turns=spec.budget + 10, cwd=str(paths.records.parent), resume=session_id_or_None)
  ```
    No temperature/top_p/top_k (brief defect 8). If the bundled CLI fails to authenticate, retry once with
    cli_path=shutil.which("claude") and record which CLI was used in the summary.
  - Public entry point (runner.py, written in parallel by another worker, calls exactly this):
  ```python
  def run_agent(spec: RunSpec, out_dir: Path, *, fresh: bool = False, query_fn=None) -> dict
      # returns the summary dict it wrote with runlog.write_summary; query_fn defaults to claude_agent_sdk.query (injectable for tests)
  ```
    Behaviour:
    * Summary exists with status "complete": return it without doing anything.
    * fresh=True: delete the run's records/summary/messages files and start over.
    * Partial run (records exist, status not complete): rebuild EtchTool via restore(records), find the
      session_id (from the summary, else the last init/system line in messages.jsonl). If found, resume with
      prompt "Continue." and resume=session_id; if not found, delete the partial files and start fresh.
    * Main thread: `sim.set_threads(os.cpu_count())`, objective = sim.Objective().
    * For each message from query_fn: append one messages.jsonl line {"type", "t", ...} for SystemMessage(init: session_id, tools list, mcp_servers),
      AssistantMessage (text blocks, tool_use blocks with input, and .model), UserMessage tool results,
      RateLimitEvent (rate_limit_info: status, resets_at, rate_limit_type) and ResultMessage
      (subtype, num_turns, session_id, total_cost_usd, usage, model_usage, result text).
    * Status: "complete" on a successful ResultMessage; "rate_limited" on a RateLimitEvent with status "rejected"
      (stop consuming the stream); "error" on an is_error ResultMessage or a ProcessError/CLIConnectionError.
      Never retry on a rate limit. Always write the summary (also on error) via runlog.summarize(..., agent={model,
      session_id, num_turns, total_cost_usd, usage, model_usage, n_rejected, result_subtype, final_text, rate_limit_events, cli})
      where model is the first AssistantMessage.model seen.
  - agent.py imports claude_agent_sdk at module top; nothing else in the package imports agent.py at import time.

  TESTS (tests/test_agent_tool.py). Fast tests use NO LLM and NO ViennaPS (a fake objective that returns
  EvalResult-like objects; the fake passes when the recipe's duration > 1.4, otherwise fails):
  - 60 concurrent calls with asyncio.gather on a never-passing fake, budget 50 => exactly 50 records in the JSONL, 10 REJECTED results, n_rejected == 10.
  - After a passing call, further calls are rejected and write no records.
  - restore() from a JSONL with 7 records => calls == 7 and the next accepted call is logged as call 8.
  - run_agent refuses when ANTHROPIC_API_KEY is set (monkeypatch.setenv).
  - run_agent with a fake query_fn (async generator yielding claude_agent_sdk message dataclasses you construct directly):
    (a) init SystemMessage + ResultMessage(success) => summary status "complete" with session_id;
    (b) a RateLimitEvent with status "rejected" => status "rate_limited", session_id kept, and a rerun with a fake
        that records its `options.resume` sees that session_id and prompt "Continue.".
  - ONE test marked `@pytest.mark.llm`: run_agent(RunSpec("agent", 0, budget=3), Path("results/smoke"), fresh=True) with the
    real SDK. It asserts status "complete", 1 ≤ n_calls ≤ 3, agent.model starts with "claude-opus-5-5", and that the init
    message's tool list is exactly ["mcp__etch__run_etch_process"] (no Bash/Read/Write/Web, no user MCP servers).

  STYLE: simple, idiomatic; type hints; no dead code; no breadcrumb comments.

  VERIFY (paste outputs):
  1. `.\.venv\Scripts\python.exe -m pytest -q tests/test_agent_tool.py` (llm test deselected by default)
  2. `.\.venv\Scripts\python.exe -m pytest -q` (whole suite)
  3. EXACTLY ONE real smoke run, and only after 1–2 pass. It uses the student's subscription, so keep it tiny and do not repeat it:
     `Remove-Item Env:ANTHROPIC_API_KEY -ErrorAction SilentlyContinue; .\.venv\Scripts\python.exe -m pytest -m llm -q tests/test_agent_tool.py`
     If it fails, do NOT rerun it in a loop. Fix only obvious wiring bugs found from results/smoke/runs/agent/agent-r00.messages.jsonl;
     you may rerun at most once more, and must report both attempts. If the failure is a usage limit, stop and report.
  4. Paste results/smoke/runs/agent/agent-r00.summary.json (agent block: model, num_turns, total_cost_usd, usage) and the init line of the messages file.

  Do not git commit or push.
  REPORT: files changed; acceptance PASS/FAIL with output excerpts; the smoke summary; number of real LLM runs made (must be 1, at most 2).
acceptance:
  - `pytest -q tests/test_agent_tool.py` passes without network; 60 concurrent calls give exactly 50 records and 10 rejects
  - Calls after a pass are rejected; restore() continues numbering; ANTHROPIC_API_KEY set => refusal
  - Fake rate-limit stream gives status "rate_limited" and the rerun resumes with the stored session_id and "Continue."
  - Exactly one real smoke run (at most one retry) wrote `results/smoke/runs/agent/agent-r00.summary.json` with status "complete", n_calls ≤ 3, model starting "claude-opus-5-5"
  - The smoke init message lists only `mcp__etch__run_etch_process` as a tool

---

TICKET id: I-4-1
domain: runner
severity: P0
title: Run matrix, process pool, resume, robust re-evaluation and the CLI
depends_on: I-1-1, I-2-1 (and I-3-1's pinned run_agent signature; its code is not required to start)
files: etchbench/runner.py, etchbench/robust.py, etchbench/__main__.py, tests/test_runner.py
worker_prompt: |
  You are a worker implementing one ticket in C:\Users\choue\Desktop\ece8803-etch-benchmark
  (agent vs Bayesian optimization benchmark on a ViennaPS etch simulator). You have not seen any earlier conversation.

  READ FIRST: docs/brief.md; docs/plan.md §2 and §3; docs/design.md §2.3, §2.4 (runner loop), §3 ("Rate limit and resume"), §4 and §6.
  Read etchbench/space.py, sim.py, runlog.py and optimizers.py (already built).
  etchbench/agent.py is being written in parallel by another worker; you only call its pinned entry point:
  `agent.run_agent(spec: RunSpec, out_dir: Path, *, fresh: bool = False) -> dict` (returns the written summary; summary["status"] in {"complete","rate_limited","error"}).
  Import it LAZILY inside the agent branch (`from etchbench import agent`) so non-agent runs never import claude_agent_sdk.

  FILES YOU OWN: etchbench/runner.py, etchbench/robust.py, etchbench/__main__.py, tests/test_runner.py. Touch nothing else.

  VENV: only C:\Users\choue\Desktop\ece8803-etch-benchmark\.venv. Never pip install.

  IMPLEMENT
  runner.py:
  ```python
  def make_optimizer(spec: RunSpec, out_dir: Path) -> Optimizer
      # random -> RandomSearch(seed); bo_scalar -> BOScalar(seed); bo_con -> BOConstrained(seed)
      # bo_warm -> BOConstrained(seed, initial=[rec["recipe"] for rec in first min(5, n) records of agent-r<repeat>])
  def run_optimizer(spec: RunSpec, out_dir: Path, objective_factory=sim.Objective) -> dict
      # fresh Objective per run; for call in 1..budget: raw=opt.ask(); res=obj(raw); opt.tell(raw,res);
      # append runlog.record(spec, call, opt.source, raw, res, best_loss); if res.passed: break
      # then write_summary(summarize(spec, records, "complete", wall_s)); return summary
  def _init_worker(threads: int) -> None       # sim.set_threads(threads); torch.set_num_threads(threads)
  def _run_one(args) -> str                    # module-level pool target (spawn-safe)
  def run_matrix(arm: str, repeats: Iterable[int], budget: int, out_dir: Path, workers: int = 8, threads: int = 4, fresh: bool = False) -> int
      # returns a process exit code (0 ok, 3 rate limited/error in an agent arm)
  ```
  Rules:
  - Skip (print f"skip {run_id}") any run whose summary has status "complete", unless fresh.
  - Non-agent arms: delete partial files of an incomplete run and redo it (cheap and deterministic).
    Run with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(threads,)); one run = one task = one file.
  - bo_warm: skip with f"skip {run_id} (agent run incomplete)" if agent-r<repeat> is not complete.
  - Agent arms (agent, agent_nohints): serially in the main process, one repeat at a time via agent.run_agent.
    If a summary comes back with status != "complete", print the status, the rate_limit_events' resets_at and STOP the loop
    (later runs would fail too), returning 3. No retries.
  robust.py (plan §2 "Robust re-evaluation"):
  ```python
  def robust_arm(arm: str, out_dir: Path, n: int = 20, workers: int = 8, threads: int = 4) -> Path
      # for each COMPLETE run of `arm` with first_pass_call not None: evaluate(pass_recipe, seed=None) n times (uncached, random seeds)
      # write out_dir/robust/<arm>.jsonl atomically (tmp + os.replace), one line per (run_id, k):
      # run_id, arm, k, recipe{6}, depth_um, bow_um, taper_deg, cd_top_um, loss, passed, failed
      # skip (print) when the existing file already has exactly n lines for every such run
  ```
  __main__.py (argparse, `if __name__ == "__main__":` guard, `sys.exit(code)`):
  ```
  python -m etchbench run --arm ARM --repeats N [--start 0] [--budget 50] [--workers 8] [--threads 4] --out DIR [--fresh]
  python -m etchbench robust --arms a,b,c [--n 20] [--workers 8] [--threads 4] --out DIR
  python -m etchbench figures --out DIR [--dest DIR2]     # calls analysis.make_all(out_dir, dest or out_dir); analysis imported lazily
  ```
  `--repeats N --start S` means repeats S..S+N-1.

  TESTS (tests/test_runner.py, fast, no ViennaPS, no LLM):
  - run_optimizer with RandomSearch and a fake objective_factory => JSONL lines carry every §2.3 key, calls numbered 1..k,
    summary keys per §2.3, first_pass_call correct, best_loss is the running min.
  - run_matrix twice on a fake arm => second call prints "skip" for each run (use workers=1 or monkeypatch the pool).
  - Agent branch with a fake module injected via monkeypatch.setitem(sys.modules, "etchbench.agent", fake): a fake run_agent returning
    status "rate_limited" on repeat 1 => run_matrix returns 3 and never calls repeat 2.
  - bo_warm make_optimizer reads min(5, n) agent records (test with an agent run that passed at call 3).

  STYLE: simple, idiomatic; type hints; no dead code; no breadcrumb comments.

  VERIFY (paste outputs; $env:TEMP is the temp dir):
  1. `.\.venv\Scripts\python.exe -m pytest -q`
  2. `.\.venv\Scripts\python.exe -m etchbench run --arm bo_con --repeats 2 --budget 10 --workers 2 --out $env:TEMP\eb_smoke`
  3. `.\.venv\Scripts\python.exe -m etchbench run --arm random --repeats 4 --budget 10 --workers 4 --out $env:TEMP\eb_smoke` then the SAME command again: the second must print "skip" 4 times
  4. `.\.venv\Scripts\python.exe -m etchbench robust --arms random,bo_con --n 3 --out $env:TEMP\eb_smoke` (may be a no-op if nothing passed in 10 calls; say so)
  5. Determinism: run step 2 again with `--fresh --out $env:TEMP\eb_smoke2` and show the two bo_con-r00 summaries have the same best_loss and first_pass_call.
  Do NOT make any real LLM call in this ticket.

  Do not git commit or push.
  REPORT: files changed; acceptance PASS/FAIL with output excerpts.
acceptance:
  - `pytest -q` passes
  - Design §6 smoke lines 2–3 succeed; the rerun prints "skip" ×4
  - Rate-limited fake agent run => exit code 3 and the loop stops
  - Rerunning bo_con-r00 with --fresh reproduces the same best_loss and first_pass_call
  - Non-agent runs never import claude_agent_sdk

---

TICKET id: I-5-1
domain: analysis
severity: P1
title: Statistics, figures and tables in GT style, developed on synthetic summaries
depends_on: I-1-1
files: etchbench/analysis.py, tests/test_analysis.py
worker_prompt: |
  You are a worker implementing one ticket in C:\Users\choue\Desktop\ece8803-etch-benchmark
  (agent vs Bayesian optimization benchmark on a ViennaPS etch simulator). You have not seen any earlier conversation.

  READ FIRST: docs/brief.md ("Course code style"); docs/plan.md §1 and §4 (every figure/table listed there); docs/design.md §1 (results layout),
  §1 "no lifelines" paragraph, §2.3 (record and summary schemas), §6. Read etchbench/runlog.py (load_summaries, load_records).
  Real results do not exist yet. Develop and test on SYNTHETIC summaries/records you create in tmp_path in the tests.

  FILES YOU OWN: etchbench/analysis.py, tests/test_analysis.py. Touch nothing else.
  VENV: only C:\Users\choue\Desktop\ece8803-etch-benchmark\.venv. Never pip install (scipy 1.18.1 has logrank, fisher_exact, binomtest().proportion_ci("wilson"), bootstrap).

  IMPLEMENT analysis.py (matplotlib with the Agg backend when there is no display; no seaborn):
  ```python
  NAVY, TEAL, GOLD, RED, GRAY, FILL = "#003057", "#008C95", "#A87900", "#A4343A", "#54585A", "#CFE6E8"
  ARM_STYLE = {"random": (GRAY, "-"), "bo_scalar": (TEAL, "-"), "bo_con": (NAVY, "-"), "bo_warm": (NAVY, "--"),
               "agent": (GOLD, "-"), "agent_nohints": (RED, "-")}
  def apply_style() -> None    # plt.rcParams.update({"figure.dpi":110,"axes.spines.top":False,"axes.spines.right":False})
  def load(out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]   # runs (complete summaries only; warn on others), calls (all records), robust (results/robust/*.jsonl); empty frames if missing
  def first_pass_times(runs, arm) -> tuple[np.ndarray, np.ndarray]           # (time, event) with censoring at budget
  def pass_by(runs, arm, n) -> tuple[int, int]                                # (k passed by call n, N runs)
  def wilson(k, n) -> tuple[float, float]
  def fisher(runs, arm_a, arm_b, n) -> float
  def logrank_p(runs, arm_a, arm_b) -> float
  def median_first_pass_ci(runs, arm, n_boot=2000, seed=0) -> tuple[float, float, float]   # censored runs count as > budget (use budget+1)
  def make_all(out_dir: Path, dest: Path) -> list[Path]   # writes dest/figures/*.png+*.pdf and dest/tables/*.csv for whatever arms exist
  ```
  make_all outputs (plan §4), each skipped cleanly when its input arms are absent:
  figures: km_pass_fraction (step curves of the fraction passed by call n, binomial/Greenwood band, vertical line at n=12),
  best_so_far (median with IQR band, log y, last value carried forward after a run stops), h3_ablation (bars of P(pass by 12) and by 50 for agent vs agent_nohints with Wilson CIs),
  final_profiles (each arm's first-pass profiles on the spec box: depth band 1.45–1.55, bow limit lines at ±(0.2+0.02)),
  trajectories (parallel coordinates in unit-cube space for one agent run and one bo_con run), agent_usage (turns and tokens per run from summary.agent.model_usage/usage), failure_modes (NaN rate, rejected calls, clipped proposals per arm).
  tables: pass_rates.csv (arm, N, pass12, pass12_lo, pass12_hi, pass50, pass50_lo, pass50_hi, median_fp, median_lo, median_hi), fisher.csv (pairs × n∈{12,50}), logrank.csv,
  robust.csv (per arm: runs re-checked, mean P̂(pass), SD, fraction with P̂ ≥ 0.8), failures.csv, agent_usage.csv (per run: num_turns, total_cost_usd, input/output/cache tokens).
  Every figure: labeled axes with units, legend(frameon=False), GT colors only, saved as both .png and .pdf.

  TESTS (tests/test_analysis.py): all-pass, none-pass and mixed synthetic arms; check wilson against a hand value
  (k=5, n=10 → about (0.237, 0.763)); pass_by and censoring at budget B; median CI includes the true median on a simple case;
  make_all on a synthetic results tree with only random+bo_con writes the expected files and does not crash on the missing arms.

  STYLE: simple, idiomatic; type hints; no dead code; no breadcrumb comments.

  VERIFY (paste outputs):
  1. `.\.venv\Scripts\python.exe -m pytest -q tests/test_analysis.py`
  2. `.\.venv\Scripts\python.exe -m pytest -q`
  3. List the files make_all wrote in the synthetic test (print them in the test or in a short -c script into $env:TEMP).

  Do not git commit or push.
  REPORT: files changed; acceptance PASS/FAIL with output excerpts; the list of figure/table names produced.
acceptance:
  - `pytest -q tests/test_analysis.py` passes, including the hand-computed Wilson, censoring and all/none-pass cases
  - make_all on a synthetic tree writes every plan §4 figure (png+pdf) and table whose inputs exist, and skips missing arms without error
  - Only GT palette colors are used; every axis is labeled

---

TICKET id: I-E-1
domain: experiments
severity: P0
title: Run the non-agent matrix (random, bo_scalar, bo_con × 30) and their robust re-checks; record wall-clock
depends_on: I-2-1, I-4-1 (I-5-1 for the draft figures)
files: results/runs/random/**, results/runs/bo_scalar/**, results/runs/bo_con/**, results/robust/random.jsonl, results/robust/bo_scalar.jsonl, results/robust/bo_con.jsonl, results/logs/e1_wallclock.json
worker_prompt: |
  You are an operator (no product code) for C:\Users\choue\Desktop\ece8803-etch-benchmark, a benchmark of a
  Claude agent vs Bayesian optimization on a ViennaPS etch simulator. You have not seen any earlier conversation.

  READ FIRST: docs/brief.md; docs/plan.md §2 and §3; docs/design.md §1 (results layout), §4 and §6.

  YOU OWN ONLY: results/runs/random/, results/runs/bo_scalar/, results/runs/bo_con/, results/robust/random.jsonl,
  results/robust/bo_scalar.jsonl, results/robust/bo_con.jsonl, results/logs/e1_wallclock.json.
  Do not edit any code. Do not write to results/figures or results/tables (another operator owns them).
  Another operator may be running agent arms in parallel on this machine. That is expected; do not touch results/runs/agent*.
  If code is broken, STOP and report the traceback; do not patch it.

  VENV: only .\.venv\Scripts\python.exe. Never pip install.

  STEPS (repo root, PowerShell). Time each step with Measure-Command and keep the seconds:
  0. `.\.venv\Scripts\python.exe -m pytest -q` must pass. If not, stop.
  1. `.\.venv\Scripts\python.exe -m etchbench run --arm random    --repeats 30 --budget 50 --workers 8 --threads 4 --out results`
  2. `.\.venv\Scripts\python.exe -m etchbench run --arm bo_scalar --repeats 30 --budget 50 --workers 8 --threads 4 --out results`
  3. `.\.venv\Scripts\python.exe -m etchbench run --arm bo_con    --repeats 30 --budget 50 --workers 8 --threads 4 --out results`
     If a step dies part way, rerun the same command (completed runs are skipped). If one step runs over 90 minutes, stop it and report.
  4. `.\.venv\Scripts\python.exe -m etchbench robust --arms random,bo_scalar,bo_con --n 20 --out results`
  5. Draft figures to temp only: `.\.venv\Scripts\python.exe -m etchbench figures --out results --dest $env:TEMP\eb_draft`
  6. Write results/logs/e1_wallclock.json: {"random_s":…, "bo_scalar_s":…, "bo_con_s":…, "robust_s":…, "workers":8, "threads":4, "cpu_count":…, "date":…}.
  7. Determinism spot check: `.\.venv\Scripts\python.exe -m etchbench run --arm bo_con --repeats 1 --budget 50 --workers 1 --out $env:TEMP\eb_det`
     and compare its bo_con-r00 summary (first_pass_call, best_loss) with results/runs/bo_con/bo_con-r00.summary.json.

  Do not git commit or push.
  REPORT: per arm: N complete, pass-by-12 and pass-by-50 counts, median first-pass call (print with a short -c script
  reading summaries via etchbench.runlog.load_summaries); robust: mean P̂(pass) per arm; wall-clock per step; the determinism check
  result; total size of results/ (MB); the path of the draft figures; any failed/NaN rate worth noting.
acceptance:
  - 30 summaries with status "complete" in each of results/runs/{random,bo_scalar,bo_con}/
  - results/robust/{random,bo_scalar,bo_con}.jsonl exist with 20 lines per passing run
  - results/logs/e1_wallclock.json exists with per-step seconds
  - The determinism spot check matches (same first_pass_call and best_loss)
  - Nothing written outside the owned paths (`git status --porcelain results` shows only those paths)

---

TICKET id: I-E-2
domain: experiments
severity: P0
title: Run the agent arms serially and resumably on the subscription, then bo_warm, their robust re-checks and final figures
depends_on: I-3-1, I-4-1, I-5-1 (I-E-1 must be complete before the final `figures` step only)
files: results/runs/agent/**, results/runs/agent_nohints/**, results/runs/bo_warm/**, results/robust/agent.jsonl, results/robust/agent_nohints.jsonl, results/robust/bo_warm.jsonl, results/logs/e2_wallclock.json, results/figures/**, results/tables/**
worker_prompt: |
  You are an operator (no product code) for C:\Users\choue\Desktop\ece8803-etch-benchmark, a benchmark of a
  Claude Opus 5.5 agent vs Bayesian optimization on a ViennaPS etch simulator. You have not seen any earlier conversation.

  READ FIRST: docs/brief.md ("Locked decisions: Agent"); docs/plan.md §2, §3 and §7; docs/design.md §3 ("Auth", "Rate limit and resume") and §6.

  IMPORTANT: every agent run uses the student's Claude Code SUBSCRIPTION, which has usage limits. Agent runs are
  SERIAL (the runner does this) and RESUMABLE (rerunning the same command continues). If a usage/rate limit is hit,
  the runner exits with code 3. Then you STOP: no retry, no waiting loop, no sleeping. Report the resets_at time from the
  latest summary's agent.rate_limit_events and exactly which command to rerun later.

  YOU OWN ONLY: results/runs/agent/, results/runs/agent_nohints/, results/runs/bo_warm/, results/robust/agent.jsonl,
  results/robust/agent_nohints.jsonl, results/robust/bo_warm.jsonl, results/logs/e2_wallclock.json, results/figures/, results/tables/.
  Do not edit code. Do not touch results/runs/{random,bo_scalar,bo_con} or results/smoke. If code is broken, STOP and report.

  VENV: only .\.venv\Scripts\python.exe. Never pip install.

  PREFLIGHT:
  - `Remove-Item Env:ANTHROPIC_API_KEY -ErrorAction SilentlyContinue` in the same shell, then confirm
    `.\.venv\Scripts\python.exe -c "import os; print('ANTHROPIC_API_KEY' in os.environ)"` prints False.
  - `claude --version`; `.\.venv\Scripts\python.exe -m pytest -q` must pass.
  - Check results/smoke/runs/agent/agent-r00.summary.json exists with status "complete" (proves the wiring works).

  AGENT RUNS, in this interleaved order so both arms grow evenly (each is one command; stop at the first exit code 3):
    agent 0–2, agent_nohints 0–2, agent 3–5, agent_nohints 3–5, agent 6–9, agent_nohints 6–9, e.g.
    `.\.venv\Scripts\python.exe -m etchbench run --arm agent --start 0 --repeats 3 --budget 50 --out results; echo "exit $LASTEXITCODE"`
  After the FIRST real run completes, open its summary and messages.jsonl and check: agent.model starts with "claude-opus-5-5",
  the init line lists only mcp__etch__run_etch_process, n_calls ≤ 50. If not, STOP and report.
  Time each command with Measure-Command.

  THEN (no subscription use):
  - `.\.venv\Scripts\python.exe -m etchbench run --arm bo_warm --repeats 10 --budget 50 --workers 8 --threads 4 --out results` (repeats whose agent run is incomplete are skipped)
  - `.\.venv\Scripts\python.exe -m etchbench robust --arms agent,agent_nohints,bo_warm --n 20 --out results`
  - Only if 30 complete runs exist for each of random, bo_scalar and bo_con (I-E-1 done):
    `.\.venv\Scripts\python.exe -m etchbench figures --out results` (writes results/figures and results/tables). Otherwise say it was skipped.
  - Write results/logs/e2_wallclock.json with per-command seconds and the number of completed runs per arm.

  If you stopped on a rate limit, still do the bo_warm/robust steps for the completed agent repeats, but NOT the figures step unless the arms are final.

  USAGE TOTALS: with a short -c script over load_summaries(results) for agent and agent_nohints, report per arm and in total:
  runs complete, sum of total_cost_usd (a list-price estimate, not a bill), sum of input/output/cache-read tokens, mean num_turns, n_rejected,
  and any rate_limit_events (status, resets_at).

  Do not git commit or push.
  REPORT: runs completed per arm (out of 10); stop reason if any, plus the exact rerun command; pass-by-12/50 per agent arm;
  usage totals; wall-clock; whether figures were regenerated.
acceptance:
  - Every summary in results/runs/agent*/ has agent.model starting "claude-opus-5-5" and n_calls ≤ budget
  - Either 10 complete runs per agent arm, or the operator stopped on the first exit code 3 with no retries and reported resets_at and the rerun command
  - bo_warm has one complete run per complete agent run; robust files exist for agent, agent_nohints and bo_warm
  - When I-E-1 is complete: results/figures and results/tables regenerated by `figures --out results`
  - The usage totals table is reported; results/logs/e2_wallclock.json exists

---

TICKET id: I-6-1
domain: notebook
severity: P1
title: CRISP-DM walkthrough notebook, executed and committed with outputs
depends_on: I-4-1, I-5-1, I-E-2
files: notebooks/walkthrough.ipynb
worker_prompt: |
  You are a worker implementing one ticket in C:\Users\choue\Desktop\ece8803-etch-benchmark (agent vs Bayesian
  optimization benchmark on a ViennaPS etch simulator, ECE 8803-AI4 course project). You have not seen any earlier conversation.

  READ FIRST: docs/brief.md (especially "Course deliverables" and "Course code style"); docs/plan.md §0, §1, §2, §4;
  docs/design.md §5 "Notebook". Read etchbench/analysis.py, runner.py and sim.py. The results already exist under results/.

  FILE YOU OWN: notebooks/walkthrough.ipynb only. Build it with nbformat from an inline -c script or a script in $env:TEMP
  (do not add a generator script to the repo). Touch nothing else. If analysis.py lacks something you need, report it instead of editing.

  VENV: only .\.venv\Scripts\python.exe. Never pip install.

  CONTENT (design §5): H1 "ECE 8803-AI4 · Agent vs Bayesian Optimization for Etch Recipes", then
  `## 1 · Business understanding` (cost-to-target framing, Kanarik et al. 2023), `## 2 · Data understanding` (simulator, plan §0 noise
  measurement, one small seeded profile plot), `## 3 · Data preparation` (spec, loss, NaN policy, transforms, CRN seeding),
  `## 4 · Modeling` (the six arms), `## 5 · Evaluation` (KM curve, pass-rate table with Wilson CIs, Fisher/log-rank, H3 ablation, robust pass,
  failure modes; state for each of H1–H4 whether it held, using the real numbers), `## 6 · Deployment & impact` (the app; business numbers each labeled as an assumption).
  Prose markdown before every code cell. First code cell: `RUN_BENCHMARK = False` and `RUN_AGENT = False`; with both False, everything loads results/.
  With RUN_BENCHMARK True it would call runner.run_matrix(...); RUN_AGENT True would run agent arms. Never set them True here.
  All figures come from etchbench.analysis (call its functions; do not re-implement plots). GT palette via analysis.apply_style().
  Insert `sys.path`/cwd handling so the notebook runs from notebooks/ (repo root = Path.cwd().parent).

  STYLE: concise prose; no dead cells; no breadcrumb comments.

  VERIFY (paste outputs):
  1. `Measure-Command { .\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace notebooks/walkthrough.ipynb }` must finish in under 2 minutes with no error.
  2. `.\.venv\Scripts\python.exe -c "import json; nb=json.load(open('notebooks/walkthrough.ipynb',encoding='utf-8')); c=[x for x in nb['cells'] if x['cell_type']=='code']; print(len(c), sum(bool(x.get('outputs')) for x in c), any(o.get('output_type')=='error' for x in c for o in x.get('outputs',[])))"`
     shows code cells with outputs and False for errors.
  3. Confirm the numbers quoted in the prose match results/tables/pass_rates.csv (paste the CSV).

  Do not git commit or push (the orchestrator commits the notebook with outputs).
  REPORT: files changed; acceptance PASS/FAIL with output excerpts; execution time.
acceptance:
  - nbconvert --execute --inplace completes in < 2 min with flags False and no error outputs
  - Every code cell is preceded by a markdown cell; H1 and `## N · Title` sections follow design §5
  - The saved notebook has outputs (figures embedded) and the quoted numbers match results/tables/pass_rates.csv

---

TICKET id: I-7-1
domain: app
severity: P1
title: Gradio app (Replay | Live | Results), Space card, Linux requirements, deploy script — local only
depends_on: I-2-1, I-5-1, I-E-1 (the Replay tab shows agent runs once I-E-2 adds them; no code change needed)
files: app/app.py, app/README.md, app/requirements.txt, app/packages.txt, app/deploy.py
worker_prompt: |
  You are a worker implementing one ticket in C:\Users\choue\Desktop\ece8803-etch-benchmark (agent vs Bayesian
  optimization benchmark on a ViennaPS etch simulator). You have not seen any earlier conversation.

  READ FIRST: docs/brief.md ("Locked decisions: Demo", "Course code style"); docs/design.md §1 (app files), §2.3 (record schema), §5 "App" and
  "Wheels and system libraries", §6. Read etchbench/space.py, sim.py, optimizers.py, runlog.py and analysis.py.

  FILES YOU OWN: app/app.py, app/README.md, app/requirements.txt, app/packages.txt, app/deploy.py. Touch nothing else.
  VENV: only .\.venv\Scripts\python.exe (gradio 6.32.0 installed). Never pip install into the venv. `pip download` into $env:TEMP is allowed for the Linux check.

  IMPLEMENT (design §5):
  - app/app.py: `REPO = Path(__file__).resolve().parents[1]`; one `sys.path.insert(0, str(REPO))`. NEVER import etchbench.agent or claude_agent_sdk,
    and never call Claude: agent runs are replayed from results/runs/agent*/ (records + messages.jsonl narrative).
    Tabs: Replay (pick arm and run from results/runs; a slider over calls shows the profile on the spec box, the best-so-far curve, the recipe table
    and, for agent runs, the agent's text before that call); Live (arm in {random, bo_scalar, bo_con}, budget slider 1–20, seed; a generator streams
    each call's profile/loss/table, using a fresh sim.Objective and the optimizers directly); Results (images from results/figures/*.png and pass_rates.csv).
    Give the Live click handler `api_name="live"` and the replay handler `api_name="replay"`. GT palette via analysis.apply_style().
    Launch only under `if __name__ == "__main__":` with `demo.launch()`.
  - app/README.md: HF Space card YAML exactly: `title`, `sdk: gradio`, `sdk_version: 6.32.0`, `python_version: "3.13"`, `app_file: app/app.py`,
    `suggested_hardware: cpu-basic`, plus a short description that says agent runs are replays of logged runs.
  - app/requirements.txt: first line `--extra-index-url https://download.pytorch.org/whl/cpu`, then `torch==2.15.0+cpu viennaps==4.6.2 viennals==5.8.5
    botorch==0.18.1 gpytorch==1.15.2 numpy==2.5.5 scipy==1.18.1 pandas==2.3.3 matplotlib==3.11.2` (one per line). Do not list gradio (the Space provides sdk_version).
  - app/packages.txt: `libx11-6` and `libxext6`.
  - app/deploy.py: argparse `--space OWNER/NAME` and `--dry-run`. It uploads app/, etchbench/ and results/ (excluding results/smoke) with
    huggingface_hub (installed with gradio), keeping the repo layout, and uploads app/README.md as the Space root README.md. --dry-run prints the file list
    and total size and uploads nothing. YOU MUST NOT run it without --dry-run; the student deploys.

  STYLE: simple, idiomatic; no dead code; no breadcrumb comments; labeled axes; legend(frameon=False).

  VERIFY (paste outputs):
  1. Import isolation: `.\.venv\Scripts\python.exe -c "import runpy,sys; runpy.run_path('app/app.py', run_name='not_main'); print('claude_agent_sdk' in sys.modules)"` prints False.
  2. Launch: start `.\.venv\Scripts\python.exe app/app.py` in the background, then
     `(Invoke-WebRequest http://127.0.0.1:7860 -UseBasicParsing).StatusCode` = 200.
  3. With gradio_client (installed with gradio): call api_name="live" with arm random, budget 3, seed 0 and print the final output; call api_name="replay"
     on one existing run. Then stop the server.
  4. Linux wheel check: `.\.venv\Scripts\python.exe -m pip download --only-binary=:all: --platform manylinux_2_28_x86_64 --python-version 3.13 -d $env:TEMP\whl -r app/requirements.txt` succeeds.
  5. `.\.venv\Scripts\python.exe app/deploy.py --space test/test --dry-run` prints the file list (no upload) and total size.

  Do not git commit or push. Do not push to Hugging Face.
  REPORT: files changed; acceptance PASS/FAIL with output excerpts.
acceptance:
  - `python app/app.py` serves HTTP 200 on 127.0.0.1:7860
  - gradio_client calls to "live" (random, budget 3) and "replay" both return without error
  - Loading app.py does not import claude_agent_sdk
  - The Linux `pip download` check against app/requirements.txt succeeds
  - deploy.py --dry-run lists files and uploads nothing; no HF push was made

---

TICKET id: I-8-1
domain: docs
severity: P0
title: README, 4-page IEEEtran report with refs.bib (PDF only if tectonic is present), python-pptx deck
depends_on: I-5-1, I-E-1, I-E-2
files: README.md, report/main.tex, report/refs.bib, report/main.pdf (only if built), slides/build_deck.py, slides/deck.pptx
worker_prompt: |
  You are a worker implementing one ticket in C:\Users\choue\Desktop\ece8803-etch-benchmark: the written deliverables of an
  ECE 8803-AI4 (Georgia Tech, Prof. Asif Khan) course project benchmarking a Claude Opus 5.5 agent against Bayesian optimization
  on a ViennaPS plasma-etch simulator. You have not seen any earlier conversation.

  READ FIRST: docs/brief.md (whole: rubric, key references, business numbers); docs/plan.md (whole: hypotheses H1–H4, protocol, risks);
  docs/design.md §5 "Report" and "Slides", §6. Then read the REAL results: results/tables/*.csv, results/figures/ (file names),
  results/logs/e1_wallclock.json, results/logs/e2_wallclock.json, and the agent summaries (agent.total_cost_usd, usage) in results/runs/agent*/.
  Every number you write must come from these files. Never invent or round a number into a better story.

  FILES YOU OWN: README.md, report/main.tex, report/refs.bib, report/main.pdf (only if built), slides/build_deck.py, slides/deck.pptx.
  Touch nothing else. VENV: only .\.venv\Scripts\python.exe (python-pptx 1.0.2 installed). Never pip install. Never download tools.

  REPORT (report/main.tex, `\documentclass[conference]{IEEEtran}`, 4 pages):
  Abstract; Introduction (motivation, Kanarik et al. 2023); Problem & simulator (spec, loss, knobs, CRN seeding, NaN policy, fixes to the
  lecture notebook's defects); Methods (random, BO-scalar LogEI, BO-constrained LogPoF, warm start, agent hinted/no-hints, Claude Agent SDK
  with an in-process MCP tool and the budget gate); Experimental protocol (budget 50, repeats, statistics: KM/Wilson/Fisher/log-rank/bootstrap);
  Results (KM figure, pass-rate table, H3 ablation, robust pass; for each of H1–H4 say supported or not, with the numbers); Failure modes and
  limitations (2-D only, grid quantization vs the 0.020 µm bow limit, 10 agent repeats → wide CIs, one simulator, one model, subscription
  usage limits and any runs that were cut); Business impact, section title includes "(illustrative)", every figure explicitly labeled an assumption
  (one sim call ≈ one $20k test-wafer learning cycle per Smith/TEL; Kelkar 1-of-5 lab trips = 20 %; Melvin 1 % yield ≈ $15M), computed from
  Δ median first-pass call; Disclosures paragraph: (1) AI-use: Claude Code was used to write and review code and drafts; (2) the agent arm
  ran on the author's personal Claude Code subscription via OAuth (not an API key) for a personal research script, total_cost_usd values are
  list-price estimates, not bills, and the public demo replays logs and never calls Claude; Conclusion.
  Figures via `\includegraphics{../results/figures/<name>.pdf}`. refs.bib holds the brief's "Key references" (Kanarik 2023 Nature 616;
  Reiter & Filipovic ViennaPS SoftwareX 2025; Balandat et al. BoTorch NeurIPS 2020; Jones et al. 1998; Gardner et al. 2014; Gelbart et al. 2014;
  AgenticTCAD) with entries you can verify from the brief. Mark any field you cannot verify with a `note = {verify}` field instead of guessing.
  PDF BUILD: tectonic is a new tool that needs the user's approval and may be absent. If `tools\tectonic.exe` exists, run
  `cd report; ..\tools\tectonic.exe -X compile main.tex` and confirm 4 pages (≤ 4 pages of body; references may spill only if IEEE rules allow, else trim).
  If it does not exist, do NOT download it. Leave main.tex/refs.bib Overleaf-ready, do not create main.pdf, and say so in your report.

  SLIDES (slides/build_deck.py → slides/deck.pptx, python-pptx): about 10 slides plus 2 business-impact slides, 16:9, GT palette
  (NAVY titles, TEAL/GOLD accents), images from results/figures/*.png, numbers read from results/tables/*.csv at build time (no hard-coded results).
  Business slides are titled "Business impact (illustrative)" and every number carries "assumption". The script is idempotent.

  README.md: what and why; install (`py -3.14 -m venv .venv` and the pip line with the CPU torch index from design §1); reproduce
  (the design §6 one-liners); headline results table (from pass_rates.csv); demo link placeholder; AI-use and subscription disclosure.

  STYLE: plain, precise, honest prose; no hype; no breadcrumb comments in code.

  VERIFY (paste outputs):
  1. `.\.venv\Scripts\python.exe slides/build_deck.py` then
     `.\.venv\Scripts\python.exe -c "from pptx import Presentation; p=Presentation('slides/deck.pptx'); t=[s.shapes.title.text if s.shapes.title else '' for s in p.slides]; print(len(t)); print(t)"`
  2. `Test-Path tools\tectonic.exe` and, if True, the tectonic build log tail and a page count:
     `.\.venv\Scripts\python.exe -c "import re; print(len(re.findall(rb'/Type\s*/Page[^s]', open('report/main.pdf','rb').read())))"`
  3. A list of every number in the Results and Business sections with the results/ file it came from.
  4. `Select-String -Path report/main.tex -Pattern "illustrative|assumption|subscription|Claude Code"` shows the labels and disclosures.

  Do not git commit or push.
  REPORT: files changed; acceptance PASS/FAIL with output excerpts; whether the PDF was built or left for Overleaf.
acceptance:
  - slides/deck.pptx builds from build_deck.py with ≥ 10 slides, including 2 titled "Business impact (illustrative)"
  - report/main.tex uses IEEEtran conference class; if tools/tectonic.exe exists, main.pdf builds at 4 pages, otherwise no PDF and the report says "Overleaf-ready"
  - Every Results/Business number traces to a file under results/ (worker's provenance list)
  - main.tex contains the AI-use disclosure, the subscription-auth disclosure and an "(illustrative)" business-impact section with assumptions labeled
  - README reproduces with the design §6 commands

---

## Design issues (decisions pinned here; plan/design text unchanged)

1. **bo_warm cannot run in E1.** It reads `agent-rNN`'s first 5 records (plan §2 H4), so it runs in I-E-2 after the agent arms, together with the robust re-check for agent-dependent arms and the final `figures`.
2. **RunSpec moved from runner.py to runlog.py (WP1).** Design §7 has `agent.run_agent(spec, …)` in WP3 depend on `RunSpec` defined in WP4's runner.py. That would serialize WP3 behind WP4 and invite an agent↔runner import cycle. Also added `runlog.paths`, `summarize` and `result_from_record` so runner and agent share one summary schema and one resume path.
3. **Smoke location.** Design §1 says smoke runs never go under `results/`. Per orchestrator, the single real agent smoke goes to `results/smoke/` (owned by I-3-1). Non-agent smokes stay in `%TEMP%`. `analysis.load` reads only `results/runs` and `results/robust`, so the smoke never contaminates statistics. `deploy.py` excludes it.
4. **Warm start when the agent passes in ≤ 5 calls.** `initial` = first min(5, n) agent records. bo_warm then passes at the same call by CRN.
5. **Record `source` field.** The ask/tell protocol (§2.4) cannot supply it. Added an `Optimizer.source` attribute set by `ask()`.
6. **CLI gaps.** `robust` needs `--arms` (so E1/E2 own disjoint robust files), `run` needs `--start` (interleaved agent blocks, bo_warm pairing), and `figures` needs `--dest` (so E1's draft figures do not overwrite E2-owned `results/figures`).
7. **NaN imputation when an outcome has no finite value yet** is undefined in plan §2. Pinned: for that outcome's GP, leave the point out (ModelListGP allows per-output data). BO-scalar falls back to the failed point's own penalized loss.
8. **Regression anchor.** The only notebook reference numbers came from macOS, Python 3.11, 1 thread, unseeded. I-1-1 uses a tolerance check (Δdepth ≤ 0.04 µm) and a stop-and-report rule instead of exact equality.
