# Design — etch-recipe benchmark (Advisor D)

Scope: code layout, interfaces, data formats, and deliverables. The science is in `plan.md` (locked), and this design implements it. §8 lists my notes back to Advisor P.

## 1 · Repo tree (one responsibility per file)
```
pyproject.toml            package metadata, exact-pinned deps, extras [agent] [dev], pytest config (markers: llm)
.gitignore                .venv/ __pycache__/ .pytest_cache/ tools/ report/*.{aux,log,bbl,blg,out} *.egg-info/
README.md                 what/why, install, reproduce (the §6 one-liners), results headline, AI-use disclosure
etchbench/__init__.py     empty (importing the package must not pull in claude_agent_sdk, because the app imports etchbench)
etchbench/space.py        Recipe, BOUNDS, LOG_KNOBS, clip_round(), to_unit()/from_unit()
etchbench/sim.py          ViennaPS setup, simulate(), ordered_profile(), metrics(), score(), recipe_seed(), EvalResult, Objective, evaluate()
etchbench/runlog.py       JSONL/summary I/O: NaN→null encoding, append, write_summary, load_records, load_summaries
etchbench/optimizers.py   Optimizer protocol, RandomSearch, BOScalar, BOConstrained (warm start through `initial=`)
etchbench/agent.py        prompts and tool texts, EtchTool (budget/pass gate), run_agent() for the Claude Agent SDK
etchbench/runner.py       RunSpec, run matrix, run_optimizer(), process pool, resume logic, agent loop driver
etchbench/robust.py       20-seed re-evaluation of each first-pass recipe → results/robust/<arm>.jsonl
etchbench/analysis.py     GT palette/rcParams, load→DataFrame, stats (pass-by-n, Wilson, Fisher, log-rank, bootstrap), every figure and table
etchbench/__main__.py     argparse CLI: run | robust | figures, with the `if __name__ == "__main__"` guard
tests/test_space.py       transforms round-trip, log knobs, clip flag, 6-sig-fig rounding
tests/test_sim.py         metrics on synthetic polylines, NaN scoring, seed stable across processes, seeded-sim determinism (tiny grid)
tests/test_optimizers.py  RandomSearch reproducible; BO ask() in bounds after tells (fake data); warm start replays `initial` first
tests/test_agent_tool.py  EtchTool with a fake objective: 60 concurrent calls → 50 accepted, 10 rejected; calls after a pass rejected; resume rebuilds counter
tests/test_runner.py      run_optimizer with a fake objective → JSONL + summary schema; rerun skips completed runs
tests/test_analysis.py    stats on synthetic summaries (all-pass, none-pass, censoring at B)
notebooks/walkthrough.ipynb  CRISP-DM walkthrough, committed with outputs
app/app.py                Gradio: Replay | Live (random/BO, budget ≤ 20) | Results
app/README.md             HF Space card (YAML header). deploy.py uploads it as the Space root README.md
app/requirements.txt      Space-only pins (torch CPU index)
app/packages.txt          apt deps for the Linux wheels: libx11-6, libxext6
app/deploy.py             upload app/, etchbench/, results/ to the Space with huggingface_hub (layout mirrors the repo)
report/main.tex, refs.bib IEEEtran 4-page conference paper; figures from ../results/figures. main.pdf committed
slides/build_deck.py      python-pptx: builds slides/deck.pptx from results/figures and tables (first draft; student edits the .pptx after)
slides/deck.pptx          committed output
results/runs/<arm>/<run_id>.jsonl          one record per budget-consuming sim call (§2.3)
results/runs/<arm>/<run_id>.summary.json   one per run; its presence with status "complete" marks the run done
results/runs/<arm>/<run_id>.messages.jsonl agent arms only: assistant text/tool_use/tool_result in order (feeds the replay)
results/robust/<arm>.jsonl                 one line per (run, seed) re-evaluation
results/figures/*.png|*.pdf, results/tables/*.csv
```
Everything under `results/` is committed. It is small: at most about 6 k records × ~1.5 kB including profiles, so ≤ 10 MB. Smoke runs write to `%TEMP%`, never to `results/`. `tools/` (the tectonic exe) is gitignored.

**Pins** (verified installed on cp314 Windows): `viennaps==4.6.2 viennals==5.8.5 numpy==2.5.5 scipy==1.18.1 pandas==2.3.3 matplotlib==3.11.2 torch==2.15.0 botorch==0.18.1 gpytorch==1.15.2`. `[agent]`: `claude-agent-sdk==0.2.189`. `[dev]`: `pytest==9.2.0 nbconvert==7.17.2 nbclient==0.11.0 ipykernel==7.4.0 python-pptx==1.0.2 gradio==6.32.0`. Install with `py -3.14 -m venv .venv` and then `.venv\Scripts\pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[agent,dev]"`. `torch==2.15.0` matches `2.15.0+cpu`. No lifelines: censoring happens only at B, so KM reduces to the empirical fraction passed. Greenwood equals the binomial SE, and scipy provides `logrank`, `fisher_exact`, `binomtest(...).proportion_ci("wilson")` and `bootstrap`.

## 2 · Interfaces
### 2.1 space.py
```python
KNOBS = ("ion_flux","etchant_flux","oxygen_flux","mean_ion_energy","ion_exponent","duration")
BOUNDS = {...}                      # notebook values verbatim
LOG_KNOBS = {"ion_flux","etchant_flux","oxygen_flux","ion_exponent"}   # plan §2
@dataclass(frozen=True) class Recipe: six floats, in KNOBS order; as_dict(); from_dict(d)
def clip_round(raw: Mapping[str, float]) -> tuple[Recipe, bool]   # clip to BOUNDS, round to 6 sig figs; bool = any knob clipped
def to_unit(r: Recipe) -> np.ndarray      # (6,), in [0,1]; log10 for LOG_KNOBS
def from_unit(u: np.ndarray) -> Recipe    # inverse, then clip_round (canonical)
```
### 2.2 sim.py
Copy the notebook's `etch`, `ordered_profile` and `metrics` faithfully, including its rounding. `etch` becomes `simulate(recipe, seed: int | None, grid=0.06, rays=250) -> np.ndarray`. With `seed` set it uses `rp.useRandomSeeds=False; rp.rngSeed=seed`. Module import performs `setDimension(2)`, sets units, and sets the log level to ERROR. `set_threads(n)` wraps `vps.setNumThreads`.
```python
TARGET = dict(depth=1.50, depth_tol=0.05, bow_max=0.020, taper_max=1.0)
NAN_PENALTY = 10.0
def recipe_seed(r: Recipe) -> int   # sha256(json.dumps(r.as_dict(), sort_keys=True)) first 4 bytes & 0x7FFFFFFF. NEVER builtin hash() (salted per process)
def score(m: dict) -> dict          # notebook formula; each NaN term → NAN_PENALTY; returns loss, depth_err, bow_pen, taper_pen, passed, failed
@dataclass(frozen=True) class EvalResult:
    recipe: Recipe; clipped: bool; seed: int | None; cached: bool
    depth: float; bow: float; taper_deg: float; cd_top: float     # µm, µm, deg, µm (NaN allowed in memory)
    depth_err: float; bow_pen: float; taper_pen: float; loss: float; passed: bool; failed: bool
    profile: np.ndarray; sim_s: float
class Objective:                    # one instance per run = fresh cache
    def __call__(self, raw: Mapping[str, float]) -> EvalResult    # clip_round → seed → cache → simulate → metrics → score
def evaluate(r: Recipe, seed: int | None) -> EvalResult            # uncached; seed=None ⇒ useRandomSeeds=True (robust re-check)
```
A sim exception or a degenerate profile gives depth/bow/taper = NaN and `failed=True`. It never raises into the optimizer.

### 2.3 JSONL sim record (one line per budget-consuming call)
`run_id, arm, repeat, call` (1-based budget index) `, source` (`sobol|init|acq|random|agent`) `, proposed{6}` (raw, as asked) `, recipe{6}` (clipped and rounded, as simulated) `, clipped, seed, cached, depth_um, bow_um, taper_deg, cd_top_um` (null if NaN) `, depth_err, bow_pen, taper_pen, loss, passed, failed, best_loss` (running min) `, profile` ([[x,y],...] µm, 4 dp) `, sim_s, t` (ISO-8601). Encoding: `runlog.dumps` maps NaN→null and uses `allow_nan=False`, so it always emits valid JSON.

**Summary** `<run_id>.summary.json`: `run_id, arm, repeat, seed, budget, status (complete|rate_limited|error), n_calls, first_pass_call (null = censored at budget), best_loss, best_recipe, pass_recipe, n_failed, n_clipped, n_cache_hits, wall_s, versions{viennaps,botorch,sdk}`. Agent arms add `agent{model, session_id, num_turns, total_cost_usd, usage, model_usage, n_rejected, result_subtype, final_text, rate_limit_events[]}`.

**Run ids and seeds.** `run_id = f"{arm}-r{repeat:02d}"` and `seed = repeat`. The seed drives the Sobol scramble, `torch.manual_seed` and `np.random.default_rng`. Arms: `random, bo_scalar, bo_con, bo_warm, agent, agent_nohints`. `bo_warm-rNN` reads `agent-rNN`'s first 5 records.

### 2.4 Optimizer protocol (ask/tell)
```python
class Optimizer(Protocol):
    def ask(self) -> Mapping[str, float]                # raw proposal
    def tell(self, raw: Mapping[str, float], res: EvalResult) -> None
RandomSearch(seed)                                       # from_unit(rng.random(6))
BOScalar(seed, n_init=8)                                 # SingleTaskGP+Standardize on −log1p(loss); LogExpectedImprovement
BOConstrained(seed, n_init=8, initial: Sequence[Mapping] = ())   # ModelListGP(depth,bow,taper); LogProbabilityOfFeasibility
```
- **Initial design.** Sobol is `draw_sobol_samples(unit_bounds, n_init, 1, seed=seed)`. With `initial` given, those recipes are asked first and `n_init = len(initial)`. They are re-simulated, which costs nothing extra under CRN because the results are identical, and they count against the budget. One code path, no special logging.
- **Constraints.** The analytic `LogProbabilityOfFeasibility(model, constraints={0:(1.45,1.55), 1:(None,0.02), 2:(-1.0,1.0)})` takes two-sided bounds natively.
- **Optimization.** `optimize_acqf(bounds=unit, q=1, num_restarts=10, raw_samples=512)`.
- **NaN imputation** happens in `tell`, per plan §2: BOScalar uses the worst non-failed loss, and BOConstrained the worst value per outcome (max bow, max |taper|).

Runner loop (non-agent arms): `for call in 1..B: raw=opt.ask(); res=obj(raw); opt.tell(raw,res); log; if res.passed: break`.

## 3 · Agent runner (agent.py), verified against claude-agent-sdk 0.2.189
**Prompts.** `SYSTEM` is the notebook's SYSTEM verbatim, built from TARGET. `USER = f"Find a passing recipe. You may call the tool at most {budget} times. Start with a baseline you can reason from."` (notebook, budget = 50). `INPUT_SCHEMA` is the notebook's `input_schema` verbatim, passed as a dict to `@tool`.
- `TOOL_HINTED` is the notebook `ETCH_TOOL["description"]` and the schema descriptions, verbatim.
- `TOOL_NOHINTS` keeps the same tool name, knob names, units and ranges, and `SYSTEM` stays identical. Only the interpretive or causal clauses are removed. Description: *"Run one feature-scale plasma etch simulation of a 400 nm masked Si trench and return virtual metrology. Returns: depth (um), taper_deg (sidewall angle 20-80% depth), bow (um), cd_top (um), and normalized penalties depth_err/bow_pen/taper_pen plus a boolean 'passed'."* Schema descriptions are ranges only: "SF6 radical flux" becomes "Etchant flux, 100-5000.", "O2 passivant flux" becomes "Oxygen flux, 1-1000.", and "Higher = more directional beam." is dropped. The deleted items are the NEGATIVE-means-bowed sign convention, mask-undercut meaning, the "costs wafer time" line, the species roles and directionality. Names stay, so H3 isolates the description hints and not the model's prior from names.

**Tool result** (JSON text): `call, recipe_used{6}, clipped, depth, taper_deg, bow, cd_top, depth_err, bow_pen, taper_pen, loss, passed, failed`, with NaN→null. `recipe_used` and `failed` fix brief defects 7 and 4. There is deliberately no `calls_remaining`, to stay faithful to the notebook.

**EtchTool** (plain class, unit-testable without the SDK): `async def __call__(self, args) -> dict`. The gate runs synchronously before any await:
```
if self.passed:            return reject("a recipe already passed; the run is over")
if self.calls >= budget:   return reject(f"budget of {budget} calls exhausted")
self.calls += 1; n = self.calls       # reserved before any await → parallel tool_use blocks cannot overshoot
res = objective(args)                  # sync, ~0.5 s; blocking the loop is fine and removes all concurrency
log.append(record(n, res))
```
`reject` returns `{"content":[{"type":"text","text":"REJECTED: …"}],"is_error":True}`, increments `n_rejected` and writes a messages-log line. It never consumes budget.

**SDK wiring:**
```python
server  = create_sdk_mcp_server("etch", tools=[tool("run_etch_process", desc, INPUT_SCHEMA)(etch_tool)])
options = ClaudeAgentOptions(
    model="claude-opus-5-5", system_prompt=SYSTEM,       # plain str replaces the Claude Code preset entirely
    tools=[],                                            # → --tools "" : no Bash/Read/Write/Web
    mcp_servers={"etch": server}, strict_mcp_config=True,  # ignore the user's own MCP servers
    allowed_tools=["mcp__etch__run_etch_process"],       # auto-approved; nothing else exists
    setting_sources=[], skills=[],                       # no CLAUDE.md, hooks, settings or skills
    max_turns=budget + 10, cwd=<results/runs/<arm>>, resume=<session_id or None>)
async for msg in query(prompt=USER, options=options): ...
```
Do not pass temperature or other sampling params. The runner captures `AssistantMessage` (text and tool_use, plus `.model` to prove Opus 5.5 served), `UserMessage` tool results, `RateLimitEvent.rate_limit_info` (status, resets_at, rate_limit_type) and `ResultMessage` (subtype, num_turns, session_id, total_cost_usd, usage, model_usage), all into `messages.jsonl` and the summary. The bundled CLI (2.1.332) is used. If auth fails, set `cli_path=shutil.which("claude")` (2.1.333, logged in).

**Auth.** `run_agent` aborts immediately with a clear message if `ANTHROPIC_API_KEY` is in `os.environ`. The SDK forwards the environment, which would switch to API billing. Subscription OAuth is used.

**Rate limit and resume.** A `RateLimitEvent` with status `rejected`, an `is_error` ResultMessage or a `ProcessError` writes the summary with `status="rate_limited"`/`"error"` and the `session_id`. The agent loop then **stops** (the remaining runs would also fail) and the process exits with code 3. On rerun, the runner rebuilds `EtchTool` state (calls, passed, cache) from the run's JSONL and calls `query(prompt="Continue.", options=…resume=session_id)`. If a crash landed between sim and tool_result, the agent may re-ask. The cache returns the same result but the call still consumes budget, per the protocol. `--fresh` deletes the partial files and restarts the run.

## 4 · Concurrency and determinism (Windows)
- **Non-agent arms.** `ProcessPoolExecutor(max_workers=8, initializer=_init_worker, initargs=(4,))` maps `RunSpec`s. One run is one task and one file, so there is no write contention. `_init_worker(threads)` calls `sim.set_threads(threads)` and `torch.set_num_threads(threads)`. Calls inside a run stay sequential.
- **Agent arms** run serially in the main process with `set_threads(os.cpu_count())`. Results are identical up to 3e-14 and identical after the notebook's 4-dp rounding.
- The only entry point is `python -m etchbench`, and `__main__.py` holds the `if __name__ == "__main__":` guard. Every pool target is a module-level function in `runner.py`, so spawn can import it. The notebook calls `runner.run_matrix(...)` the same way.
- **Resume.** `run_matrix` skips run_ids whose summary has `status=="complete"`. For non-agent arms it deletes and redoes partial runs, which is cheap and deterministic.
- **Determinism.** The CRN seed comes from the recipe, and optimizer RNGs come from `seed=repeat`. A test asserts that the same recipe gives the same EvalResult twice, and that `recipe_seed` is identical in a subprocess.

## 5 · Deliverables
- **Notebook** (H1 "ECE 8803-AI4 · Agent vs Bayesian Optimization for Etch Recipes"). The sections follow CRISP-DM: `## 1 · Business understanding` (cost-to-target framing), `## 2 · Data understanding` (simulator, noise measurement, landscape slices), `## 3 · Data preparation` (spec, NaN policy, transforms, CRN), `## 4 · Modeling` (the arms), `## 5 · Evaluation` (KM, stats, H3 ablation, robust pass, failure modes), `## 6 · Deployment & impact` (app, business numbers labeled as assumptions). It has prose before every code cell. `RUN_BENCHMARK = False` and `RUN_AGENT = False` load `results/`, and all figures come from `analysis.py`, so nothing is duplicated.
- **App.** The Space layout mirrors the repo, so `REPO = Path(__file__).resolve().parents[1]` works locally and on the Space. It has one `sys.path.insert(0, str(REPO))`. The app never imports `agent.py` and never calls Claude. The Replay tab steps through a run's records: profile on the spec box, best-so-far curve, recipe table and, for agent runs, the narrative from messages.jsonl. The Live tab offers random, bo_scalar or bo_con, budget ≤ 20 and a seed, and streams with a generator. The Results tab shows the figures. `app/README.md` YAML: `sdk: gradio`, `sdk_version: 6.32.0`, `python_version: "3.13"`, `app_file: app/app.py`, `suggested_hardware: cpu-basic` (2 vCPU / 16 GB; a sim takes ~1–2 s there and live BO with 20 calls takes ~1 min). `app/requirements.txt` starts with `--extra-index-url https://download.pytorch.org/whl/cpu` and pins `torch==2.15.0+cpu`, viennaps, viennals, botorch, gpytorch, numpy, scipy, pandas and matplotlib at the versions above. Without the CPU index a Linux torch install pulls multi-GB CUDA wheels.
- **Wheels and system libraries.** Linux wheels exist for viennaps 4.6.2 and viennals 5.8.5 (manylinux_2_28 x86_64, cp310–cp314). They vendor libgomp, tbb, embree and libGL. `_core.so` still needs **libX11.so.6 and libXext.so.6** from the system, hence `packages.txt`. `libViennaLS_GPU.so` (CUDA) is not loaded by `_core`.
- **Report.** No TeX on this machine: no pdflatex, xelatex, tectonic, pandoc or MiKTeX. Recommendation: LaTeX IEEEtran, built with **tectonic 0.17.0** (`tectonic-0.17.0-x86_64-pc-windows-msvc.zip` from GitHub releases, unzipped to `tools/`). It is a single exe that fetches IEEEtran on demand. **This needs the user's OK** (new tool). If the user declines, compile the same `main.tex` on Overleaf.
- **Slides.** python-pptx gives a real .pptx the student can edit in PowerPoint or Google Slides, with no Node/Chrome toolchain. Marp would need `npx @marp-team/marp-cli` plus a browser. The deck runs about 10 slides plus 2 business-impact slides, in the GT palette.

## 6 · Build/verify one-liners (repo root, `.venv` active)
```
pytest -q -m "not llm"                                                     # fast; no LLM, no network
python -m etchbench run --arm bo_con --repeats 2 --budget 10 --workers 2 --out %TEMP%\eb_smoke
python -m etchbench run --arm random --repeats 4 --budget 10 --workers 4 --out %TEMP%\eb_smoke   # then rerun: must print "skip" ×4
python -m etchbench run --arm agent --repeats 1 --budget 5 --out %TEMP%\eb_agent              # real LLM; ANTHROPIC_API_KEY unset
python -m etchbench robust --n 20 --out results && python -m etchbench figures --out results
jupyter nbconvert --to notebook --execute --inplace notebooks/walkthrough.ipynb
python app/app.py                                                         # http://127.0.0.1:7860
pip download --only-binary=:all: --platform manylinux_2_28_x86_64 --python-version 3.13 -d %TEMP%\whl -r app/requirements.txt
cd report && ..\tools\tectonic.exe -X compile main.tex
python slides/build_deck.py
```

## 7 · Work packages (no two write the same file)
| WP | Files owned | Depends on | Acceptance |
|---|---|---|---|
| 1 Core | pyproject.toml, .gitignore, etchbench/{__init__,space,sim,runlog}.py, tests/test_space.py, tests/test_sim.py | — | `pip install -e .[agent,dev]` works. Space and sim tests pass. `metrics` matches the notebook on the default recipe. NaN scoring gives 10 per term. Records round-trip as valid JSON. |
| 2 Optimizers | etchbench/optimizers.py, tests/test_optimizers.py | 1 | Tests pass. A bo_con run with budget 15 on the real sim completes in under 60 s. |
| 3 Agent | etchbench/agent.py, tests/test_agent_tool.py | 1 | 60 concurrent calls → exactly 50 records and 10 rejects. Resume rebuilds state. The `llm`-marked smoke passes 1 real call with `.model` = Opus 5.5. |
| 4 Runner/CLI | etchbench/{runner,robust,__main__}.py, tests/test_runner.py | 1, 2; calls `agent.run_agent(spec, out_dir)` (§3) | The §6 smoke lines pass. Rerun skips completed runs. Exit code 3 on rate limit. |
| 5 Analysis | etchbench/analysis.py, tests/test_analysis.py | 1 (schema only; develop on synthetic data) | All plan §4 figures and tables come from `figures` in GT style. Stats are correct on hand-computed cases. |
| E Execute | results/** (operator, not a coding worker) | 2–5 | Runs the plan §3 matrix and robust re-checks. `figures` regenerates. |
| 6 Notebook | notebooks/walkthrough.ipynb | 4, 5, E | nbconvert execute with flags False finishes in under 2 min, with outputs committed. |
| 7 App | app/{app.py,README.md,requirements.txt,packages.txt,deploy.py} | 2, 5, E | Runs locally in all 3 tabs. Linux `pip download` check passes. The Space builds after the student runs `deploy.py`. |
| 8 Docs | README.md, report/{main.tex,refs.bib,main.pdf}, slides/{build_deck.py,deck.pptx} | 5, E | Report is 4 pages IEEEtran, builds. Deck builds. README reproduces. Every business number is labeled as an assumption. |

WPs 2, 3 and 5 can run in parallel after WP1. Agent runs (E) can begin as soon as WPs 3 and 4 land, so subscription time is not idle.

## 8 · Notes to Advisor P (no science changed here)
1. Random search uses the same unit cube as BO, so ion_flux is log-uniform too. The notebook did not log ion_flux, but the brief says "log-uniform on flux knobs". The arms then share one search space.
2. `Normalize(d=6)` is dropped because inputs are already in [0,1]^6 by construction (data-fitted bounds would change the model). Two-sided constraints go directly into `LogProbabilityOfFeasibility`.
3. `qLogNEI` past-pass mode and the infeasible-spec stretch are not in WPs 1–8 (YAGNI). The infeasible spec needs a `Spec` parameter on `score()`. Add it only if stretch 1 is approved.
