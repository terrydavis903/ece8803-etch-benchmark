# Agent vs Bayesian optimization for plasma-etch recipes

ECE 8803-AI4 (Georgia Tech, Fall 2026) course project. It benchmarks a Claude Opus 5.5 agent that calls a ViennaPS 2-D SF6/O2 trench-etch simulator as a tool against random search and two BoTorch Bayesian-optimization baselines. All arms get the same budget of 50 simulator calls.

The spec is depth 1.50 ± 0.05 µm, bow ≤ 0.020 µm and |taper| ≤ 1.0°. The objective is deterministic: each recipe is clipped, rounded and simulated with a seed hashed from the recipe, so every arm sees the same landscape. The primary metric is the call index of the first passing recipe.

The question comes from the course's Module 4 demo, whose slide predicted that "Bayesian optimization will likely beat the agent at n = 50." Kanarik et al. (Nature 616, 2023) frame the cost of recipe development the same way.

## Install (Windows, Python 3.14)

```
py -3.14 -m venv .venv
.venv\Scripts\pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[agent,dev]"
```

Pins are in `pyproject.toml`. `viennals==5.8.5` is required because newer releases fail to import with `viennaps==4.6.2`.

## Reproduce

Run these from the repo root with `.venv` active.

```
pytest -q -m "not llm"                                                     # fast; no LLM, no network
python -m etchbench run --arm bo_con --repeats 2 --budget 10 --workers 2 --out %TEMP%\eb_smoke
python -m etchbench run --arm random --repeats 4 --budget 10 --workers 4 --out %TEMP%\eb_smoke   # then rerun: must print "skip" x4
python -m etchbench run --arm agent --repeats 1 --budget 5 --out %TEMP%\eb_agent              # real LLM; ANTHROPIC_API_KEY unset
python -m etchbench robust --n 20 --out results && python -m etchbench figures --out results
jupyter nbconvert --to notebook --execute --inplace notebooks/walkthrough.ipynb
python app/app.py                                                         # http://127.0.0.1:7860
cd report && ..\tools\tectonic.exe -X compile main.tex
python slides/build_deck.py
```

`tools/` is gitignored, so a fresh clone has no tectonic: download tectonic 0.17.0 (`tectonic-0.17.0-x86_64-pc-windows-msvc.zip` from the [tectonic GitHub releases](https://github.com/tectonic-typesetting/tectonic/releases)) and unzip `tectonic.exe` into `tools/`, or compile `report/main.tex` on Overleaf.

The full experiment uses `python -m etchbench run --arm <arm> --repeats <N> --out results`:

- 30 repeats each of `random`, `bo_scalar` and `bo_con`.
- 10 repeats each of `agent` and `agent_nohints`.
- 10 repeats of `bo_warm`, which needs the agent runs first.

Runs resume: a completed run is skipped. Agent runs execute serially. Wall-clock logs are in `results/logs/`.

## Headline results (`results/tables/pass_rates.csv`)

| Arm | N | P(pass by 12) [95 % Wilson] | P(pass by 50) [95 % Wilson] | Median first-pass call [95 % bootstrap] |
|---|---|---|---|---|
| random | 30 | 0.03 [0.01, 0.17] | 0.07 [0.02, 0.21] | > 50 (censored) |
| bo_scalar | 30 | 0.07 [0.02, 0.21] | 0.37 [0.22, 0.54] | > 50 (censored) |
| bo_con | 30 | 0.33 [0.19, 0.51] | 1.00 [0.89, 1.00] | 14 [12.5, 15.5] |
| bo_warm | 10 | 1.00 [0.72, 1.00] | 1.00 [0.72, 1.00] | 5 [5, 6] |
| agent | 10 | 1.00 [0.72, 1.00] | 1.00 [0.72, 1.00] | 5 [5, 6] |
| agent_nohints | 10 | 1.00 [0.72, 1.00] | 1.00 [0.72, 1.00] | 5 [4, 6] |

- The agent leads early (H1 supported).
- H2 is falsified by the pre-specified rule: the KM curves never cross, so constrained BO never overtakes the agent. It reaches pass-rate parity by call 24.
- Removing the causal hints from the tool description changes nothing (H3 falsified).
- In 7 of 10 paired runs, `bo_warm` simply replays a passing recipe that the agent found within its first 5 calls.
- Corner cases (exploratory; `run --spec shallow|infeasible`, then `figures --spec ...`, results in `results/corner/<spec>/`): on a 0.80 µm depth target the agent still led (median first pass 9 vs 22 calls for bo_con); on an unreachable 12 µm target all 5 agent runs stopped after 11–13 calls and reported the spec out of reach, while bo_con and random spent all 50.

The 20-seed re-check (`results/tables/robust.csv`) gives a mean P̂(pass) of 0.815 for the hinted agent's recipes and 0.892 for bo_con's. The no-hints agent's mean is 0.885, the same as bo_con's to two decimals. See `report/main.pdf` for the full analysis.

## Deliverables

- Report: `report/main.tex` (IEEEtran; `main.pdf` built with tectonic 0.17.0).
- Slides: `slides/AI4_BAYESIAN_OPTIMIZATION.pptx` (final). `slides/build_deck.py` generates the draft `slides/deck.pptx` from `results/`.
- Walkthrough notebook: `notebooks/walkthrough.ipynb`.
- Demo: [Hugging Face Space](https://huggingface.co/spaces/poprer656sad/etch-benchmark). It replays the saved agent logs and runs random search and BO live.

## AI use and subscription disclosure

- Claude Code was used to write and review the code, the report and the slides.
- The agent arms ran on the author's personal Claude Code subscription through OAuth, not an API key, as a personal research script.
- The `total_cost_usd` values in `results/` are list-price estimates reported by the SDK, not bills.
- The public demo never calls Claude.
