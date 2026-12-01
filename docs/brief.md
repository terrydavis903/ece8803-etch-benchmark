# Project brief — shared contract for all advisors and workers

**Project:** "Benchmarking an Agentic Etch-Recipe Optimizer Against Bayesian Optimization"
**Course:** ECE 8803-AI4 "AI/ML for Semiconductor Process Technology and Digital Twins", Prof. Asif Khan, Georgia Tech, Fall 2026.
**Today:** 2026-11-30. Final presentations run Dec 1, 3, 8 2026 (student's slot unknown — design for "results + slides by Dec 7, earliest-usable draft ASAP").
**Repo:** `C:\Users\choue\Desktop\ece8803-etch-benchmark` (this repo; will be pushed to a private GitHub repo under the student's account at milestones — never push/merge without the orchestrator).

## Source material (read-only; do not edit anything under khan-lab-website)
- Starting code: `C:\Users\choue\Desktop\khan-lab-website\AI4Semi\notebooks\Module 4 Agentic AI as a Process Engineer\agentic_etch_lab_ECE8803_AI4_2.ipynb` (+ `diag.py`). JSON notebook; parse with python, `PYTHONIOENCODING=utf-8` (Windows console is cp1252).
- Lecture slides: `C:\Users\choue\Desktop\khan-lab-website\AI4Semi\slides\AI4Semi - Module 4 Agentic AI - Lecture 1.pdf`, `... Module Intro - Lecture 1.pdf`.
- Syllabus: `C:\Users\choue\Desktop\khan-lab-website\AI4Semi\Khan_AI4Semiconductor_Fall_2026_syllabus.pdf`.
- Lecture transcripts (auto-captions, noisy): `C:\Users\choue\Desktop\khan-lab-website\transcripts\` — esp. `ECE 8803 AIQ 10-08-2026.txt` (agent etch demo) and `ECE 8803 AIQ 11-03-2026.txt` (BO lecture). NEVER open `cookies_storage.txt`, `session_storage.txt`, or `docs/cookies.txt.txt` (credentials).

## The physical problem (from Module 4)
ViennaPS 4.6.2 2-D SF6/O2 plasma etch of a masked Si trench: trench 0.4 µm wide, 0.4 µm hard mask, xExtent 1.0 µm, reflective boundary, gridDelta 0.06, raysPerPoint 250, sigmaIonEnergy 10.
Six knobs and bounds: ion_flux 1–50, etchant_flux 100–5000, oxygen_flux 1–1000, mean_ion_energy 50–300 eV, ion_exponent 50–1000, duration 0.2–1.5 min.
Spec: depth 1.50 ± 0.05 µm, bow ≤ 0.020 µm, |taper| ≤ 1.0° (taper measured 20–80 % depth, negative = bowed). Also reported: cd_top.
Loss = |depth−1.5|/0.05 + max(0,bow−0.02)/0.02 + max(0,|taper|−1)/1; pass iff depth term ≤ 1 and the other two are 0.
Lecture result: Claude agent passed at call 6 (loss 17.2 → 0.14); random search (12 calls) best 8.1, never passed. Khan's slide: "Bayesian optimization will likely beat the agent at n = 50"; agent prior "may buy sample efficiency in the first ten runs and nothing after." Suggested bridge: warm-start BO with the agent's first 5 proposals vs Sobol init ("helps at n=10, gone by n=50"). Exercises: strip causal hints from tool description; BO baseline at n=12/50 and crossover; infeasible spec (cd_top ≤ 0.41 and depth ≥ 2.0); proposer/critic; 3-D; repeat runs for spread.

## Known defects in the Module 4 notebook (must not be carried into the benchmark)
1. Global `HISTORY` never reset → saved agent-vs-random numbers mix runs (trace passes at call 6, comparison cell says call 10).
2. Global `_cache` shared across methods → later methods get free repeats; cache hits still logged/counted.
3. Agent budget checked only at loop top → parallel tool calls can overshoot the budget.
4. `max(0.0, nan) == 0.0` → NaN bow/taper get zero penalty; `json.dumps(nan)` emits invalid JSON.
5. Grid 0.06 µm vs 0.020 µm bow limit → metrics quantized, loss piecewise-flat.
6. No seed for Monte-Carlo ray tracing → results may be stochastic for identical params (UNVERIFIED — must be measured).
7. Silent clipping; logged params are raw, not clipped.
8. `MODEL="claude-sonnet-5"` and `temperature` — current models reject sampling params (temperature/top_p/top_k → 400). Repeats = repeated runs at default sampling.

## Locked decisions (from the student)
- **BO:** BoTorch (+ PyTorch CPU). Two BO arms: (a) GP-EI on the scalar loss (the "student baseline"); (b) constrained multi-output BO that models depth, bow, taper separately and maximizes probability-of-meeting-spec / constrained EI (the strong baseline). Plus random search (log-uniform on flux knobs) as floor.
- **Agent:** Claude **Opus 5.5** only, run through the student's **Claude Code subscription** (Claude Code CLI v2.1.333 is installed and logged in; NO `ANTHROPIC_API_KEY`). Mechanism: Claude Code headless mode (`claude -p ... --output-format stream-json`) or the Claude Agent SDK, with the etch simulator exposed as a local MCP tool (`run_etch_process`). Built-in tools (Bash/Read/Write/Web) must be disabled so the agent can only call the etch tool. Subscription has usage limits → runs must be resumable and logged to disk.
- **Demo:** Gradio app deployed to **Hugging Face Spaces** (student pushes with their HF account). Live: run BO/random on ViennaPS; agent runs replayed from saved logs.
- **Repo:** standalone git repo, private GitHub under the student's account.

## Course deliverables & rubric (syllabus)
Project = 80 % of grade. Deliverables: GitHub repo + Jupyter walkthrough notebook (committed WITH outputs) + deployed Gradio demo + oral presentation + written report (lectures say 4-page IEEE-style) + 1–2 business-impact slides. Follow CRISP-DM. Rubric: motivation/relevance; choice of ML methods; rigor (data splits, **baselines, ablations**); analysis; clarity of report & talk; novelty; **quantified manufacturing/business impact** (yield, cost, cycle time); **corner cases & failure modes**; deployed artifact quality. AI tool use must be disclosed.

## Key references
- Kanarik et al., "Human–machine collaboration for improving semiconductor process development," Nature 616 (2023) — Lam Research; humans vs BO on virtual plasma etch; "human-first, computer-last" halved cost-to-target ($105k→~$52k).
- Reiter & Filipovic, ViennaPS, SoftwareX (2025).
- AgenticTCAD (multi-agent TCAD; 2 nm nanosheet specs in 4.2 h vs 7.1 days).
- Balandat et al., BoTorch (NeurIPS 2020); Jones et al. 1998 EGO/EI; Gardner et al. 2014 constrained BO; Gelbart et al. 2014.
- Business numbers from guest lectures: Melvin (Synopsys) 1 % yield ≈ $15M, an information turn ≤ 6 months; Kelkar (AMAT) saving 1 of 5 lab trips = 20 %; M1 test wafer ≈ $20k (Smith, TEL).

## Environment
Windows 11, 32 cores, Python 3.14.5 and 3.13.7 (`py -3.13`). ViennaPS 4.6.2 has a cp314 win_amd64 wheel. gh CLI logged in. Use a project venv (`.venv`) — do not pip-install into the global interpreter. Pin dependency versions.

## Course code style (match it)
GT palette: NAVY #003057, TEAL #008C95, GOLD #A87900, RED #A4343A, GRAY #54585A, FILL #CFE6E8. `plt.rcParams.update({"figure.dpi":110,"axes.spines.top":False,"axes.spines.right":False})`. Labeled axes on every figure, `legend(frameon=False)`. Notebook: H1 "ECE 8803-AI4 · …", `## N · Title` sections, prose before each code cell, expensive cells behind flags (e.g. `RUN_BENCHMARK = False` loads saved results).
