# Experimental plan — Agent vs Bayesian optimization on the ViennaPS trench etch

Advisor P. Scope: the research/run plan only; code layout belongs to Advisor D. Builds on `docs/brief.md`.

## 0 · Measured simulator facts (2026-11-30, scratch venv, Py 3.14.5, 32 cores)
| Fact | Measurement | Consequence |
|---|---|---|
| Install | `viennaps==4.6.2` pulls `viennals 5.10.0`, which **fails to import** (pybind `BoundaryType` error). 5.9.0 fails too. **`viennals==5.8.5` works.** | Pin both. |
| Speed (raysPerPoint 250, grid 0.06) | Default recipe: 2.2 s with 1 thread, 0.4 s with 32. 64 random recipes: mean 0.50 s per sim with 32 threads (median 0.26, max 1.9); mean 3.1 s with 1 thread (max 19 s). | Sim cost is negligible. LLM latency dominates the agent arms, and GP fitting dominates the BO arms. |
| Parallelism | `ProcessPoolExecutor` works on Windows (spawn). Throughput: 8 procs × 4 threads 3.5 sims/s (best), 16×2 3.2, 32×1 2.3, 1×32 2.0. | Run **independent repeats** in parallel, 8 workers × 4 threads each. Do not parallelize calls inside a run. |
| Stochasticity | Default `RayTracingParameters`: `useRandomSeeds=True`, so identical recipes give different results. Over 30 repeats the SD was depth 0.004–0.012 µm (0.1–0.25 of the ±0.05 tolerance), bow 0.002 µm (0.1 of the limit), taper 0.13°. | Noise only matters near the spec boundary. It does matter there. |
| Seed API | `rp.useRandomSeeds=False; rp.rngSeed=s` → bit-identical with 1 thread. Across thread counts or process layouts results differ by ≤3e-14. | The benchmark can be made deterministic. |
| Failures | 1 of 64 random recipes gave depth 0.078 with NaN bow and taper. | NaN policy needed (§2). |

## 1 · Research questions and hypotheses
Primary metric: the **first-pass call**, i.e. the index of the first simulation whose recipe passes spec. It is computed by the same `score()` for every arm and censored at the budget.
| H | Claim | Falsified if |
|---|---|---|
| H1 | The agent passes more often than both BO arms by n ≤ 12. | P(pass by 12) for agent-Opus ≤ BO-constrained, or the Fisher exact test gives p > 0.1 with point estimates in the wrong order. |
| H2 | Constrained BO catches up with or overtakes the agent by n = 50. | P(pass by 50) for BO-constrained is lower than agent-Opus, or the KM curves never cross. |
| H3 | The agent's early edge comes from the causal hints in the tool description. | Agent-no-hints shows the same P(pass by 12) as agent-Opus, within about 1 run in 10. In that case the edge comes from the model's own physics prior. |
| H4 | BO warm-started with the agent's first k=5 proposals beats both parents. | Its P(pass by 12) is below agent-Opus, or its P(pass by 50) is below BO-constrained. |

## 2 · Protocol (identical for every arm)
- **Deterministic objective (common random numbers).** Each recipe is clipped to the bounds and logged after clipping. Then `rngSeed = hash(rounded clipped params) mod 2^31`. The objective is a fixed function f(x), so every arm sees the same landscape and a per-run cache is legitimate. Cache hits still consume budget, and each run starts with a fresh cache and history.
- **NaN policy.** If bow or taper is NaN, each NaN term scores a penalty of 10, `pass=False`, and the record is flagged `failed`. BO-scalar imputes the worst observed loss for these points. BO-constrained imputes the worst observed value for each outcome.
- **Stopping.** Every arm stops at its first pass or when the budget B = 50 is spent. The agent is told the budget is 50 and may stop early. H1 is read off the same runs at n = 12, so no separate 12-call runs are needed. Best-so-far curves carry the last value forward after a run stops.
- **Robust re-evaluation.** Each arm's first-pass recipe is re-run with 20 fresh seeds (`useRandomSeeds=True`, uncached). Report P̂(pass) and its mean ± SD. The secondary metric is **robust pass**, P̂ ≥ 0.8.
- **BO settings.**
  - Inputs: log10 for ion, etchant and O2 flux and for ion_exponent; linear for energy and duration. Mapped to [0,1]^6 with `Normalize(d=6)`.
  - Model: `SingleTaskGP` with `Standardize(m=1)` and learned homoskedastic noise.
  - Initial design: n_init = 8 Sobol points (scrambled, seed = repeat index), then sequential q = 1.
  - (a) BO-scalar: model log1p(loss) and maximize analytic `LogExpectedImprovement` on −log1p(loss).
  - (b) BO-constrained: `ModelListGP` with three `SingleTaskGP`s on depth, bow and taper. While no observation is feasible, maximize `LogProbabilityOfFeasibility` with constraints |depth−1.5| ≤ 0.05, bow ≤ 0.02 and |taper| ≤ 1. The two-sided constraints become two one-sided ones. After the first feasible point the run stops (protocol). For runs past a pass, as in the stretch experiments, use `qLogNoisyExpectedImprovement` with objective −|depth−1.5| and the same constraints.
  - Acquisition is optimized with `optimize_acqf(num_restarts=10, raw_samples=512)`.
  - Verified: torch 2.15.0+cpu, botorch 0.18.1 and gpytorch 1.15.2 install on cp314 Windows. `LogConstrainedExpectedImprovement` and `LogProbabilityOfFeasibility` import fine. torch warns about `torch.jit` on 3.14; fall back to `py -3.13` if anything breaks.
- **Warm start (H4).** For agent-Opus run i, take its first 5 proposals and their results as BO-constrained's initial data in place of Sobol. Then continue to 50 calls, counting those 5 against the budget. This costs no extra subscription use, and the repeats are paired with the agent runs.

## 3 · Run matrix
| Arm | Repeats | Budget | Est. wall-clock | Subscription use |
|---|---|---|---|---|
| random (log-uniform fluxes) | 30 | 50 | <2 min total | 0 |
| BO-scalar LogEI | 30 | 50 | ~1–3 s/iter, about 1.5 h serial, ~15 min with 8 procs | 0 |
| BO-constrained | 30 | 50 | same as BO-scalar | 0 |
| BO-constrained warm-start k=5 | 10 (paired) | 50 | ~5 min | 0 |
| agent-Opus (hinted tool description) | 10 | 50 | ~10–20 s per turn, ~3–8 min per run, ~1 h | ~10 runs × ~$1–3 list-price estimate* |
| agent-Opus-no-hints | 10 | 50 | ~1 h | same |
\*The smoke call reported `total_cost_usd` 0.042 for a 5.2 k-token cached prompt. Under a subscription this is an estimate, not a bill. The binding constraint is the 5-hour usage window. Run agent runs **serially**, and run them resumably, one run per JSONL file.
Power check: with 10 vs 30 repeats, Fisher's test detects roughly 80 % vs 30 % pass rates at α = 0.05. Smaller gaps are reported descriptively.

## 4 · Statistics, metrics and figures
1. **KM curve of the fraction passed by call n**, with a Greenwood band, one curve per arm, shown for n ≤ 50 with n = 12 marked. This is the headline figure for H1, H2 and H4.
2. P(pass by 12) and P(pass by 50) with **Wilson 95 % CIs**. Compare arms with Fisher's exact test and use log-rank tests for whole curves.
3. **Median first-pass call** with a bootstrap 95 % CI (2 000 resamples; censored runs count as > B).
4. Best-so-far loss curves showing the median with an IQR band, on a log y-axis.
5. H3 ablation bar: hinted vs no-hints agent.
6. Robust-pass table: P̂(pass | 20 seeds) for each arm's first-pass recipe.
7. Final profiles overlaid on the spec box. Recipe-trajectory parallel coordinates for one agent run and one BO run.
8. Agent token and turn statistics from `modelUsage`.
9. Failure modes: NaN rate, agent rejected calls, out-of-bounds proposals.

**Business impact (illustrative only).** Treat one sim call as one test-wafer learning cycle at about $20 k (Smith, TEL) and roughly 1 day of fab turn. Then Δ(median first-pass call) × $20 k gives cost-to-target, framed the way Kanarik et al. 2023 report $105 k → $52 k. Saving 1 of 5 lab trips is 20 % (Kelkar). Label every number as an assumption.

## 5 · Stretch experiments (by value/effort)
1. **Infeasible spec** (cd_top ≤ 0.41 and depth ≥ 2.0). Does the agent say "infeasible", or burn the budget? BO-PoF gives a quantitative max P(feasible). High value, low effort: 3 agent runs.
2. **Noisy-objective variant**: unseeded sim with BO using `qLogNEI`, 10 repeats. Medium value, low effort.
3. **Multi-fidelity** (grid 0.12 / rays 100 as the cheap fidelity): `SingleTaskMultiFidelityGP`. Medium value, high effort.
4. Sonnet arm, only if the student asks.

## 6 · Timeline (today Mon 11-30; due Dec 7)
| Date | Milestone |
|---|---|
| 11-30 / 12-01 | Pinned env, sim wrapper with seeding and NaN policy, random + BO-scalar running. One agent run end-to-end. |
| 12-02 | **First usable draft**: KM curves for random and both BO arms, plus 3 agent runs. Push. |
| 12-03 | Remaining agent-Opus runs, no-hints runs, warm-start runs, re-evaluation. |
| 12-04 | Stats and figures notebook. Stretch item 1. |
| 12-05 | Gradio demo on HF Spaces. Report draft. |
| 12-06 / 07 | Slides, business slide, buffer. |

## 7 · Risks and mitigations
| Risk | Mitigation |
|---|---|
| Subscription rate limits or usage window stall the agent arms | Serial, resumable runs. Agent arms start on 12-01. If the window runs out, cut to 6 + 6 repeats and report the wider CIs. |
| The sim is stochastic, so "passes" are seed luck | Hash-seeded CRN objective plus 20-seed robust re-evaluation. Report both. |
| Windows/py3.14 stack: viennals ABI break (seen), torch.jit deprecation | Pin `viennals==5.8.5`. Keep a `py -3.13` venv as fallback. Use the spawn-safe `if __name__=="__main__"` pool. |
| Policy: Anthropic docs say subscription OAuth is for "ordinary use"; products must use API keys | This is a personal research script on the student's own machine and is not shipped. Disclose it in the report. The Gradio demo **replays logs** and never calls Claude. |
| The agent gets parallel tool calls past the budget | Count calls inside the tool with the counter checked and incremented before any await. Over-budget calls are rejected and logged. |
