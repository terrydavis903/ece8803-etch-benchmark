# Review (Advisor R), at commit 457bb1d

## What I verified, with evidence
- `pytest -q`: 45 passed and 1 deselected (`llm`). `jupyter nbconvert --execute` on a scratch copy: 0 errors. `python -m etchbench figures --dest <scratch>` regenerates all 6 `results/tables/*.csv` byte-identically.
- I recomputed the numbers independently from `results/runs/**/*.jsonl`:
  - Pass by 12 and by 50: random 1/30 and 2/30; bo_scalar 2/30 and 11/30; bo_con 10/30 and 30/30; bo_warm, agent and agent_nohints 10/10 and 10/10.
  - Medians: bo_con 14, the agent arms 5.
  - Robust P̂: 0.775, 0.791, 0.892, 0.885, 0.815, 0.885.
  - Agent cost: $0.731 + $0.713 = $1.44. Median turns 6. One rejected call, in agent-r07.
  - bo_warm passed on a replayed agent point in 7 runs and on its first BO proposal in 3 (agent first passes 7, 6, 6).
  - Every number in the report, the deck, the notebook and the README matches these. Every record's `passed` flag agrees with the raw metrics. No run continues after a pass, and there were no cache hits or clipping in any arm.
- Physics: `simulate`, `ordered_profile`, `metrics` and `score` match notebook cells 5, 7 and 12 line for line. The only change is the NaN penalty plus seeding.
- Seeding and caching are isolated: there is one fresh `Objective` per run, and seeds come from the recipe via sha256. The agent sessions are independent: init tools = `['mcp__etch__run_etch_process']`, model claude-opus-5-5, and there is no memory directory under `~/.claude/projects/...results-runs-agent`. The budget gate reserves a call before any await.
- BoTorch 0.18.1: `LogProbabilityOfFeasibility` handles two-sided bounds natively (checked in the source). Each GP uses `Standardize(m=1)`. Inputs are in [0,1]^6 by construction, and the acquisition optimizer uses the same unit bounds.
- App: `GET /` returns 200. A live bo_con run with budget 10 streamed 10 updates in 11 s, and `/replay` works. The server was stopped afterwards.
- The report is 3 pages. I looked at every page.

## Tickets
Order: R-code-1 runs first because it changes the KM figure. R-report-1, R-nb-1, R-slides-1 and R-readme-1 then run in parallel. R-deploy-1 is independent. All tickets are file-disjoint.

```
TICKET id: R-deploy-1
domain: deploy
severity: P0
title: HF Space gets no requirements.txt/packages.txt at its root; smoke artifacts committed under results/
files: app/deploy.py, tests/test_agent_tool.py, results/smoke/** (delete)
worker_prompt: |
  Repo: C:\Users\choue\Desktop\ece8803-etch-benchmark (venv: .venv\Scripts\python). Do NOT commit or push. Do not run real LLM calls.

  Problem 1 (P0): Hugging Face Spaces installs Python deps only from `requirements.txt` at the Space ROOT, and apt packages only from
  `packages.txt` at the root. app/deploy.py mirrors the repo layout, so these files are uploaded only as app/requirements.txt and
  app/packages.txt. Evidence: `.venv\Scripts\python app\deploy.py --space x/y --dry-run` lists README.md at the root but no requirements.txt or packages.txt.
  The Space would then build without torch, viennaps or botorch, and app/app.py would fail on import.
  Fix: in `space_files()`, add the root copies the same way README.md is added:
  (REPO/"app"/"requirements.txt", "requirements.txt") and (REPO/"app"/"packages.txt", "packages.txt"). Update the module docstring.

  Problem 2 (P2): tests/test_agent_tool.py::test_real_agent_smoke (marked llm) writes to Path("results/smoke") inside the repo.
  The design says smoke output belongs in a temp dir, but results/smoke/runs/agent/* is committed, and deploy.py has to exclude "smoke".
  Fix: give that test the pytest `tmp_path` fixture and write there (both occurrences). Delete the results/smoke directory
  (`git rm -r results/smoke`, but do not commit). Remove "smoke" from EXCLUDED_DIRS in app/deploy.py.

  Verify:
    .venv\Scripts\python app\deploy.py --space x/y --dry-run   -> shows requirements.txt and packages.txt at root, nothing under results/smoke
    .venv\Scripts\python -m pytest -q                         -> all pass (llm test stays deselected)
  Report: a diff summary and the verification output (last 5 lines of each).
acceptance:
  - The dry-run lists root requirements.txt and packages.txt.
  - results/smoke no longer exists, and nothing references it.
  - pytest is green.
```

```
TICKET id: R-code-1
domain: analysis+code
severity: P1
title: KM band claims Wilson but is normal-approx (zero width at 10/10); dead param/import cleanup
files: etchbench/analysis.py, etchbench/robust.py, etchbench/optimizers.py, etchbench/runner.py, app/app.py, tests/test_optimizers.py, tests/test_runner.py, results/figures/** (regenerated)
worker_prompt: |
  Repo: C:\Users\choue\Desktop\ece8803-etch-benchmark (venv .venv). Do NOT commit or push. Do not run agent/LLM runs.

  1) etchbench/analysis.py `fig_km` draws a band of p ± 1.96*sqrt(p(1-p)/N). At p = 1.0, which is the agent arms at 10/10, the band has
     zero width, so the figure hides exactly the uncertainty that matters (the Wilson lower bound is 0.72). The report caption and the
     deck footer both say "Wilson 95 % bands". Fix: build the band from the existing `wilson(k, n)` helper at each n
     (k = number passed by n) and fill between the low and high bounds. Remove the Greenwood comment. In the module docstring, keep the
     KM == empirical fraction sentence and replace the Greenwood clause with "bands are Wilson 95 % intervals".
     Also fix the make_all docstring: "whose input arms exist under dest" should say out_dir.
  2) etchbench/robust.py: `import json` is unused. Delete it.
  3) `Optimizer.tell(raw, res)`: no implementation uses `raw` (RandomSearch.tell is a no-op, and _BO.tell uses res.recipe). Per the repo
     rule "if a function no longer needs a parameter, delete it and update callers", change the protocol and all implementations to
     `tell(res)`. Update the callers in etchbench/runner.py (run_optimizer) and app/app.py (live), and the tests (grep for `.tell(`).
     While there, give `_BO.__init__` the default `n_init: int = 8` and delete `BOConstrained.__init__`, which only forwards to super.
  4) Regenerate the figures and tables: `.venv\Scripts\python -m etchbench figures --out results`. The tables must stay byte-identical
     (check with `git diff --stat results/tables`). Only km_pass_fraction.{png,pdf} should change visually.
  Verify: `.venv\Scripts\python -m pytest -q` passes. Open results/figures/km_pass_fraction.png with an image viewer or the Read tool
  and confirm the agent arms show a band from about 0.72 to 1.0 after call 7, and that the legend does not cover the bo_con step
  (move it to "lower right" if it does).
  Report: a diff summary, the pytest tail, and confirmation that the tables are unchanged.
acceptance:
  - The KM bands are Wilson intervals and are visible for the 10/10 arms.
  - `tell` has no unused parameter, and pyflakes is clean on etchbench/.
  - results/tables/*.csv are unchanged, and pytest is green.
```

```
TICKET id: R-report-1
domain: report
severity: P0
title: Bibliography prints "verify:" notes and a wrong ViennaPS title; several factual/wording errors in main.tex
files: report/refs.bib, report/main.tex, report/main.pdf
worker_prompt: |
  Repo: C:\Users\choue\Desktop\ece8803-etch-benchmark. Build: `cd report && ..\tools\tectonic.exe -X compile main.tex`
  (tools/tectonic.exe exists locally). Do NOT commit or push. Wait until ticket R-code-1 has regenerated
  results/figures/km_pass_fraction.pdf, or rebuild after it lands.

  A) refs.bib (P0). Every `note = {verify: ...}` is printed in the PDF reference list, so delete all such notes. Use these verified fields:
   - kanarik2023: Keren J. Kanarik, Wojciech T. Osowiecki, Yu (Joe) Lu, Dipongkar Talukder, Niklas Roschewsky, Sae Na Park,
     Mattan Kamon, David M. Fried, Richard A. Gottscho; Nature 616(7958):707--711, 2023; doi 10.1038/s41586-023-05773-7.
   - viennaps2025: title is "ViennaPS: A flexible framework for semiconductor process simulation"; Tobias Reiter, Lado Filipovic;
     SoftwareX 32, art. 102453, 2025; doi 10.1016/j.softx.2025.102453.
   - botorch2020: Maximilian Balandat, Brian Karrer, Daniel R. Jiang, Samuel Daulton, Benjamin Letham, Andrew Gordon Wilson,
     Eytan Bakshy; NeurIPS vol. 33, 2020 (omit pages).
   - jones1998: J. Global Optim. 13(4):455--492, 1998; doi 10.1023/A:1008306431147.
   - gardner2014: Jacob R. Gardner, Matt J. Kusner, Zhixiang (Eddie) Xu, Kilian Q. Weinberger, John P. Cunningham; ICML 2014,
     PMLR vol. 32, pp. 937--945.
   - gelbart2014: UAI 2014, pp. 250--259.
   - agentictcad: @misc. Guangxi Fan, Tianliang Ma, Xuguang Sun, Xun Wang, Kain Lu Low, Leilai Shao, "AgenticTCAD: A LLM-based
     Multi-Agent Framework for Automated TCAD Code Generation and Device Optimization", arXiv:2512.23742, 2025 (accepted to DATE 2026).
     It is currently uncited. Cite it in one Introduction sentence on related LLM agents for TCAD (2 nm nanosheet specs in 4.2 h vs 7.1 days).
   - Add @misc guestlectures: "ECE 8803-AI4 guest lectures (Smith, TEL; Kelkar, AMAT; Melvin, Synopsys)", Georgia Tech, Fall 2026.
     Cite it in Business Impact.
   - Check the "$105k to $52k" claim against https://pmc.ncbi.nlm.nih.gov/articles/PMC10132970/. If the paper does not state these numbers,
     rewrite the sentence to say what it does state.
  B) main.tex fixes:
   1. Methods: "over the four one-sided constraints" is wrong. The code uses 3 constraints: depth in [1.45, 1.55], bow <= 0.02 and
      taper in [-1, 1]. Write "over the three spec constraints (two of them two-sided)".
   2. Random search is log-uniform on the three fluxes AND the ion exponent (etchbench/space.py LOG_KNOBS). Say so.
   3. No-hints paragraph: the notebook clause "NEGATIVE means bowed" is a sign convention for TAPER. The removed items are the taper sign
      convention, the bow and cd_top interpretations (lateral excursion, mask undercut), the species roles (SF6 radical, O2 passivant),
      "Higher = more directional beam", and the "costs wafer time" line.
   4. "pre-registered" (Intro) becomes "pre-specified". The hypotheses were fixed in docs/plan.md, not in a registry.
   5. "eight defects that we removed": grid quantization (defect 5) is not removed; it is listed under Limitations. Reword to "seven of
      the eight known defects", and keep the grid as a limitation.
   6. H2: the plan's pre-specified falsification rule was "P(pass by 50) for bo_con lower than agent, OR the KM curves never cross".
      The curves never cross, so state plainly that H2 is falsified by its pre-specified criterion, while noting that pass-rate parity
      at n = 50 holds. Keep the numbers.
   7. Limitations: add (a) the agent's first calls are nearly identical across repeats. Hinted runs started from (20, 1500, 100-200,
      150, 300-500, 0.8) and no-hints runs from (20, 1500-2000, 100-200, 150, 300-400, 0.8). So the 10 repeats sample one strategy,
      not diverse ones, and a BO run started from a textbook default recipe would be the natural control, which was not run.
      (b) Remove the internal label "E2" and say "the 20 agent runs took 1,470 s of wall-clock time in total".
   8. Disclosures: add that Claude Code also made a small auxiliary claude-haiku-5-5 call per run (about 1.2k input and 16 output tokens,
      visible in model_usage). All recipe reasoning and tool calls came from claude-opus-5-5.
   9. Robustness wording: the no-hints agent's mean P̂ (0.885) equals bo_con's (0.89). Abstract and Conclusion should say only the HINTED
      agent's recipes "may sit closer to the spec edge", which is descriptive with N = 10.
   10. Fig. 1 caption: once R-code-1 lands, the "95 % Wilson bands" caption becomes true. Keep it.
   11. The paper has about 1 page of slack (it is 3 of 4 pages). Optionally add results/figures/best_so_far.pdf or h3_ablation.pdf at
      single-column width. It must stay <= 4 pages.
   Do NOT change "Author Name": the human fills it in.
  Verify: rebuild, then confirm with pymupdf (any scratch venv) that the page count is <= 4 and that the PDF text contains no "verify".
  Render every page to PNG and look at it: no overfull text or figures, and the references are complete.
  Report: the list of changes, the page count, and any claim you could not verify.
acceptance:
  - main.pdf has no "verify" text, has correct bib fields, and is <= 4 pages.
  - The constraint count, the H2 verdict, the hints description, "pre-specified", the defect count, the limitations and the Haiku
    disclosure are all fixed.
```

```
TICKET id: R-nb-1
domain: notebook
severity: P1
title: Notebook wording: KM band description, H2 pre-specified verdict, robust nuance; re-execute with outputs
files: notebooks/walkthrough.ipynb
worker_prompt: |
  Repo: C:\Users\choue\Desktop\ece8803-etch-benchmark (venv .venv). Do NOT commit or push. Wait until R-code-1 has landed: it changes
  fig_km to Wilson bands and changes Optimizer.tell to tell(res).
  Edit only the markdown cells (use python json, encoding utf-8):
   - §5 headline cell: "the band is ±1.96 binomial SE" becomes "the band is the Wilson 95 % interval".
   - Verdicts table, H2 row: the pre-specified falsification rule (docs/plan.md §1) was "...or the KM curves never cross". They never
     cross, so the verdict is "Falsified by the pre-specified rule; pass-rate parity at n = 50 holds".
   - Final business cell: "the agent's first passing recipe is less robust (P̂ 0.82 vs 0.89)" becomes "the hinted agent's first passing
     recipe is less robust (P̂ 0.82 vs 0.89 for bo_con; the no-hints agent's is 0.89)".
   - Wherever the notebook says "pre-registered", change it to "pre-specified".
  Then re-execute in place with outputs: `cd notebooks && ..\.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace walkthrough.ipynb`.
  Verify: no error outputs, the KM figure shows bands on the agent arms, and the assert_frame_equal cell passes.
  Report: the cells changed and the execution result.
acceptance:
  - The notebook executes cleanly, with outputs committed in the working tree.
  - The three wording fixes are present.
```

```
TICKET id: R-slides-1
domain: slides
severity: P1
title: Deck wording (pre-registered, H2 rule, robust nuance, Haiku note) and slide-1 title overflow; rebuild
files: slides/build_deck.py, slides/deck.pptx
worker_prompt: |
  Repo: C:\Users\choue\Desktop\ece8803-etch-benchmark (venv .venv). Do NOT commit or push. Wait until R-code-1 has regenerated
  results/figures/km_pass_fraction.png.
  In slides/build_deck.py:
   - Slide 4 title: "pre-registered" becomes "pre-specified".
   - Slide 6: add a bullet saying that by the plan's pre-specified rule ("...or KM curves never cross") H2 is falsified, and that
     pass-rate parity at 50 holds.
   - Slide 9: keep the numbers, but make the first bullet say "Hinted agent recipes may sit nearer the spec edge (descriptive, N = 10)".
   - Slide 13 disclosures: add "Claude Code also made one tiny auxiliary Haiku call per run; all recipe reasoning was Opus 5.5".
   - Slide 1: the 76-character title at 30 pt bold wraps to 2 lines in a 0.9-inch box and spills onto the accent bar at y = 1.2 in.
     Give slide() an optional size parameter and use 26 pt for slide 1, or raise that title box, so the title fits. The slide-1 body box
     (top 2.2, height 5.5) runs past the 7.5-inch slide bottom; set height=4.8.
  Rebuild: `.venv\Scripts\python slides\build_deck.py`. Verify with python-pptx that no shape's top+height exceeds 7.5 in. Estimate
  text fit at chars-per-line ≈ width_pt/(0.5*font_pt) and line height 1.2*font_pt + 6.
  Do NOT change "Author Name": the human fills it in.
  Report: the changes and the bounds check output.
acceptance:
  - The deck rebuilds, no shape extends past the slide bounds, and the wording fixes are present.
```

```
TICKET id: R-readme-1
domain: readme
severity: P2
title: README reproduce gaps and H2/robust wording
files: README.md
worker_prompt: |
  Repo: C:\Users\choue\Desktop\ece8803-etch-benchmark. Do NOT commit or push. Edit README.md only:
   - The reproduce block runs `..\tools\tectonic.exe`, but tools/ is gitignored, so a fresh clone has no tectonic. Add one line: download
     tectonic 0.17.0 (tectonic-0.17.0-x86_64-pc-windows-msvc.zip from the tectonic GitHub releases) into tools/, or compile on Overleaf.
   - The H2 bullet should say: falsified by the pre-specified rule (the KM curves never cross); pass-rate parity by call 24.
   - The robust sentence should add that the no-hints agent's mean is 0.885, the same as bo_con.
   - Keep `<demo link placeholder>`: the human fills it in after deploying.
  Report: the diff.
acceptance:
  - The README matches the report's verdicts, and the tectonic setup is documented.
```

## Only the human can do these
- Replace "Author Name" in report/main.tex and in slide 1 (slides/build_deck.py), and fill in the README demo link once the Space is deployed.
- Run `app/deploy.py` after R-deploy-1 and confirm the Space builds on Linux. I verified the app locally only.
- Open deck.pptx in PowerPoint and check it visually. LibreOffice is not installed, so the slides were checked from shape bounds and text-fit estimates, not renders.
- Decide whether to run a BO arm started from a default recipe as a control. It is listed as a limitation and was not run.
