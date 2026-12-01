"""Build slides/deck.pptx from results/tables and results/figures. Run from anywhere; idempotent."""
import json
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
FIGS = ROOT / "results" / "figures"
RUNS = ROOT / "results" / "runs"
OUT = ROOT / "slides" / "deck.pptx"

NAVY, TEAL, GOLD, RED, GRAY, FILL = (RGBColor.from_string(c) for c in
                                     ("003057", "008C95", "A87900", "A4343A", "54585A", "CFE6E8"))
WAFER_COST = 20_000
BUDGET = 50

pr = pd.read_csv(TABLES / "pass_rates.csv").set_index("arm")
rob = pd.read_csv(TABLES / "robust.csv").set_index("arm")
fis = pd.read_csv(TABLES / "fisher.csv")
lr = pd.read_csv(TABLES / "logrank.csv")
use = pd.read_csv(TABLES / "agent_usage.csv")
fail = pd.read_csv(TABLES / "failures.csv").set_index("arm")


def fisher(a, b, n):
    row = fis[(fis.arm_a == a) & (fis.arm_b == b) & (fis.n == n)].iloc[0]
    return row


def logrank(a, b):
    return lr[(lr.arm_a == a) & (lr.arm_b == b)].p.iloc[0]


def first_pass(arm):
    return [json.loads(p.read_text(encoding="utf-8"))["first_pass_call"]
            for p in sorted((RUNS / arm).glob("*.summary.json"))]


def k_of(arm, col):
    return round(pr.loc[arm, col] * pr.loc[arm, "N"])


def med(arm):
    m = pr.loc[arm, "median_fp"]
    return f">{BUDGET}" if m > BUDGET else f"{m:g}"


def p_fmt(p):
    return f"{p:.2f}" if p >= 0.01 else f"{p:.1e}"


prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
LAYOUT = prs.slide_layouts[5]


def slide(title, size=30, height=0.9):
    s = prs.slides.add_slide(LAYOUT)
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.5), Inches(0.3), Inches(12.3), Inches(height)
    t.text = title
    para = t.text_frame.paragraphs[0]
    para.font.size, para.font.bold, para.font.color.rgb = Pt(size), True, NAVY
    bar = s.shapes.add_shape(1, Inches(0.5), Inches(0.3 + height), Inches(2.0), Inches(0.08))
    bar.fill.solid(); bar.fill.fore_color.rgb = GOLD; bar.line.fill.background()
    return s


def bullets(s, items, left=0.6, top=1.5, width=12.0, height=5.5, size=20):
    tf = s.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height)).text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        sub = item.startswith("  ")
        p.text = ("– " if sub else "• ") + item.strip()
        p.level = 1 if sub else 0
        p.font.size = Pt(size - 3 if sub else size)
        p.font.color.rgb = GRAY if sub else NAVY
        p.space_after = Pt(6)
    return tf


def image(s, name, left, top, width=None, height=None):
    kw = {k: Inches(v) for k, v in (("width", width), ("height", height)) if v}
    s.shapes.add_picture(str(FIGS / name), Inches(left), Inches(top), **kw)


def table(s, header, rows, left, top, width, row_h=0.4, size=14):
    shape = s.shapes.add_table(len(rows) + 1, len(header), Inches(left), Inches(top),
                               Inches(width), Inches(row_h * (len(rows) + 1)))
    for r, vals in enumerate([header] + rows):
        for c, v in enumerate(vals):
            cell = shape.table.cell(r, c)
            cell.text = str(v)
            para = cell.text_frame.paragraphs[0]
            para.font.size = Pt(size)
            para.font.bold = r == 0
            para.font.color.rgb = RGBColor(255, 255, 255) if r == 0 else NAVY
            cell.fill.solid()
            cell.fill.fore_color.rgb = TEAL if r == 0 else (FILL if r % 2 else RGBColor(255, 255, 255))


def footer(s, text):
    tf = s.shapes.add_textbox(Inches(0.6), Inches(6.85), Inches(12.0), Inches(0.5)).text_frame
    tf.text = text
    tf.paragraphs[0].font.size, tf.paragraphs[0].font.color.rgb = Pt(12), GRAY


ARMS = ["random", "bo_scalar", "bo_con", "bo_warm", "agent", "agent_nohints"]
d_med = pr.loc["bo_con", "median_fp"] - pr.loc["agent", "median_fp"]

s = slide("Benchmarking an Agentic Etch-Recipe Optimizer Against Bayesian Optimization", size=26, height=1.3)
bullets(s, ["Omar Hu · Georgia Tech",
            "ECE 8803-AI4: AI/ML for Semiconductor Process Technology and Digital Twins (Prof. Asif Khan), Fall 2026",
            "Claude Opus 5.5 agent vs. random search vs. two BoTorch BO baselines on a ViennaPS 2-D trench etch",
            "Live demo: huggingface.co/spaces/poprer656sad/etch-benchmark"],
        top=2.2, height=4.8, size=22)

s = slide("Why: recipe learning cycles are expensive")
bullets(s, ["Each etch learning cycle costs test wafers, tool time and metrology",
            "Kanarik et al., Nature 2023 (Lam): BO alone is slow when data is scarce; "
            "'human first, computer last' roughly halved cost-to-target ($105k → ~$52k)",
            "Module 4 demo: a Claude agent passed at call 6; 12 random calls never passed",
            "Lecture slide prediction: 'BO will likely beat the agent at n = 50'; the agent prior "
            "'may buy sample efficiency in the first ten runs and nothing after'",
            "This project tests that prediction with repeats, strong baselines, an ablation and fixed hypotheses"])

s = slide("Problem: SF6/O2 trench etch in ViennaPS 4.6.2 (2-D)")
bullets(s, ["0.4 µm trench under a 0.4 µm hard mask; grid 0.06 µm; 250 rays per point",
            "Six knobs: ion flux, etchant flux, O2 flux, ion energy, ion exponent, duration",
            "Spec: depth 1.50 ± 0.05 µm, bow ≤ 0.020 µm, |taper| ≤ 1.0°",
            "Loss = |d − 1.5|/0.05 + max(0, b − 0.02)/0.02 + max(0, |t| − 1)",
            f"Budget {BUDGET} simulator calls per run; stop at the first pass",
            "Fixes to the lecture notebook: per-run history and cache, budget gate reserved before any await, "
            "NaN penalty, seeded rays (CRN: seed = hash(recipe)), clipped recipes logged"])

s = slide("Arms and pre-specified hypotheses")
bullets(s, ["random (log-uniform fluxes) · bo_scalar (GP + LogEI on log1p loss) · "
            "bo_con (3 GPs, LogProbabilityOfFeasibility) · bo_warm (bo_con seeded with the agent's first 5 calls)",
            "agent: Opus 5.5 via the Claude Agent SDK, one in-process MCP tool, no built-in tools; "
            "agent_nohints: causal clauses removed from the tool description",
            "H1: agent beats both BO arms by n ≤ 12",
            "H2: bo_con catches up with or overtakes the agent by n = 50",
            "H3: the agent's edge comes from the tool-description hints",
            "H4: bo_warm beats both parents"], size=19)

s = slide("Headline: fraction passed by call n")
image(s, "km_pass_fraction.png", 0.4, 1.45, width=7.2)
rows = [[a, int(pr.loc[a, "N"]), f"{k_of(a, 'pass12')}/{int(pr.loc[a, 'N'])}",
         f"{k_of(a, 'pass50')}/{int(pr.loc[a, 'N'])}", med(a)] for a in ARMS]
table(s, ["arm", "N", "pass by 12", "pass by 50", "median"], rows, 7.8, 1.7, 5.2, size=13)
footer(s, "Wilson 95 % bands; median first-pass call with censoring at 50 (results/tables/pass_rates.csv)")

s = slide("H1 supported · H2 only 'catches up'")
f12, f12s = fisher("bo_con", "agent", 12), fisher("bo_scalar", "agent", 12)
f50, f50s = fisher("bo_con", "agent", 50), fisher("bo_scalar", "agent", 50)
bullets(s, [f"H1: by call 12 the agent passed {f12.k_b}/{f12.N_b}, bo_con {f12.k_a}/{f12.N_a} "
            f"(Fisher p = {p_fmt(f12.p)}), bo_scalar {f12s.k_a}/{f12s.N_a} (p = {p_fmt(f12s.p)})",
            f"  Log-rank agent vs bo_con p = {p_fmt(logrank('bo_con', 'agent'))}",
            f"H2: by call 50 bo_con {f50.k_a}/{f50.N_a} vs agent {f50.k_b}/{f50.N_b} (p = {p_fmt(f50.p)}); "
            f"last bo_con pass at call {max(first_pass('bo_con'))}",
            f"  It catches up in pass rate but never overtakes: median {med('bo_con')} vs {med('agent')} calls",
            f"  bo_scalar reaches only {f50s.k_a}/{f50s.N_a} by call 50 (p = {p_fmt(f50s.p)} vs agent)",
            "By the plan's pre-specified rule ('...or KM curves never cross') H2 is falsified; "
            "pass-rate parity at 50 holds",
            "The slide's 'BO will beat the agent at n = 50' did not happen here; "
            "modeling the constraints separately is what makes BO competitive"])

s = slide("H3 falsified: the hints are not the edge")
image(s, "h3_ablation.png", 0.4, 1.45, width=6.2)
bullets(s, [f"agent: {k_of('agent', 'pass12')}/10 by call 12, median {med('agent')}",
            f"agent_nohints: {k_of('agent_nohints', 'pass12')}/10 by call 12, median {med('agent_nohints')}",
            f"Log-rank p = {p_fmt(logrank('agent', 'agent_nohints'))}",
            "The edge comes from the model's own prior (system prompt, knob names, "
            "and possibly etch heuristics seen in training)"], left=6.9, width=6.0, size=18)

s = slide("H4: warm start ties the agent, by inheritance")
agent_fp, warm_fp = first_pass("agent"), first_pass("bo_warm")
inherited = sum(a <= 5 for a in agent_fp)
image(s, "best_so_far.png", 0.4, 1.45, width=6.6)
bullets(s, [f"bo_warm: {k_of('bo_warm', 'pass12')}/10 by call 12, median {med('bo_warm')}",
            f"In {inherited}/10 paired runs the agent passed within its first 5 calls, "
            "so bo_warm replays the agent's passing recipe (CRN gives the same result)",
            f"Other runs: agent first pass {[a for a in agent_fp if a > 5]} vs bo_warm "
            f"{[w for a, w in zip(agent_fp, warm_fp) if a > 5]}",
            f"Log-rank bo_warm vs agent p = {p_fmt(logrank('bo_warm', 'agent'))}",
            "A fair warm-start test needs a harder spec"], left=7.2, width=5.8, size=17)

s = slide("Robustness: 20 fresh seeds per first-pass recipe")
rows = [[a, int(rob.loc[a, "runs"]), f"{rob.loc[a, 'mean_p_pass']:.3f}",
         f"{rob.loc[a, 'sd_p_pass']:.2f}", f"{rob.loc[a, 'frac_robust']:.2f}"] for a in ARMS]
table(s, ["arm", "runs", "mean P̂(pass)", "SD", "robust (P̂ ≥ 0.8)"], rows, 0.6, 1.6, 6.4, size=13)
image(s, "final_profiles.png", 0.9, 4.7, width=11.5)
bullets(s, [f"Hinted agent recipes may sit nearer the spec edge (descriptive, N = 10): mean {rob.loc['agent', 'mean_p_pass']:.3f} "
            f"vs bo_con {rob.loc['bo_con', 'mean_p_pass']:.3f}",
            f"no-hints agent {rob.loc['agent_nohints', 'mean_p_pass']:.3f}; both agent arms "
            f"{rob.loc['agent', 'frac_robust']:.0%} robust vs bo_con {rob.loc['bo_con', 'frac_robust']:.0%}",
            "10 runs per agent arm: descriptive only"], left=7.2, top=1.5, width=5.8, height=3.2, size=16)

s = slide("Failure modes and limitations")
g = use.groupby("arm")
bullets(s, [f"NaN bow/taper: random {fail.loc['random', 'failed_rate']:.1%}, bo_con "
            f"{fail.loc['bo_con', 'failed_rate']:.1%}, agent {fail.loc['agent', 'failed_rate']:.1%}; "
            f"budget gate rejected {int(fail.loc[['agent', 'agent_nohints'], 'rejected'].sum())} call (after a pass)",
            f"Agent: median {g.num_turns.median()['agent']:g} turns, list-price estimate "
            f"${g.total_cost_usd.median()['agent']:.3f}/run, ${use.total_cost_usd.sum():.2f} for all {len(use)} runs",
            "Limits: 2-D only; one spec; grid 0.06 µm vs 0.020 µm bow limit (quantized, piecewise-flat loss)",
            "  10 agent repeats per arm → lower Wilson bound 0.72 at 10/10",
            "  One simulator, one model; possible training-data familiarity with plasma-etch heuristics",
            "  Agent ran on a personal Claude Code subscription (OAuth, not an API key); no runs were cut"], size=18)

s = slide("Business impact (illustrative)")
c_agent = pr.loc["agent", "median_fp"] * WAFER_COST
c_con = pr.loc["bo_con", "median_fp"] * WAFER_COST
bullets(s, [f"Assumption: one simulator call ≈ one test-wafer learning cycle ≈ ${WAFER_COST/1e3:.0f}k (Smith, TEL)",
            f"Assumption applied to measured medians: agent {med('agent')} calls ≈ ${c_agent/1e3:.0f}k; "
            f"bo_con {med('bo_con')} calls ≈ ${c_con/1e3:.0f}k to target",
            f"Assumption-based saving: {d_med:g} cycles ≈ ${(c_con - c_agent)/1e3:.0f}k per recipe",
            f"bo_scalar median is censored > {BUDGET} → > ${(BUDGET - pr.loc['agent', 'median_fp']) * WAFER_COST/1e3:.0f}k "
            "more under the same assumption",
            "Kanarik et al. 2023: expert-first development halved cost-to-target ($105k → ~$52k); here the agent plays the expert"], size=19)
footer(s, "Every dollar figure is an assumption, not a measurement.")

s = slide("Business impact (illustrative)")
bullets(s, [f"Assumption (Kelkar, AMAT): saving 1 of 5 lab trips = 20 %; here {d_med:g} of "
            f"{med('bo_con')} cycles = {d_med / pr.loc['bo_con', 'median_fp']:.0%} fewer trips",
            f"Assumption: ~1 day of fab turn per cycle → target about {d_med:g} days sooner",
            "Assumption (Melvin, Synopsys): 1 % yield ≈ $15M; not converted from our data, "
            "but sets the scale at which faster learning matters",
            f"Agent compute: ${g.total_cost_usd.median()['agent']:.2f}/run list-price estimate "
            "(assumption: negligible next to wafer cost)",
            "Deployment idea: agent proposes first, constrained BO refines for margin"], size=19)
footer(s, "Every number on this slide is an assumption, not a measurement.")

s = slide("Conclusion and disclosures")
bullets(s, [f"Agent: {k_of('agent', 'pass50')}/10 passes, median call {med('agent')}, with and without hints",
            f"bo_con: {k_of('bo_con', 'pass12')}/30 by call 12, {k_of('bo_con', 'pass50')}/30 by call 50 "
            f"(median {med('bo_con')}); bo_scalar {k_of('bo_scalar', 'pass50')}/30; random {k_of('random', 'pass50')}/30",
            "The agent's advantage is sample efficiency, not final pass rate; its recipes may need a margin step",
            "AI use: Claude Code helped write and review the code, report and slides",
            "Claude Code also made one tiny auxiliary Haiku call per run; all recipe reasoning was Opus 5.5",
            "Agent arms used the author's Claude Code subscription via OAuth; costs are list-price estimates; "
            "the public demo replays logs and never calls Claude"], size=19)

OUT.parent.mkdir(exist_ok=True)
prs.save(OUT)
print(f"wrote {OUT} ({len(prs.slides)} slides)")
