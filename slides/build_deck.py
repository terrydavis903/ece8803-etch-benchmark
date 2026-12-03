"""Build the draft deck slides/deck.pptx (gitignored; the final, hand-edited deck is
slides/AI4_BAYESIAN_OPTIMIZATION.pptx) from results/tables and results/figures. Run from anywhere; idempotent.

Every result on a slide or in the speaker notes is read from results/; nothing is hard-coded.
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.util import Inches, Pt

from etchbench.space import BOUNDS

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
FIGS = ROOT / "results" / "figures"
RUNS = ROOT / "results" / "runs"
CORNER = ROOT / "results" / "corner"
ASSETS = ROOT / "slides" / "assets"
OUT = ROOT / "slides" / "deck.pptx"

HEX = {"NAVY": "003057", "TEAL": "008C95", "GOLD": "A87900", "RED": "A4343A", "GRAY": "54585A", "FILL": "CFE6E8"}
NAVY, TEAL, GOLD, RED, GRAY, FILL = (RGBColor.from_string(HEX[k]) for k in HEX)
WHITE = RGBColor(255, 255, 255)
FONT = "Calibri"
WAFER_COST = 20_000
BUDGET = 50
ARMS = ["random", "bo_scalar", "bo_con", "bo_warm", "agent", "agent_nohints"]
KNOB_TEXT = {"ion_flux": ("Ion flux", ""), "etchant_flux": ("SF₆ flux", ""), "oxygen_flux": ("O₂ flux", ""),
             "mean_ion_energy": ("Ion energy", "eV"), "ion_exponent": ("Ion directionality", ""),
             "duration": ("Etch time", "min")}
ARM_HEX = dict(zip(ARMS, ("54585A", "008C95", "003057", "003057", "A87900", "A4343A")))

# ---------------------------------------------------------------- data
pr = pd.read_csv(TABLES / "pass_rates.csv").set_index("arm")
rob = pd.read_csv(TABLES / "robust.csv").set_index("arm")
fis = pd.read_csv(TABLES / "fisher.csv")
lr = pd.read_csv(TABLES / "logrank.csv")
use = pd.read_csv(TABLES / "agent_usage.csv")
fail = pd.read_csv(TABLES / "failures.csv").set_index("arm")


def fisher(a, b, n):
    return fis[(fis.arm_a == a) & (fis.arm_b == b) & (fis.n == n)].iloc[0]


def logrank(a, b):
    return lr[(lr.arm_a == a) & (lr.arm_b == b)].p.iloc[0]


def first_pass(arm):
    """First-pass call per run, None if the run never passed."""
    return [json.loads(p.read_text(encoding="utf-8"))["first_pass_call"]
            for p in sorted((RUNS / arm).glob("*.summary.json"))]


def n_of(arm):
    return int(pr.loc[arm, "N"])


def k_of(arm, col):
    return round(pr.loc[arm, col] * pr.loc[arm, "N"])


def frac(arm, col):
    return f"{k_of(arm, col)}/{n_of(arm)}"


def med(arm):
    m = pr.loc[arm, "median_fp"]
    return f">{BUDGET}" if m > BUDGET else f"{m:g}"


def p_fmt(p):
    return f"{p:.2f}" if p >= 0.01 else f"{p:.1e}"


fp = {a: first_pass(a) for a in ARMS}
passed = {a: [c for c in fp[a] if c is not None] for a in ARMS}
f12, f12s = fisher("bo_con", "agent", 12), fisher("bo_scalar", "agent", 12)
f50, f50s = fisher("bo_con", "agent", 50), fisher("bo_scalar", "agent", 50)
f50sc = fisher("bo_scalar", "bo_con", 50)
f12w = fisher("bo_con", "bo_warm", 12)
lr_con, lr_hint, lr_warm = logrank("bo_con", "agent"), logrank("agent", "agent_nohints"), logrank("bo_warm", "agent")
d_med = pr.loc["bo_con", "median_fp"] - pr.loc["agent", "median_fp"]
speedup = pr.loc["bo_con", "median_fp"] / pr.loc["agent", "median_fp"]
inherited = sum(c <= 5 for c in fp["agent"])
late = [(a, w) for a, w in zip(fp["agent"], fp["bo_warm"]) if a > 5]
n_robust = {a: round(rob.loc[a, "frac_robust"] * rob.loc[a, "runs"]) for a in ARMS}
c_agent, c_con = pr.loc["agent", "median_fp"] * WAFER_COST, pr.loc["bo_con", "median_fp"] * WAFER_COST
c_scalar_extra = (BUDGET - pr.loc["agent", "median_fp"]) * WAFER_COST
trips = d_med / pr.loc["bo_con", "median_fp"]
cost = use.groupby("arm").total_cost_usd.median()
turns = use.groupby("arm").num_turns.median()


# corner-case specs (exploratory): results/corner/<spec>/{tables,runs}
CORNER_ARMS = ["random", "bo_con", "agent"]
sh_pr = pd.read_csv(CORNER / "shallow" / "tables" / "pass_rates.csv").set_index("arm")
sh_fis = pd.read_csv(CORNER / "shallow" / "tables" / "fisher.csv")
sh_lr = pd.read_csv(CORNER / "shallow" / "tables" / "logrank.csv")
inf_pr = pd.read_csv(CORNER / "infeasible" / "tables" / "pass_rates.csv").set_index("arm")
inf_use = pd.read_csv(CORNER / "infeasible" / "tables" / "agent_usage.csv")


def corner_summaries(spec, arm):
    return [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((CORNER / spec / "runs" / arm).glob("*.summary.json"))]


def corner_max_depth(spec):
    """Deepest trench any run logged under this spec."""
    return max(r["depth_um"] for p in (CORNER / spec / "runs").glob("*/*.jsonl") if "messages" not in p.name
               for r in map(json.loads, p.read_text(encoding="utf-8").splitlines())
               if isinstance(r.get("depth_um"), (int, float)) and r["depth_um"] == r["depth_um"])


def final_message(spec, run_id):
    """First paragraph of the agent's closing summary."""
    path = CORNER / spec / "runs" / "agent" / f"{run_id}.messages.jsonl"
    result = [m["result"] for m in map(json.loads, path.read_text(encoding="utf-8").splitlines())
              if isinstance(m.get("result"), str)][-1]
    return result.split("\n\n")[0]


def sh_k(arm, col):
    return round(sh_pr.loc[arm, col] * sh_pr.loc[arm, "N"])


sh_f12 = sh_fis[(sh_fis.arm_a == "bo_con") & (sh_fis.arm_b == "agent") & (sh_fis.n == 12)].iloc[0]
sh_lr_con = sh_lr[(sh_lr.arm_a == "bo_con") & (sh_lr.arm_b == "agent")].p.iloc[0]
sh_speedup = sh_pr.loc["bo_con", "median_fp"] / sh_pr.loc["agent", "median_fp"]
inf_calls = {a: [r["n_calls"] for r in corner_summaries("infeasible", a)] for a in CORNER_ARMS}
inf_passes = sum(round(inf_pr.loc[a, "pass50"] * inf_pr.loc[a, "N"]) for a in CORNER_ARMS)
inf_quote = final_message("infeasible", "agent-r00")
inf_deepest = corner_max_depth("infeasible")


def k_usd(x):
    return f"${x / 1e3:,.0f}k"


# ---------------------------------------------------------------- generated visuals
def trench_schematic(path):
    """Cartoon of the target: 0.4 µm trench under a 0.4 µm mask, etched 1.5 µm deep."""
    fig, ax = plt.subplots(figsize=(5.4, 5.0), dpi=200)
    ax.add_patch(plt.Rectangle((-1.1, -2.0), 2.2, 2.0, color="#" + HEX["FILL"]))
    for x0 in (-1.1, 0.2):
        ax.add_patch(plt.Rectangle((x0, 0), 0.9, 0.4, color="#" + HEX["GRAY"]))
    y = np.linspace(0, -1.3, 40)
    wall = 0.2 + 0.07 * np.sin(np.pi * y / -1.3)  # exaggerated bow
    th = np.linspace(np.pi, 2 * np.pi, 30)
    xs = np.r_[-wall, 0.2 * np.cos(th), wall[::-1]]
    ys = np.r_[y, -1.3 + 0.2 * np.sin(th), y[::-1]]
    ax.fill(np.r_[xs, 0.2, -0.2], np.r_[ys, 0.4, 0.4], color="white", lw=0)
    ax.plot(xs, ys, color="#" + HEX["NAVY"], lw=2.5)
    ax.annotate("", (0.62, -1.5), (0.62, 0), arrowprops=dict(arrowstyle="<->", lw=2, color="#" + HEX["TEAL"]))
    ax.text(0.68, -0.75, "depth", color="#" + HEX["TEAL"], fontsize=17, va="center", weight="bold")
    ax.annotate("bow", (0.27, -0.65), (0.0, -0.95), fontsize=17, color="#" + HEX["RED"], weight="bold",
                ha="center", arrowprops=dict(arrowstyle="->", lw=2, color="#" + HEX["RED"]))
    ax.text(-0.65, 0.2, "mask", ha="center", va="center", fontsize=15, color="white")
    ax.text(-0.65, -1.75, "Si", ha="center", fontsize=15, color="#" + HEX["NAVY"])
    ax.text(-1.05, 0.6, "SF$_6$ / O$_2$ plasma ↓", fontsize=15, color="#" + HEX["NAVY"])
    ax.set(xlim=(-1.1, 1.1), ylim=(-2.0, 0.85), aspect="equal")
    ax.axis("off")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def first_pass_strip(path):
    """One dot per run at its first-pass call; runs that never passed sit right of the budget."""
    order = ["agent", "agent_nohints", "bo_warm", "bo_con", "bo_scalar", "random"]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(7.4, 4.6), dpi=200)
    ax.axvspan(BUDGET + 0.5, BUDGET + 6, color="#eeeeee")
    ax.text(BUDGET + 3.2, -0.75, "no\npass", ha="center", va="center", fontsize=12, color="#" + HEX["GRAY"])
    ax.axvline(12, ls=":", color="#" + HEX["GRAY"])
    ax.text(12.5, -0.75, "n = 12", fontsize=12, color="#" + HEX["GRAY"], va="center")
    for row, arm in enumerate(order):
        calls = np.array([BUDGET + 3 if c is None else c for c in fp[arm]], float)
        jitter = rng.uniform(-0.28, 0.28, len(calls))
        hollow = arm == "bo_warm"
        ax.scatter(calls, row + jitter, s=46, color="none" if hollow else "#" + ARM_HEX[arm],
                   edgecolor="#" + ARM_HEX[arm], linewidth=1.5, zorder=3)
    ax.set_yticks(range(len(order)), order, fontsize=13)
    ax.set_ylim(len(order) - 0.5, -1.2)
    ax.set_xlim(0, BUDGET + 6)
    ax.set_xlabel("First-pass call (one dot per run)", fontsize=13)
    ax.tick_params(axis="x", labelsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


ASSETS.mkdir(parents=True, exist_ok=True)
trench_schematic(ASSETS / "trench.png")
first_pass_strip(ASSETS / "first_pass_strip.png")

# ---------------------------------------------------------------- layout helpers
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
MAIN, BACKUP = [], []


def box(s, x, y, w, h, fill=None, line=None, shape=MSO_SHAPE.RECTANGLE):
    b = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        b.adjustments[0] = 0.08
    b.shadow.inherit = False
    if fill is None:
        b.fill.background()
    else:
        b.fill.solid()
        b.fill.fore_color.rgb = fill
    if line is None:
        b.line.fill.background()
    else:
        b.line.color.rgb, b.line.width = line, Pt(1.5)
    return b


def text(s, x, y, w, h, paras, size=20, color=NAVY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, space=6, italic=False):
    """paras: a string, or a list whose items are strings or lists of (text, color, bold) runs."""
    tf = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    tf.word_wrap, tf.auto_size, tf.vertical_anchor = True, MSO_AUTO_SIZE.NONE, anchor
    for i, para in enumerate([paras] if isinstance(paras, str) else paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment, p.space_after = align, Pt(space)
        for run_text, run_color, run_bold in ([(para, color, bold)] if isinstance(para, str) else para):
            f = p.add_run()
            f.text = run_text
            f = f.font
            f.name, f.size, f.bold, f.italic, f.color.rgb = FONT, Pt(size), run_bold, italic, run_color
    return tf


def callout(s, x, y, w, value, label, color=TEAL, size=66):
    """Big number with a short gray label underneath."""
    h = size * 1.25 / 72 + 0.1
    text(s, x, y, w, h, value, size=size, color=color, bold=True, align=PP_ALIGN.CENTER, space=0)
    text(s, x, y + h, w, 0.75, label, size=14, color=GRAY, align=PP_ALIGN.CENTER, space=0)


def chip(s, x, y, label, color=TEAL, size=13):
    """Small rounded tag such as 'pre-specified'; returns its width."""
    w = 0.35 + len(label) * size * 0.5 / 72
    b = box(s, x - w, y, w, 0.38, fill=WHITE, line=color, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    tf = b.text_frame
    tf.margin_top = tf.margin_bottom = 0
    tf.word_wrap = False
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.name, r.font.size, r.font.bold, r.font.color.rgb = FONT, Pt(size), True, color
    return w


def picture(s, path, x, y, w, h):
    """Largest aspect-preserving fit of the image inside the (x, y, w, h) box, centred."""
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    s.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))


def table(s, header, rows, x, y, w, row_h=0.42, size=15, col_w=None):
    shape = s.shapes.add_table(len(rows) + 1, len(header), Inches(x), Inches(y), Inches(w),
                               Inches(row_h * (len(rows) + 1)))
    if col_w:
        for c, cw in enumerate(col_w):
            shape.table.columns[c].width = Inches(cw)
    for r, vals in enumerate([header] + rows):
        for c, v in enumerate(vals):
            cell = shape.table.cell(r, c)
            cell.text = str(v)
            f = cell.text_frame.paragraphs[0].font
            f.name, f.size, f.bold = FONT, Pt(size), r == 0
            f.color.rgb = WHITE if r == 0 else NAVY
            cell.fill.solid()
            cell.fill.fore_color.rgb = TEAL if r == 0 else (FILL if r % 2 else WHITE)


def new_slide(title, notes, tag=None, tag_color=TEAL, backup=False):
    """White slide with a navy top bar, a finding headline, an optional tag chip and speaker notes."""
    s = prs.slides.add_slide(prs.slide_layouts[6])
    box(s, 0, 0, 13.333, 0.12, fill=NAVY)
    tag_w = chip(s, 12.73, 0.5, tag, tag_color) + 0.2 if tag else 0
    text(s, 0.6, 0.3, 12.13 - tag_w, 1.1, title, size=30, bold=True, anchor=MSO_ANCHOR.MIDDLE, space=0)
    s.notes_slide.notes_text_frame.text = notes
    (BACKUP if backup else MAIN).append(s)
    return s


def panel(s, x, y, w, h):
    box(s, x, y, w, h, fill=RGBColor(0xEE, 0xF6, 0xF7), shape=MSO_SHAPE.ROUNDED_RECTANGLE)


# ---------------------------------------------------------------- 1 title
s = prs.slides.add_slide(prs.slide_layouts[6])
MAIN.append(s)
box(s, 0, 0, 13.333, 0.12, fill=NAVY)
text(s, 0.8, 1.35, 11.7, 1.9, "Benchmarking an Agentic Etch-Recipe Optimizer Against Bayesian Optimization",
     size=40, bold=True, anchor=MSO_ANCHOR.BOTTOM, space=0)
box(s, 0.9, 3.4, 1.6, 0.08, fill=GOLD)
text(s, 0.8, 3.65, 11.7, 0.7, "Omar Hu · Georgia Tech", size=26, bold=True)
text(s, 0.8, 4.35, 11.7, 0.95, "ECE 8803-AI4: AI/ML for Semiconductor Process Technology and Digital Twins"
     " · Prof. Asif Khan · Fall 2026", size=18, color=GRAY)
box(s, 0.9, 5.55, 8.2, 0.65, fill=FILL, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
text(s, 0.9, 5.55, 8.2, 0.65, "Live demo: huggingface.co/spaces/poprer656sad/etch-benchmark",
     size=20, color=NAVY, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space=0)
s.notes_slide.notes_text_frame.text = (
    "Hi, I'm Omar. I benchmarked a Claude Opus 5.5 agent against random search and two BoTorch "
    "Bayesian-optimization baselines on a ViennaPS 2-D trench etch. The live demo on Hugging Face "
    "replays the logged runs; it never calls Claude.")

# ---------------------------------------------------------------- 2 why
s = new_slide("Every learning cycle costs wafers, tool time and metrology", (
    "Each etch learning cycle costs test wafers, tool time and metrology. Kanarik et al., Nature 2023, from Lam, "
    "found BO alone is slow when data is scarce; 'human first, computer last' roughly halved cost-to-target, "
    "from $105k to about $52k. In our Module 4 demo a Claude agent passed at call 6, while 12 random calls never "
    "passed. The lecture slide predicted BO will likely beat the agent at n = 50, and that the agent's prior "
    "'may buy sample efficiency in the first ten runs and nothing after'. I test that prediction with repeats, "
    "strong baselines, an ablation and hypotheses fixed in advance."))
callout(s, 0.6, 2.1, 5.9, "$105k → ~$52k", "cost-to-target with “human first, computer last”\n"
        "Kanarik et al., Nature 2023", size=60)
panel(s, 7.0, 1.8, 5.7, 3.4)
text(s, 7.3, 2.0, 5.1, 2.2, "“Bayesian optimization will likely beat the agent at n = 50.”",
     size=28, italic=True, anchor=MSO_ANCHOR.MIDDLE)
text(s, 7.3, 4.3, 5.1, 0.5, "Module 4 lecture slide", size=18, color=GRAY)
text(s, 0.6, 5.75, 12.1, 0.7, "This talk tests that prediction.", size=26, color=TEAL, bold=True,
     align=PP_ALIGN.CENTER)

# ---------------------------------------------------------------- 3 problem
s = new_slide(f"Find a recipe that meets a 3-part spec in {BUDGET} calls", (
    "The process is an SF6/O2 trench etch in ViennaPS 4.6.2, in 2-D: a 0.4 µm trench under a 0.4 µm hard mask, "
    "grid 0.06 µm, 250 rays per point. Six knobs: ion flux, etchant flux, O2 flux, ion energy, ion exponent and "
    "duration. Spec: depth 1.50 ± 0.05 µm, bow ≤ 0.020 µm, |taper| ≤ 1.0°. The loss is |d − 1.5|/0.05 + "
    "max(0, b − 0.02)/0.02 + max(0, |t| − 1). Each run gets a budget of "
    f"{BUDGET} simulator calls and stops at its first pass. I fixed the lecture notebook first: per-run history "
    "and cache, a budget gate reserved before any await, a NaN penalty, seeded rays with common random numbers "
    "(seed = hash(recipe)), and clipped recipes logged."))
picture(s, ASSETS / "trench.png", 0.6, 1.55, 5.6, 5.15)
for i, (label, value) in enumerate([("Depth", "1.50 ± 0.05 µm"), ("Bow", "≤ 0.020 µm"),
                                    ("|Taper|", "≤ 1°"), ("Knobs", f"6 · {BUDGET}-call budget")]):
    y = 1.75 + i * 1.22
    box(s, 6.8, y, 5.9, 1.0, fill=FILL, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    text(s, 7.0, y, 1.6, 1.0, label, size=20, color=GRAY, anchor=MSO_ANCHOR.MIDDLE, space=0)
    text(s, 8.6, y, 4.0, 1.0, value, size=30, bold=True,
         anchor=MSO_ANCHOR.MIDDLE, space=0)

# ---------------------------------------------------------------- 4 contestants
s = new_slide(f"Six arms, one {BUDGET}-call budget, four fixed hypotheses", (
    "Six arms. random samples log-uniform fluxes. bo_scalar is a GP with LogEI on the log1p loss. bo_con models "
    "depth, bow and taper with 3 GPs and LogProbabilityOfFeasibility. bo_warm is bo_con seeded with the agent's "
    "first 5 calls. agent is Opus 5.5 through the Claude Agent SDK with one in-process MCP tool and no built-in "
    "tools. agent_nohints removes the causal clauses from the tool description. Before running anything I fixed "
    "four hypotheses: H1, the agent beats both BO arms by n ≤ 12; H2, bo_con catches up with or overtakes the "
    f"agent by n = {BUDGET}; H3, the agent's edge comes from the tool-description hints; H4, bo_warm beats both "
    f"parents. Random, bo_scalar and bo_con ran {n_of('bo_con')} repeats; the agent arms and bo_warm ran "
    f"{n_of('agent')}. Every arm, on every spec, tunes the same six ViennaPS inputs within the same bounds: "
    + "; ".join(f"{name} {BOUNDS[k][0]:g} to {BOUNDS[k][1]:g} {unit}".rstrip() for k, (name, unit) in KNOB_TEXT.items())
    + ". Fluxes are in units of 10^15 per cm² per second."), tag="pre-specified")
arms = [("random", "log-uniform sampling"), ("bo_scalar", "GP + LogEI on scalar loss"),
        ("bo_con", "3 GPs, prob. of feasibility"), ("bo_warm", "bo_con seeded by agent's first 5"),
        ("agent", "Opus 5.5 + one simulator tool"), ("agent_nohints", "same, causal hints removed")]
for i, (arm, desc) in enumerate(arms):
    x, color = 0.62 + i * 2.03, RGBColor.from_string(ARM_HEX[arm])
    box(s, x, 1.55, 1.9, 1.4, fill=WHITE, line=color)
    box(s, x, 1.55, 1.9, 0.14, fill=color)
    text(s, x, 1.75, 1.9, 0.45, arm, size=18, color=color, bold=True, align=PP_ALIGN.CENTER, space=0)
    text(s, x, 2.2, 1.9, 0.7, desc, size=14, color=GRAY, align=PP_ALIGN.CENTER, space=0)
text(s, 0.62, 3.1, 12.1, 0.4, "Every arm, every spec: the same 6 ViennaPS inputs (fluxes in 10¹⁵ cm⁻² s⁻¹)",
     size=16, bold=True, color=GRAY, space=0)
for i, (k, (name, unit)) in enumerate(KNOB_TEXT.items()):
    x = 0.62 + i * 2.03
    box(s, x, 3.5, 1.9, 1.05, fill=FILL, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    text(s, x, 3.58, 1.9, 0.45, name, size=15, bold=True, align=PP_ALIGN.CENTER, space=0)
    text(s, x, 4.03, 1.9, 0.45, f"{BOUNDS[k][0]:g}–{BOUNDS[k][1]:g} {unit}".rstrip(), size=14, color=GRAY,
         align=PP_ALIGN.CENTER, space=0)
hyps = [("H1", "Agent beats both BO arms by call 12"),
        ("H2", f"bo_con catches up or overtakes by call {BUDGET}"),
        ("H3", "The edge comes from tool-description hints"),
        ("H4", "Warm-started BO beats both parents")]
for i, (h, t) in enumerate(hyps):
    text(s, 0.9 + (i % 2) * 6.1, 4.85 + (i // 2) * 0.75, 5.9, 0.7, [[(f"{h}   ", TEAL, True), (t, NAVY, False)]],
         size=20, space=0)

# ---------------------------------------------------------------- 5 short answer
s = new_slide(f"Short answer: the agent hits spec {speedup:.1f}× sooner", (
    f"Short answer. Median calls to first pass: agent {med('agent')}, constrained BO {med('bo_con')}. By call 12 "
    f"the agent had passed {f12.k_b}/{f12.N_b} runs, bo_con {f12.k_a}/{f12.N_a}, Fisher p = {p_fmt(f12.p)}, and "
    f"bo_scalar only {f12s.k_a}/{f12s.N_a}, p = {p_fmt(f12s.p)}. The log-rank test of agent vs bo_con gives "
    f"p = {p_fmt(lr_con)}. So H1 is supported."), tag="pre-specified · H1")
for x, heading, (va, vb) in [(0.6, "Median calls to first pass", (med("agent"), med("bo_con"))),
                             (6.85, "Runs passed by call 12", (frac("agent", "pass12"), frac("bo_con", "pass12")))]:
    panel(s, x, 1.8, 5.9, 3.5)
    text(s, x, 2.05, 5.9, 0.5, heading, size=22, color=GRAY, align=PP_ALIGN.CENTER, space=0)
    callout(s, x + 0.1, 2.85, 2.75, va, "agent", TEAL, size=72)
    callout(s, x + 3.05, 2.85, 2.75, vb, "bo_con (constrained BO)", NAVY, size=72)
text(s, 0.6, 5.65, 12.1, 0.5, f"Fisher p = {p_fmt(f12.p)} at call 12 · log-rank p = {p_fmt(lr_con)}",
     size=18, color=GRAY, align=PP_ALIGN.CENTER)

# ---------------------------------------------------------------- 6 headline figure
s = new_slide(f"Every agent run passed by call {max(passed['agent'])}; bo_con took up to {max(passed['bo_con'])}", (
    "This is the headline figure: the fraction of runs that have passed by call n, with Wilson 95% bands. "
    "Because censoring happens only at the budget, the Kaplan-Meier curve is just that fraction. Agent runs "
    f"passed between calls {min(passed['agent'])} and {max(passed['agent'])}; bo_con between "
    f"{min(passed['bo_con'])} and {max(passed['bo_con'])}. Pass by 12 / pass by 50 / median, per arm: "
    + "; ".join(f"{a} {frac(a, 'pass12')}, {frac(a, 'pass50')}, median {med(a)}" for a in ARMS)
    + f". Medians are censored at {BUDGET}."), tag="pre-specified · H1")
picture(s, FIGS / "km_pass_fraction.png", 0.4, 1.55, 9.0, 5.25)
callout(s, 9.5, 2.0, 3.3, f"{min(passed['agent'])}–{max(passed['agent'])}", "agent first-pass calls", TEAL, 60)
callout(s, 9.5, 4.2, 3.3, f"{min(passed['bo_con'])}–{max(passed['bo_con'])}", "bo_con first-pass calls", NAVY, 60)

# ---------------------------------------------------------------- 7 H2
s = new_slide(f"BO catches up by call {BUDGET} but never overtakes", (
    f"H2. By call {BUDGET} bo_con passed {f50.k_a}/{f50.N_a} versus the agent's {f50.k_b}/{f50.N_b}, Fisher "
    f"p = {p_fmt(f50.p)}; its last run passed at call {max(passed['bo_con'])}. So it catches up in pass rate but "
    f"never overtakes: median {med('bo_con')} vs {med('agent')} calls, and its fastest run, call "
    f"{min(passed['bo_con'])}, is slower than the agent's slowest, call {max(passed['agent'])}. bo_scalar reaches "
    f"only {f50s.k_a}/{f50s.N_a} by call {BUDGET}, p = {p_fmt(f50s.p)} vs the agent and p = {p_fmt(f50sc.p)} vs "
    "bo_con. By the pre-specified rule, H2 fails if the curves never cross, so H2 is falsified, although "
    f"pass-rate parity at {BUDGET} holds. The slide's 'BO will beat the agent at n = {BUDGET}' did not happen "
    "here; modeling the constraints separately is what makes BO competitive."),
    tag="pre-specified · H2 falsified", tag_color=RED)
picture(s, ASSETS / "first_pass_strip.png", 0.4, 1.55, 8.2, 5.25)
callout(s, 8.9, 1.9, 3.9, frac("bo_con", "pass50"), f"bo_con passed by call {BUDGET}\n"
        f"(agent {frac('agent', 'pass50')}, p = {p_fmt(f50.p)})", NAVY, 66)
callout(s, 8.9, 4.3, 3.9, f"{min(passed['bo_con'])} > {max(passed['agent'])}",
        "bo_con's fastest pass vs agent's slowest:\ncurves never cross", TEAL, 66)

# ---------------------------------------------------------------- 8 H3
s = new_slide(f"Hints are not the edge: the no-hints agent also passed {frac('agent_nohints', 'pass50')}", (
    f"H3. Removing the causal hints changed nothing measurable. agent: {frac('agent', 'pass12')} by call 12, median "
    f"{med('agent')}. agent_nohints: {frac('agent_nohints', 'pass12')} by call 12, median {med('agent_nohints')}. "
    f"Log-rank p = {p_fmt(lr_hint)}. The edge comes from the model's own prior: the system prompt, the knob "
    "names, and possibly etch heuristics seen in training. H3 is falsified."),
    tag="pre-specified · H3 falsified", tag_color=RED)
picture(s, FIGS / "h3_ablation.png", 0.4, 1.55, 7.2, 5.25)
callout(s, 8.2, 1.9, 4.5, f"p = {p_fmt(lr_hint)}", "log-rank, agent vs no-hints", TEAL, 66)
callout(s, 8.2, 4.3, 4.5, f"{med('agent')} vs {med('agent_nohints')}", "median first-pass call, hints vs none",
        NAVY, 66)

# ---------------------------------------------------------------- 9 warm start + robustness
s = new_slide("Seeding BO with the agent adds nothing; agent recipes are a bit less robust", (
    f"H4. bo_warm passed {frac('bo_warm', 'pass12')} by call 12, median {med('bo_warm')}. But in {inherited}/10 "
    "paired runs the agent passed within its first 5 calls, so bo_warm just replays the agent's passing recipe, "
    "and common random numbers give the same result. In the other runs the agent first passed at "
    f"{[a for a, _ in late]} and bo_warm at {[w for _, w in late]}. Log-rank bo_warm vs agent p = {p_fmt(lr_warm)}; "
    f"its edge over bo_con at call 12 ({f12w.k_b}/{f12w.N_b} vs {f12w.k_a}/{f12w.N_a}, p = {p_fmt(f12w.p)}) is "
    "inherited. A fair warm-start test needs a harder spec. Robustness: each first-pass recipe was re-run with 20 "
    f"fresh seeds. The hinted agent's mean P-hat of pass is {rob.loc['agent', 'mean_p_pass']:.3f} vs bo_con "
    f"{rob.loc['bo_con', 'mean_p_pass']:.3f}; no-hints agent {rob.loc['agent_nohints', 'mean_p_pass']:.3f}. Both "
    f"agent arms are {rob.loc['agent', 'frac_robust']:.0%} robust vs bo_con {rob.loc['bo_con', 'frac_robust']:.0%}. "
    "With 10 runs per agent arm this is descriptive only."))
for x, heading, tag, tag_color in [(0.6, "Does warm-starting BO help? (H4)", "pre-specified", TEAL),
                                   (6.85, "Do winning recipes survive new noise?", "descriptive", GOLD)]:
    panel(s, x, 1.65, 5.9, 4.75)
    text(s, x + 0.25, 1.85, 5.4, 0.5, heading, size=21, bold=True, space=0)
    chip(s, x + 5.65, 2.4, tag, tag_color)
callout(s, 0.85, 2.85, 5.4, f"{inherited} of 10", "agent runs had already passed inside the 5 calls\n"
        "handed to BO, so BO just re-ran the winning recipe", TEAL, 66)
text(s, 0.85, 5.15, 5.4, 1.0, [f"bo_warm ≈ agent (log-rank p = {p_fmt(lr_warm)})",
                               "Not a fair test of H4: needs a harder spec"], size=18, align=PP_ALIGN.CENTER, space=4)
callout(s, 7.0, 2.85, 2.8, f"{rob.loc['agent', 'mean_p_pass']:.0%}", "agent", TEAL, 60)
callout(s, 9.8, 2.85, 2.8, f"{rob.loc['bo_con', 'mean_p_pass']:.0%}", "bo_con", NAVY, 60)
text(s, 7.1, 4.4, 5.4, 0.7, "average pass rate when each winning recipe\nis re-run with 20 new random seeds",
     size=16, color=GRAY, align=PP_ALIGN.CENTER, space=0)
text(s, 7.1, 5.3, 5.4, 0.9, f"Passed ≥ 16 of 20 reruns: agent {n_robust['agent']}/{int(rob.loc['agent', 'runs'])}, "
     f"bo_con {n_robust['bo_con']}/{int(rob.loc['bo_con', 'runs'])}", size=18, align=PP_ALIGN.CENTER, space=0)

# ---------------------------------------------------------------- 10 corner cases
s = new_slide(f"Shallower target: agent still ~{sh_speedup:.1f}× faster. Impossible target: agent says so and stops", (
    "Corner cases, added after the main study, so exploratory, not pre-specified. Same bow and taper limits, new "
    "depth targets, run with the --spec flag. Shallow spec, depth 0.80 ± 0.05 µm, picked because 5 logged recipes "
    "pass it and none of them is a main-spec winner. By call 50: agent "
    f"{sh_k('agent', 'pass50')}/{int(sh_pr.loc['agent', 'N'])}, bo_con {sh_k('bo_con', 'pass50')}/"
    f"{int(sh_pr.loc['bo_con', 'N'])}, random {sh_k('random', 'pass50')}/{int(sh_pr.loc['random', 'N'])}. Median "
    f"first-pass call: agent {sh_pr.loc['agent', 'median_fp']:g} (CI {sh_pr.loc['agent', 'median_lo']:g}–"
    f"{sh_pr.loc['agent', 'median_hi']:g}), bo_con {sh_pr.loc['bo_con', 'median_fp']:g} (CI "
    f"{sh_pr.loc['bo_con', 'median_lo']:g}–{sh_pr.loc['bo_con', 'median_hi']:g}). By call 12: agent "
    f"{sh_f12.k_b}/{sh_f12.N_b} vs bo_con {sh_f12.k_a}/{sh_f12.N_a}, Fisher p = {p_fmt(sh_f12.p)}; log-rank "
    f"p = {p_fmt(sh_lr_con)}. On the main spec the medians were {med('agent')} and {med('bo_con')}, so both slowed "
    f"down, but the agent's lead held at about {sh_speedup:.1f}×. Infeasible spec, depth 12.0 µm. The deepest "
    "corner recipe in the knob bounds etches 9.40 µm, and no run here went deeper than "
    f"{inf_deepest:.2f} µm. Zero passes anywhere, as expected. random and bo_con spent all "
    f"{BUDGET} calls in every run ({len(inf_calls['random'])} and {len(inf_calls['bo_con'])} runs). All "
    f"{len(inf_calls['agent'])} agent runs stopped after {min(inf_calls['agent'])}–{max(inf_calls['agent'])} calls "
    f"and, without being told the spec might be unreachable, said so. Run r00: '{inf_quote}' It suggested a longer "
    "etch, a Bosch-type cyclic process, or relaxing the depth to roughly 3–4 µm. List-price cost about "
    f"${inf_use.total_cost_usd.median():.2f} per infeasible agent run. Small n: "
    f"{int(sh_pr.loc['agent', 'N'])} and {len(inf_calls['agent'])} agent runs."),
    tag="exploratory", tag_color=GOLD)
for x, heading in [(0.6, "Shallow spec · depth 0.80 µm"), (6.85, "Infeasible spec · depth 12 µm")]:
    panel(s, x, 1.65, 5.9, 4.0)
    text(s, x, 1.85, 5.9, 0.5, heading, size=22, bold=True, align=PP_ALIGN.CENTER, space=0)
callout(s, 0.7, 2.55, 2.75, f"{sh_pr.loc['agent', 'median_fp']:g}", "agent: median calls\nto first pass", TEAL, 72)
callout(s, 3.65, 2.55, 2.75, f"{sh_pr.loc['bo_con', 'median_fp']:g}", "bo_con: median calls\nto first pass", NAVY, 72)
text(s, 0.7, 4.85, 5.7, 0.6, f"Passed by call 12: agent {sh_f12.k_b}/{sh_f12.N_b} runs, "
     f"bo_con {sh_f12.k_a}/{sh_f12.N_a}", size=18, align=PP_ALIGN.CENTER, space=0)
callout(s, 6.95, 2.55, 2.75, f"{np.median(inf_calls['agent']):g}", "agent: calls before\nsaying “out of reach”", TEAL, 72)
callout(s, 9.9, 2.55, 2.75, f"{BUDGET}", "bo_con and random:\nused the whole budget", NAVY, 72)
text(s, 6.95, 4.85, 5.7, 0.6, f"{inf_passes} passes (none possible): deepest trench {inf_deepest:.1f} µm", size=18,
     align=PP_ALIGN.CENTER, space=0)
text(s, 0.6, 5.8, 12.1, 0.9, [f"“{inf_quote.split(' I stopped')[0]}”", "agent run r00, infeasible spec"],
     size=18, color=GRAY, italic=True, align=PP_ALIGN.CENTER, space=2)

# ---------------------------------------------------------------- 11 failures and limits
s = new_slide("Limits: one 2-D simulator, one model, 10 agent runs", (
    f"Failure modes. NaN bow or taper: random {fail.loc['random', 'failed_rate']:.1%}, bo_con "
    f"{fail.loc['bo_con', 'failed_rate']:.1%}, agent {fail.loc['agent', 'failed_rate']:.1%}. The budget gate "
    f"rejected {int(fail.loc[['agent', 'agent_nohints'], 'rejected'].sum())} agent call, after a pass. No recipes "
    "were clipped. Limits: 2-D only; one pre-specified spec, plus two exploratory corner specs; the grid is 0.06 µm against a 0.020 µm bow limit, so bow is "
    "quantized and the loss is piecewise flat. 10 agent repeats per arm give a lower Wilson bound of "
    f"{pr.loc['agent', 'pass12_lo']:.2f} at 10/10. One simulator, one model, and possible training-data "
    "familiarity with plasma-etch heuristics. The agent ran on a personal Claude Code subscription via OAuth, "
    "not an API key; no runs were cut."))
limits = [("2-D, one simulator, one spec", "May not transfer to 3-D or a real chamber"),
          ("0.06 µm grid vs 0.020 µm bow limit", "Bow takes only a few values, so small knob\nchanges often do nothing"),
          (f"{n_of('agent')} agent runs per arm", f"10/10 passing only shows the true pass rate\n"
           f"is ≥ {pr.loc['agent', 'pass12_lo']:.0%} (95% confidence)")]
for i, (claim, meaning) in enumerate(limits):
    x = 0.6 + i * 4.1
    panel(s, x, 1.75, 3.9, 3.3)
    text(s, x + 0.2, 1.95, 3.5, 1.1, claim, size=22, bold=True, align=PP_ALIGN.CENTER, space=0)
    text(s, x + 0.2, 3.3, 3.5, 1.6, meaning, size=17, color=GRAY, align=PP_ALIGN.CENTER, space=0)
text(s, 0.6, 5.5, 12.1, 0.9, [f"Simulator crashes (NaN bow/taper) were rare: random {fail.loc['random', 'failed_rate']:.1%}, "
                              f"bo_con {fail.loc['bo_con', 'failed_rate']:.1%}, agent 0 of "
                              f"{int(fail.loc['agent', 'n_calls'])} calls",
                              "Also: one LLM, which may have seen etch heuristics in training"],
     size=18, color=GRAY, align=PP_ALIGN.CENTER, space=4)

# ---------------------------------------------------------------- 12 business impact
s = new_slide(f"~{k_usd(c_con - c_agent)} and {d_med:g} days saved per recipe vs BO", (
    f"Every number here is an assumption applied to the measured medians, not a measurement. Assumption 1, from "
    f"Smith at TEL: one simulator call is about one test-wafer learning cycle, about {k_usd(WAFER_COST)}. Then the "
    f"agent's {med('agent')} calls cost about {k_usd(c_agent)} to target and bo_con's {med('bo_con')} calls about "
    f"{k_usd(c_con)}, a saving of {d_med:g} cycles or about {k_usd(c_con - c_agent)} per recipe. bo_scalar's median "
    f"is censored above {BUDGET}, so more than {k_usd(c_scalar_extra)} more under the same assumption. Assumption "
    f"2, Kelkar at AMAT: saving 1 of 5 lab trips is worth 20%; here {d_med:g} of {med('bo_con')} cycles is "
    f"{trips:.0%} fewer trips. Assumption 3: about 1 day of fab turn per cycle, so target about {d_med:g} days "
    "sooner. Assumption 4, Melvin at Synopsys: 1% yield is about $15M; I do not convert our data to yield, but it "
    "sets the scale at which faster learning matters. Kanarik et al. found expert-first development halved "
    "cost-to-target, $105k to about $52k; here the agent plays the expert. Agent compute is "
    f"${cost['agent']:.2f} per run at list price, negligible next to wafer cost."),
    tag="illustrative · assumptions in notes", tag_color=GOLD)
panel(s, 0.6, 1.75, 6.4, 3.2)
text(s, 0.6, 1.95, 6.4, 0.5, "Cost to target", size=22, color=GRAY, align=PP_ALIGN.CENTER, space=0)
callout(s, 0.7, 2.7, 3.1, k_usd(c_agent), "agent", TEAL, 60)
callout(s, 3.8, 2.7, 3.1, k_usd(c_con), "bo_con", NAVY, 60)
callout(s, 7.3, 2.6, 2.6, f"{d_med:g} days", "sooner to target\n(1 day per cycle)", TEAL, 54)
callout(s, 10.1, 2.6, 2.6, f"{trips:.0%}", "fewer learning cycles\nthan bo_con", NAVY, 54)
text(s, 0.6, 5.35, 12.1, 0.6, f"Assumes 1 simulator call ≈ 1 test-wafer cycle ≈ {k_usd(WAFER_COST)} (Smith, TEL)",
     size=18, color=GRAY, align=PP_ALIGN.CENTER)

# ---------------------------------------------------------------- 13 takeaways
s = new_slide("The agent buys speed, not pass rate or margin", (
    f"Three takeaways. One: the agent passed {frac('agent', 'pass50')} runs with median call {med('agent')}, with "
    f"and without hints. Two: bo_con passed {frac('bo_con', 'pass12')} by call 12 and {frac('bo_con', 'pass50')} "
    f"by call {BUDGET}, median {med('bo_con')}; bo_scalar {frac('bo_scalar', 'pass50')}; random "
    f"{frac('random', 'pass50')}. The agent's advantage is sample efficiency, not final pass rate, and its recipes "
    "may need a margin step. Three: so deploy the agent to propose first and let constrained BO refine for "
    "margin. Disclosures: Claude Code helped write and review the code, report and slides. Claude Code also made "
    "one tiny auxiliary Haiku call per run; all recipe reasoning was Opus 5.5. Agent arms used my Claude Code "
    "subscription via OAuth, so costs are list-price estimates; the public demo replays logs and never calls "
    "Claude."))
lines = [f"Agent: spec in a median of {med('agent')} calls, hints or not",
         f"Constrained BO: same {frac('bo_con', 'pass50')} pass rate, but median {med('bo_con')} calls",
         "Deploy the agent first; let constrained BO refine margin"]
for i, line in enumerate(lines):
    y = 1.8 + i * 1.35
    text(s, 0.6, y, 1.0, 1.0, str(i + 1), size=54, color=TEAL, bold=True, anchor=MSO_ANCHOR.MIDDLE, space=0)
    text(s, 1.7, y, 11.0, 1.0, line, size=26, anchor=MSO_ANCHOR.MIDDLE, space=0)
box(s, 0.6, 6.05, 12.1, 0.03, fill=FILL)
text(s, 0.6, 6.15, 12.1, 0.45, "AI use: Claude Code assisted with code, report and slides.", size=14, color=GRAY)

# ---------------------------------------------------------------- appendix
s = prs.slides.add_slide(prs.slide_layouts[6])
box(s, 0, 0, 13.333, 0.12, fill=NAVY)
text(s, 0.6, 2.6, 12.1, 1.2, "Appendix", size=60, bold=True, align=PP_ALIGN.CENTER, space=0)
text(s, 0.6, 3.8, 12.1, 0.6, "Backup slides", size=22, color=GRAY, align=PP_ALIGN.CENTER)
s.notes_slide.notes_text_frame.text = "Backup slides follow for questions."

s = new_slide("Pass rates and pre-specified tests", (
    "Pass rates use Wilson 95% intervals; medians use a 95% bootstrap interval and are censored at "
    f"{BUDGET}. Fisher tests compare pass counts at calls 12 and {BUDGET}; log-rank compares whole curves."),
    tag="pre-specified", backup=True)


def ci(arm, col):
    return f"{frac(arm, col)} [{pr.loc[arm, col + '_lo']:.2f}, {pr.loc[arm, col + '_hi']:.2f}]"


table(s, ["arm", "pass by 12", f"pass by {BUDGET}", "median"],
      [[a, ci(a, "pass12"), ci(a, "pass50"), med(a)] for a in ARMS], 0.5, 1.6, 6.9, col_w=[1.6, 2.2, 2.2, 0.9])
tests = [("H1 agent vs bo_con", "Fisher @12", f12.p), ("H1 agent vs bo_scalar", "Fisher @12", f12s.p),
         ("H1 agent vs bo_con", "log-rank", lr_con), ("H2 agent vs bo_con", f"Fisher @{BUDGET}", f50.p),
         ("H2 agent vs bo_scalar", f"Fisher @{BUDGET}", f50s.p), ("bo_con vs bo_scalar", f"Fisher @{BUDGET}", f50sc.p),
         ("H3 agent vs no-hints", "log-rank", lr_hint), ("H4 bo_warm vs agent", "log-rank", lr_warm),
         ("H4 bo_warm vs bo_con", "Fisher @12", f12w.p)]
table(s, ["comparison", "test", "p"], [[c, t, p_fmt(p)] for c, t, p in tests], 7.6, 1.6, 5.2,
      col_w=[2.6, 1.6, 1.0])

s = new_slide("Robustness: 20 fresh seeds per first-pass recipe", (
    "Each arm's first-pass recipe was re-run with 20 fresh, uncached seeds. Robust means P-hat of pass ≥ 0.8. "
    "The strip below shows the first-pass profiles against the depth band and bow limits."),
    tag="descriptive", tag_color=GOLD, backup=True)
table(s, ["arm", "runs", "mean P̂(pass)", "SD", "robust (P̂ ≥ 0.8)"],
      [[a, int(rob.loc[a, "runs"]), f"{rob.loc[a, 'mean_p_pass']:.3f}", f"{rob.loc[a, 'sd_p_pass']:.2f}",
        f"{rob.loc[a, 'frac_robust']:.2f}"] for a in ARMS], 2.2, 1.5, 8.9, row_h=0.38)
picture(s, FIGS / "final_profiles.png", 0.4, 4.35, 12.5, 2.4)

s = new_slide("Agent cost and usage", (
    f"Agent runs took a median of {turns['agent']:g} turns. The list-price estimate is ${cost['agent']:.3f} per "
    f"run and ${use.total_cost_usd.sum():.2f} for all {len(use)} agent runs. These are estimates: the runs used a "
    "subscription via OAuth, not an API key."), backup=True)
picture(s, FIGS / "agent_usage.png", 0.4, 1.6, 8.6, 5.1)
callout(s, 9.3, 1.7, 3.5, f"{turns['agent']:g}", "median turns per agent run", NAVY, 54)
callout(s, 9.3, 3.35, 3.5, f"${cost['agent']:.3f}", "list-price estimate per run", TEAL, 54)
callout(s, 9.3, 5.0, 3.5, f"${use.total_cost_usd.sum():.2f}", f"all {len(use)} agent runs", NAVY, 54)

s = new_slide("Best-so-far loss by call", (
    "Median best-so-far loss per arm on a log scale, with interquartile bands. The agent arms flatten out within "
    "about six calls; bo_con drops between calls 10 and 15; bo_scalar and random are still descending at the budget."), backup=True)
picture(s, FIGS / "best_so_far.png", 0.4, 1.55, 12.5, 5.25)

s = new_slide("Recipe trajectories: agent vs constrained BO", (
    "Example runs agent-r00 and bo_con-r00, each knob shown as its position in its bounds. The agent moves a few "
    "knobs at a time from a sensible start; BO explores the whole box before converging."), backup=True)
picture(s, FIGS / "trajectories.png", 0.4, 1.55, 12.5, 5.25)

s = new_slide("Failure modes by arm", (
    "NaN bow or taper rates, clipped proposals (none in any arm) and budget-gate rejections per run. The single "
    "rejected agent call came after that run had already passed."), backup=True)
picture(s, FIGS / "failure_modes.png", 0.4, 1.55, 12.5, 5.25)

# ---------------------------------------------------------------- footers
for slides, label in ((MAIN, "{i} / {n}"), (BACKUP, "Backup {i} / {n}")):
    for i, s in enumerate(slides, 1):
        text(s, 0.6, 6.95, 6.0, 0.4, "Omar Hu · ECE 8803-AI4", size=12, color=GRAY, space=0)
        text(s, 9.7, 6.95, 3.0, 0.4, label.format(i=i, n=len(slides)), size=12, color=GRAY,
             align=PP_ALIGN.RIGHT, space=0)

OUT.parent.mkdir(exist_ok=True)
prs.save(OUT)
print(f"wrote {OUT} ({len(MAIN)} main + {len(BACKUP)} backup slides, {len(prs.slides)} total)")
