"""Gradio demo: simulate one recipe, replay logged benchmark runs, run random/BO live on ViennaPS, and browse the results.

Agent runs are replayed from results/runs/agent*/ (records plus messages.jsonl). The app never calls Claude.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import gradio as gr
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from etchbench import runlog, sim
from etchbench.analysis import AGENT_ARMS, ARM_STYLE, FILL, GRAY, LOSS_FLOOR, RED, apply_style
from etchbench.optimizers import BOConstrained, BOScalar, RandomSearch
from etchbench.runlog import ARMS, RunSpec
from etchbench.space import BOUNDS, KNOBS

RESULTS = REPO / "results"
RUNS = RESULTS / "runs"
LIVE_ARMS = {"random": RandomSearch, "bo_scalar": BOScalar, "bo_con": BOConstrained}
KNOB_LABELS = {
    "ion_flux": "Ion flux (10¹⁵ cm⁻² s⁻¹)",
    "etchant_flux": "SF6 etchant flux (10¹⁵ cm⁻² s⁻¹)",
    "oxygen_flux": "O2 passivant flux (10¹⁵ cm⁻² s⁻¹)",
    "mean_ion_energy": "Mean ion energy (eV)",
    "ion_exponent": "Ion angular exponent (higher = more directional)",
    "duration": "Etch time (min)",
}
PRESETS = {
    "Agent's passing recipe (agent-r00, call 5)": dict(ion_flux=20.0, etchant_flux=1500.0, oxygen_flux=800.0,
                                                       mean_ion_energy=150.0, ion_exponent=600.0, duration=0.65),
    "Too little O2: bowed sidewalls": dict(ion_flux=20.0, etchant_flux=1500.0, oxygen_flux=50.0,
                                           mean_ion_energy=150.0, ion_exponent=600.0, duration=0.65),
    "Too short: shallow trench": dict(ion_flux=20.0, etchant_flux=1500.0, oxygen_flux=800.0,
                                      mean_ion_energy=150.0, ion_exponent=600.0, duration=0.3),
}
SCOPE = ("**Scope.** 2-D feature-scale ViennaPS SF6/O2 model of one 400 nm trench under a 400 nm mask "
         "(grid 0.06 µm, 250 rays per point, ray seed fixed per recipe). Inputs are limited to the benchmark bounds. "
         "Fluxes are model inputs, not tool set points: the result is a simulated profile, not a calibrated "
         "prediction for a real chamber.")

apply_style()


def profile_figure(records: list[dict], arm: str) -> Figure:
    """The current call's profile over the spec box, with earlier calls in light gray."""
    fig = Figure(figsize=(4.6, 4.2))
    ax = fig.subplots()
    lo, hi = sim.TARGET["depth"] - sim.TARGET["depth_tol"], sim.TARGET["depth"] + sim.TARGET["depth_tol"]
    bow_x = sim.TRENCH_W / 2 + sim.TARGET["bow_max"]
    ax.axhspan(-hi, -lo, color=FILL, label="depth spec")
    for x in (-bow_x, bow_x):
        ax.axvline(x, color=GRAY, ls="--", lw=1, label="bow limit" if x > 0 else None)
    for rec in records[:-1]:
        p = np.asarray(rec["profile"]).reshape(-1, 2)
        ax.plot(p[:, 0], p[:, 1], color=GRAY, lw=0.6, alpha=0.25)
    if records:
        cur = records[-1]
        p = np.asarray(cur["profile"]).reshape(-1, 2)
        verdict = "pass" if cur["passed"] else "failed sim" if cur["failed"] else "fail"
        ax.plot(p[:, 0], p[:, 1], color=ARM_STYLE[arm][0], lw=1.8, label=f"call {cur['call']} ({verdict})")
    ax.set(xlabel="x (µm)", ylabel="y (µm)", title="Etched profile")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    return fig


def curve_figure(records: list[dict], arm: str) -> Figure:
    """Loss of every call so far and the best-so-far curve, on a log axis."""
    fig = Figure(figsize=(4.6, 4.2))
    ax = fig.subplots()
    calls = [r["call"] for r in records]
    ax.scatter(calls, [max(r["loss"], LOSS_FLOOR) for r in records], s=14, color=GRAY, label="loss of call")
    ax.step(calls, [max(r["best_loss"], LOSS_FLOOR) for r in records], where="post",
            color=ARM_STYLE[arm][0], lw=1.8, label="best so far")
    passes = [r for r in records if r["passed"]]
    if passes:
        ax.scatter([r["call"] for r in passes], [LOSS_FLOOR] * len(passes), marker="*", s=90, color=RED,
                   zorder=3, label="passed spec")
    ax.set_yscale("log")
    ax.set(xlabel="sim call", ylabel="loss", title="Best-so-far loss")
    ax.legend(frameon=False, fontsize=8)
    return fig


def recipe_table(records: list[dict]) -> pd.DataFrame:
    rows = [{"call": r["call"], "source": r["source"], **r["recipe"], "depth_um": r["depth_um"], "bow_um": r["bow_um"],
             "taper_deg": r["taper_deg"], "loss": r["loss"], "passed": r["passed"]} for r in records]
    return pd.DataFrame(rows, columns=["call", "source", *KNOBS, "depth_um", "bow_um", "taper_deg", "loss", "passed"])


def arm_of(run_id: str) -> str:
    return run_id.rsplit("-r", 1)[0]


def run_paths(run_id: str) -> runlog.RunPaths:
    arm, repeat = run_id.rsplit("-r", 1)
    return runlog.paths(RESULTS, RunSpec(arm, int(repeat)))


def available_runs() -> dict[str, list[str]]:
    """Run ids with at least one logged call, by arm. Agent arms may still be running, so runs can be partial."""
    found = {}
    for arm in ARMS:
        ids = [p.name.removesuffix(".jsonl") for p in sorted((RUNS / arm).glob("*.jsonl"))
               if not p.name.endswith(".messages.jsonl") and p.stat().st_size]
        if ids:
            found[arm] = ids
    return found


def known_run(run_id: str | None) -> bool:
    return bool(run_id) and run_id in available_runs().get(arm_of(run_id), [])


def agent_narrative(path: Path) -> dict[int, str]:
    """The agent's text written before each accepted tool call, keyed by budget call number."""
    messages = runlog.load_records(path)
    call_of = {}
    for m in messages:
        for res in m.get("tool_results", []) if m["type"] == "user" else []:
            for block in res["content"] if isinstance(res["content"], list) else []:
                try:
                    call_of[res["tool_use_id"]] = json.loads(block["text"])["call"]
                except (KeyError, TypeError, ValueError):
                    pass
    narrative, pending = {}, []
    for m in messages:
        if m["type"] != "assistant":
            continue
        for block in m["content"]:
            if block["type"] == "text":
                pending.append(block["text"])
            elif block["type"] == "tool_use" and block["id"] in call_of:
                narrative[call_of[block["id"]]] = "\n\n".join(pending)
                pending = []
    return narrative


def replay(run_id: str, call: int):
    """Render a logged run up to `call`: profile, best-so-far curve, recipe table and run notes."""
    if not known_run(run_id):
        return None, None, recipe_table([]), f"No logged run named {run_id!r} under results/runs."
    paths = run_paths(run_id)
    arm = arm_of(run_id)
    records = [r for r in runlog.load_records(paths.records) if r["call"] <= call]
    summary = json.loads(paths.summary.read_text(encoding="utf-8")) if paths.summary.exists() else {}
    status = summary.get("status", "in progress")
    first = summary.get("first_pass_call")
    notes = [f"**{run_id}** · status: {status} · first pass: {first if first else 'none'}"]
    if records:
        notes.append(f"Call {records[-1]['call']} · source `{records[-1]['source']}` · loss {records[-1]['loss']:.3f}")
    if arm in AGENT_ARMS and records:
        text = agent_narrative(paths.messages).get(records[-1]["call"], "").strip()
        notes.append("**Agent, before this call:**\n\n" + (text or "_(no text; the agent called the tool directly)_"))
    return profile_figure(records, arm), curve_figure(records, arm), recipe_table(records), "\n\n".join(notes)


def select_arm(arm: str):
    ids = available_runs().get(arm, [])
    return gr.Dropdown(choices=ids, value=ids[0] if ids else None)


def select_run(run_id: str):
    n = max(len(runlog.load_records(run_paths(run_id).records)), 1) if known_run(run_id) else 1
    return gr.Slider(minimum=1, maximum=n, value=n, step=1), *replay(run_id, n)


def refresh_arms():
    arms = list(available_runs())
    return gr.Dropdown(choices=arms, value=arms[0] if arms else None)


def live(arm: str, budget: int, seed: int):
    """Run one optimizer live with a fresh objective, streaming every call."""
    budget, seed = int(budget), int(seed)
    spec = RunSpec(arm, seed, budget)
    opt, obj = LIVE_ARMS[arm](seed), sim.Objective()
    records, best = [], float("inf")
    for call in range(1, budget + 1):
        raw = opt.ask()
        res = obj(raw)
        opt.tell(res)
        best = min(best, res.loss)
        records.append(runlog.record(spec, call, opt.source, raw, res, best))
        done = res.passed or call == budget
        status = (f"Passed spec at call {call}." if res.passed else
                  f"Budget of {budget} used; best loss {best:.3f}." if done else
                  f"Call {call}/{budget} · loss {res.loss:.3f} · best {best:.3f}")
        yield profile_figure(records, arm), curve_figure(records, arm), recipe_table(records), status
        if res.passed:
            break


def try_recipe(*values: float):
    """Simulate one recipe and score it against the spec, criterion by criterion."""
    res = sim.Objective()(dict(zip(KNOBS, values, strict=True)))
    rows = [
        ("depth", res.depth, "µm", f"{sim.TARGET['depth']} ± {sim.TARGET['depth_tol']}", abs(res.depth - sim.TARGET['depth']) <= sim.TARGET['depth_tol']),
        ("bow", res.bow, "µm", f"≤ {sim.TARGET['bow_max']}", res.bow <= sim.TARGET['bow_max']),
        ("taper", res.taper_deg, "°", f"|taper| ≤ {sim.TARGET['taper_max']}", abs(res.taper_deg) <= sim.TARGET['taper_max']),
        ("top CD", res.cd_top, "µm", "not in spec (mask opening is 0.4)", None),
    ]
    table = pd.DataFrame(rows, columns=["metric", "value", "unit", "spec", "meets spec"])
    verdict = ("**PASS**: meets all three specs." if res.passed else
               "**Simulation failed** (no measurable trench); try a longer or stronger etch." if res.failed else
               f"**FAIL**: loss {res.loss:.2f} (0 means dead on target).")
    shown = dict(call=1, profile=res.profile, passed=res.passed, failed=res.failed)
    return profile_figure([shown], "agent"), table, f"{verdict} Simulated in {res.sim_s:.1f} s."


def load_preset(name: str):
    return [PRESETS[name][k] for k in KNOBS]


def results_view():
    figures = sorted((RESULTS / "figures").glob("*.png"))
    table_path = RESULTS / "tables" / "pass_rates.csv"
    table = pd.read_csv(table_path) if table_path.exists() else pd.DataFrame()
    note = "" if figures or table_path.exists() else "No figures or tables yet: run `python -m etchbench figures --out results`."
    return [(str(p), p.stem) for p in figures], table, note


with gr.Blocks(title="Etch recipe benchmark") as demo:
    gr.Markdown("# Agent vs Bayesian optimization for etch recipes\n"
                f"ViennaPS SF6/O2 trench etch. Spec: depth {sim.TARGET['depth']} ± {sim.TARGET['depth_tol']} µm, "
                f"bow ≤ {sim.TARGET['bow_max']} µm, |taper| ≤ {sim.TARGET['taper_max']}°. "
                "Agent runs are replays of logged runs; this app never calls Claude.")
    with gr.Tab("Try a recipe"):
        gr.Markdown(SCOPE)
        with gr.Row():
            with gr.Column():
                t_preset = gr.Dropdown(list(PRESETS), label="Start from a preset (optional)")
                t_knobs = [gr.Slider(*BOUNDS[k], value=PRESETS[next(iter(PRESETS))][k], label=KNOB_LABELS[k])
                           for k in KNOBS]
                t_run = gr.Button("Simulate", variant="primary")
            with gr.Column():
                t_verdict = gr.Markdown()
                t_profile = gr.Plot(label="Profile")
                t_table = gr.Dataframe(label="Virtual metrology vs spec")
        t_preset.input(load_preset, t_preset, t_knobs)
        t_run.click(try_recipe, t_knobs, [t_profile, t_table, t_verdict], api_name="try_recipe")
    with gr.Tab("Replay"):
        with gr.Row():
            arm_dd = gr.Dropdown(label="Arm")
            run_dd = gr.Dropdown(label="Run", allow_custom_value=True)
            call_slider = gr.Slider(1, 50, value=1, step=1, label="Sim call")
        with gr.Row():
            r_profile, r_curve = gr.Plot(label="Profile"), gr.Plot(label="Best so far")
        r_notes = gr.Markdown()
        r_table = gr.Dataframe(label="Recipes")
        replay_outputs = [r_profile, r_curve, r_table, r_notes]
        arm_dd.change(select_arm, arm_dd, run_dd)
        run_dd.change(select_run, run_dd, [call_slider, *replay_outputs])
        call_slider.input(replay, [run_dd, call_slider], replay_outputs, api_name="replay")
    with gr.Tab("Live"):
        with gr.Row():
            l_arm = gr.Dropdown(list(LIVE_ARMS), value="bo_con", label="Arm")
            l_budget = gr.Slider(1, 20, value=10, step=1, label="Budget (sim calls)")
            l_seed = gr.Number(0, precision=0, label="Seed")
            l_run = gr.Button("Run", variant="primary")
        l_status = gr.Markdown()
        with gr.Row():
            l_profile, l_curve = gr.Plot(label="Profile"), gr.Plot(label="Best so far")
        l_table = gr.Dataframe(label="Recipes")
        l_run.click(live, [l_arm, l_budget, l_seed], [l_profile, l_curve, l_table, l_status], api_name="live")
    with gr.Tab("Results"):
        res_note = gr.Markdown()
        res_gallery = gr.Gallery(label="Figures", columns=2, height="auto")
        res_table = gr.Dataframe(label="Pass rates (pass_rates.csv)")
    demo.load(refresh_arms, None, arm_dd)
    demo.load(results_view, None, [res_gallery, res_table, res_note])

if __name__ == "__main__":
    demo.launch()
