"""Statistics, figures and tables for the benchmark (plan §4), in the course's GT style.

Censoring happens only at the budget B, so the Kaplan-Meier curve of "passed by call n" is the
empirical fraction passed; bands are Wilson 95 % intervals (design §1).
"""
import warnings
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy import stats

from etchbench.runlog import ARMS, load_records, load_summaries
from etchbench.sim import SPECS, TRENCH_W, Spec
from etchbench.space import KNOBS, Recipe, to_unit

NAVY, TEAL, GOLD, RED, GRAY, FILL = "#003057", "#008C95", "#A87900", "#A4343A", "#54585A", "#CFE6E8"
ARM_STYLE = {"random": (GRAY, "-"), "bo_scalar": (TEAL, "-"), "bo_con": (NAVY, "-"), "bo_warm": (NAVY, "--"),
             "agent": (GOLD, "-"), "agent_nohints": (RED, "-")}
AGENT_ARMS = ("agent", "agent_nohints")
EARLY, LATE = 12, 50
ROBUST_PASS = 0.8
LOSS_FLOOR = 1e-3  # loss is rounded to 3 dp, so 0 is plotted at the rounding resolution on the log axis
USAGE_KEYS = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")


def apply_style() -> None:
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})


def load(out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(runs, calls, robust): complete run summaries, every sim record, every robust re-evaluation."""
    out_dir = Path(out_dir)
    summaries = load_summaries(out_dir)
    incomplete = [s["run_id"] for s in summaries if s["status"] != "complete"]
    if incomplete:
        warnings.warn(f"ignoring {len(incomplete)} incomplete run(s): {', '.join(incomplete)}")
    runs = pd.DataFrame([s for s in summaries if s["status"] == "complete"])
    calls = pd.DataFrame([rec for p in sorted((out_dir / "runs").glob("*/*.jsonl"))
                          if not p.name.endswith(".messages.jsonl") for rec in load_records(p)])
    robust = pd.DataFrame([rec for p in sorted((out_dir / "robust").glob("*.jsonl")) for rec in load_records(p)])
    return runs, calls, robust


def arms_in(runs: pd.DataFrame) -> list[str]:
    present = set(runs["arm"]) if "arm" in runs else set()
    return [a for a in ARMS if a in present]


def first_pass_times(runs: pd.DataFrame, arm: str) -> tuple[np.ndarray, np.ndarray]:
    """(time, event): the first-pass call, or the run's budget with event=False when it never passed."""
    r = runs[runs["arm"] == arm]
    fp = pd.to_numeric(r["first_pass_call"])
    return fp.fillna(r["budget"]).to_numpy(int), fp.notna().to_numpy()


def pass_by(runs: pd.DataFrame, arm: str, n: int) -> tuple[int, int]:
    time, event = first_pass_times(runs, arm)
    return int(np.sum(event & (time <= n))), len(time)


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    ci = stats.binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
    return float(ci.low), float(ci.high)


def fisher(runs: pd.DataFrame, arm_a: str, arm_b: str, n: int) -> float:
    (ka, na), (kb, nb) = pass_by(runs, arm_a, n), pass_by(runs, arm_b, n)
    return float(stats.fisher_exact([[ka, na - ka], [kb, nb - kb]]).pvalue)


def logrank_p(runs: pd.DataFrame, arm_a: str, arm_b: str) -> float:
    (ta, ea), (tb, eb) = first_pass_times(runs, arm_a), first_pass_times(runs, arm_b)
    if not (ea.any() or eb.any()):
        return np.nan  # no events in either arm: the curves are identical and the test is undefined
    data = [stats.CensoredData(uncensored=t[e], right=t[~e]) for t, e in ((ta, ea), (tb, eb))]
    return float(stats.logrank(*data).pvalue)


def median_first_pass_ci(runs: pd.DataFrame, arm: str, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Median first-pass call with a percentile-bootstrap 95 % CI; censored runs count as budget + 1."""
    time, event = first_pass_times(runs, arm)
    x = np.where(event, time, time + 1).astype(float)
    ci = stats.bootstrap((x,), np.median, n_resamples=n_boot, method="percentile",
                         rng=np.random.default_rng(seed)).confidence_interval
    return float(np.median(x)), float(ci.low), float(ci.high)


# ---------- tables ----------

def pass_rates_table(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for arm in arms_in(runs):
        row = {"arm": arm, "N": pass_by(runs, arm, LATE)[1]}
        for n in (EARLY, LATE):
            k, total = pass_by(runs, arm, n)
            row[f"pass{n}"] = k / total
            row[f"pass{n}_lo"], row[f"pass{n}_hi"] = wilson(k, total)
        row["median_fp"], row["median_lo"], row["median_hi"] = median_first_pass_ci(runs, arm)
        rows.append(row)
    return pd.DataFrame(rows)


def fisher_table(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for a, b in combinations(arms_in(runs), 2):
        for n in (EARLY, LATE):
            (ka, na), (kb, nb) = pass_by(runs, a, n), pass_by(runs, b, n)
            rows.append({"arm_a": a, "arm_b": b, "n": n, "k_a": ka, "N_a": na, "k_b": kb, "N_b": nb,
                         "p": fisher(runs, a, b, n)})
    return pd.DataFrame(rows)


def logrank_table(runs: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([{"arm_a": a, "arm_b": b, "p": logrank_p(runs, a, b)}
                         for a, b in combinations(arms_in(runs), 2)])


def robust_table(robust: pd.DataFrame) -> pd.DataFrame:
    if robust.empty:
        return pd.DataFrame()
    p_hat = robust.groupby(["arm", "run_id"])["passed"].mean().groupby(level="arm")
    table = pd.DataFrame({"runs": p_hat.size(), "mean_p_pass": p_hat.mean(), "sd_p_pass": p_hat.std(),
                          "frac_robust": p_hat.apply(lambda p: (p >= ROBUST_PASS).mean())})
    return table.reindex([a for a in ARMS if a in table.index]).rename_axis("arm").reset_index()


def failures_table(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for arm in arms_in(runs):
        r = runs[runs["arm"] == arm]
        n_calls = r["n_calls"].sum()
        rejected = sum(a["n_rejected"] for a in r["agent"]) if arm in AGENT_ARMS else 0
        rows.append({"arm": arm, "runs": len(r), "n_calls": n_calls,
                     "failed_rate": r["n_failed"].sum() / n_calls, "clipped_rate": r["n_clipped"].sum() / n_calls,
                     "rejected": rejected, "rejected_per_run": rejected / len(r)})
    return pd.DataFrame(rows)


def agent_usage_table(runs: pd.DataFrame) -> pd.DataFrame:
    agent_runs = runs[runs["arm"].isin(AGENT_ARMS)] if "arm" in runs else runs
    return pd.DataFrame([{"run_id": r.run_id, "arm": r.arm, "num_turns": r.agent["num_turns"],
                          "total_cost_usd": r.agent["total_cost_usd"],
                          **{k: (r.agent.get("usage") or {}).get(k, 0) for k in USAGE_KEYS}}
                         for r in agent_runs.itertuples()])


# ---------- figures (each returns None when its input arms are absent) ----------

def fig_km(runs: pd.DataFrame) -> Figure | None:
    arms = arms_in(runs)
    if not arms:
        return None
    n = np.arange(0, int(runs["budget"].max()) + 1)
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for arm in arms:
        time, event = first_pass_times(runs, arm)
        k = np.array([np.sum(event & (time <= i)) for i in n])
        p = k / len(time)
        lo, hi = np.array([wilson(int(ki), len(time)) for ki in k]).T
        color, ls = ARM_STYLE[arm]
        ax.step(n, p, where="post", color=color, ls=ls, label=f"{arm} (N={len(time)})")
        ax.fill_between(n, lo, hi, step="post", color=color, alpha=0.15, lw=0)
    ax.axvline(EARLY, color=GRAY, ls=":", lw=1, label=f"n = {EARLY}")
    ax.set(xlabel="Simulation call n", ylabel="Fraction of runs passed by call n", ylim=(0, 1.02), xlim=(0, n[-1]))
    ax.legend(frameon=False, loc="lower right")
    return fig


def fig_best_so_far(runs: pd.DataFrame, calls: pd.DataFrame) -> Figure | None:
    arms = [a for a in arms_in(runs) if not calls.empty and a in set(calls["arm"])]
    if not arms:
        return None
    budget = int(runs["budget"].max())
    n = np.arange(1, budget + 1)
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for arm in arms:
        ids = set(runs.loc[runs["arm"] == arm, "run_id"])
        c = calls[calls["run_id"].isin(ids)]
        curves = pd.concat([g.set_index("call")["best_loss"].reindex(n).ffill() for _, g in c.groupby("run_id")],
                           axis=1).clip(lower=LOSS_FLOOR)
        color, ls = ARM_STYLE[arm]
        ax.plot(n, curves.median(axis=1), color=color, ls=ls, label=arm)
        ax.fill_between(n, curves.quantile(0.25, axis=1), curves.quantile(0.75, axis=1), color=color, alpha=0.15, lw=0)
    ax.set(yscale="log", xlabel="Simulation call n", ylabel="Best-so-far loss (dimensionless)", xlim=(1, budget))
    ax.legend(frameon=False)
    return fig


def fig_h3_ablation(runs: pd.DataFrame) -> Figure | None:
    arms = [a for a in AGENT_ARMS if a in arms_in(runs)]
    if not arms:
        return None
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    width = 0.8 / len(arms)
    for i, arm in enumerate(arms):
        ks = [pass_by(runs, arm, n) for n in (EARLY, LATE)]
        p = np.array([k / total for k, total in ks])
        ci = np.array([wilson(k, total) for k, total in ks])
        x = np.arange(2) + (i - (len(arms) - 1) / 2) * width
        ax.bar(x, p, width, color=ARM_STYLE[arm][0], label=f"{arm} (N={ks[0][1]})")
        ax.errorbar(x, p, yerr=[p - ci[:, 0], ci[:, 1] - p], fmt="none", ecolor=GRAY, capsize=4)
    ax.set_xticks(np.arange(2), [f"by call {EARLY}", f"by call {LATE}"])
    ax.set(xlabel="Budget checkpoint", ylabel="P(pass) with Wilson 95 % CI", ylim=(0, 1.05))
    ax.legend(frameon=False)
    return fig


def fig_final_profiles(runs: pd.DataFrame, calls: pd.DataFrame, spec: Spec = SPECS["main"]) -> Figure | None:
    if calls.empty:
        return None
    first = calls[calls["passed"] & calls["run_id"].isin(set(runs["run_id"]))].sort_values("call").groupby("run_id").head(1)
    arms = [a for a in ARMS if a in set(first["arm"])]
    if not arms:
        return None
    fig, axes = plt.subplots(1, len(arms), figsize=(2.6 * len(arms) + 0.6, 3.8), sharey=True, squeeze=False)
    lo, hi = spec.depth - spec.depth_tol, spec.depth + spec.depth_tol
    bow_x = TRENCH_W / 2 + spec.bow_max
    for ax, arm in zip(axes[0], arms):
        ax.axhspan(-hi, -lo, color=FILL, label="depth spec")
        for x in (-bow_x, bow_x):
            ax.axvline(x, color=GRAY, ls="--", lw=1, label="bow limit" if x > 0 else None)
        for i, prof in enumerate(first.loc[first["arm"] == arm, "profile"]):
            p = np.asarray(prof)
            ax.plot(p[:, 0], p[:, 1], color=ARM_STYLE[arm][0], lw=0.8, alpha=0.7, label="first-pass profile" if i == 0 else None)
        ax.set(title=arm, xlabel="x (µm)")
        ax.legend(frameon=False, fontsize=7, loc="center")
    axes[0, 0].set_ylabel("y (µm)")
    return fig


def fig_trajectories(runs: pd.DataFrame, calls: pd.DataFrame) -> Figure | None:
    picks = []
    for arm in ("agent", "bo_con"):
        ids = sorted(runs.loc[runs["arm"] == arm, "run_id"]) if "arm" in runs else []
        if ids and not calls.empty and (calls["run_id"] == ids[0]).any():
            picks.append((arm, ids[0]))
    if not picks:
        return None
    fig, axes = plt.subplots(1, len(picks), figsize=(5.6 * len(picks), 3.8), sharey=True, squeeze=False)
    for ax, (arm, run_id) in zip(axes[0], picks):
        c = calls[calls["run_id"] == run_id].sort_values("call")
        u = np.array([to_unit(Recipe.from_dict(r)) for r in c["recipe"]])
        color = ARM_STYLE[arm][0]
        for i, row in enumerate(u):
            last = i == len(u) - 1
            ax.plot(range(len(KNOBS)), row, color=color, lw=2.2 if last else 0.8,
                    alpha=1.0 if last else 0.2 + 0.6 * i / max(len(u) - 1, 1),
                    label=f"call {i + 1} (last)" if last else ("earlier calls" if i == 0 else None))
        ax.set_xticks(range(len(KNOBS)), KNOBS, rotation=30, ha="right", fontsize=8)
        ax.set(title=run_id, xlabel="Recipe knob", ylim=(-0.02, 1.02))
        ax.legend(frameon=False, fontsize=8)
    axes[0, 0].set_ylabel("Position in bounds (unit cube, log knobs in log10)")
    return fig


def fig_agent_usage(runs: pd.DataFrame) -> Figure | None:
    usage = agent_usage_table(runs)
    if usage.empty:
        return None
    fig, (ax_t, ax_k) = plt.subplots(1, 2, figsize=(9.0, 3.6))
    for arm, g in usage.groupby("arm", sort=False):
        color = ARM_STYLE[arm][0]
        repeat = g["run_id"].str.rsplit("-r", n=1).str[1].astype(int)
        ax_t.plot(repeat, g["num_turns"], "o", color=color, label=arm)
        ax_k.plot(repeat, g[list(USAGE_KEYS)].sum(axis=1) / 1e3, "o", color=color, label=arm)
    ax_t.set(xlabel="Repeat", ylabel="Turns per run")
    ax_k.set(xlabel="Repeat", ylabel="Tokens per run (thousands, incl. cache)")
    for ax in (ax_t, ax_k):
        ax.legend(frameon=False)
    return fig


def fig_failure_modes(runs: pd.DataFrame) -> Figure | None:
    table = failures_table(runs)
    if table.empty:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
    panels = (("failed_rate", "NaN (failed) calls (%)", 100), ("clipped_rate", "Clipped proposals (%)", 100),
              ("rejected_per_run", "Rejected agent calls per run", 1))
    x = np.arange(len(table))
    colors = [ARM_STYLE[a][0] for a in table["arm"]]
    for ax, (col, label, scale) in zip(axes, panels):
        for xi, (arm, v, color) in enumerate(zip(table["arm"], table[col] * scale, colors)):
            ax.bar(xi, v, color=color, label=arm)
        ax.set_xticks(x, table["arm"], rotation=30, ha="right", fontsize=8)
        ax.set(xlabel="Arm", ylabel=label)
    axes[0].legend(frameon=False, fontsize=8)
    return fig


def _save(fig: Figure, figures: Path, name: str) -> list[Path]:
    out = [figures / f"{name}.{ext}" for ext in ("png", "pdf")]
    fig.tight_layout()
    for p in out:
        fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return out


def make_all(out_dir: Path, dest: Path, spec: Spec = SPECS["main"]) -> list[Path]:
    """Write every plan §4 figure (png + pdf) and table (csv) whose input arms exist under out_dir."""
    apply_style()
    runs, calls, robust = load(out_dir)
    figures, tables = Path(dest) / "figures", Path(dest) / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, fig in (("km_pass_fraction", fig_km(runs)), ("best_so_far", fig_best_so_far(runs, calls)),
                      ("h3_ablation", fig_h3_ablation(runs)), ("final_profiles", fig_final_profiles(runs, calls, spec)),
                      ("trajectories", fig_trajectories(runs, calls)), ("agent_usage", fig_agent_usage(runs)),
                      ("failure_modes", fig_failure_modes(runs))):
        if fig is not None:
            written += _save(fig, figures, name)
    for name, table in (("pass_rates", pass_rates_table(runs)), ("fisher", fisher_table(runs)),
                        ("logrank", logrank_table(runs)), ("robust", robust_table(robust)),
                        ("failures", failures_table(runs)), ("agent_usage", agent_usage_table(runs))):
        if not table.empty:
            path = tables / f"{name}.csv"
            table.to_csv(path, index=False)
            written.append(path)
    return written
