import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402

from abr_sim import (B_INIT, BITRATES, METRIC_NAMES, N_CHUNKS,  # noqa: E402
                     evaluate, metrics, run_episode, trace_A, trace_B, trace_C,
                     trace_D, trace_E)
from policies import (N_BUF, N_PREV, N_TPUT, BufferBasedPolicy,  # noqa: E402
                      FixedPolicy, QLearningAgent, RateBasedPolicy)

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")
RES_DIR = os.path.join(HERE, "results")

TRAIN_SEED = 0          # Q-learning (exploration + training traces)
TEST_SEED_C = 12345     # shared C test traces
TEST_SEED_E = 54321     # independent E test traces
N_TEST = 100            # >= 30 required
N_EPISODES = 2000
SUPP_SEEDS = [0, 1, 2, 3, 4]

# --------------------------------------------------------------------------
# Plot styling (validated categorical slots; colour follows the policy)
# --------------------------------------------------------------------------
INK, INK2, GRID, AXIS, NEUTRAL = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9c9c9c"
RL_NAME = QLearningAgent.name
COLORS = {
    "Rate-based": "#257de0",
    "Buffer-based": "#f47230",
    RL_NAME: "#00b894",
    "Fixed-0.75": "#f2a600",
    "Fixed-2.85": "#ee7fac",
}
STYLES = {  # secondary encoding so identity is never colour alone
    "Rate-based": "-", "Buffer-based": "--", RL_NAME: "-",
    "Fixed-0.75": "-", "Fixed-2.85": "--",
}
SCEN_COLORS = {"A": "#6a4ce2", "B": "#008a17", "C": "#ec4647"}
MU_COLORS = {1.0: "#84b9f3", 4.3: "#257de0", 10.0: "#0f4a96"}   # ordinal blue ramp

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "axes.titlecolor": INK,
    "axes.titlesize": 10.5,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "legend.frameon": False,
    "legend.labelcolor": INK,
    "lines.linewidth": 1.6,
    "figure.dpi": 130,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})

METRIC_TITLES = {
    "mean_bitrate": "Mean bitrate (Mbps)",
    "total_rebuffer": "Total rebuffer (s)",
    "mean_abs_change": "Mean abs. bitrate change (Mbps)",
    "mean_qoe": "Mean QoE",
}
CHUNKS = np.arange(1, N_CHUNKS + 1)


def savefig(fig, name):
    """Save PNG and vector PDF."""
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path)
    fig.savefig(os.path.splitext(path)[0] + ".pdf")
    plt.close(fig)
    print(f"  saved {os.path.relpath(path, HERE)} (+ .pdf)")


def buffer_series(log):
    """Buffer occupancy at chunk index 0 (initial 4 s) and after each chunk."""
    return np.concatenate([[B_INIT], log["buffer_after"]])


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------
def fmt(mean, std, n):
    return f"{mean:.3f} ± {std:.3f}" if n > 1 else f"{mean:.3f}"


def write_table(name, title, rows, extra_cols=()):
    """Print the table to the console and save it as results/<name>.csv.

    rows: dicts with scenario, policy, n, summary {metric: (mean, std)}.
    """
    head =["Scenario", "Policy", *[c for c, _ in extra_cols], "n",
            *[METRIC_TITLES[m] for m in METRIC_NAMES]]
    lines = [f"### {title}", "", "| " + " | ".join(head) + " |",
             "|" + "---|" * len(head)]
    for r in rows:
        cells = [r["scenario"], r["policy"], *[str(r[k]) for _, k in extra_cols], str(r["n"]),
                 *[fmt(*r["summary"][m], r["n"]) for m in METRIC_NAMES]]
        lines.append("| " + " | ".join(cells) + " |")
    md = "\n".join(lines) + "\n"
    with open(os.path.join(RES_DIR, f"{name}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "policy", *[k for _, k in extra_cols], "n",
                    *[f"{m}_{s}" for m in METRIC_NAMES for s in ("mean", "std")]])
        for r in rows:
            w.writerow([r["scenario"], r["policy"], *[r[k] for _, k in extra_cols], r["n"],
                        *[f"{v:.6f}" for m in METRIC_NAMES for v in r["summary"][m]]])
    print(md)


def eval_grid(policies, scen_traces, mu=4.3, lam=1.0):
    rows, logs = [], {}
    for scen, traces in scen_traces.items():
        for p in policies:
            summ, lg = evaluate(p, traces, mu, lam)
            rows.append({"scenario": scen, "policy": p.name, "n": len(traces), "summary": summ})
            logs[(scen, p.name)] = lg
    return rows, logs


def grouped_metric_bars(rows, scenarios, series, color_of, label_of, title, fname,
                        series_key="policy"):
    """One panel per metric: bars grouped by scenario, std error bars when n > 1."""
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.6))
    k = len(series)
    width = 0.8 / k
    for ax, m in zip(axes.flat, METRIC_NAMES):
        for j, s in enumerate(series):
            xs, ys, es = [], [], []
            for i, scen in enumerate(scenarios):
                r = next(r for r in rows if r["scenario"] == scen and r[series_key] == s)
                xs.append(i - 0.4 + width * (j + 0.5))
                ys.append(r["summary"][m][0])
                es.append(r["summary"][m][1] if r["n"] > 1 else 0.0)
            ax.bar(xs, ys, width * 0.88, color=color_of(s), label=label_of(s), zorder=3)
            has_err = [i for i, e in enumerate(es) if e > 0]   # only randomised scenarios
            if has_err:
                ax.errorbar([xs[i] for i in has_err], [ys[i] for i in has_err],
                            yerr=[es[i] for i in has_err], fmt="none", ecolor=INK2,
                            elinewidth=0.8, capsize=2, zorder=4)
        ax.axhline(0, color=AXIS, lw=0.8, zorder=2)
        ax.set_xticks(range(len(scenarios)))
        ax.set_xticklabels(scenarios)
        ax.set_title(METRIC_TITLES[m])
        ax.grid(axis="x", visible=False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(title, color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=k if k <= 3 else 3,
               bbox_to_anchor=(0.5, 0.0))
    savefig(fig, fname)


# --------------------------------------------------------------------------
# Problem 1 - Simulator with fixed bitrates
# --------------------------------------------------------------------------
def problem1(scen_traces):
    print("=" * 70 + "\nProblem 1: fixed-bitrate policies\n" + "=" * 70)
    policies = [FixedPolicy(0.75), FixedPolicy(2.85)]
    rows, _ = eval_grid(policies, {k: scen_traces[k] for k in "ABC"})
    write_table("p1_fixed", f"Problem 1 - fixed bitrates (C: mean ± std over {N_TEST} test traces)",
                rows)

    examples = {"A": trace_A(), "B": trace_B(), "C (example trace)": scen_traces["C"][0]}
    fig, axes = plt.subplots(3, 3, figsize=(9.5, 8), sharex=True)
    for row, (label, tr) in enumerate(examples.items()):
        ax_c, ax_b, ax_r = axes[row]
        ax_c.step(CHUNKS, tr, where="mid", color=INK, lw=1.4, label="Throughput C_t")
        total_rebuf = 0.0
        for j, p in enumerate(policies):
            log = run_episode(p, tr)
            c = COLORS[p.name]
            ax_c.axhline(BITRATES[p.idx], color=c, ls=STYLES[p.name], lw=1.6,
                         label=f"{p.name} bitrate")
            ax_b.plot(np.arange(N_CHUNKS + 1), buffer_series(log), color=c,
                      ls=STYLES[p.name], label=p.name)
            ax_r.bar(CHUNKS - 0.2 + 0.4 * j, log["rebuffer"], 0.38, color=c, label=p.name,
                     zorder=3)
            total_rebuf += log["rebuffer"].sum()
        if total_rebuf == 0:
            ax_r.set_ylim(0, 1)
            ax_r.text(25, 0.5, "No rebuffering\nfor either policy", ha="center",
                      va="center", color=INK2)
        ax_c.set_ylabel(f"Scenario {label}\nMbps")
        ax_b.set_ylabel("Buffer after chunk (s)")
        ax_b.set_ylim(0, 21)
        ax_r.set_ylabel("Rebuffer (s)")
    axes[0, 0].set_title("Throughput (lines: fixed bitrate)")
    axes[0, 1].set_title("Buffer occupancy")
    axes[0, 2].set_title("Rebuffering per chunk")
    for ax in axes[-1]:
        ax.set_xlabel("Chunk index")
    fig.suptitle("Problem 1 - Fixed 0.75 vs 2.85 Mbps", color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    handles = [Line2D([], [], color=INK, lw=1.4, label="Throughput $C_t$")] + [
        Line2D([], [], color=COLORS[p.name], ls=STYLES[p.name], label=p.name) for p in policies]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    savefig(fig, "p1_fixed.png")
    return rows


# --------------------------------------------------------------------------
# Problem 2 - Conventional ABR
# --------------------------------------------------------------------------
def problem2(scen_traces):
    print("=" * 70 + "\nProblem 2: rate-based and buffer-based ABR\n" + "=" * 70)
    policies = [RateBasedPolicy(), BufferBasedPolicy()]
    rows, _ = eval_grid(policies, {k: scen_traces[k] for k in "ABC"})
    write_table("p2_heuristics",
                f"Problem 2 - heuristics (C: mean ± std over {N_TEST} test traces)", rows)

    examples = {"A": trace_A(), "B": trace_B(), "C (example trace)": scen_traces["C"][0]}
    fig, axes = plt.subplots(3, 2, figsize=(9, 8), sharex=True)
    for row, (label, tr) in enumerate(examples.items()):
        ax_c, ax_b = axes[row]
        ax_c.step(CHUNKS, tr, where="mid", color=NEUTRAL, lw=1.2, label="Throughput C_t")
        for p in policies:
            log = run_episode(p, tr)
            c = COLORS[p.name]
            ax_c.step(CHUNKS, log["bitrate"], where="mid", color=c, ls=STYLES[p.name],
                      label=f"{p.name} bitrate")
            ax_b.plot(np.arange(N_CHUNKS + 1), buffer_series(log), color=c,
                      ls=STYLES[p.name], label=p.name)
            for t in np.nonzero(log["rebuffer"] > 0)[0]:
                ax_b.plot(t + 1, 0.4, marker="v", color=c, ms=6, ls="none")
        ax_c.set_ylabel(f"Scenario {label}\nMbps")
        ax_b.set_ylabel("Buffer after chunk (s)")
        ax_b.set_ylim(0, 21)
    axes[0, 0].set_title("Selected bitrate and throughput")
    axes[0, 1].set_title("Buffer occupancy (▼ = chunk with rebuffering)")
    for ax in axes[-1]:
        ax.set_xlabel("Chunk index")
    fig.suptitle("Problem 2 - Rate-based vs buffer-based ABR", color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    handles = [Line2D([], [], color=NEUTRAL, lw=1.2, label="Throughput $C_t$")] + [
        Line2D([], [], color=COLORS[p.name], ls=STYLES[p.name], label=p.name) for p in policies]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    savefig(fig, "p2_heuristics.png")
    return rows


# --------------------------------------------------------------------------
# Problem 3 - Q-learning
# --------------------------------------------------------------------------
def moving_average(x, w):
    cs = np.cumsum(np.insert(x, 0, 0.0))
    return (cs[w:] - cs[:-w]) / w


def scenario_moving_average(qoe, scen, name, w):
    mask = (scen == name).astype(float)
    cs_q = np.cumsum(np.insert(qoe * mask, 0, 0.0))
    cs_n = np.cumsum(np.insert(mask, 0, 0.0))
    num, den = cs_q[w:] - cs_q[:-w], cs_n[w:] - cs_n[:-w]
    return np.where(den > 0, num / np.maximum(den, 1), np.nan)


def train_agent(mu, seed=TRAIN_SEED):
    agent = QLearningAgent(seed=seed)
    hist = agent.train(N_EPISODES, mu=mu, lam=1.0)
    return agent, hist


def problem3():
    print("=" * 70 + "\nProblem 3: tabular Q-learning (mu = 4.3)\n" + "=" * 70)
    agent, hist = train_agent(4.3)
    qoe, scen, eps = hist["qoe"], hist["scenario"], hist["eps"]
    ep = np.arange(1, N_EPISODES + 1)
    w = 100

    visited_states = int((agent.visits.sum(axis=-1) > 0).sum())
    total_states = N_BUF * N_TPUT * N_PREV
    eps_floor_ep = int(np.argmax(eps <= agent.eps_min + 1e-12)) + 1
    stats = {
        "visited_states": visited_states,
        "total_states": total_states,
        "eps_floor_episode": eps_floor_ep,
        "first100_mean": float(qoe[:100].mean()),
        "last100_mean": float(qoe[-100:].mean()),
        "last500_by_scenario": {s: float(qoe[-500:][scen[-500:] == s].mean()) for s in "ABC"},
        "first100_by_scenario": {s: float(qoe[:100][scen[:100] == s].mean()) for s in "ABC"},
    }
    lines = ["### Problem 3 - training summary", "",
             f"- Episodes: {N_EPISODES}; scenario counts: " +
             ", ".join(f"{s}={int((scen == s).sum())}" for s in "ABC"),
             f"- ε reaches its floor 0.05 at episode {eps_floor_ep}",
             f"- Visited states: {visited_states}/{total_states} "
             f"(buffer bin [0,4) is unreachable because B_t >= 4 s for every chunk)",
             "- Share of training steps per throughput-estimate bin "
             "[0,1) / [1,2) / [2,3) / [3,4) / [4,∞): " +
             " / ".join(f"{100 * v:.2f}%" for v in
                        agent.visits.sum(axis=(0, 2, 3)) / agent.visits.sum()),
             f"- Mean training QoE, first 100 episodes: {stats['first100_mean']:.3f}; "
             f"last 100 episodes: {stats['last100_mean']:.3f}",
             "- Mean training QoE by scenario, first 100 → last 500 episodes: " +
             ", ".join(f"{s}: {stats['first100_by_scenario'][s]:.3f} → "
                       f"{stats['last500_by_scenario'][s]:.3f}" for s in "ABC"),
             ""]
    print("\n".join(lines))

    # Training curve (three stacked panels; no dual axes)
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9, 7.4), sharex=True,
                                        gridspec_kw={"height_ratios": [3, 3, 1.3]})
    ax1.plot(ep, qoe, ".", color=NEUTRAL, ms=2.5, alpha=0.5, label="Per-episode mean QoE")
    ax1.plot(ep[w - 1:], moving_average(qoe, w), color=INK, lw=2,
             label=f"{w}-episode moving average")
    ax1.set_ylabel("Training QoE")
    ax1.set_title("Problem 3 - Q-learning training QoE (μ = 4.3, λ = 1)")
    ax1.legend(loc="lower right")
    for s in "ABC":
        ax2.plot(ep[w - 1:], scenario_moving_average(qoe, scen, s, w), color=SCEN_COLORS[s],
                 label=f"Scenario {s}")
    ax2.set_ylabel(f"QoE ({w}-episode MA)")
    ax2.set_title(f"Per-scenario {w}-episode moving average")
    ax2.legend(loc="lower right", ncol=3)
    ax3.plot(ep, eps, color=INK, lw=1.4)
    ax3.set_ylabel("ε")
    ax3.set_xlabel("Episode")
    ax3.set_ylim(0, 1.05)
    fig.tight_layout()
    savefig(fig, "p3_training.png")

    # Learned greedy policy: one panel per previous bitrate
    fig, axes = plt.subplots(2, 3, figsize=(9, 6.2), sharex=True, sharey=True)
    axes = axes.ravel()
    cmap = matplotlib.colors.ListedColormap(
        ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#0f4a96"])
    for p, ax in enumerate(axes):
        greedy = np.argmax(agent.Q[:, :, p, :], axis=-1)
        seen = agent.visits[:, :, p, :].sum(axis=-1) > 0
        img = np.ma.masked_where(~seen, greedy)
        ax.imshow(img, cmap=cmap, vmin=-0.5, vmax=5.5, origin="lower", aspect="auto")
        for bi in range(N_BUF):
            for ci in range(N_TPUT):
                txt = f"{BITRATES[greedy[bi, ci]]:.2f}" if seen[bi, ci] else "–"
                ax.text(ci, bi, txt, ha="center", va="center", fontsize=8.5,
                        color="#ffffff" if seen[bi, ci] and greedy[bi, ci] >= 3 else INK)
        ax.set_title(f"prev bitrate {BITRATES[p]:.2f}")
        ax.set_xticks(range(N_TPUT))
        ax.set_xticklabels(["0-1", "1-2", "2-3", "3-4", "4+"])
        if p >= 3:
            ax.set_xlabel("Throughput estimate (Mbps)")
        if p % 3 == 0:
            ax.set_ylabel("Buffer (s)")
        ax.grid(False)
    axes[0].set_yticks(range(N_BUF))
    axes[0].set_yticklabels(["0-4", "4-8", "8-12", "12-16", "16-20"])
    fig.suptitle("Learned greedy bitrate per state (– = never visited)", color=INK,
                 fontsize=11)
    fig.tight_layout()
    savefig(fig, "p3_policy.png")
    return agent, hist, stats


# --------------------------------------------------------------------------
# Problem 4 - Evaluation and generalisation
# --------------------------------------------------------------------------
def problem4(agent, scen_traces):
    print("=" * 70 + "\nProblem 4(a): comparison on A, B, C\n" + "=" * 70)
    q_before = agent.Q.copy()
    all_policies = [FixedPolicy(0.75), FixedPolicy(2.85), RateBasedPolicy(),
                    BufferBasedPolicy(), agent]
    rows_a, logs_a = eval_grid(all_policies, {k: scen_traces[k] for k in "ABC"})
    write_table("p4a_comparison",
                f"Problem 4(a) - all policies (C: mean ± std over {N_TEST} shared test traces)",
                rows_a)
    paired_comparison(logs_a)
    grouped_metric_bars(rows_a, list("ABC"), [p.name for p in all_policies],
                        lambda s: COLORS[s], lambda s: s,
                        "Problem 4(a) - comparison on A, B, C (error bars: ±1 std over C traces)",
                        "p4a_comparison.png")

    print("=" * 70 + "\nProblem 4(b): generalisation to D and E\n" + "=" * 70)
    gen_policies = [RateBasedPolicy(), BufferBasedPolicy(), agent]
    rows_b, logs_b = eval_grid(gen_policies, {k: scen_traces[k] for k in "DE"})
    write_table("p4b_generalization",
                f"Problem 4(b) - generalisation (E: mean ± std over {N_TEST} traces)", rows_b)
    assert np.array_equal(q_before, agent.Q), "evaluation must not change the Q table"

    tr_d = trace_D()
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.2))
    (ax_r, ax_b), (ax_cr, ax_e) = axes
    ax_r.step(CHUNKS, tr_d, where="mid", color=NEUTRAL, lw=1.2, label="Throughput C_t")
    for p in gen_policies:
        log = logs_b[("D", p.name)][0]
        c = COLORS[p.name]
        ax_r.step(CHUNKS, log["bitrate"], where="mid", color=c, ls=STYLES[p.name], label=p.name)
        ax_b.plot(np.arange(N_CHUNKS + 1), buffer_series(log), color=c, ls=STYLES[p.name],
                  label=p.name)
        ax_cr.plot(CHUNKS, np.cumsum(log["rebuffer"]), color=c, ls=STYLES[p.name], label=p.name)
    for ax in (ax_r, ax_b, ax_cr):
        ax.axvspan(15.5, 30.5, color="#efefef", zorder=0)
        ax.set_xlabel("Chunk index")
    ax_r.set_title("Scenario D: bitrate and throughput (shaded = 0.5 Mbps)")
    ax_r.set_ylabel("Mbps")
    ax_r.set_ylim(0, 5.6)
    ax_r.legend(loc="upper center", fontsize=8, ncol=4)
    ax_b.set_title("Scenario D: buffer occupancy")
    ax_b.set_ylabel("Buffer after chunk (s)")
    ax_b.set_ylim(0, 21)
    ax_cr.set_title("Scenario D: cumulative rebuffering")
    ax_cr.set_ylabel("Seconds")
    ax_cr.legend(loc="upper left", fontsize=8)
    # E: mean bitrate per chunk over the 100 traces
    for p in gen_policies:
        br = np.mean([lg["bitrate"] for lg in logs_b[("E", p.name)]], axis=0)
        ax_e.plot(CHUNKS, br, color=COLORS[p.name], ls=STYLES[p.name], label=p.name)
    ax_e.set_title(f"Scenario E: mean selected bitrate per chunk ({N_TEST} traces)")
    ax_e.set_ylabel("Mbps")
    ax_e.set_xlabel("Chunk index")
    ax_e.set_ylim(0, 4.6)
    ax_e.legend(loc="lower right", fontsize=8)
    fig.suptitle("Problem 4(b) - Generalisation without retraining", color=INK, fontsize=11)
    fig.tight_layout()
    savefig(fig, "p4b_generalization.png")
    return rows_a, rows_b


def paired_comparison(logs):
    """Per-trace QoE differences RL - heuristic on the shared C test traces."""
    qoe = {name: np.array([metrics(lg)["mean_qoe"] for lg in logs[("C", name)]])
           for name in (RL_NAME, "Buffer-based", "Rate-based")}
    md = ["### Problem 4(a) - paired QoE difference on the shared C traces", "",
          "| Comparison | Mean difference ± standard error | RL better on |", "|---|---|---|"]
    for other in ("Buffer-based", "Rate-based"):
        d = qoe[RL_NAME] - qoe[other]
        se = d.std(ddof=1) / np.sqrt(len(d))
        win = 100 * np.mean(d > 0)
        md.append(f"| RL - {other} | {d.mean():+.3f} ± {se:.3f} | {win:.0f}% of traces |")
    print("\n".join(md) + "\n")


def supplementary_seeds(scen_traces):
    """RL mean QoE across independent training seeds (variance of the learner)."""
    print("=" * 70 + "\nSupplementary: RL seed sensitivity\n" + "=" * 70)
    scen_names = list("ABCDE")
    per_seed = []
    for seed in SUPP_SEEDS:
        ag, _ = train_agent(4.3, seed=seed)
        per_seed.append([evaluate(ag, scen_traces[s])[0]["mean_qoe"][0] for s in scen_names])
    per_seed = np.array(per_seed)
    heur = {p.name: [evaluate(p, scen_traces[s])[0]["mean_qoe"][0] for s in scen_names]
            for p in (RateBasedPolicy(), BufferBasedPolicy())}
    head = ["Training seed", *scen_names]
    lines = ["### Supplementary - RL mean QoE across training seeds (μ = 4.3)", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for seed, vals in zip(SUPP_SEEDS, per_seed):
        lines.append(f"| RL seed {seed} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
    lines.append("| **RL mean ± std over seeds** | " + " | ".join(
        f"{m:.3f} ± {s:.3f}" for m, s in zip(per_seed.mean(0), per_seed.std(0))) + " |")
    for name, vals in heur.items():
        lines.append(f"| {name} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
    print("\n".join(lines) + "\n")
    return per_seed, heur


# --------------------------------------------------------------------------
# Problem 5 - Reward sensitivity
# --------------------------------------------------------------------------
def problem5(scen_traces, agent_43):
    print("=" * 70 + "\nProblem 5: reward sensitivity (train mu = 1, 4.3, 10)\n" + "=" * 70)
    rows = []
    for mu in (1.0, 4.3, 10.0):
        ag, _ = train_agent(mu)
        if mu == 4.3:   # same seed + same procedure must reproduce the Problem 3 agent
            assert np.array_equal(ag.Q, agent_43.Q)
        ag.name = f"RL μ={mu:g}"
        for scen in "BCD":
            summ, _ = evaluate(ag, scen_traces[scen], mu=4.3, lam=1.0)
            rows.append({"scenario": scen, "policy": ag.name, "train_mu": mu,
                         "n": len(scen_traces[scen]), "summary": summ})
    write_table("p5_reward_sensitivity",
                "Problem 5 - agents trained with different μ, all scored with μ = 4.3, λ = 1 "
                f"(C: mean ± std over {N_TEST} shared test traces)", rows,
                extra_cols=[("Training μ", "train_mu")])
    grouped_metric_bars(rows, list("BCD"), [1.0, 4.3, 10.0],
                        lambda mu: MU_COLORS[mu], lambda mu: f"trained with μ = {mu:g}",
                        "Problem 5 - reward sensitivity (evaluation reward μ = 4.3, λ = 1)",
                        "p5_reward_sensitivity.png", series_key="train_mu")
    return rows


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(RES_DIR, exist_ok=True)
    rng_c = np.random.default_rng(TEST_SEED_C)
    rng_e = np.random.default_rng(TEST_SEED_E)
    scen_traces = {
        "A": [trace_A()],
        "B": [trace_B()],
        "C": [trace_C(rng_c) for _ in range(N_TEST)],
        "D": [trace_D()],
        "E": [trace_E(rng_e) for _ in range(N_TEST)],
    }
    problem1(scen_traces)
    problem2(scen_traces)
    agent, _, _ = problem3()
    problem4(agent, scen_traces)
    supplementary_seeds(scen_traces)
    problem5(scen_traces, agent)


if __name__ == "__main__":
    main()
