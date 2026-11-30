"""All figures. Each function reads DataFrames (as saved in results/) and writes PNGs."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from src.agents import corollary4_delta  # noqa: E402
from src.strategies import ALL_STRATEGIES, HELD_OUT, TRAINING  # noqa: E402

# Validated categorical palette (fixed order) + neutral inks.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
SEQ = "Blues"

plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 14, "xtick.labelsize": 12,
    "ytick.labelsize": 12, "legend.fontsize": 12, "figure.titlesize": 16,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "lines.linewidth": 2, "lines.markersize": 8, "savefig.dpi": 200, "figure.dpi": 100,
    "legend.frameon": False,
})


def _save(fig, outdir, name):
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, name)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _clip_err(mean, std, lo=0.0, hi=1.0):
    """Asymmetric error bars (mean ± std) clipped to the feasible range [lo, hi]."""
    mean, std = np.asarray(mean, float), np.nan_to_num(np.asarray(std, float))
    return np.vstack([mean - np.maximum(lo, mean - std), np.minimum(hi, mean + std) - mean])


def _fmt_x(x):
    return "1/3" if abs(x - 1 / 3) < 1e-9 else f"{x:g}"


# ---------------------------------------------------------------------------
# A. Phase 1
# ---------------------------------------------------------------------------

def plot_phase1(df, outdir):
    paths = []
    alphas = sorted(df.alpha.unique())
    xs = sorted(df.x.unique())
    labels = {"egreedy": "ε-greedy (ε = 0.05)", "boltzmann": "Boltzmann / logit (τ = 0.2)"}
    for rule in ("egreedy", "boltzmann"):
        sub = df[df.rule == rule].groupby(["x", "alpha"]).cc.mean().unstack("alpha")
        sub = sub.reindex(index=xs, columns=alphas)
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.grid(False)
        im = ax.imshow(sub.values, origin="lower", cmap=SEQ, vmin=0, vmax=1, aspect="auto")
        for i, x in enumerate(xs):
            for j, a in enumerate(alphas):
                v = sub.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=12,
                        color="white" if v > 0.6 else INK)
                if rule == "boltzmann":
                    th = corollary4_delta(a, x)
                    if abs(th) < 1e-9:
                        ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, ec=PALETTE[1],
                                               lw=2, ls="--"))
                    elif th < 0:
                        ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, ec=PALETTE[1], lw=2.5))
        ax.set_xticks(range(len(alphas)), [f"{a:g}" for a in alphas])
        ax.set_yticks(range(len(xs)), [_fmt_x(x) for x in xs])
        ax.set_xlabel("learning rate α")
        ax.set_ylabel("relative punishment payoff  x = (P − S) / (R − S)")
        ax.set_title(f"Phase 1: share of mutual cooperation (CC), {labels[rule]}\n"
                     f"memoryless self-play, last 20% of rounds, mean of {df.seed.nunique()} seeds")
        cb = fig.colorbar(im, ax=ax, fraction=0.04)
        cb.set_label("CC share")
        if rule == "boltzmann":
            ax.legend(handles=[Patch(fill=False, ec=PALETTE[1], lw=2.5, label="theory: cooperation"),
                               Patch(fill=False, ec=PALETTE[1], lw=2, ls="--", label="theory: boundary (Δ = 0)")],
                      loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
        paths.append(_save(fig, outdir, f"phase1_{rule}.png"))

    # Theory map (Corollary 4, Figure 2 of the paper)
    ag = np.linspace(0.005, 1.0, 300)
    xg = np.linspace(0.005, 0.995, 300)
    D = np.array([[corollary4_delta(a, x) for a in ag] for x in xg])
    Z = np.sign(np.where(np.abs(D) < 1e-9, 0, D))
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.grid(False)
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap([PALETTE[0], "#d9d8d3", "#f3c7b5"])
    ax.pcolormesh(ag, xg, Z, cmap=cmap, vmin=-1, vmax=1, shading="auto")
    a_star = 1 - (2 / 3) ** 0.5  # z = 1 for alpha >= a_star, so Delta = 3x - 1 there
    ax.axhline(1 / 3, color=INK, ls=":", lw=1.5)
    ax.plot([a_star, 1.0], [1 / 3, 1 / 3], color=MUTED, lw=5, solid_capstyle="butt")
    ax.text(0.02, 1 / 3 + 0.015, "our trade-war game (x = 1/3): on the boundary for α ≥ 0.18",
            fontsize=12)
    ax.set_xlabel("learning rate α")
    ax.set_ylabel("relative punishment payoff  x")
    ax.set_title("Theory (Dolgopolov 2022, Corollary 4, logit rule)\n"
                 "sign of Δ: cooperation vs defection is stochastically stable")
    ax.legend(handles=[Patch(color=PALETTE[0], label="cooperation (Δ < 0)"),
                       Patch(color=MUTED, label="boundary (Δ = 0)"),
                       Patch(color="#f3c7b5", label="defection (Δ > 0)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    paths.append(_save(fig, outdir, "phase1_theory.png"))

    # Our game: CC share vs alpha
    ours = df[np.isclose(df.x, 1 / 3)]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for c, rule in enumerate(("egreedy", "boltzmann")):
        g = ours[ours.rule == rule].groupby("alpha").cc.agg(["mean", "std"])
        ax.errorbar(g.index, g["mean"], yerr=_clip_err(g["mean"], g["std"]), marker="o", capsize=4,
                    color=PALETTE[c], label=labels[rule])
    ax.set_xscale("log")
    ax.set_xticks(alphas, [f"{a:g}" for a in alphas])
    ax.minorticks_off()
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("learning rate α (log scale)")
    ax.set_ylabel("CC share (last 20% of rounds)")
    ax.set_title("Phase 1 at our trade-war payoffs (T=5, R=3, P=1, S=0)\nmean ± std over seeds")
    ax.legend(loc="upper left")
    paths.append(_save(fig, outdir, "phase1_ourgame.png"))
    return paths


# ---------------------------------------------------------------------------
# B. MemoryQ
# ---------------------------------------------------------------------------

POLICY_ORDER = ["TitForTat", "Pavlov", "Grim", "AllD", "AllC", "other"]


def plot_memory(df, outdir):
    paths = []
    sp = df[df.opponent == "self"].copy()
    sp["pol"] = np.where(sp.policy.isin(POLICY_ORDER), sp.policy, "other")
    gammas = sorted(df.gamma.unique())
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), sharey=True)
    for ax, rule, title in zip(axes, ("egreedy", "boltzmann"), ("ε-greedy", "Boltzmann")):
        sub = sp[sp.rule == rule]
        freq = sub.groupby("gamma").pol.value_counts(normalize=True).unstack(fill_value=0)
        freq = freq.reindex(index=gammas, columns=POLICY_ORDER, fill_value=0)
        bottom = np.zeros(len(gammas))
        xs = np.arange(len(gammas))
        for c, pol in enumerate(POLICY_ORDER):
            color = PALETTE[c] if pol != "other" else "#c3c2b7"
            ax.bar(xs, freq[pol].values, 0.7, bottom=bottom, color=color, label=pol,
                   edgecolor="white", linewidth=2)
            bottom += freq[pol].values
        ax.set_xticks(xs, [f"{g:g}" for g in gammas])
        ax.set_xlabel("discount factor γ")
        ax.set_title(f"{title}")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("share of learned greedy policies")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), title="memory-1 policy")
    fig.suptitle(f"MemoryQ self-play: which memory-1 policy is learned? "
                 f"(both players, {df.seed.nunique()} seeds)")
    paths.append(_save(fig, outdir, "memory_policy_freq.png"))

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    for c, ctx in enumerate(("self", "pool")):
        for ls, rule in (("-", "egreedy"), ("--", "boltzmann")):
            g = df[(df.opponent == ctx) & (df.rule == rule)].groupby("gamma").tft_agree.agg(["mean", "std"])
            xi = np.arange(len(g)) + (0.06 if rule == "boltzmann" else 0)
            ax.errorbar(xi, g["mean"],
                        yerr=_clip_err(g["mean"], g["std"]),
                        marker="o", ls=ls, capsize=4, color=PALETTE[c],
                        label=f"{'self-play' if ctx == 'self' else 'vs pool'}, "
                              f"{'ε-greedy' if rule == 'egreedy' else 'Boltzmann'}")
    ax.axhline(1.0, color=MUTED, lw=1, ls=":")
    ax.set_ylim(-0.03, 1.08)
    ax.set_xticks(range(len(gammas)), [f"{g:g}" for g in gammas])
    ax.set_xlabel("discount factor γ")
    ax.set_ylabel("TfT agreement (share of 4 states)")
    ax.set_title("TfT agreement vs γ")
    ax.legend(loc="lower left", fontsize=11)
    ax = axes[1]
    ax.grid(False)
    opps = TRAINING + ["pool", "self"]
    m = df.groupby(["opponent", "gamma"]).tft_agree.mean().unstack("gamma").reindex(opps)
    im = ax.imshow(m.values, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=12,
                    color="white" if v > 0.6 else INK)
    ax.set_xticks(range(len(gammas)), [f"{g:g}" for g in gammas])
    ax.set_yticks(range(len(opps)), [o if o != "self" else "self-play" for o in opps])
    ax.set_xlabel("discount factor γ")
    ax.set_title("TfT agreement by opponent (visited states only, both rules)")
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.suptitle("Does 1-step memory produce Tit-for-Tat?")
    paths.append(_save(fig, outdir, "memory_tft_agreement.png"))
    return paths


# ---------------------------------------------------------------------------
# C. DQN
# ---------------------------------------------------------------------------

AGENT_COLORS = {"MLP(k=1)": PALETTE[0], "MLP(k=3)": PALETTE[1], "GRU": PALETTE[2],
                "GRU (trained with noise)": PALETTE[3]}


def plot_training(log, outdir):
    log = log[log.noise == 0]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    n = log[log.type == "train"].match.max() + 1
    win = max(5, n // 30)
    lims = []
    for tag, color in AGENT_COLORS.items():
        tr = log[(log.agent == tag) & (log.type == "train")]
        if tr.empty:
            continue
        curves = np.array([g.sort_values("match").payoff.rolling(win, min_periods=1).mean().values
                           for _, g in tr.groupby("seed")])
        mu, sd = curves.mean(0), curves.std(0)
        x = np.arange(len(mu))
        lims.append((mu[win:].min(), mu[win:].max()))
        axes[0].plot(x, mu, color=color, label=tag)
        axes[0].fill_between(x, mu - sd, mu + sd, color=color, alpha=0.15, lw=0)
        va = log[(log.agent == tag) & (log.type == "val")].groupby("match").payoff.agg(["mean", "std"])
        axes[1].errorbar(va.index, va["mean"], yerr=_clip_err(va["mean"], va["std"], 0, 5), color=color, marker="o",
                         markersize=5, capsize=3, label=tag)
    axes[0].set_ylim(min(a for a, _ in lims) - 0.3, max(b for _, b in lims) + 0.3)
    axes[0].set_title(f"Training payoff (ε-greedy play, rolling mean of {win} matches)")
    axes[0].set_xlabel("training match")
    axes[0].set_ylabel("payoff per round")
    axes[1].set_title("Validation payoff (greedy, training opponents)")
    axes[1].set_xlabel("training match")
    axes[1].set_ylabel("payoff per round")
    for ax in axes:
        ax.legend(loc="lower right")
    fig.suptitle(f"DQN training curves (mean ± std over {log.seed.nunique()} seeds)")
    return [_save(fig, outdir, "training_curves.png")]


def plot_dqn_eval(ev, outdir):
    ev = ev[ev.noise == 0]
    tags = [t for t in AGENT_COLORS if t in set(ev.agent)]
    fig, axes = plt.subplots(3, 1, figsize=(15, 13), sharex=True)
    xs = np.arange(len(ALL_STRATEGIES))
    w = 0.8 / len(tags)
    metrics = [("payoff", "payoff per round"), ("coop", "cooperation rate"),
               ("tft_agree", "TfT agreement")]
    for ax, (col, lab) in zip(axes, metrics):
        for c, tag in enumerate(tags):
            g = ev[ev.agent == tag].groupby("opponent")[col].agg(["mean", "std"]).reindex(ALL_STRATEGIES)
            hi = 5.0 if col == "payoff" else 1.0
            ax.bar(xs + (c - (len(tags) - 1) / 2) * w, g["mean"], w * 0.92,
                   yerr=_clip_err(g["mean"], g["std"], 0, hi),
                   color=AGENT_COLORS[tag], label=tag, capsize=3, error_kw={"lw": 1.2, "ecolor": INK2})
        ax.axvspan(len(TRAINING) - 0.5, len(ALL_STRATEGIES) - 0.5, color="#f0efec", zorder=0)
        ax.set_ylabel(lab)
        ax.grid(axis="x", visible=False)
    axes[0].text(len(TRAINING) + 0.5, axes[0].get_ylim()[1] * 0.97, "held-out", ha="center",
                 va="top", fontsize=13, color=INK2)
    axes[0].legend(loc="lower center", ncol=len(tags), bbox_to_anchor=(0.5, 1.02))
    axes[-1].set_xticks(xs, [n + ("\n(held-out)" if n in HELD_OUT else "") for n in ALL_STRATEGIES],
                        rotation=0)
    axes[-1].tick_params(axis="x", labelsize=11)
    fig.suptitle("Frozen DQN agents vs every opponent (mean ± std over seeds)", y=0.995)
    return [_save(fig, outdir, "dqn_vs_opponents.png")]


# ---------------------------------------------------------------------------
# D. Noise
# ---------------------------------------------------------------------------

def plot_noise(df, outdir):
    sp = df[df.context == "selfplay"]
    refs = {"TitForTat": ("-", "o"), "Pavlov": ("--", "s"), "GenerousTFT": (":", "^")}
    tab = [a for a in sp.agent.unique() if a.startswith("Memory")]
    nn = [a for a in AGENT_COLORS if a in set(sp.agent)]
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), sharey=True)
    for ax, group, title in ((axes[0], tab, "Tabular agents"), (axes[1], nn, "Neural agents (DQN)")):
        for name, (ls, mk) in refs.items():
            g = sp[sp.agent == name].groupby("noise").coop.agg(["mean", "std"])
            ax.errorbar(g.index, g["mean"], yerr=_clip_err(g["mean"], g["std"]), color=MUTED, ls=ls,
                        marker=mk, capsize=3, label=f"{name} (reference)")
        for c, name in enumerate(sorted(group) if group is tab else group):
            g = sp[sp.agent == name].groupby("noise").coop.agg(["mean", "std"])
            color = PALETTE[4 + c % 4] if group is tab else AGENT_COLORS[name]
            ax.errorbar(g.index, g["mean"], yerr=_clip_err(g["mean"], g["std"]), color=color,
                        marker="o", capsize=4, label=name.replace("eps-greedy", "ε-greedy")
                        .replace("alpha", "α"))
        ax.set_title(title)
        ax.set_xlabel("observation noise ε (probability of misreading a move)")
        ax.set_xticks(sorted(sp.noise.unique()))
        ax.set_ylim(-0.03, 1.05)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=11)
    axes[0].set_ylabel("cooperation rate in self-play")
    fig.suptitle("Effect of noise on cooperation (self-play, mean ± std over seeds)")
    return [_save(fig, outdir, "noise.png")]


# ---------------------------------------------------------------------------
# E. Tournament and PCA
# ---------------------------------------------------------------------------

def plot_tournament(df, outdir):
    rank = df.drop_duplicates("player").sort_values("rank")
    names = list(rank.player)
    mat = df.pivot(index="player", columns="opponent", values="payoff").reindex(index=names, columns=names)
    fig, axes = plt.subplots(1, 2, figsize=(21, 9), gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.55})
    ax = axes[0]
    ax.grid(False)
    im = ax.imshow(mat.values, cmap=SEQ, vmin=0, vmax=5, aspect="auto")
    for i in range(len(names)):
        for j in range(len(names)):
            v = mat.values[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=12,
                    color="white" if v > 3.2 else INK)
    ax.set_xticks(range(len(names)), names, rotation=50, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("opponent")
    ax.set_ylabel("player")
    ax.set_title("Payoff per round of row player vs column player")
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label="payoff per round")
    ax = axes[1]
    learned = {"MemoryQ", "MLP(k=1)", "MLP(k=3)", "GRU"}
    colors = [PALETTE[2] if n in learned else (PALETTE[1] if n in HELD_OUT else PALETTE[0]) for n in names]
    ax.barh(range(len(names)), rank.mean_payoff, color=colors, height=0.7)
    for i, v in enumerate(rank.mean_payoff):
        ax.text(v + 0.03, i, f"{v:.2f}", va="center", fontsize=12)
    ax.set_yticks(range(len(names)), [f"{k}. {n}" for k, n in zip(rank["rank"], names)])
    ax.invert_yaxis()
    ax.set_xlim(0, max(rank.mean_payoff) * 1.15)
    ax.set_xlabel("mean payoff per round (all opponents incl. self)")
    ax.set_title("Ranking")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color=PALETTE[0], label="training strategy"),
                       Patch(color=PALETTE[1], label="held-out strategy"),
                       Patch(color=PALETTE[2], label="learned agent")],
              loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    fig.suptitle("Round-robin tournament (no noise)")
    return [_save(fig, outdir, "tournament.png")]


def plot_pca(df, outdir):
    colors = PALETTE + [INK2]
    fig, ax = plt.subplots(figsize=(11, 8))
    rng = np.random.default_rng(0)
    for c, name in enumerate(ALL_STRATEGIES):
        g = df[df.opponent == name]
        jit = rng.normal(0, 0.01, (len(g), 2)) * (df[["pc1", "pc2"]].std().values)
        ax.scatter(g.pc1 + jit[:, 0], g.pc2 + jit[:, 1], s=28, alpha=0.55, color=colors[c],
                   marker="X" if name in HELD_OUT else "o", edgecolors="white", linewidths=0.4,
                   label=name + (" (held-out)" if name in HELD_OUT else ""))
    e1, e2 = df.evr1.iloc[0], df.evr2.iloc[0]
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.set_title(f"PCA of GRU hidden states, coloured by opponent\n"
                 f"explained variance: PC1 {e1:.0%}, PC2 {e2:.0%}")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), markerscale=1.5)
    return [_save(fig, outdir, "pca_gru.png")]


# ---------------------------------------------------------------------------
# F. Supervised (Stage 1)
# ---------------------------------------------------------------------------

SUP_COLORS = {"GRU": PALETTE[2], "MLP(k=1)": PALETTE[0], "MLP(k=3)": PALETTE[1], "MLP(k=5)": PALETTE[6]}


def plot_supervised(summ, byr, conf, outdir):
    paths = []
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    ax = axes[0]
    metrics = [("next_move_acc_test", "next move\n(training opponents)"),
               ("next_move_acc_heldout", "next move\n(held-out opponents)"),
               ("strategy_acc_final_test", "strategy class\n(last round)")]
    models = [m for m in SUP_COLORS if m in set(summ.model)]
    w = 0.8 / len(models)
    for c, m in enumerate(models):
        g = summ[summ.model == m]
        mu = [g[k].mean() for k, _ in metrics]
        sd = [g[k].std() for k, _ in metrics]
        ax.bar(np.arange(3) + (c - (len(models) - 1) / 2) * w, mu, w * 0.92,
               yerr=_clip_err(mu, sd), capsize=3, error_kw={"lw": 1.2, "ecolor": INK2},
               color=SUP_COLORS[m], label=m)
    ax.set_xticks(range(3), [lab for _, lab in metrics])
    ax.set_ylim(0, 1.2)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("accuracy (test set)")
    ax.set_title("Prediction accuracy")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=4, fontsize=11, columnspacing=1.0, handlelength=1.5)
    ax = axes[1]
    for m in models:
        g = byr[byr.model == m].groupby("round").strategy_acc.mean()
        g = g[g.index < 40]
        ax.plot(g.index + 1, g.values, color=SUP_COLORS[m], label=m)
    ax.axhline(1 / len(TRAINING), color=MUTED, ls=":", lw=1.5)
    ax.text(1, 1 / len(TRAINING) - 0.05, "chance (1/7)", color=INK2, fontsize=12)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("round of the match")
    ax.set_ylabel("strategy classification accuracy")
    ax.set_title("Identifying the opponent as the match unfolds")
    ax.legend(loc="upper left", ncol=2)
    fig.suptitle(f"Stage 1: supervised prediction from the move history "
                 f"(mean over {summ.seed.nunique()} seeds)")
    paths.append(_save(fig, outdir, "supervised_accuracy.png"))

    g = conf[conf.model == "GRU"]
    rows = TRAINING + HELD_OUT
    cm = pd.crosstab(g.true, g.pred, normalize="index").reindex(index=rows, columns=TRAINING, fill_value=0)
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.grid(False)
    im = ax.imshow(cm.values, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=12,
                    color="white" if v > 0.6 else INK)
    ax.axhline(len(TRAINING) - 0.5, color=INK, lw=2)
    ax.set_xticks(range(len(TRAINING)), TRAINING, rotation=40, ha="right")
    ax.set_yticks(range(len(rows)), [r + (" (held-out)" if r in HELD_OUT else "") for r in rows])
    ax.set_xlabel("predicted strategy")
    ax.set_ylabel("true opponent strategy")
    ax.set_title("GRU strategy classification at the last round (row-normalised)")
    fig.colorbar(im, ax=ax, fraction=0.04)
    paths.append(_save(fig, outdir, "supervised_confusion.png"))
    return paths

