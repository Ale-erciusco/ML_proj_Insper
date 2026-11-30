"""One function per experiment (A-F). Each returns DataFrames and writes nothing itself;
run_all.py handles files, caching and plotting.

A  Phase 1: memoryless self-play sweep (alpha x relative punishment payoff x rule)
B  MemoryQ (1-step memory) vs each opponent and in self-play, sweep over gamma
C  MLP-DQN (k=1, k=3) and GRU-DQN trained against the opponent pool, evaluated frozen
D  Noise: cooperation under misread moves
E  Round-robin tournament + PCA of GRU hidden states
F  Stage 1 of the proposal: supervised next-move prediction and strategy classification
"""
import atexit
import copy
import os
import random
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA

from src.agents import (DQNAgent, GRUPredictor, MemorylessQ, MemoryQ, MLPPredictor,
                        batch_memoryless_selfplay, classify_policy, corollary4_delta,
                        corollary4_prediction, memory_state, mlp_states, onehot_history,
                        tft_agreement)
from src.game import PAYOFF, match_length, observe, play_match, set_seed, tft_move
from src.strategies import ALL_STRATEGIES, HELD_OUT, TRAINING, MemoryOne, make_strategy

CONFIGS = {
    "full": dict(
        seeds=5, nn_seeds=5,
        p1_rounds=200_000, p1_alphas=[0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0],
        p1_x=[0.1, 0.2, 0.3, 1 / 3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        mem_matches=10_000, mem_gammas=[0.0, 0.5, 0.9, 0.95, 0.99], mem_eval_matches=200,
        dqn_matches=3000, dqn_matches_gru=4500, val_every=150, val_matches=5, eval_matches=100,
        noise_levels=[0.0, 0.05, 0.10], noise_rounds=100_000, noise_eval_matches=200,
        noise_retrain_seeds=3,
        tourn_matches=50, pca_matches=30,
        sup_matches=20_000, sup_epochs=20, sup_heldout_matches=2000,
    ),
    "quick": dict(
        seeds=2, nn_seeds=2,
        p1_rounds=6_000, p1_alphas=[0.1, 1.0], p1_x=[0.2, 1 / 3, 0.6],
        mem_matches=300, mem_gammas=[0.0, 0.95], mem_eval_matches=10,
        dqn_matches=120, dqn_matches_gru=120, val_every=40, val_matches=2, eval_matches=8,
        noise_levels=[0.0, 0.10], noise_rounds=3_000, noise_eval_matches=10,
        noise_retrain_seeds=1,
        tourn_matches=3, pca_matches=3,
        sup_matches=600, sup_epochs=2, sup_heldout_matches=100,
    ),
}

EPS, TAU = 0.05, 0.2  # Phase 1 exploration (epsilon-greedy / Boltzmann temperature)
# MemoryQ: step size 1/n(s,a)^0.7 (floor 0.005), eps-greedy eps, Boltzmann tau0 / (1 - gamma*delta)
MEM_ALPHA, MEM_POWER, MEM_EPS, MEM_TAU0 = 1.0, 0.7, 0.1, 0.3
NN_TAGS = {"MLP(k=1)": ("mlp", 1), "MLP(k=3)": ("mlp", 3), "GRU": ("gru", 1)}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _init_worker():
    torch.set_num_threads(1)


_POOL = None


def _get_pool():
    """One process pool shared by all experiments (spawning workers is slow on Windows)."""
    global _POOL
    if _POOL is None:
        workers = max(1, (os.cpu_count() or 2) - 1)
        _POOL = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker)
        atexit.register(_POOL.shutdown)
    return _POOL


def parallel_map(fn, jobs, workers=None):
    """Run fn(*job) for every job in worker processes (results in job order).
    workers=1 (or a single job) runs in this process."""
    jobs = list(jobs)
    if workers == 1 or len(jobs) <= 1:
        return [fn(*j) for j in jobs]
    return list(_get_pool().map(_star_call, [(fn, j) for j in jobs]))


def _star_call(fn_job):
    fn, job = fn_job
    return fn(*job)


def payoffs_for_x(x: float):
    """T, R, P, S with T=5, R=3, S=0 and P set so that (P-S)/(R-S) = x."""
    return 5.0, 3.0, 3.0 * x, 0.0


def summarize(hists, player=1):
    """Round-weighted payoff per round, cooperation rate and TfT agreement over matches."""
    me, ob, pay = (("move1", "obs1", "payoff1") if player == 1 else ("move2", "obs2", "payoff2"))
    n = p = c = t = 0
    for h in hists:
        obs = []
        for r in h:
            p += r[pay]
            c += r[me] == "C"
            t += r[me] == tft_move(obs)
            obs.append(r[ob])
            n += 1
    return {"payoff": p / n, "coop": c / n, "tft_agree": t / n, "rounds": n}


def evaluate(agent, opponents, n_matches, noise=0.0, seed=0):
    """Frozen evaluation against each named opponent; same match lengths for every agent."""
    rows = []
    for j, name in enumerate(opponents):
        rng = random.Random(1_000_003 * (seed + 1) + 7919 * j)
        opp = make_strategy(name, rng)
        hists = [play_match(agent, opp, noise=noise, rng=rng) for _ in range(n_matches)]
        rows.append({"opponent": name, **summarize(hists)})
    return rows


def selfplay(p1, p2, n_matches, noise, seed):
    rng = random.Random(seed)
    hists = [play_match(p1, p2, noise=noise, rng=rng) for _ in range(n_matches)]
    a, b = summarize(hists, 1), summarize(hists, 2)
    return {"coop": (a["coop"] + b["coop"]) / 2, "payoff": (a["payoff"] + b["payoff"]) / 2}


# ---------------------------------------------------------------------------
# A. Phase 1 sweep
# ---------------------------------------------------------------------------

def _phase1_batch(rule, cells, n_rounds, seed):
    alphas = [a for a, _ in cells]
    pays = [payoffs_for_x(x) for _, x in cells]
    out, _ = batch_memoryless_selfplay(alphas, [rule == "boltzmann"] * len(cells), pays,
                                       n_rounds=2 * n_rounds, seed=seed, eps=EPS, tau=TAU,
                                       windows=(0.5, 1.0))
    rows = []
    for i, (a, x) in enumerate(cells):
        rows.append({"alpha": a, "x": x, "rule": rule, "seed": seed,
                     "cc": out[0.5]["cc"][i], "mixed": out[0.5]["mixed"][i], "dd": out[0.5]["dd"][i],
                     "cc_2x": out[1.0]["cc"][i], "dd_2x": out[1.0]["dd"][i],
                     "delta": corollary4_delta(a, x), "theory": corollary4_prediction(a, x)})
    return rows


def exp_phase1(cfg):
    """Two MemorylessQ agents, one continuous run of p1_rounds (and a 2x run for the
    run-length check: the same random stream, continued). Shares over the last 20%."""
    cells = [(a, x) for a in cfg["p1_alphas"] for x in cfg["p1_x"]]
    jobs = [(rule, cells, cfg["p1_rounds"], s) for rule in ("egreedy", "boltzmann")
            for s in range(cfg["seeds"])]
    res = parallel_map(_phase1_batch, jobs)
    df = pd.DataFrame([r for rows in res for r in rows])
    df["rounds"] = cfg["p1_rounds"]
    return df


# ---------------------------------------------------------------------------
# B. MemoryQ (1-step memory)
# ---------------------------------------------------------------------------

def run_memory_job(opponent, gamma, rule, seed, n_matches, n_eval, noise=0.0):
    """Train MemoryQ vs `opponent` (a strategy name, 'pool' or 'self'), then evaluate frozen."""
    set_seed(seed)
    rng = random.Random(seed * 1_000_003 + int(gamma * 1000) + zlib.crc32(opponent.encode()))

    def mk():
        return MemoryQ(MEM_ALPHA, gamma, rule, MEM_EPS, MEM_TAU0, alpha_power=MEM_POWER,
                       rng=random.Random(rng.getrandbits(64)))

    agent = mk()
    agent2 = mk() if opponent == "self" else None
    pool = {n: make_strategy(n, rng) for n in TRAINING}
    tail_start = int(0.8 * n_matches)
    tail_c = tail_n = 0
    for m in range(n_matches):
        opp = None if agent2 else pool[rng.choice(TRAINING) if opponent == "pool" else opponent]
        if opp:
            opp.reset()
        L = match_length(rng)
        my1, ob1, my2, ob2 = [], [], [], []
        for t in range(L):
            s1 = memory_state(my1, ob1)
            a1 = agent.act(s1)
            if agent2:
                s2 = memory_state(my2, ob2)
                a2 = agent2.act(s2)
            else:
                a2 = opp.act(my2, ob2)
            o1, o2 = observe(a2, noise, rng), observe(a1, noise, rng)
            r1, r2 = PAYOFF[(a1, a2)]
            my1.append(a1); ob1.append(o1); my2.append(a2); ob2.append(o2)
            done = t == L - 1
            agent.update(s1, a1, r1, a1 + o1, done)
            if agent2:
                agent2.update(s2, a2, r2, a2 + o2, done)
            if m >= tail_start:
                tail_c += (a1 == "C") + (agent2 is not None and a2 == "C")
                tail_n += 1 + (agent2 is not None)
    # frozen evaluation
    agent.greedy = True
    if agent2:
        agent2.greedy = True
        ev = selfplay(agent, agent2, n_eval, noise, seed + 99)
    else:
        names = TRAINING if opponent == "pool" else [opponent]
        ev_rows = [evaluate(agent, [n], n_eval, noise, seed)[0] for n in names]
        ev = {"coop": np.mean([r["coop"] for r in ev_rows]),
              "payoff": np.mean([r["payoff"] for r in ev_rows])}
    rows = []
    for player, ag in ((1, agent), (2, agent2)):
        if ag is None:
            continue
        code = ag.policy_code()
        rows.append({"opponent": opponent, "gamma": gamma, "rule": rule, "seed": seed,
                     "player": player, "noise": noise, "start": ag.greedy_policy()["start"],
                     "policy_code": code, "policy": classify_policy(code),
                     "tft_agree": tft_agreement(code), "train_coop_last20": tail_c / tail_n,
                     "eval_coop": ev["coop"], "eval_payoff": ev["payoff"]})
    return rows


def exp_memory(cfg):
    opps = TRAINING + ["pool", "self"]
    jobs = [(o, g, r, s, cfg["mem_matches"], cfg["mem_eval_matches"])
            for o in opps for g in cfg["mem_gammas"] for r in ("egreedy", "boltzmann")
            for s in range(cfg["seeds"])]
    res = parallel_map(run_memory_job, jobs)
    return pd.DataFrame([r for rows in res for r in rows])


# ---------------------------------------------------------------------------
# C. DQN agents
# ---------------------------------------------------------------------------

def model_path(model_dir, tag, seed, noise=0.0):
    safe = tag.replace("(", "").replace(")", "").replace("=", "").replace(",", "")
    suffix = f"_noise{noise:.2f}" if noise > 0 else ""
    return os.path.join(model_dir, f"{safe}{suffix}_s{seed}.pt")


def make_dqn(tag, seed=0):
    kind, k = NN_TAGS[tag]
    return DQNAgent(kind, k, target_sync=500 if kind == "mlp" else 200, seed=seed)


def load_dqn(tag, path):
    agent = make_dqn(tag)
    agent.net.load_state_dict(torch.load(path, weights_only=True))
    agent.eps = 0.0
    return agent


def train_dqn(tag, seed, n_matches, val_every, val_matches, noise=0.0, eps_decay_frac=0.6):
    """Train one DQN against opponents sampled from the training pool.
    Returns (agent with best-validation weights, log rows)."""
    set_seed(seed)
    rng = random.Random(seed * 7_919 + 1)
    agent = make_dqn(tag, seed)
    pool = {n: make_strategy(n, rng) for n in TRAINING}
    best, best_state, log = -np.inf, None, []
    for m in range(n_matches):
        agent.eps = max(0.05, 1.0 - 0.95 * m / (eps_decay_frac * n_matches))
        name = rng.choice(TRAINING)
        hist = play_match(agent, pool[name], noise=noise, rng=rng)
        rewards = [h["payoff1"] for h in hist]
        agent.end_match([h["move1"] for h in hist], [h["obs1"] for h in hist], rewards)
        n_upd = 1 if agent.kind == "gru" else max(1, len(hist) // 4)
        for _ in range(n_upd):
            agent.update()
        log.append({"agent": tag, "seed": seed, "noise": noise, "type": "train", "match": m,
                    "payoff": float(np.mean(rewards)), "eps": agent.eps})
        if (m + 1) % val_every == 0 or m == n_matches - 1:
            eps, agent.eps = agent.eps, 0.0
            rows = evaluate(agent, TRAINING, val_matches, noise, seed=10_000 + seed)
            val = float(np.mean([r["payoff"] for r in rows]))
            agent.eps = eps
            log.append({"agent": tag, "seed": seed, "noise": noise, "type": "val", "match": m,
                        "payoff": val, "eps": eps})
            if val > best:
                best, best_state = val, copy.deepcopy(agent.net.state_dict())
    agent.net.load_state_dict(best_state)
    agent.eps = 0.0
    return agent, log


def dqn_job(tag, seed, cfg, model_dir, noise=0.0):
    n_matches = cfg["dqn_matches_gru"] if tag == "GRU" else cfg["dqn_matches"]
    agent, log = train_dqn(tag, seed, n_matches, cfg["val_every"], cfg["val_matches"], noise=noise)
    os.makedirs(model_dir, exist_ok=True)
    torch.save(agent.net.state_dict(), model_path(model_dir, tag, seed, noise))
    ev = evaluate(agent, ALL_STRATEGIES, cfg["eval_matches"], noise=noise, seed=seed)
    code = agent.greedy_memory1_code()
    for r in ev:
        r.update({"agent": tag, "seed": seed, "noise": noise,
                  "held_out": r["opponent"] in HELD_OUT, "memory1_code": code})
    return ev, log


def exp_dqn(cfg, model_dir):
    # longest jobs (GRU) first so the process pool packs well
    jobs = [(tag, s, cfg, model_dir) for tag in reversed(list(NN_TAGS)) for s in range(cfg["nn_seeds"])]
    res = parallel_map(dqn_job, jobs)
    ev = pd.DataFrame([r for e, _ in res for r in e])
    log = pd.DataFrame([r for _, lg in res for r in lg])
    return ev, log


def ensure_models(cfg, model_dir, tags=tuple(NN_TAGS), noises=(0.0,), seeds=None):
    """Load-or-train: retrain any missing checkpoint (e.g. after a fresh clone)."""
    seeds = range(cfg["nn_seeds"]) if seeds is None else seeds
    missing = [(t, s, cfg, model_dir, nz) for t in tags for nz in noises for s in seeds
               if not os.path.exists(model_path(model_dir, t, s, nz))]
    if missing:
        print(f"  training {len(missing)} missing DQN checkpoint(s)")
        return parallel_map(dqn_job, missing)
    return []


def mlp_memoryq_sanity(cfg, mem_df, dqn_df):
    """Compare MLP(k=1) greedy memory-1 policies with MemoryQ trained vs the same pool at
    gamma = 0.95. Reference = most common eps-greedy MemoryQ policy (the DQNs explore with
    eps-greedy too); agreement = share of the 4 states (CC, CD, DC, DD) with the same move."""
    mq = mem_df[(mem_df.opponent == "pool") & (np.isclose(mem_df.gamma, 0.95))]
    ref = Counter(mq[mq.rule == "egreedy"].policy_code).most_common(1)[0][0]
    mlp = dqn_df[dqn_df.agent == "MLP(k=1)"].drop_duplicates("seed")
    rows = [{"agent": f"MemoryQ (pool, gamma=0.95, {r.rule})", "seed": r.seed,
             "code": r.policy_code} for r in mq.itertuples()]
    rows += [{"agent": "MLP(k=1)", "seed": r.seed, "code": r.memory1_code} for r in mlp.itertuples()]
    df = pd.DataFrame(rows)
    df["reference"] = ref
    df["state_agreement"] = [sum(a == b for a, b in zip(c, ref)) / 4 for c in df.code]
    return df


# ---------------------------------------------------------------------------
# D. Noise
# ---------------------------------------------------------------------------

def memoryless_noise_job(alpha, rule, noise, seed, n_rounds):
    """MemorylessQ self-play under observation noise (the agents never look at moves,
    so noise should not matter: a control line). Cooperation over the last 20%."""
    rng = random.Random(seed * 31 + 5)
    T, R, P, S = PAYOFF[("D", "C")][0], PAYOFF[("C", "C")][0], PAYOFF[("D", "D")][0], PAYOFF[("C", "D")][0]
    agents = [MemorylessQ(alpha, rule, EPS, TAU, (rng.uniform(S, R), rng.uniform(P, T)),
                          rng=random.Random(rng.getrandbits(64))) for _ in range(2)]
    c = n = 0
    pay = 0.0
    for t in range(n_rounds):
        a1, a2 = agents[0].act(), agents[1].act()
        observe(a2, noise, rng)  # observations are drawn but ignored by the agents
        observe(a1, noise, rng)
        r1, r2 = PAYOFF[(a1, a2)]
        agents[0].update(a1, r1)
        agents[1].update(a2, r2)
        if t >= 0.8 * n_rounds:
            c += (a1 == "C") + (a2 == "C")
            pay += r1 + r2
            n += 2
    return {"coop": c / n, "payoff": pay / n}


def dqn_noise_eval(tag, path, seed, noise, n_eval, label=None):
    agent = load_dqn(tag, path)
    sp = selfplay(agent, agent.clone(), n_eval, noise, seed + 500)
    pool = evaluate(agent, ALL_STRATEGIES, max(1, n_eval // 10), noise, seed)
    label = label or tag
    return [{"agent": label, "context": "selfplay", "noise": noise, "seed": seed, **sp},
            {"agent": label, "context": "pool", "noise": noise, "seed": seed,
             "coop": np.mean([r["coop"] for r in pool]),
             "payoff": np.mean([r["payoff"] for r in pool])}]


def _noise_task(kind, *args):
    if kind == "memoryless":
        alpha, rule, noise, seed, n_rounds, label = args
        return [{"agent": label, "context": "selfplay", "noise": noise, "seed": seed,
                 **memoryless_noise_job(alpha, rule, noise, seed, n_rounds)}]
    if kind == "memoryq":
        rule, noise, seed, n_matches, n_eval, label = args
        rows = run_memory_job("self", 0.95, rule, seed, n_matches, n_eval, noise)
        return [{"agent": label, "context": "selfplay", "noise": noise, "seed": seed,
                 "coop": rows[0]["eval_coop"], "payoff": rows[0]["eval_payoff"]}]
    if kind == "reference":
        name, noise, seed, n_eval = args
        rng = random.Random(seed)
        sp = selfplay(make_strategy(name, rng), make_strategy(name, rng), n_eval, noise, seed + 1)
        return [{"agent": name, "context": "selfplay", "noise": noise, "seed": seed, **sp}]
    if kind == "dqn":
        tag, path, seed, noise, n_eval, label = args
        return dqn_noise_eval(tag, path, seed, noise, n_eval, label)
    raise ValueError(kind)


def exp_noise(cfg, phase1_df, model_dir):
    ensure_models(cfg, model_dir)
    noise_levels = [n for n in cfg["noise_levels"] if n > 0]
    retrain_seeds = range(cfg["noise_retrain_seeds"])
    ensure_models(cfg, model_dir, tags=("GRU",), noises=noise_levels, seeds=retrain_seeds)
    ours = phase1_df[np.isclose(phase1_df.x, 1 / 3)]
    best = ours.groupby(["rule", "alpha"]).cc.mean().reset_index()
    best_alpha = {r: float(g.sort_values(["cc", "alpha"]).iloc[-1].alpha) for r, g in best.groupby("rule")}
    rule_lbl = {"egreedy": "eps-greedy", "boltzmann": "Boltzmann"}
    tasks = []
    for nz in cfg["noise_levels"]:
        for s in range(cfg["seeds"]):
            for rule, a in best_alpha.items():
                tasks.append(("memoryless", a, rule, nz, s, cfg["noise_rounds"],
                              f"Memoryless {rule_lbl[rule]} (alpha={a:g})"))
                tasks.append(("memoryq", rule, nz, s, cfg["mem_matches"], cfg["noise_eval_matches"],
                              f"MemoryQ {rule_lbl[rule]}"))
            for name in ("TitForTat", "Pavlov", "GenerousTFT"):
                tasks.append(("reference", name, nz, s, cfg["noise_eval_matches"]))
        for s in range(cfg["nn_seeds"]):
            for tag in NN_TAGS:
                tasks.append(("dqn", tag, model_path(model_dir, tag, s), s, nz,
                              cfg["noise_eval_matches"], tag))
        for s in retrain_seeds:
            path = model_path(model_dir, "GRU", s, nz)
            tasks.append(("dqn", "GRU", path, s, nz, cfg["noise_eval_matches"],
                          "GRU (trained with noise)"))
    res = parallel_map(_noise_task, tasks)
    return pd.DataFrame([r for rows in res for r in rows])


# ---------------------------------------------------------------------------
# E. Tournament and PCA
# ---------------------------------------------------------------------------

def _entrant(spec, seed, rng):
    kind, val = spec
    if kind == "strategy":
        return make_strategy(val, rng)
    if kind == "memory1":
        return MemoryOne(val, name="MemoryQ")
    tag, model_dir = val
    return load_dqn(tag, model_path(model_dir, tag, seed % 10_000))


def _tourn_pair(i, j, specs, n_matches, n_seeds):
    tot1 = tot2 = n = 0
    for s in range(n_seeds):
        rng = random.Random(100_000 * s + 101 * i + j)
        p1 = _entrant(specs[i], s, rng)
        p2 = _entrant(specs[j], s, rng)  # a separate instance, also when i == j
        for _ in range(n_matches):
            h = play_match(p1, p2, rng=rng)
            tot1 += sum(r["payoff1"] for r in h)
            tot2 += sum(r["payoff2"] for r in h)
            n += len(h)
    return {"i": i, "j": j, "payoff_ij": tot1 / n, "payoff_ji": tot2 / n}


def exp_tournament(cfg, mem_df, model_dir):
    ensure_models(cfg, model_dir)
    mq = mem_df[(mem_df.opponent == "pool") & np.isclose(mem_df.gamma, 0.95)]
    code = Counter(mq.policy_code).most_common(1)[0][0]
    start = Counter(mq.start).most_common(1)[0][0]
    code = code.replace("?", "C")  # unvisited state: the untrained tie-break move
    policy = {"start": start, "CC": code[0], "CD": code[1], "DC": code[2], "DD": code[3]}
    names = list(ALL_STRATEGIES) + ["MemoryQ", *NN_TAGS]
    specs = [("strategy", n) for n in ALL_STRATEGIES] + [("memory1", policy)]
    specs += [("dqn", (tag, model_dir)) for tag in NN_TAGS]
    pairs = [(i, j, specs, cfg["tourn_matches"], cfg["nn_seeds"])
             for i in range(len(specs)) for j in range(i, len(specs))]
    res = parallel_map(_tourn_pair, pairs)
    mat = np.zeros((len(specs), len(specs)))
    for r in res:
        mat[r["i"], r["j"]] = r["payoff_ij"]
        mat[r["j"], r["i"]] = r["payoff_ji"] if r["i"] != r["j"] else (r["payoff_ij"] + r["payoff_ji"]) / 2
    rows = []
    for a, na in enumerate(names):
        for b, nb in enumerate(names):
            rows.append({"player": na, "opponent": nb, "payoff": mat[a, b]})
    df = pd.DataFrame(rows)
    rank = df.groupby("player").payoff.mean().sort_values(ascending=False)
    df["mean_payoff"] = df.player.map(rank)
    df["rank"] = df.player.map({n: k + 1 for k, n in enumerate(rank.index)})
    df["memoryq_policy"] = start + "/" + code
    return df


def exp_pca(cfg, model_dir, seed=0):
    ensure_models(cfg, model_dir)
    agent = load_dqn("GRU", model_path(model_dir, "GRU", seed))
    H, labels, rounds = [], [], []
    for j, name in enumerate(ALL_STRATEGIES):
        rng = random.Random(555 + j)
        opp = make_strategy(name, rng)
        for _ in range(cfg["pca_matches"]):
            agent.reset()
            opp.reset()
            L = match_length(rng)
            my1, ob1, my2, ob2 = [], [], [], []
            for t in range(L):
                a1 = agent.act(my1, ob1)
                H.append(agent.last_hidden)
                labels.append(name)
                rounds.append(t)
                a2 = opp.act(my2, ob2)
                my1.append(a1); ob1.append(a2); my2.append(a2); ob2.append(a1)
    H = np.array(H)
    pca = PCA(n_components=2, random_state=0)
    Z = pca.fit_transform(H)
    df = pd.DataFrame({"pc1": Z[:, 0], "pc2": Z[:, 1], "opponent": labels, "round": rounds})
    df["evr1"], df["evr2"] = pca.explained_variance_ratio_
    return df


# ---------------------------------------------------------------------------
# F. Stage 1: supervised prediction of the opponent (proposal's core stage)
# ---------------------------------------------------------------------------

def make_sup_dataset(n_matches, rng, opponents=TRAINING, max_len=60):
    """Matches between a focal strategy (uniform over TRAINING) and an opponent.
    Returns list of (onehots (L,4), opp moves (L,) 1 = C, class index)."""
    data = []
    for _ in range(n_matches):
        f = make_strategy(rng.choice(TRAINING), rng)
        oname = rng.choice(list(opponents))
        o = make_strategy(oname, rng)
        h = play_match(f, o, rng=rng)[:max_len]
        x = onehot_history([r["move1"] for r in h], [r["obs1"] for r in h])
        y = np.array([r["move2"] == "C" for r in h], np.float32)
        data.append((x, y, TRAINING.index(oname) if oname in TRAINING else -1, oname))
    return data


def _sup_batch(items, model_kind, k):
    L = max(len(it[1]) for it in items)
    B = len(items)
    dim = 4 if model_kind == "gru" else 4 * k
    X = np.zeros((B, L, dim), np.float32)
    Y = np.zeros((B, L), np.float32)
    M = np.zeros((B, L), np.float32)
    C = np.zeros(B, np.int64)
    for b, (x, y, c, _) in enumerate(items):
        n = len(y)
        if model_kind == "gru":
            X[b, 1:n] = x[:n - 1]  # input t = round t-1
        else:
            X[b, :n] = mlp_states(x, k)[:n]
        Y[b, :n], M[b, :n], C[b] = y, 1.0, max(c, 0)
    return tuple(map(torch.from_numpy, (X, Y, M, C)))


def _sup_forward(model, batch):
    X, Y, M, C = batch
    move_logit, cls_logit = model(X)
    lm = (F.binary_cross_entropy_with_logits(move_logit, Y, reduction="none") * M).sum() / M.sum()
    ce = F.cross_entropy(cls_logit.reshape(-1, cls_logit.shape[-1]),
                         C.unsqueeze(1).expand_as(Y).reshape(-1), reduction="none")
    lc = (ce * M.reshape(-1)).sum() / M.sum()
    return lm + lc, move_logit, cls_logit


def sup_job(model_name, seed, cfg):
    set_seed(seed)
    rng = random.Random(seed * 13 + 3)
    data = make_sup_dataset(cfg["sup_matches"], rng)
    held = make_sup_dataset(cfg["sup_heldout_matches"], rng, opponents=HELD_OUT)
    n = len(data)
    tr, va, te = data[:int(0.7 * n)], data[int(0.7 * n):int(0.85 * n)], data[int(0.85 * n):]
    kind = "gru" if model_name == "GRU" else "mlp"
    k = 1 if kind == "gru" else int(model_name.split("=")[1].rstrip(")"))
    model = GRUPredictor(len(TRAINING)) if kind == "gru" else MLPPredictor(k, len(TRAINING))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    bs = 128
    best, best_state, patience = np.inf, None, 0
    for _ in range(cfg["sup_epochs"]):
        model.train()
        order = list(range(len(tr)))
        rng.shuffle(order)
        for i in range(0, len(order), bs):
            loss, _, _ = _sup_forward(model, _sup_batch([tr[j] for j in order[i:i + bs]], kind, k))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(np.mean([float(_sup_forward(model, _sup_batch(va[i:i + bs], kind, k))[0])
                                for i in range(0, len(va), bs)]))
        if vl < best - 1e-4:
            best, best_state, patience = vl, copy.deepcopy(model.state_dict()), 0
        else:
            patience += 1
            if patience >= 3:  # early stopping
                break
    model.load_state_dict(best_state)
    model.eval()

    def predict(ds):
        mv_ok, mv_n, by_round, final_pred, final_true, names = 0, 0, {}, [], [], []
        with torch.no_grad():
            for i in range(0, len(ds), bs):
                items = ds[i:i + bs]
                X, Y, M, C = _sup_batch(items, kind, k)
                ml, cl = model(X)
                mv = ((ml > 0).float() == Y).float() * M
                mv_ok += float(mv.sum()); mv_n += float(M.sum())
                pred = cl.argmax(-1).numpy()
                for b, it in enumerate(items):
                    L = len(it[1])
                    for t in range(L):
                        d = by_round.setdefault(t, [0, 0])
                        d[0] += int(pred[b, t] == it[2]); d[1] += 1
                    final_pred.append(int(pred[b, L - 1]))
                    final_true.append(it[2])
                    names.append(it[3])
        return mv_ok / mv_n, by_round, np.array(final_pred), np.array(final_true), names

    mv_te, byr, fp, ft, _ = predict(te)
    mv_ho, _, fp_ho, _, names_ho = predict(held)
    summary = {"model": model_name, "seed": seed, "next_move_acc_test": mv_te,
               "strategy_acc_final_test": float(np.mean(fp == ft)),
               "next_move_acc_heldout": mv_ho, "best_val_loss": best}
    by_round = [{"model": model_name, "seed": seed, "round": t, "strategy_acc": v[0] / v[1],
                 "n": v[1]} for t, v in sorted(byr.items())]
    conf = [{"model": model_name, "seed": seed, "true": TRAINING[a], "pred": TRAINING[b]}
            for a, b in zip(ft, fp)]
    conf += [{"model": model_name, "seed": seed, "true": nm, "pred": TRAINING[b]}
             for nm, b in zip(names_ho, fp_ho)]
    return summary, by_round, conf


def exp_supervised(cfg):
    models = ["GRU", "MLP(k=1)", "MLP(k=3)", "MLP(k=5)"]
    jobs = [(m, s, cfg) for s in range(cfg["nn_seeds"]) for m in models]
    res = parallel_map(sup_job, jobs)
    summ = pd.DataFrame([r[0] for r in res])
    byr = pd.DataFrame([x for r in res for x in r[1]])
    conf = pd.DataFrame([x for r in res for x in r[2]])
    return summ, byr, conf
