"""Iterated prisoner's dilemma framed as a trade war.

C = keep trade open, D = impose tariffs. After each round the match continues
with probability delta. With noise eps, each player *observes* the opponent's
move flipped with probability eps (independently per player); payoffs always
use the actual moves.
"""
import random

import numpy as np
import torch

T, R, P, S = 5, 3, 1, 0
ACTIONS = ("C", "D")
PAYOFF = {
    ("C", "C"): (R, R),
    ("C", "D"): (S, T),
    ("D", "C"): (T, S),
    ("D", "D"): (P, P),
}
# Joint observed states (my move, opponent's observed move).
JOINT = ("CC", "CD", "DC", "DD")
JOINT_INDEX = {s: i for i, s in enumerate(JOINT)}


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch global generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def flip(move: str) -> str:
    return "D" if move == "C" else "C"


def observe(move: str, noise: float, rng) -> str:
    """What a player sees of `move`: flipped with probability `noise`.

    No random number is drawn when noise == 0, so noise-free runs consume the
    same random stream whatever code path is used.
    """
    if noise > 0 and rng.random() < noise:
        return flip(move)
    return move


def tft_move(opp_obs_hist) -> str:
    """The move Tit-for-Tat would play given an observed opponent history."""
    return "C" if not opp_obs_hist else opp_obs_hist[-1]


def match_length(rng, delta: float = 0.95, max_rounds: int = 10_000) -> int:
    """Number of rounds of a match: continue with probability delta after each round."""
    n = 1
    while n < max_rounds and rng.random() < delta:
        n += 1
    return n


def play_match(p1, p2, delta=0.95, noise=0.0, rng=None, n_rounds=None):
    """Play one match and return a list of per-round dicts.

    p1, p2 : objects with act(my_hist, opp_obs_hist) -> "C"|"D" and optional reset().
    n_rounds: fixed match length (if None it is drawn with continuation prob delta).
    Each round dict has: move1, move2, obs1 (p1's view of p2), obs2, payoff1, payoff2.
    """
    if rng is None:
        rng = random.Random()
    for p in (p1, p2):
        if hasattr(p, "reset"):
            p.reset()
    if n_rounds is None:
        n_rounds = match_length(rng, delta)
    my1, ob1, my2, ob2 = [], [], [], []
    hist = []
    for _ in range(n_rounds):
        m1 = p1.act(my1, ob1)
        m2 = p2.act(my2, ob2)
        if m1 not in ACTIONS or m2 not in ACTIONS:
            raise ValueError(f"moves must be 'C' or 'D', got {m1!r}, {m2!r}")
        o1 = observe(m2, noise, rng)
        o2 = observe(m1, noise, rng)
        r1, r2 = PAYOFF[(m1, m2)]
        my1.append(m1); ob1.append(o1); my2.append(m2); ob2.append(o2)
        hist.append({"move1": m1, "move2": m2, "obs1": o1, "obs2": o2,
                     "payoff1": r1, "payoff2": r2})
    return hist


def match_stats(hist, player: int = 1) -> dict:
    """Payoff per round, cooperation rate and TfT agreement for one player of a match."""
    me, opp_obs = ("move1", "obs1") if player == 1 else ("move2", "obs2")
    pay = "payoff1" if player == 1 else "payoff2"
    moves = [h[me] for h in hist]
    obs = [h[opp_obs] for h in hist]
    tft = [tft_move(obs[:t]) for t in range(len(moves))]
    n = len(moves)
    return {
        "payoff": sum(h[pay] for h in hist) / n,
        "coop": sum(m == "C" for m in moves) / n,
        "tft_agree": sum(m == t for m, t in zip(moves, tft)) / n,
        "rounds": n,
    }
