"""Learning agents.

- MemorylessQ          : the paper's agent, Q(C) and Q(D) only (Dolgopolov 2022).
- batch_memoryless_selfplay : the same agent, vectorised over many independent runs.
- MemoryQ              : tabular Q-learning with 1-step memory (state = last joint observed move).
- DQNAgent             : MLP-DQN (window of k rounds) or GRU-DQN (DRQN, whole history).
- MLPPredictor / GRUPredictor : supervised models that predict the opponent's next move
  and classify its strategy from the history (Stage 1 of the proposal).
"""
import copy
import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.game import JOINT, JOINT_INDEX

# ---------------------------------------------------------------------------
# Memoryless Q-learner
# ---------------------------------------------------------------------------


def boltzmann_p_cooperate(q_c: float, q_d: float, tau: float) -> float:
    """P(C) = exp(Qc/tau) / (exp(Qc/tau) + exp(Qd/tau)), computed without overflow."""
    m = max(q_c, q_d)
    e_c = math.exp((q_c - m) / tau)
    e_d = math.exp((q_d - m) / tau)
    return e_c / (e_c + e_d)


class MemorylessQ:
    """Q(a) <- (1 - alpha) Q(a) + alpha * payoff. No state; Q persists across matches."""

    def __init__(self, alpha, explore="boltzmann", eps=0.05, tau=0.2, q_init=(0.0, 0.0), rng=None):
        if explore not in ("egreedy", "boltzmann"):
            raise ValueError(explore)
        self.alpha, self.explore, self.eps, self.tau = alpha, explore, eps, tau
        self.Q = {"C": float(q_init[0]), "D": float(q_init[1])}
        self.rng = rng if rng is not None else random.Random()

    def greedy_action(self) -> str:
        return "C" if self.Q["C"] >= self.Q["D"] else "D"  # ties -> C

    def p_cooperate(self) -> float:
        if self.explore == "boltzmann":
            return boltzmann_p_cooperate(self.Q["C"], self.Q["D"], self.tau)
        greedy_c = 1.0 if self.greedy_action() == "C" else 0.0
        return (1 - self.eps) * greedy_c + self.eps / 2

    def act(self, *args) -> str:
        """Histories (if passed) are ignored: the agent is memoryless."""
        if self.explore == "egreedy":
            if self.rng.random() < self.eps:
                return "C" if self.rng.random() < 0.5 else "D"
            return self.greedy_action()
        return "C" if self.rng.random() < self.p_cooperate() else "D"

    def update(self, action: str, payoff: float) -> None:
        self.Q[action] = (1 - self.alpha) * self.Q[action] + self.alpha * payoff


def batch_memoryless_selfplay(alpha, boltzmann, payoffs, n_rounds, seed, eps=0.05, tau=0.2,
                              windows=(1.0,), tail=0.2, chunk=5000):
    """Run N independent self-play runs of two MemorylessQ agents at once (NumPy).

    alpha     : (N,) learning rates
    boltzmann : (N,) bool, True = Boltzmann, False = epsilon-greedy
    payoffs   : (N, 4) columns T, R, P, S
    windows   : fractions of n_rounds at which to report; for each window w the shares of
                CC / CD+DC / DD are measured over the last `tail` share of the first w*n_rounds rounds.
    Starting Q-values are drawn inside each action's payoff range (as in the paper's state
    space): Q(C) ~ U[S, R], Q(D) ~ U[P, T].
    Returns {w: dict(cc, mixed, dd) of (N,) arrays} and final Q-values.
    """
    alpha = np.asarray(alpha, float)
    boltz = np.asarray(boltzmann, bool)
    pay = np.asarray(payoffs, float)
    n = len(alpha)
    Tp, Rp, Pp, Sp = pay[:, 0], pay[:, 1], pay[:, 2], pay[:, 3]
    rng = np.random.default_rng(seed)
    qc = [rng.uniform(Sp, Rp), rng.uniform(Sp, Rp)]
    qd = [rng.uniform(Pp, Tp), rng.uniform(Pp, Tp)]
    ends = sorted(int(round(w * n_rounds)) for w in windows)
    starts = [e - int(round(tail * e)) for e in ends]
    counts = {e: np.zeros((3, n)) for e in ends}
    half_inv_tau = 1.0 / (2 * tau)
    all_b, any_b = bool(boltz.all()), bool(boltz.any())
    t = 0
    total = ends[-1]
    while t < total:
        m = min(chunk, total - t)
        u = rng.random((m, 4, n))
        for i in range(m):
            moves = []
            for p in range(2):
                u0 = u[i, 2 * p]
                if any_b:
                    bc = u0 < 0.5 * (1 + np.tanh((qc[p] - qd[p]) * half_inv_tau))
                if not all_b:
                    ec = np.where(u0 < eps, u[i, 2 * p + 1] < 0.5, qc[p] >= qd[p])
                moves.append(bc if all_b else (ec if not any_b else np.where(boltz, bc, ec)))
            c1, c2 = moves
            r1 = np.where(c1, np.where(c2, Rp, Sp), np.where(c2, Tp, Pp))
            r2 = np.where(c2, np.where(c1, Rp, Sp), np.where(c1, Tp, Pp))
            for p, c, r in ((0, c1, r1), (1, c2, r2)):
                new = (1 - alpha) * np.where(c, qc[p], qd[p]) + alpha * r
                qc[p] = np.where(c, new, qc[p])
                qd[p] = np.where(c, qd[p], new)
            step = t + i
            if step >= starts[0]:
                cc = c1 & c2
                dd = ~(c1 | c2)
                for e, s in zip(ends, starts):
                    if s <= step < e:
                        counts[e][0] += cc
                        counts[e][2] += dd
        t += m
    out = {}
    for w, e, s in zip(sorted(windows), ends, starts):
        c = counts[e] / (e - s)
        out[w] = {"cc": c[0], "mixed": 1 - c[0] - c[2], "dd": c[2]}
    return out, {"qc1": qc[0], "qd1": qd[0], "qc2": qc[1], "qd2": qd[1]}


def corollary4_delta(alpha: float, x: float) -> float:
    """Dolgopolov (2022) Corollary 4 with payoffs normalised to pi_CC = 1, pi_CN = 0, pi_NN = x.

    Delta = 2x + 1[z>1] * sum_{l=2}^{z} (x - q_l) - (1 - x),  q_l = 1 - (1-alpha)^(l-1),
    z = largest integer strictly below log_{1-alpha}(1 - x)  (z = 1 when alpha = 1).
    Delta > 0 -> defection, < 0 -> cooperation, = 0 -> both possible.
    """
    if alpha >= 1:
        z = 1
    else:
        v = math.log(1 - x) / math.log(1 - alpha)
        z = math.ceil(v) - 1 if abs(v - round(v)) > 1e-12 else int(round(v)) - 1
        z = max(z, 1)
    s = sum(x - (1 - (1 - alpha) ** (l - 1)) for l in range(2, z + 1)) if z > 1 else 0.0
    return 2 * x + s - (1 - x)


def corollary4_prediction(alpha: float, x: float, tol=1e-9) -> str:
    d = corollary4_delta(alpha, x)
    return "boundary" if abs(d) < tol else ("defect" if d > 0 else "cooperate")


# ---------------------------------------------------------------------------
# Tabular Q-learning with 1-step memory
# ---------------------------------------------------------------------------

STATES = ("start",) + JOINT


def memory_state(my_hist, opp_obs_hist) -> str:
    return "start" if not my_hist else my_hist[-1] + opp_obs_hist[-1]


POLICY_NAMES = {"CDCD": "TitForTat", "CDDC": "Pavlov", "DDDD": "AllD", "CCCC": "AllC",
                "CDDD": "Grim"}


def classify_policy(code: str) -> str:
    """Name of a memory-1 policy given its moves in states CC, CD, DC, DD."""
    return POLICY_NAMES.get(code, code)


def tft_agreement(code: str) -> float:
    """Share of states (CC, CD, DC, DD) where the policy plays like TfT, counting only
    states the agent visited ('?' = never visited, its move would be an untrained tie)."""
    pairs = [(a, b) for a, b in zip(code, "CDCD") if a != "?"]
    return sum(a == b for a, b in pairs) / len(pairs) if pairs else float("nan")


class MemoryQ:
    """Q(s,a) <- Q(s,a) + alpha [r + gamma max Q(s',.) - Q(s,a)], target = r at match end.

    alpha is a constant by default. With alpha_power set, the step size decays with the
    visit count n(s,a): alpha_n = max(alpha_min, alpha / n^alpha_power) (Robbins-Monro),
    which averages out the large target noise caused by random match ends.
    Boltzmann temperature is tau0 / (1 - gamma * delta) so that exploration is comparable
    across gamma (Q-values scale roughly with 1 / (1 - gamma * delta)).
    """

    def __init__(self, alpha=0.1, gamma=0.95, explore="egreedy", eps=0.1, tau0=0.3,
                 delta=0.95, alpha_power=None, alpha_min=0.005, rng=None):
        self.alpha, self.gamma, self.explore, self.eps = alpha, gamma, explore, eps
        self.alpha_power, self.alpha_min = alpha_power, alpha_min
        self.N = {s: {"C": 0, "D": 0} for s in STATES}
        self.tau = tau0 / (1 - gamma * delta)
        self.Q = {s: {"C": 0.0, "D": 0.0} for s in STATES}
        self.rng = rng if rng is not None else random.Random()
        self.greedy = False  # frozen evaluation mode

    def reset(self):
        pass

    def act(self, *args) -> str:
        state = args[0] if len(args) == 1 else memory_state(*args)
        q = self.Q[state]
        greedy = "C" if q["C"] >= q["D"] else "D"
        if self.greedy:
            return greedy
        if self.explore == "egreedy":
            if self.rng.random() < self.eps:
                return "C" if self.rng.random() < 0.5 else "D"
            return greedy
        return "C" if self.rng.random() < boltzmann_p_cooperate(q["C"], q["D"], self.tau) else "D"

    def update(self, s, a, r, s_next, done) -> None:
        target = r if done else r + self.gamma * max(self.Q[s_next].values())
        lr = self.alpha
        self.N[s][a] += 1
        if self.alpha_power is not None:
            lr = max(self.alpha_min, self.alpha / self.N[s][a] ** self.alpha_power)
        self.Q[s][a] += lr * (target - self.Q[s][a])

    def greedy_policy(self) -> dict:
        return {s: ("C" if self.Q[s]["C"] >= self.Q[s]["D"] else "D") for s in STATES}

    def policy_code(self) -> str:
        """Greedy moves in CC, CD, DC, DD; '?' marks a state never visited in training
        (e.g. CD and DD can never occur against AllC)."""
        p = self.greedy_policy()
        return "".join(p[s] if sum(self.N[s].values()) else "?" for s in JOINT)


# ---------------------------------------------------------------------------
# Deep Q-Networks
# ---------------------------------------------------------------------------


def onehot_history(my_hist, opp_obs_hist) -> np.ndarray:
    """(L, 4) one-hot of the joint observed moves."""
    x = np.zeros((len(my_hist), 4), np.float32)
    for t, (a, b) in enumerate(zip(my_hist, opp_obs_hist)):
        x[t, JOINT_INDEX[a + b]] = 1.0
    return x


def mlp_states(onehots: np.ndarray, k: int) -> np.ndarray:
    """States before every round t = 0..L: last k rounds (most recent first), zero-padded."""
    L = len(onehots)
    padded = np.concatenate([np.zeros((k, 4), np.float32), onehots], 0)
    out = np.zeros((L + 1, 4 * k), np.float32)
    for t in range(L + 1):
        out[t] = padded[t:t + k][::-1].reshape(-1)
    return out


class MLPQNet(nn.Module):
    def __init__(self, k: int, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4 * k, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 2))

    def forward(self, x):
        return self.net(x)


class GRUQNet(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.gru = nn.GRU(4, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x, h0=None):
        out, h = self.gru(x, h0)
        return self.head(out), out, h


class DQNAgent:
    """MLP-DQN (kind='mlp', window k) or GRU-DQN / DRQN (kind='gru').

    Player interface: act(my_hist, opp_obs_hist), reset(). Learning: the experiment code
    calls end_match(...) to store a finished match, then update() for gradient steps.
    GRU input at round t is the one-hot of round t-1 (zeros at t = 0); the hidden state is
    stepped round by round and reset at every match. Replay stores whole matches for the
    GRU and single transitions for the MLP. GRU training unrolls at most max_unroll rounds
    from the start of each sampled match (longer matches, ~8% at delta=0.95, are cut and
    the last kept round bootstraps from the next state instead of being terminal).
    """

    def __init__(self, kind="gru", k=1, gamma=0.95, lr=1e-3, weight_decay=1e-4, batch=64,
                 target_sync=500, buffer_matches=2000, buffer_transitions=50_000, max_unroll=50,
                 seed=0):
        self.kind, self.k, self.gamma, self.batch, self.target_sync = kind, k, gamma, batch, target_sync
        self.max_unroll = max_unroll  # GRU: train on the first max_unroll rounds of a match
        self.net = GRUQNet() if kind == "gru" else MLPQNet(k)
        self.target = copy.deepcopy(self.net)
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=weight_decay,
                                    foreach=True)
        self.rng = np.random.default_rng(seed)
        self.eps = 0.0
        self.n_updates = 0
        self.name = "GRU" if kind == "gru" else f"MLP(k={k})"
        if kind == "gru":
            self.replay = []
            self.buffer_matches = buffer_matches
        else:
            cap = buffer_transitions
            self.cap, self.size, self.ptr = cap, 0, 0
            self.buf_s = np.zeros((cap, 4 * k), np.float32)
            self.buf_s2 = np.zeros((cap, 4 * k), np.float32)
            self.buf_a = np.zeros(cap, np.int64)
            self.buf_r = np.zeros(cap, np.float32)
            self.buf_d = np.zeros(cap, np.float32)
        self.reset()

    # --- acting -----------------------------------------------------------
    def reset(self):
        self._h = None
        self._consumed = 0
        self.last_hidden = None
        self._last_q = None

    def q_values(self, my_hist, opp_obs_hist) -> np.ndarray:
        with torch.no_grad():
            if self.kind == "gru":
                t = len(my_hist)
                if t + 1 < self._consumed:  # history went backwards: start again
                    self.reset()
                while self._consumed <= t:
                    x = np.zeros((1, 1, 4), np.float32)
                    if self._consumed > 0:
                        j = self._consumed - 1
                        x[0, 0, JOINT_INDEX[my_hist[j] + opp_obs_hist[j]]] = 1.0
                    q, out, self._h = self.net(torch.from_numpy(x), self._h)
                    self._consumed += 1
                    self.last_hidden = out[0, -1].numpy().copy()
                    self._last_q = q[0, -1].numpy().copy()
                return self._last_q
            x = onehot_history(my_hist[-self.k:], opp_obs_hist[-self.k:])
            s = mlp_states(x, self.k)[-1]
            return self.net(torch.from_numpy(s)).numpy()

    def act(self, my_hist, opp_obs_hist) -> str:
        q = self.q_values(my_hist, opp_obs_hist)  # always called so the GRU state advances
        if self.eps > 0 and self.rng.random() < self.eps:
            return "C" if self.rng.random() < 0.5 else "D"
        return "C" if q[0] >= q[1] else "D"

    def clone(self):
        """A frozen copy with its own hidden state (for self-play evaluation)."""
        other = copy.copy(self)
        other.rng = np.random.default_rng(int(self.rng.integers(1 << 31)))
        other.reset()
        return other

    # --- learning ---------------------------------------------------------
    def end_match(self, my_hist, opp_obs_hist, rewards):
        x = onehot_history(my_hist, opp_obs_hist)
        a = np.array([0 if m == "C" else 1 for m in my_hist], np.int64)
        r = np.asarray(rewards, np.float32)
        if self.kind == "gru":
            inputs = np.concatenate([np.zeros((1, 4), np.float32), x], 0)  # (L+1, 4)
            self.replay.append((inputs, a, r))
            if len(self.replay) > self.buffer_matches:
                self.replay.pop(0)
            return
        states = mlp_states(x, self.k)
        L = len(a)
        for t in range(L):
            i = self.ptr
            self.buf_s[i], self.buf_s2[i] = states[t], states[t + 1]
            self.buf_a[i], self.buf_r[i], self.buf_d[i] = a[t], r[t], float(t == L - 1)
            self.ptr = (self.ptr + 1) % self.cap
            self.size = min(self.size + 1, self.cap)

    def ready(self) -> bool:
        if self.kind == "gru":
            return len(self.replay) >= self.batch
        return self.size >= 10 * self.batch

    def update(self):
        """One gradient step on a replay batch. Returns the loss (or None if not ready)."""
        if not self.ready():
            return None
        if self.kind == "gru":
            idx = self.rng.integers(0, len(self.replay), self.batch)
            items = [self.replay[i] for i in idx]
            Lmax = min(self.max_unroll, max(len(it[1]) for it in items))
            B = len(items)
            X = np.zeros((B, Lmax + 1, 4), np.float32)
            A = np.zeros((B, Lmax), np.int64)
            Rw = np.zeros((B, Lmax), np.float32)
            M = np.zeros((B, Lmax), np.float32)
            D = np.zeros((B, Lmax), np.float32)
            for b, (inp, a, r) in enumerate(items):
                L = min(len(a), Lmax)
                X[b, :L + 1], A[b, :L], Rw[b, :L], M[b, :L] = inp[:L + 1], a[:L], r[:L], 1.0
                D[b, L - 1] = float(L == len(a))
            X, A, Rw, M, D = map(torch.from_numpy, (X, A, Rw, M, D))
            q_all, _, _ = self.net(X)
            q = q_all[:, :-1].gather(2, A.unsqueeze(-1)).squeeze(-1)
            with torch.no_grad():
                q_next = self.target(X)[0][:, 1:].max(-1).values
                y = Rw + self.gamma * (1 - D) * q_next
            loss = (F.smooth_l1_loss(q, y, reduction="none") * M).sum() / M.sum()
        else:
            idx = self.rng.integers(0, self.size, self.batch)
            s, s2 = torch.from_numpy(self.buf_s[idx]), torch.from_numpy(self.buf_s2[idx])
            a, r, d = (torch.from_numpy(self.buf_a[idx]), torch.from_numpy(self.buf_r[idx]),
                       torch.from_numpy(self.buf_d[idx]))
            q = self.net(s).gather(1, a.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                y = r + self.gamma * (1 - d) * self.target(s2).max(1).values
            loss = F.smooth_l1_loss(q, y)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 10.0)
        self.opt.step()
        self.n_updates += 1
        if self.n_updates % self.target_sync == 0:
            self.target.load_state_dict(self.net.state_dict())
        return float(loss.detach())

    def greedy_memory1_code(self) -> str:
        """Greedy moves after each joint state (as the only history), order CC, CD, DC, DD."""
        out = ""
        for s in JOINT:
            self.reset()
            q = self.q_values([s[0]], [s[1]])
            out += "C" if q[0] >= q[1] else "D"
        self.reset()
        return out


# ---------------------------------------------------------------------------
# Stage-1 supervised predictors (next opponent move + opponent strategy)
# ---------------------------------------------------------------------------


class GRUPredictor(nn.Module):
    """Reads the joint-move history; at each round outputs P(opponent plays C next) and
    logits over the training strategies."""

    def __init__(self, n_classes, hidden=64, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(4, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.move_head = nn.Linear(hidden, 1)
        self.class_head = nn.Linear(hidden, n_classes)

    def forward(self, x):  # x (B, L, 4): input t = one-hot of round t-1
        out, _ = self.gru(x)
        out = self.drop(out)
        return self.move_head(out).squeeze(-1), self.class_head(out)


class MLPPredictor(nn.Module):
    """Same heads, but sees only the last k rounds (input built with mlp_states)."""

    def __init__(self, k, n_classes, hidden=64, dropout=0.2):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(4 * k, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.move_head = nn.Linear(hidden, 1)
        self.class_head = nn.Linear(hidden, n_classes)

    def forward(self, x):  # x (B, L, 4k)
        h = self.body(x)
        return self.move_head(h).squeeze(-1), self.class_head(h)
