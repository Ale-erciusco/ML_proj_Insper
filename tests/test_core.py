"""Fast sanity tests (run: python -m pytest)."""
import random

import numpy as np
import pytest
import torch

from src.agents import (DQNAgent, GRUPredictor, MemorylessQ, MemoryQ, MLPPredictor,
                        batch_memoryless_selfplay, boltzmann_p_cooperate, classify_policy,
                        corollary4_delta, corollary4_prediction, memory_state, mlp_states,
                        onehot_history)
from src.experiments import CONFIGS, evaluate, run_memory_job, train_dqn
from src.game import PAYOFF, match_length, play_match, set_seed
from src.strategies import (AllC, AllD, GenerousTFT, GrimTrigger, Pavlov, SuspiciousTFT,
                            TitForTat, TitForTwoTats, MemoryOne)


def moves(hist, p):
    return "".join(h[f"move{p}"] for h in hist)


# --- game and strategies --------------------------------------------------

def test_tft_vs_alld():
    h = play_match(TitForTat(), AllD(), n_rounds=5, rng=random.Random(0))
    assert moves(h, 1) == "CDDDD"
    assert [x["payoff1"] for x in h] == [0, 1, 1, 1, 1]


def test_tft_selfplay_no_noise_all_c():
    rng = random.Random(1)
    for _ in range(50):
        h = play_match(TitForTat(), TitForTat(), rng=rng)
        assert set(moves(h, 1) + moves(h, 2)) == {"C"}


def test_mean_match_length_about_20():
    rng = random.Random(2)
    lengths = [match_length(rng, 0.95) for _ in range(20_000)]
    assert 19.0 < np.mean(lengths) < 21.0


def test_payoffs_use_actual_moves_under_noise():
    rng = random.Random(3)
    flips = 0
    for _ in range(30):
        for r in play_match(AllC(), AllD(), noise=0.3, rng=rng):
            assert (r["payoff1"], r["payoff2"]) == PAYOFF[(r["move1"], r["move2"])] == (0, 5)
            flips += (r["obs1"] != r["move2"]) + (r["obs2"] != r["move1"])
    assert flips > 0  # observations were flipped, payoffs were not


def test_strategy_rules():
    assert Pavlov().act(["C"], ["D"]) == "D" and Pavlov().act(["D"], ["D"]) == "C"
    assert Pavlov().act(["D"], ["C"]) == "D" and Pavlov().act(["C"], ["C"]) == "C"
    assert TitForTwoTats().act(["C", "C"], ["C", "D"]) == "C"
    assert TitForTwoTats().act(["C", "C"], ["D", "D"]) == "D"
    assert GrimTrigger().act(["C"] * 3, ["D", "C", "C"]) == "D"
    assert SuspiciousTFT().act([], []) == "D"
    g = GenerousTFT(random.Random(0))
    assert np.mean([g.act(["C"], ["D"]) == "C" for _ in range(5000)]) == pytest.approx(0.1, abs=0.02)
    assert MemoryOne({"start": "C", "CC": "C", "CD": "D", "DC": "C", "DD": "D"}).act(["C"], ["D"]) == "D"


# --- memoryless Q ---------------------------------------------------------

@pytest.mark.parametrize("opponent_move", ["C", "D"])
@pytest.mark.parametrize("rule", ["egreedy", "boltzmann"])
def test_memoryless_learns_defection_vs_fixed(opponent_move, rule):
    ag = MemorylessQ(0.1, rule, eps=0.1, tau=0.5, rng=random.Random(4))
    for _ in range(3000):
        a = ag.act()
        ag.update(a, PAYOFF[(a, opponent_move)][0])
    assert ag.greedy_action() == "D"


def test_boltzmann_limits():
    assert boltzmann_p_cooperate(1.0, 0.0, 1e-4) == pytest.approx(1.0)
    assert boltzmann_p_cooperate(0.0, 1.0, 1e-4) == pytest.approx(0.0)
    assert boltzmann_p_cooperate(1.0, 0.0, 1e4) == pytest.approx(0.5, abs=1e-3)
    p = boltzmann_p_cooperate(1e6, 0.0, 1e-3)  # would overflow without the max-shift
    assert np.isfinite(p) and p == 1.0


def test_batch_selfplay_egreedy_defects():
    out, _ = batch_memoryless_selfplay([0.5] * 4, [False] * 4, [[5, 3, 1, 0]] * 4,
                                       n_rounds=4000, seed=0)
    assert out[1.0]["dd"].mean() > 0.8


def test_corollary4():
    assert corollary4_prediction(1.0, 1 / 3) == "boundary"
    assert corollary4_prediction(1.0, 0.2) == "cooperate"
    assert corollary4_prediction(1.0, 0.6) == "defect"
    assert corollary4_prediction(0.01, 0.2) == "defect"  # slow learners defect (Corollary 5)
    assert corollary4_delta(1.0, 0.2) == pytest.approx(-0.4)


# --- MemoryQ --------------------------------------------------------------

def test_memoryq_gamma0_learns_all_d_vs_tft():
    rows = run_memory_job("TitForTat", 0.0, "egreedy", seed=0, n_matches=600, n_eval=5)
    assert rows[0]["policy_code"] == "DDDD"
    assert classify_policy("CDCD") == "TitForTat" and classify_policy("CDDC") == "Pavlov"


def test_unvisited_states_marked_vs_alld():
    rows = run_memory_job("AllD", 0.95, "egreedy", seed=0, n_matches=200, n_eval=2)
    code = rows[0]["policy_code"]
    assert code[0] == "?" and code[2] == "?"  # CC and DC never occur against AllD
    assert rows[0]["tft_agree"] == 1.0  # D after CD and DD, like TfT


def test_memoryq_update_and_state():
    q = MemoryQ(alpha=0.5, gamma=0.9)
    q.update("CC", "C", 3.0, "CC", done=True)
    assert q.Q["CC"]["C"] == 1.5
    assert memory_state([], []) == "start" and memory_state(["C", "D"], ["C", "C"]) == "DC"


# --- DQN ------------------------------------------------------------------

def test_encodings_and_forward_shapes():
    x = onehot_history(["C", "D", "D"], ["D", "D", "C"])
    assert x.shape == (3, 4) and x.sum() == 3
    s = mlp_states(x, 3)
    assert s.shape == (4, 12) and s[0].sum() == 0 and s[1].sum() == 1
    mlp = DQNAgent("mlp", k=3)
    assert mlp.net(torch.zeros(5, 12)).shape == (5, 2)
    gru = DQNAgent("gru")
    q, out, h = gru.net(torch.zeros(5, 7, 4))
    assert q.shape == (5, 7, 2) and out.shape == (5, 7, 64) and h.shape == (1, 5, 64)
    q, cls = GRUPredictor(7)(torch.zeros(2, 6, 4))
    assert q.shape == (2, 6) and cls.shape == (2, 6, 7)
    q, cls = MLPPredictor(3, 7)(torch.zeros(2, 6, 12))
    assert q.shape == (2, 6) and cls.shape == (2, 6, 7)


def test_gru_stepping_matches_full_unroll():
    set_seed(0)
    ag = DQNAgent("gru")
    my, ob = list("CDDC"), list("DDCC")
    for t in range(len(my) + 1):
        q_step = ag.q_values(my[:t], ob[:t])
    x = np.concatenate([np.zeros((1, 4), np.float32), onehot_history(my, ob)])
    q_full = ag.net(torch.from_numpy(x)[None])[0][0, -1].detach().numpy()
    assert np.allclose(q_step, q_full, atol=1e-5)


@pytest.mark.parametrize("tag", ["MLP(k=1)", "GRU"])
def test_tiny_dqn_training_run(tag):
    torch.set_num_threads(1)
    agent, log = train_dqn(tag, seed=0, n_matches=80, val_every=40, val_matches=1)
    assert agent.eps == 0 and any(r["type"] == "val" for r in log)
    rows = evaluate(agent, ["TitForTat", "AllD"], n_matches=2)
    assert all(0 <= r["payoff"] <= 5 for r in rows)


def test_configs_have_same_keys():
    assert CONFIGS["quick"].keys() == CONFIGS["full"].keys()
