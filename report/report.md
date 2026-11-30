# Learning to Cooperate in an Iterated Trade War: Q-Learning and GRU Agents

Author 1, Author 2

Deep Learning, Insper — December 2026

Code and data: https://github.com/<your-username>/<your-repo>

**Abstract.** We study whether reinforcement-learning agents learn to cooperate in an iterated prisoner's dilemma framed as a trade war. We first reproduce Dolgopolov (2022): memoryless Q-learners almost never sustain cooperation under ε-greedy exploration (mean mutual-cooperation share 0.01), whereas under Boltzmann exploration they cooperate in the region predicted by the theory (agreement in 70 of 75 parameter settings). We then give the agents memory: a one-step Q-table, multilayer-perceptron deep Q-networks (DQN) that see the last k rounds, and a recurrent GRU deep Q-network that reads the whole history. Agents with memory learn reciprocal strategies that agree with Tit-for-Tat in 92–95% of rounds, but they are typically unforgiving (Grim Trigger). The GRU identifies the opponent's strategy better than any fixed-window MLP (accuracy 0.52 vs at most 0.44) but does not earn more as a player. Under observation noise, unforgiving policies collapse; only a GRU retrained with noise keeps cooperating at the level of Generous Tit-for-Tat (0.72 at 10% noise).

**Keywords:** iterated prisoner's dilemma, Q-learning, deep recurrent Q-network, GRU, exploration, Tit-for-Tat.

## 1. Context

Two trading countries repeatedly choose between keeping trade open (C) and imposing tariffs (D). The stage game is a prisoner's dilemma with payoffs (3, 3) for C/C, (0, 5) for C/D, (5, 0) for D/C and (1, 1) for D/D: D is the best reply in a single round, so self-interested players end in a trade war worth 1 each instead of 3. Cooperation can be sustained when the game is repeated and players condition on the past, because retaliation tomorrow makes cooperation worthwhile today. Tit-for-Tat (TfT), which cooperates first and then copies the opponent's last move, won Axelrod's (1984) tournaments, and win-stay, lose-shift (Pavlov) is more robust when moves are misread (Nowak & Sigmund, 1993).

Whether *learning* agents discover such strategies is a separate question, studied by simulation since Sandholm & Crites (1996). Dolgopolov (2022) shows that even two Q-learners **without memory**, each storing a single value per action, can converge to cooperation, and that the outcome depends on the learning rate α and on the exploration rule: ε-greedy exploration always leads to defection, while logit (Boltzmann) exploration leads to cooperation in part of the parameter space. We reproduce this result and extend it to agents with memory, including deep Q-networks.

## 2. Goals

Following the approved proposal (with the reproduction of Dolgopolov (2022) added after the professor's feedback), we address four research questions:

- **RQ1.** Do memoryless Q-learners converge to cooperation or defection, how does this depend on α, and does the simulation agree with the theory?
- **RQ2.** Does ε-greedy exploration always lead to defection while Boltzmann exploration allows cooperation?
- **RQ3.** Do agents with memory (a one-step Q-table, an MLP with a fixed window, a GRU) learn Tit-for-Tat-like strategies? Does the GRU outperform the MLP, both as a player and at identifying the opponent's strategy and predicting its next move?
- **RQ4.** Does cooperation break down when moves are misread with probability 5% or 10%, and which agent copes best?

## 3. Methodology

### 3.1 Game and opponents

Payoffs are T = 5, R = 3, P = 1, S = 0, so T > R > P > S and 2R > T + S. After each round the match continues with probability δ = 0.95 (expected length 20 rounds). Under noise ε ∈ {0, 0.05, 0.10}, each player observes the opponent's move flipped with probability ε, independently; payoffs depend on the actual moves, while players act only on their observations. The training opponents are AllC, AllD, Random (C with probability 0.5), TitForTat, GrimTrigger, Pavlov and TitForTwoTats; GenerousTFT (forgives an observed D with probability 0.1) and SuspiciousTFT (opens with D) are held out for evaluation.

### 3.2 Memoryless Q-learning

Each agent stores Q(C) and Q(D) only. After playing a and receiving r,

$$ Q(a) ← (1 − α) Q(a) + α r $$ (1)

Actions are chosen ε-greedily (ε = 0.05) or with the Boltzmann (logit) rule

$$ P(a) = exp(Q(a)/τ) / Σ_b exp(Q(b)/τ),   τ = 0.2 $$ (2)

Initial values are drawn inside each action's payoff range, Q(C) ~ U[S, R] and Q(D) ~ U[P, T], which is the state space of the paper.

### 3.3 Tabular Q-learning with one-step memory

The state s is the last joint observed move (CC, CD, DC, DD, or a start state), and

$$ Q(s,a) ← Q(s,a) + α_n [ r + γ (1 − d) max_{a′} Q(s′,a′) − Q(s,a) ] $$ (3)

with d = 1 on the last round of a match. Because matches end at random, the target is very noisy, and a constant α = 0.1 produced seed-dependent policies even against fixed opponents; we therefore use a visit-count step size $α_n = max(0.005, n^{−0.7})$, which satisfies the Robbins–Monro conditions (Sutton & Barto, 2018). Exploration is ε-greedy (ε = 0.1) or Boltzmann with τ = 0.3/(1 − 0.95γ), scaled because Q-values grow with γ.

### 3.4 Deep Q-networks

Each round is encoded as a one-hot vector of the joint observed move (4 dimensions). The **MLP-DQN** receives the last k ∈ {1, 3} rounds, zero-padded at the start of a match, through Linear(4k, 64)–ReLU–Linear(64, 64)–ReLU–Linear(64, 2). The **GRU-DQN**, a deep recurrent Q-network (Hausknecht & Stone, 2015), is a GRU with 64 hidden units followed by Linear(64, 2); its hidden state is updated once per round and reset at the start of each match. Both minimise the Huber loss $ℓ_H$ of the temporal-difference error with a target network $θ^{−}$ (Mnih et al., 2015):

$$ L(θ) = E[ ℓ_H( r + γ (1 − d) max_{a′} Q_{θ⁻}(s′,a′) − Q_θ(s,a) ) ] $$ (4)

with γ = 0.95, Adam (learning rate 10⁻³, weight decay 10⁻⁴), batch 64, gradient clipping at norm 10, and ε decaying linearly from 1.0 to 0.05 over the first 60% of training; each match is played against an opponent drawn uniformly from the training pool. The MLP updates every 4 rounds from a buffer of 50,000 transitions (target synchronised every 500 updates). The GRU stores whole matches and performs one update per match on 64 matches unrolled for at most 50 rounds with a padding mask (target synchronised every 200 updates). The MLPs are trained for 3,000 matches and the GRU for 4,500, since its validation payoff was still rising at 3,000. Every 150 matches the greedy agent is validated on 5 matches per training opponent and the best checkpoint is kept (early stopping).

### 3.5 Supervised opponent models (Stage 1)

The same architectures (a GRU and MLPs with k ∈ {1, 3, 5}) are trained to predict, at every round, the opponent's next move (binary cross-entropy) and its strategy (cross-entropy over the 7 training strategies). The data are 20,000 matches between a focal strategy and an opponent, both drawn from the training strategies and cut at 60 rounds, split 70/15/15, plus 2,000 matches against held-out opponents. Training uses Adam (10⁻³, weight decay 10⁻⁴), dropout 0.2, batch 128 and early stopping on the validation loss (patience 3, at most 20 epochs).

### 3.6 Experimental protocol and metrics

**A** (RQ1–2): two memoryless learners play 200,000 rounds; we report the shares of CC, CD/DC and DD over the last 20%. As in the paper's Figure 2, we vary α ∈ {0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1} and the relative punishment payoff x = (P − S)/(R − S) ∈ {0.1, 0.2, 0.3, 1/3, 0.4, …, 0.9} with P = 3x (our game is x = 1/3); each run is continued to 400,000 rounds to verify that the run length suffices. **B** (RQ3): the tabular agent plays 10,000 matches against each opponent, against the pool and in self-play, for γ ∈ {0, 0.5, 0.9, 0.95, 0.99}; its greedy policy over (CC, CD, DC, DD) is classified among the 16 memory-1 policies, e.g. CDCD = TitForTat, CDDC = Pavlov, CDDD = Grim, DDDD = AllD. **C** (RQ3): the frozen DQNs play 100 matches against every opponent. **D** (RQ4): key settings are repeated at each noise level in self-play. **E**: a round-robin tournament and a principal component analysis (PCA) of GRU hidden states. **F**: Stage-1 accuracies. Metrics are payoff per round, cooperation rate and **TfT agreement**, the share of rounds in which an agent plays what TfT would play given the same observed history. All values are mean ± standard deviation over 5 seeds (3 for the GRU retrained under noise). The full pipeline runs in about 21 minutes on a 12-core laptop CPU.

## 4. Results

### 4.1 Memoryless learners (Experiment A; RQ1, RQ2)

For symmetric learners under the logit rule, the paper's Corollary 4 predicts cooperation if Δ < 0 and defection if Δ > 0, where, with payoffs normalised so that R = 1 and S = 0,

$$ Δ = 2x + Σ_{l=2}^{z} (x − q_l) − (1 − x),   q_l = 1 − (1 − α)^{l−1} $$ (5)

and z is the number of rounds of mutual cooperation needed before C is valued above D. Our game lies exactly on the boundary Δ = 0 whenever α ≥ 1 − √(2/3) ≈ 0.18, so both outcomes are possible there.

![Figure 1. Share of mutual cooperation under Boltzmann exploration (last 20% of 200,000 rounds, mean of 5 seeds). Solid outlines: Corollary 4 predicts cooperation; dashed: boundary Δ = 0. The ε-greedy map is in figures/phase1_egreedy.png.](../figures/phase1_boltzmann.png){h=3.1}

*Table 1. Share of mutual cooperation at our payoffs (x = 1/3), mean ± std over 5 seeds.*

| α | ε-greedy | Boltzmann | α | ε-greedy | Boltzmann |
|---|---|---|---|---|---|
| 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.3 | 0.00 ± 0.00 | 0.12 ± 0.27 |
| 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.5 | 0.02 ± 0.00 | 0.22 ± 0.17 |
| 0.1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.7 | 0.01 ± 0.00 | 0.45 ± 0.32 |
| 0.2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.0 | 0.01 ± 0.00 | 0.29 ± 0.19 |

Under ε-greedy exploration mutual cooperation is essentially absent (0.01 on average over all 80 settings, at most 0.11), confirming **RQ2**. Under Boltzmann exploration a cooperation region appears (Figure 1): for x ≤ 0.2 and α ≥ 0.2 the CC share is 0.99 ± 0.05. Off the boundary, the simulation agrees with the sign of Δ in 70 of 75 settings (**RQ1**). All five disagreements are cases where theory predicts cooperation but the simulation defects, at small α (0.01 and 0.05 with x ≤ 0.2) or next to the boundary (x = 0.3). This is the expected direction for a finite simulation: the theory is a limit as exploration vanishes, and the expected time to reach cooperation grows quickly when many joint experiments are required (the paper's Section 6.1); slow learners defecting is Corollary 5. On the boundary (Table 1), runs alternate between long cooperative and defecting phases, producing intermediate shares with large variance across seeds. Doubling the run length changes the CC share by at most 0.05 in 153 of 160 settings (maximum 0.17, next to the boundary).

### 4.2 One-step memory (Experiment B; RQ3)

Against fixed opponents the tabular agent learns the correct best replies: for γ ≥ 0.9 it defects against AllC (payoff 4.89 ± 0.30) and AllD, and cooperates with GrimTrigger (policy CDDD in all 30 runs, payoff 3.00 ± 0.00) and TitForTat (AllC in 17 of 30 runs, payoff 2.87 ± 0.18). Since cooperating forever is already a best reply to TfT or Grim, nothing pushes the agent towards TfT itself.

![Figure 2. Policies learned by two tabular agents in self-play, by discount factor γ and exploration rule (both players, 5 seeds). TfT agreement by opponent is in figures/memory_tft_agreement.png.](../figures/memory_policy_freq.png)

In self-play (Figure 2), every run with γ ≤ 0.5 learns AllD. With ε-greedy exploration and γ ≥ 0.9, 73% of the learned policies are reciprocal (Grim, Pavlov or TfT) and 23% are AllD, but exact TfT appears only once in 30 cases. With Boltzmann exploration, 93% of the policies are AllD even for γ ≥ 0.9: the larger exploration makes the partner unreliable, and defection is the best reply to an unreliable partner. The TfT agreement of the learned policies peaks at 0.72 ± 0.18 (ε-greedy, γ = 0.9); reciprocal policies match TfT after CC and CD but usually not after DC and DD.

### 4.3 Deep Q-networks (Experiment C; RQ3)

![Figure 3. DQN training (mean ± std over 5 seeds): payoff during ε-greedy training (left) and greedy validation payoff (right).](../figures/training_curves.png)

All networks converge (Figure 3); the best validation payoff is 2.69 ± 0.05 for MLP(k=1), 2.62 ± 0.02 for MLP(k=3) and 2.66 ± 0.06 for the GRU, which learns more slowly and keeps improving until about 3,000 matches.

*Table 2. Frozen DQN agents: payoff per round and TfT agreement (mean ± std over 5 seeds). Per-opponent results: figures/dqn_vs_opponents.png.*

| Agent | Training opponents | Held-out opponents | All opponents | TfT agreement |
|---|---|---|---|---|
| MLP(k=1) | 2.69 ± 0.00 | 2.07 ± 0.00 | 2.55 ± 0.00 | 0.95 ± 0.00 |
| MLP(k=3) | 2.61 ± 0.02 | 2.78 ± 0.09 | 2.65 ± 0.03 | 0.92 ± 0.09 |
| GRU | 2.65 ± 0.04 | 2.40 ± 0.37 | 2.59 ± 0.06 | 0.94 ± 0.01 |

All three agents learn the same type of strategy: cooperate first, keep cooperating while the opponent does, and defect after being exploited, matching TfT in 92–95% of rounds (Table 2). Read as a memory-1 policy, MLP(k=1) is Grim (CDDD) in all five seeds, while the GRU learns CDDD (2 seeds), CDCC (2) or Pavlov (1). No agent exploits AllC (payoff 3.00 rather than 5): early in a match AllC is indistinguishable from TitForTat or GrimTrigger, and probing would trigger permanent punishment from GrimTrigger. The agents differ against the held-out SuspiciousTFT, which opens with D: the Grim-like MLP(k=1) never recovers (1.15 ± 0.01), the GRU sometimes does (1.79 ± 0.74) and MLP(k=3) usually does (2.58 ± 0.20). As a consistency check, MLP(k=1) agrees with the tabular agent trained against the same pool (γ = 0.95, ε-greedy, modal policy CDCC) on the two reciprocity states (C after CC, D after CD) but not on the two forgiveness states.

### 4.4 Noise (Experiment D; RQ4)

![Figure 4. Cooperation rate in self-play under observation noise (mean ± std over seeds); grey lines are fixed reference strategies.](../figures/noise.png){h=3.0}

*Table 3. Cooperation rate in self-play under observation noise ε (mean ± std over seeds).*

| Agent | ε = 0 | ε = 0.05 | ε = 0.10 |
|---|---|---|---|
| TitForTat | 1.00 ± 0.00 | 0.67 ± 0.01 | 0.60 ± 0.01 |
| Pavlov | 1.00 ± 0.00 | 0.88 ± 0.00 | 0.78 ± 0.01 |
| GenerousTFT | 1.00 ± 0.00 | 0.81 ± 0.02 | 0.73 ± 0.01 |
| MLP(k=1) | 1.00 ± 0.00 | 0.36 ± 0.01 | 0.24 ± 0.01 |
| MLP(k=3) | 0.90 ± 0.22 | 0.64 ± 0.18 | 0.52 ± 0.19 |
| GRU | 1.00 ± 0.00 | 0.56 ± 0.21 | 0.42 ± 0.23 |
| GRU trained with noise | 1.00 ± 0.00 | 0.71 ± 0.04 | 0.72 ± 0.07 |

A single misread move makes TfT retaliate and triggers a chain of mutual retaliation, so TfT's cooperation falls from 1.00 to 0.60 at 10% noise, while Pavlov (0.78) and GenerousTFT (0.73) recover, as predicted by Nowak & Sigmund (1993). Agents trained without noise degrade more than TfT, in proportion to how unforgiving their policy is: the Grim-like MLP(k=1) falls to 0.24. The GRU retrained under noise is the most robust learned agent (0.72 ± 0.07 at 10% noise, payoff 2.59 per round), on par with GenerousTFT. The tabular agent loses its limited cooperation as soon as noise is present (0.29 ± 0.39 without noise, at most 0.05 with noise), and the memoryless learners, which never observe the opponent's moves, are unaffected by construction (Boltzmann, α = 0.7: 0.25 ± 0.20 at every noise level).

### 4.5 Tournament and hidden-state analysis (Experiment E)

In a round-robin tournament of all 13 strategies and frozen agents (50 matches per pair and seed; figures/tournament.png), the top three are GenerousTFT (2.74 per round), TitForTat (2.74) and TitForTwoTats (2.71), followed by the learned agents MLP(k=3) (2.70), GRU (2.70), the tabular agent (2.68) and MLP(k=1) (2.66); AllD ranks last (1.93), reproducing Axelrod's (1984) finding that unconditional defection wins individual encounters but loses overall.

![Figure 5. First two principal components of 5,770 GRU hidden states (seed 0), coloured by opponent; explained variance 56% and 22%.](../figures/pca_gru.png){h=2.9}

The first component separates trade-war histories (AllD, mean PC1 = −4.75) from cooperative ones (all nice opponents near +1.1), and the second isolates histories with mixed moves (Random +1.25, SuspiciousTFT +1.80) (Figure 5). The five nice training opponents and the held-out GenerousTFT lie on a single curve: against a cooperating agent they generate identical histories, so the hidden state encodes how cooperative the match has been rather than the opponent's identity.

### 4.6 Opponent prediction (Experiment F; RQ3)

![Figure 6. Stage 1 (mean over 5 seeds): test accuracies (left) and strategy-classification accuracy by round (right). The GRU confusion matrix is in figures/supervised_confusion.png.](../figures/supervised_accuracy.png)

*Table 4. Supervised prediction accuracy on the test set (mean ± std over 5 seeds).*

| Model | Next move (test) | Next move (held-out) | Strategy (last round) |
|---|---|---|---|
| GRU | 0.906 ± 0.005 | 0.851 ± 0.003 | 0.517 ± 0.004 |
| MLP(k=1) | 0.878 ± 0.006 | 0.763 ± 0.002 | 0.284 ± 0.005 |
| MLP(k=3) | 0.904 ± 0.004 | 0.883 ± 0.020 | 0.388 ± 0.006 |
| MLP(k=5) | 0.906 ± 0.005 | 0.882 ± 0.014 | 0.443 ± 0.005 |

Next-move prediction is easy for every model with more than one round of context (0.90–0.91); the residual error comes mainly from the Random opponent. Strategy identification is where memory matters: the GRU reaches 0.517 against 0.284–0.443 for the MLPs (chance 1/7 ≈ 0.14). Each MLP plateaus once its window is full (MLP(k=1) at 0.29 from round 3), whereas the GRU keeps accumulating evidence (0.55 by round 10). Most remaining confusions are unavoidable: AllD (0.95) and Random (0.84) are recognised reliably, while the five nice strategies are confused with one another because they all cooperate against a cooperator. On held-out opponents the GRU predicts next moves slightly worse than MLP(k=3) and MLP(k=5) (0.851 vs 0.883), suggesting a closer fit to the training strategies.

## 5. Discussion

**Memory produces reciprocity, not exact Tit-for-Tat.** Every agent with memory that learns to cooperate does so conditionally, cooperating after mutual cooperation and retaliating after exploitation, the two defining features of TfT. What follows a punishment round varies, and the most frequent choice is Grim (never forgive). Without noise, forgiveness is never tested, because a well-behaved opponent never needs to be forgiven, so the training signal does not select TfT over Grim.

**The GRU is a better model of the opponent but not a better player.** It identifies the opponent's strategy far better than any fixed window (0.52 vs at most 0.44) because it integrates evidence over the whole match, yet its payoff is within 0.1 per round of the MLPs. The PCA explains the gap: against this opponent pool, a good policy only needs to know whether the opponent defected recently, which a short window already provides.

**Noise reverses the ranking of strategies.** Unforgiving policies, optimal without noise, collapse into trade wars after a single misread move, whereas training under noise teaches the GRU to forgive. In trade-policy terms, when signals are unreliable, some forgiveness is necessary to avoid escalation.

**Exploration matters with and without memory.** Without memory, ε-greedy exploration makes leaving cooperation (one player's mistake) more likely than returning to it (two simultaneous mistakes), so defection prevails, as the theory predicts. With memory the ordering reverses in our tabular experiments: ε-greedy self-play sustains reciprocity more often than Boltzmann, whose larger exploration makes the partner look unreliable.

## 6. Limitations

The paper's predictions are limits as exploration vanishes, whereas our runs use fixed exploration (ε = 0.05, τ = 0.2) and 200,000 rounds; the disagreements at small α are consistent with finite-time effects but not proven to vanish. At x = 1/3 the process is bistable, so 5 seeds give imprecise means (standard deviation up to 0.32). Five of the seven training opponents behave identically against a cooperator; a richer pool would reward memory more and could favour the GRU as a player. Network size, learning rates, exploration schedules and training lengths were not tuned systematically, and the GRU was trained longer than the MLPs. The tabular agent's decaying step size and γ-scaled temperature were necessary for stable results, and other choices would change the Boltzmann results. Finally, only the GRU was retrained under noise, with 3 seeds.

## 7. Conclusion

We reproduced the central result of Dolgopolov (2022): memoryless Q-learners cooperate only with Boltzmann exploration and a sufficiently large learning rate (mutual cooperation 0.99 ± 0.05 for x ≤ 0.2 and α ≥ 0.2; agreement with the theory in 70 of 75 settings), while ε-greedy learners defect; our trade-war payoffs lie exactly on the theoretical boundary, where both outcomes occur. Agents with memory, whether tabular, MLP or GRU deep Q-networks, learn reciprocal strategies that agree with Tit-for-Tat in over 90% of rounds but tend towards the unforgiving Grim Trigger. The GRU is the best model of the opponent but not the best player, and under noise only the GRU trained with noise keeps cooperating at the level of Generous Tit-for-Tat: forgiveness, for learning agents as for countries, must be learned in a noisy environment.

## 8. References

- Axelrod, R. (1984). *The Evolution of Cooperation*. New York: Basic Books.
- Dolgopolov, A. (2022). Reinforcement learning in a prisoner's dilemma. SSRN Working Paper 4240842.
- Hausknecht, M., & Stone, P. (2015). Deep recurrent Q-learning for partially observable MDPs. In *AAAI Fall Symposium on Sequential Decision Making for Intelligent Agents*.
- Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533.
- Nowak, M., & Sigmund, K. (1993). A strategy of win-stay, lose-shift that outperforms tit-for-tat in the Prisoner's Dilemma game. *Nature*, 364, 56–58.
- Sandholm, T. W., & Crites, R. H. (1996). Multiagent reinforcement learning in the iterated prisoner's dilemma. *Biosystems*, 37(1–2), 147–166.
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). Cambridge, MA: MIT Press.
