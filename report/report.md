# Learning to Cooperate in an Iterated Trade War: Q-Learning and GRU Agents

Author 1, Author 2

Deep Learning project, Insper, December 2026

Code: https://github.com/<your-username>/<your-repo>

## 1. Context

Two trading countries face a recurring choice: keep trade open (C) or impose tariffs (D). A tariff pays off for the country that imposes it alone, but when both impose tariffs both lose. Each round pays (my payoff, other's payoff) of (3, 3) for C/C, (0, 5) for C/D, (5, 0) for D/C and (1, 1) for D/D: a prisoner's dilemma. In a single round D is always the better reply, so two self-interested countries end in a trade war worth 1 each instead of 3.

Cooperation can survive when the same players meet repeatedly and remember the past, because retaliation tomorrow makes cooperation worthwhile today. Axelrod's tournaments (1984) made Tit-for-Tat (TfT: cooperate first, then copy the opponent's last move) the classic example, and Nowak & Sigmund (1993) showed that "win-stay, lose-shift" (Pavlov) is more robust when moves are sometimes misread.

Whether *learning* agents find such strategies is a different question. Dolgopolov (2022) studies two Q-learners with **no memory at all**, each storing one value for C and one for D. He proves that they can still end up cooperating, and that the outcome depends on the learning rate α and the exploration rule: with ε-greedy exploration (a random action with fixed probability) they always end in defection, while with logit/Boltzmann exploration (actions tried more often when their estimated value is close to the best) cooperation is the long-run outcome in part of the parameter space. This project reproduces that result and then gives the agents memory: a small table, then neural networks, including a recurrent GRU that reads the whole history of a match.

## 2. Goals

The project answers four research questions, as approved in the proposal (following the professor's feedback, the reproduction of Dolgopolov (2022) became its first part):

- **RQ1.** Do memoryless Q-learners converge to cooperation or defection, and how does this depend on α? Does the simulation agree with the paper's theory?
- **RQ2.** Does ε-greedy exploration always lead to defection while Boltzmann exploration allows cooperation?
- **RQ3.** Do agents with memory (a 1-step Q-table, an MLP with a fixed window, a GRU reading the whole history) learn Tit-for-Tat-like strategies? Does the GRU beat the MLP, both as a player and at identifying the opponent's strategy and predicting its next move (Stage 1 of the proposal)?
- **RQ4.** When moves are sometimes misread (noise of 0%, 5% and 10%), does cooperation break down, and which agent copes best?

## 3. Methodology

### 3.1 Game and opponents

Payoffs are T = 5, R = 3, P = 1, S = 0 (T > R > P > S and 2R > T + S). After each round the match continues with probability δ = 0.95 (20 rounds on average, with no known last round). With noise ε ∈ {0, 0.05, 0.10}, each player *observes* the opponent's move flipped with probability ε, independently; payoffs use the actual moves, but players act only on what they observe.

The seven **training opponents** are AllC, AllD, Random (C with probability 0.5), TitForTat, GrimTrigger (C until the opponent defects once, then D forever), Pavlov (repeat after CC or DC, switch after CD or DD) and TitForTwoTats (D only after two observed Ds in a row). Two **held-out opponents** are only used for evaluation: GenerousTFT (TfT that forgives an observed D with probability 0.1) and SuspiciousTFT (TfT that opens with D).

### 3.2 Agents

**Memoryless Q-learner (the paper's agent).** Only Q(C) and Q(D); after playing a and receiving r, Q(a) ← (1 − α)Q(a) + α·r. Exploration is ε-greedy (ε = 0.05, ties go to C) or Boltzmann, P(a) = exp(Q(a)/τ)/Σ exp(Q(b)/τ) with τ = 0.2, computed after subtracting the larger Q-value so it cannot overflow. Starting values are drawn inside each action's payoff range, Q(C) ~ U[S, R], Q(D) ~ U[P, T], the state space used in the paper.

**MemoryQ (1-step memory).** Tabular Q-learning whose state is the last joint *observed* move (CC, CD, DC, DD, plus a start state): Q(s,a) ← Q(s,a) + α[r + γ max Q(s′,·) − Q(s,a)], with target r on the last round. Because matches end at random, the target jumps between r and r + γ·max Q; with a constant α = 0.1 the learned policies changed from seed to seed even against fixed opponents. We therefore use a step size that decays with the visit count n of each state–action pair, α = 1/n^0.7 with a floor of 0.005 (the Robbins–Monro condition; Sutton & Barto 2018). Exploration is ε-greedy (ε = 0.1) or Boltzmann with τ = 0.3/(1 − 0.95γ), scaled because Q-values grow with γ.

**DQN agents (the deep learning part).** Each round is a one-hot vector of the joint observed move (4 dimensions). The **MLP-DQN** sees the last k ∈ {1, 3} rounds, zero-padded at the start of a match: Linear(4k, 64)–ReLU–Linear(64, 64)–ReLU–Linear(64, 2). The **GRU-DQN** (a deep recurrent Q-network; Hausknecht & Stone 2015) is a GRU with 64 hidden units followed by Linear(64, 2). It steps its hidden state one round at a time (reset each match); replay stores whole matches, and training unrolls them with a padding mask, computing the loss at every round. Both follow Mnih et al. (2015): γ = 0.95, Adam (learning rate 10⁻³, weight decay 10⁻⁴), Huber loss, batch 64, gradient clipping at 10, a target network, and ε decaying linearly from 1.0 to 0.05 over the first 60% of training, with a random training opponent each match. The MLP updates every 4 rounds from 50,000 stored transitions (target synced every 500 updates); the GRU updates once per match on 64 matches, unrolled for at most 50 rounds (target synced every 200 updates). The MLPs train for 3,000 matches and the GRU for 4,500, because its validation payoff was still rising at 3,000. Every 150 matches, the greedy agent plays 5 validation matches against each training opponent, and the best checkpoint is kept (early stopping, also a form of regularisation).

**Stage-1 predictors.** The same architectures (a GRU and MLPs with k ∈ {1, 3, 5}) are trained by supervised learning with two heads, the opponent's next move and the opponent's strategy, at every round. Data: 20,000 matches between a focal strategy and an opponent, both drawn from the training strategies (cut at 60 rounds), split 70/15/15, plus 2,000 matches against the held-out opponents. Loss = binary + categorical cross-entropy; Adam (10⁻³, weight decay 10⁻⁴), dropout 0.2, batch 128, up to 20 epochs with early stopping (patience 3).

### 3.3 Experiments and metrics

**A** (RQ1, RQ2): two memoryless learners play one run of 200,000 rounds; we report the shares of CC, CD+DC and DD in the last 20%. As in the paper's Figure 2, we sweep α ∈ {0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1} and the relative punishment payoff x = (P − S)/(R − S) ∈ {0.1, 0.2, 0.3, 1/3, 0.4, …, 0.9}, keeping T = 5, R = 3, S = 0 and P = 3x (our game is x = 1/3). Every run is continued to 400,000 rounds to check that the length suffices. **B** (RQ3): MemoryQ plays 10,000 matches against each training opponent, against the whole pool and in self-play, for γ ∈ {0, 0.5, 0.9, 0.95, 0.99}; its greedy policy over CC, CD, DC, DD is classified among the 16 memory-1 policies (CDCD = TitForTat, CDDC = Pavlov, CDDD = Grim, DDDD = AllD, CCCC = AllC), ignoring states that cannot occur against a given opponent. **C** (RQ3): frozen DQNs play 100 matches against every opponent. **D** (RQ4): key settings repeated at noise 0, 0.05 and 0.10 in self-play (an agent against a copy of itself). **E**: a round-robin tournament and a PCA of the GRU's hidden states. **F**: Stage-1 accuracies.

Metrics are **payoff per round**, **cooperation rate** and **TfT agreement**, the share of rounds in which the agent plays what TfT would play given the same observed history (for tables: the share of states where the policy equals TfT's). All numbers are **mean ± standard deviation over 5 seeds** (3 seeds for the GRU retrained under noise). The full pipeline (python run_all.py) takes about 21 minutes on a 12-core laptop CPU.

## 4. Results

### 4.1 Experiment A: memoryless learners (RQ1, RQ2)

![Figure 1. Theory: sign of Δ in Dolgopolov's Corollary 4 (symmetric learners, logit rule).](../figures/phase1_theory.png){h=2.7}

For symmetric learners under the logit rule, Corollary 4 predicts cooperation when Δ = 2x + Σₗ₌₂..z (x − qₗ) − (1 − x) < 0 and defection when Δ > 0, where qₗ = 1 − (1 − α)^(l−1) is the value of C after l − 1 rounds of mutual cooperation and z is the number of such rounds needed before C looks better than D. Our trade-war game (x = 1/3) lies exactly on the boundary Δ = 0 whenever α ≥ 1 − √(2/3) ≈ 0.18 (Figure 1), so the theory says both outcomes are possible there.

![Figure 2. Phase 1, Boltzmann exploration: share of mutual cooperation (last 20% of 200,000 rounds, mean of 5 seeds). Solid outlines: theory predicts cooperation; dashed: boundary.](../figures/phase1_boltzmann.png){h=3.3}

| Learning rate α | 0.01 | 0.05 | 0.1 | 0.2 | 0.3 | 0.5 | 0.7 | 1.0 |
|---|---|---|---|---|---|---|---|---|
| ε-greedy | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.02 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.00 |
| Boltzmann | 0.00 | 0.00 | 0.00 | 0.00 | 0.12 ± 0.27 | 0.22 ± 0.17 | 0.45 ± 0.32 | 0.29 ± 0.19 |

*Table 1. Share of mutual cooperation (CC) at our payoffs (x = 1/3), mean ± std over 5 seeds.*

**RQ2 is confirmed.** Under ε-greedy, mutual cooperation is essentially absent: 0.01 on average over all 80 settings and at most 0.11 in any one, with mutual defection 0.94 on average. Under Boltzmann a clear cooperation region appears (Figure 2): for x ≤ 0.2 and α ≥ 0.2 the CC share is 0.99 ± 0.05.

**RQ1 is confirmed, with the expected finite-run deviations.** Off the boundary, the simulation agrees with the sign of Δ in 70 of 75 settings. All five disagreements are "theory predicts cooperation, simulation defects", at small α (0.01 and 0.05 with x ≤ 0.2) or next to the boundary (x = 0.3, α = 0.2 and 0.3). This is the expected direction: the theory is a limit as exploration vanishes, and the paper's Section 6.1 shows that the time needed to reach cooperation grows very fast when many joint experiments are needed, as for small α. Slow learners defecting everywhere is the paper's Corollary 5. On the boundary (Table 1), CC shares are intermediate with a large spread across seeds: single runs alternate between long cooperative and long defecting stretches, which is what "both outcomes are possible" looks like in a finite simulation. Doubling the run length changes the CC share by at most 0.05 in 153 of 160 settings; the largest change (0.17) is at α = 0.3, x = 0.3 under Boltzmann, next to the boundary.

### 4.2 Experiment B: 1-step memory and Tit-for-Tat (RQ3, tabular)

![Figure 3. MemoryQ self-play: learned memory-1 policies (both players, 5 seeds).](../figures/memory_policy_freq.png)

Against fixed opponents MemoryQ learns the correct best replies. For γ ≥ 0.9 it defects against AllC (payoff 4.89 ± 0.30) and AllD, cooperates with GrimTrigger (CDDD in all 30 runs, payoff 3.00 ± 0.00) and mostly cooperates with TitForTat (AllC in 17 of 30 runs, payoff 2.87 ± 0.18). Against TfT or Grim, cooperating forever is a best reply, so there is no pressure to learn TfT itself.

In self-play (Figure 3), memory changes the outcome compared with Experiment A, but only with ε-greedy exploration and a long horizon. With γ ≤ 0.5 every run learns AllD. With ε-greedy and γ ≥ 0.9, 73% of learned policies are **reciprocal** (Grim, Pavlov or TfT) and 23% are AllD; exact TfT appears in only 1 of 30 cases (3%). With Boltzmann, 93% are AllD even for γ ≥ 0.9: its scaled temperature makes the partner explore much more, and against a partner that often defects at random, defecting is the best reply. In frozen self-play at γ = 0.95, ε-greedy learners cooperate 0.29 ± 0.37 of the time (payoff 1.67 ± 0.73), Boltzmann learners 0.10 ± 0.21.

![Figure 4. TfT agreement of the learned policy, by discount factor and by training opponent (visited states only).](../figures/memory_tft_agreement.png)

TfT agreement (Figure 4) peaks at 0.72 ± 0.18 for ε-greedy self-play at γ = 0.9 and averages 0.49–0.55 over all opponents for every γ. The reciprocal policies agree with TfT after CC (cooperate) and CD (retaliate) but often differ after DC and DD, where Grim keeps punishing and Pavlov forgives.

### 4.3 Experiment C: neural agents (RQ3)

![Figure 5. DQN training curves: training payoff (left, ε-greedy play) and validation payoff of the greedy agent (right), mean ± std over 5 seeds.](../figures/training_curves.png)

All three agents learn and their validation payoff flattens (Figure 5); the best validation payoff is 2.69 ± 0.05 for MLP(k=1), 2.62 ± 0.02 for MLP(k=3) and 2.66 ± 0.06 for the GRU. The GRU learns more slowly: its validation payoff keeps rising until about 3,000 matches, when both MLPs have already levelled off.

![Figure 6. Frozen DQN agents against every opponent: payoff, cooperation rate and TfT agreement (mean ± std over 5 seeds). Shaded: held-out opponents.](../figures/dqn_vs_opponents.png){h=4.4}

| Agent | Payoff, training opponents | Payoff, held-out | Payoff, all | TfT agreement |
|---|---|---|---|---|
| MLP(k=1) | 2.69 ± 0.00 | 2.07 ± 0.00 | 2.55 ± 0.00 | 0.95 ± 0.00 |
| MLP(k=3) | 2.61 ± 0.02 | 2.78 ± 0.09 | 2.65 ± 0.03 | 0.92 ± 0.09 |
| GRU | 2.65 ± 0.04 | 2.40 ± 0.37 | 2.59 ± 0.06 | 0.94 ± 0.01 |

*Table 2. Frozen DQN agents: payoff per round and TfT agreement (mean ± std over 5 seeds).*

All three learn the same kind of strategy: **cooperate first, keep cooperating while the opponent does, defect after being exploited**, agreeing with TfT in 0.92–0.95 of rounds (Table 2). As a memory-1 policy, MLP(k=1) is Grim (CDDD) in all 5 seeds; the GRU learns CDDD in 2 seeds, CDCC in 2 and Pavlov (CDDC) in 1. None exploits AllC (payoff 3.00, not 5): early in a match AllC looks exactly like TfT or GrimTrigger, and testing whether the opponent forgives would cost a whole match of punishment against GrimTrigger. The differences appear against the held-out SuspiciousTFT, which opens with D: the Grim-like MLP(k=1) then defects forever (payoff 1.15 ± 0.01), the GRU sometimes recovers (1.79 ± 0.74) and MLP(k=3) recovers most often (2.58 ± 0.20). As a sanity check, MLP(k=1) agrees with the most common MemoryQ policy trained against the same pool (γ = 0.95, ε-greedy: CDCC) on the two reciprocity states, C after CC and D after CD, but not on the two forgiveness states (state agreement 0.50).

### 4.4 Experiment D: noise (RQ4)

![Figure 7. Cooperation rate in self-play as observation noise increases (mean ± std over seeds). Grey lines: fixed reference strategies.](../figures/noise.png){h=3.2}

| Agent (self-play) | ε = 0 | ε = 0.05 | ε = 0.10 |
|---|---|---|---|
| TitForTat | 1.00 ± 0.00 | 0.67 ± 0.01 | 0.60 ± 0.01 |
| Pavlov | 1.00 ± 0.00 | 0.88 ± 0.00 | 0.78 ± 0.01 |
| GenerousTFT | 1.00 ± 0.00 | 0.81 ± 0.02 | 0.73 ± 0.01 |
| MLP(k=1) | 1.00 ± 0.00 | 0.36 ± 0.01 | 0.24 ± 0.01 |
| MLP(k=3) | 0.90 ± 0.22 | 0.64 ± 0.18 | 0.52 ± 0.19 |
| GRU | 1.00 ± 0.00 | 0.56 ± 0.21 | 0.42 ± 0.23 |
| GRU trained with noise (3 seeds) | 1.00 ± 0.00 | 0.71 ± 0.04 | 0.72 ± 0.07 |
| MemoryQ ε-greedy (γ = 0.95) | 0.29 ± 0.39 | 0.00 ± 0.00 | 0.05 ± 0.10 |
| Memoryless Boltzmann (α = 0.7) | 0.25 ± 0.20 | 0.25 ± 0.20 | 0.25 ± 0.20 |

*Table 3. Cooperation rate in self-play under observation noise ε.*

**Noise breaks cooperation, but not equally.** A single misread move makes TfT retaliate, its partner retaliates back, and they fall into alternating or mutual defection: TfT drops from 1.00 to 0.67 at 5% noise and 0.60 at 10%. Pavlov (0.78 at 10%) and GenerousTFT (0.73) recover better, as Nowak & Sigmund (1993) predict. Neural agents trained without noise lose more than TfT, in proportion to how unforgiving their policy is: the Grim-like MLP(k=1) falls to 0.24. The GRU **retrained with noise** copes best of the learned agents (0.72 ± 0.07 at 10%, payoff 2.59 per round), about as well as GenerousTFT. MemoryQ loses its little cooperation as soon as there is noise. The memoryless learners are a control: they never look at the opponent's moves, so noise cannot change their behaviour (their 0.25 differs from Table 1's 0.45 at α = 0.7 because of the large spread across seeds and a shorter run of 100,000 rounds).

### 4.5 Experiment E: tournament and PCA

![Figure 8. Round-robin tournament of all strategies and frozen agents (no noise).](../figures/tournament.png){h=3.0}

In the round-robin tournament (Figure 8, 50 matches per pair and seed), the top three are fixed strategies: GenerousTFT (2.74 per round), TitForTat (2.74) and TitForTwoTats (2.71). The learned agents follow closely: MLP(k=3) 2.70, GRU 2.70, MemoryQ 2.68 (its most common policy against the pool: cooperate first, then CDCC) and MLP(k=1) 2.66. AllD is last (1.93), Axelrod's (1984) classic result: defecting beats any single cooperator head-to-head but loses overall, because it turns every match into a trade war.

![Figure 9. PCA of GRU hidden states (seed 0) collected while playing each opponent.](../figures/pca_gru.png){h=3.0}

The PCA of 5,770 GRU hidden states (Figure 9) explains 56% (PC1) and 22% (PC2) of the variance. PC1 separates the trade-war states (AllD, mean PC1 = −4.75) from the cooperative ones (all nice opponents near +1.1); PC2 separates Random (+1.25) and SuspiciousTFT (+1.80), whose histories mix moves. The five nice training opponents and the held-out GenerousTFT lie on the same curve: against a cooperating agent they produce identical histories, so the GRU cannot, and need not, tell them apart. The hidden state encodes "how cooperative has this match been" rather than the opponent's identity.

### 4.6 Stage 1: predicting and identifying the opponent

![Figure 10. Stage 1: next-move and strategy accuracy (left) and strategy accuracy by round (right), mean over 5 seeds.](../figures/supervised_accuracy.png)

| Model | Next move, test | Next move, held-out | Strategy, last round |
|---|---|---|---|
| GRU | 0.906 ± 0.005 | 0.851 ± 0.003 | 0.517 ± 0.004 |
| MLP(k=1) | 0.878 ± 0.006 | 0.763 ± 0.002 | 0.284 ± 0.005 |
| MLP(k=3) | 0.904 ± 0.004 | 0.883 ± 0.020 | 0.388 ± 0.006 |
| MLP(k=5) | 0.906 ± 0.005 | 0.882 ± 0.014 | 0.443 ± 0.005 |

*Table 4. Stage-1 accuracies (mean ± std over 5 seeds).*

Next-move prediction is easy for every model with more than one round of memory (0.90–0.91); most errors come from the Random opponent, which cannot be predicted. **Identifying the opponent is where memory matters**: the GRU reaches 0.517 at the last round, against 0.284, 0.388 and 0.443 for windows of 1, 3 and 5 rounds (chance is 1/7 ≈ 0.14). Each MLP stops improving once its window is full (MLP(k=1) at 0.29 from round 3), while the GRU keeps accumulating evidence (0.55 by round 10). On held-out opponents, however, the GRU predicts next moves slightly worse than MLP(k=3) and MLP(k=5) (0.851 vs 0.883), a sign that it fits the training strategies more closely.

![Figure 11. GRU strategy classification at the last round (row-normalised; bottom rows: held-out opponents).](../figures/supervised_confusion.png){h=3.0}

The remaining errors are mostly unavoidable (Figure 11): AllD (0.95) and Random (0.84) are recognised reliably, while AllC, TfT, GrimTrigger, Pavlov and TitForTwoTats are confused with each other because, against a cooperating player, they all just cooperate. GenerousTFT is spread over these nice classes, and SuspiciousTFT, which opens with D and then echoes, is mostly classified as Random (0.76).

## 5. Discussion

**Does memory produce Tit-for-Tat?** Memory produces *reciprocity*, not exact TfT. Every agent with memory that learns to cooperate does so conditionally: it cooperates after mutual cooperation and retaliates after being exploited, the two defining features of TfT, so its play agrees with TfT in 92–95% of rounds. What it does after a punishment round varies, and the most common answer is Grim (never forgive) rather than TfT (forgive at once). Without noise forgiveness is never tested, because a well-behaved opponent never needs to be forgiven, so nothing pushes the agents towards TfT's forgiveness.

**Does the GRU add value over the MLP?** As a *predictor*, yes: it identifies the opponent's strategy far better than any fixed window (0.52 vs at most 0.44), because it keeps accumulating evidence over the whole match. As a *player*, not clearly: payoffs differ by less than 0.1 per round and the ranking changes between training and held-out opponents. The PCA explains why: against this pool a good policy only needs to know whether the opponent has defected recently, which a short window already provides.

**Effect of noise.** Noise reverses the noise-free ranking. Unforgiving policies, which look optimal without noise, collapse into trade wars after a single misread move; training under noise teaches the GRU to forgive, and it then cooperates about as much as GenerousTFT. For trade negotiations the lesson matches the classic literature: when signals are noisy, some forgiveness is necessary to avoid escalation.

**Back to Dolgopolov.** Without memory the exploration rule decides the outcome: under ε-greedy, leaving cooperation needs one player's mistake but returning to it needs both players' mistakes at once, so defection wins in the long run. With memory the roles reverse in our tabular experiments: ε-greedy self-play sustains reciprocity more often than Boltzmann, whose larger exploration makes the partner look unreliable.

## 6. Limitations

- **Finite runs approximate limit results.** The paper's predictions hold as exploration vanishes and time goes to infinity; our runs use fixed exploration (ε = 0.05, τ = 0.2) and 200,000 rounds. The disagreements at small α and near the boundary fit this, but we cannot prove they disappear in longer runs.
- **Few seeds for a bistable process.** At our payoffs single runs switch between long cooperative and defecting periods, so 5 seeds give imprecise means (std up to 0.32).
- **Small opponent pool.** Five of the seven training strategies behave identically against a cooperator. A richer pool (exploitable or probing opponents) would reward memory more and might favour the GRU as a player.
- **Hyperparameters.** Network size, learning rate, exploration schedule and training length were not tuned systematically; the GRU was trained longer than the MLPs (4,500 vs 3,000 matches).
- **Tabular design choices.** MemoryQ's decaying step size and γ-scaled temperature were needed for stable results; other choices would change the Boltzmann results.
- **Noise retraining** was done only for the GRU, with 3 seeds.

## 7. Conclusion

We reproduced the main result of Dolgopolov (2022): memoryless Q-learners can cooperate, but only with Boltzmann exploration and a learning rate that is not too small (mutual cooperation 0.99 ± 0.05 for x ≤ 0.2 and α ≥ 0.2; agreement with the theory in 70 of 75 settings), while ε-greedy always ends in defection. Our trade-war payoffs sit exactly on the paper's boundary, where both outcomes occur. Agents with memory, whether a Q-table, an MLP or a GRU deep Q-network, learn reciprocal strategies that agree with Tit-for-Tat in over 90% of rounds, but they tend to be unforgiving (Grim) rather than exact TfT. The GRU is clearly better than the MLP at identifying the opponent (0.52 vs at most 0.44) but not at playing against this pool. Under noise, unforgiving learned strategies collapse, and only the GRU trained with noise keeps cooperating at the level of Generous Tit-for-Tat: for learning agents as for countries, forgiveness has to be learned in a noisy world.

## 8. References

- Axelrod, R. (1984). *The Evolution of Cooperation*. Basic Books.
- Dolgopolov, A. (2022). Reinforcement learning in a prisoner's dilemma. SSRN Working Paper 4240842.
- Hausknecht, M., & Stone, P. (2015). Deep recurrent Q-learning for partially observable MDPs. *AAAI Fall Symposium on Sequential Decision Making for Intelligent Agents*.
- Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533.
- Nowak, M., & Sigmund, K. (1993). A strategy of win-stay, lose-shift that outperforms tit-for-tat in the Prisoner's Dilemma game. *Nature*, 364, 56–58.
- Sandholm, T. W., & Crites, R. H. (1996). Multiagent reinforcement learning in the iterated prisoner's dilemma. *Biosystems*, 37(1–2), 147–166.
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
