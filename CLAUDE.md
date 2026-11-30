# CLAUDE.md — Deep Learning Project: Q-Learning and GRU Agents in an Iterated Trade-War Game

> **For Claude Code.** This file is the full brief. There is no other context and no code yet.
> The folder already contains the paper PDF (Dolgopolov, *Reinforcement Learning in a Prisoner's Dilemma*) and the
> project proposal (Word file). **Read both before Prompt 1.** The proposal was discussed with and approved by the professor:
> if it conflicts with this file on goals or scope, follow the proposal and tell the user in one line.
>
> The user wants the project **finished, working and error-free in 4 prompts** (Section 9). They do not need explanations
> while you work. Work autonomously: make reasonable decisions yourself, fix your own errors, and only stop to ask if you are
> truly blocked. Keep chat output short: what was done, what was produced, any problems.

---

## 1. Deliverables and deadline

Course: deep learning project, done in pairs. **Deadline: 2 December 2026.** Deliverables:

1. **Report** — context, goals, methodology, results, conclusion.
2. **Code** — a GitHub repository (this folder).
3. **5-minute video** — replaces a formal presentation.

The project **must contain a deep learning model**: here, a GRU-based Deep Q-Network (plus an MLP baseline).

## 2. Project in one paragraph

Two countries play an iterated prisoner's dilemma framed as a trade war: each round **C = keep trade open**, **D = impose tariffs**.
Part 1 reproduces Dolgopolov (2022): **memoryless** Q-learners (only Q(C) and Q(D)) can still end up cooperating, and the outcome
depends on the learning rate α and the exploration rule (ε-greedy → defection; Boltzmann/logit → cooperation possible in part of
the parameter space). Part 2 gives agents memory — a 1-step Q-table, then a **GRU Deep Q-Network** reading the whole history,
compared against an **MLP** that sees a fixed window — and asks whether agents with memory **rediscover Tit-for-Tat**.
Part 3 adds noise (misread moves) and looks inside the GRU with PCA.

## 3. Research questions

- **RQ1** — Do memoryless Q-learners converge to cooperation or defection, and how does it depend on α (vs the paper)?
- **RQ2** — Does ε-greedy always lead to defection while Boltzmann allows cooperation?
- **RQ3** — Do agents with memory (1-step table, MLP, GRU) learn Tit-for-Tat-like strategies? Does the GRU beat the MLP?
- **RQ4** — With noise, does cooperation break down, and which agent copes best?

## 4. Game specification (fixed)

| | Opponent C | Opponent D |
|---|---|---|
| **Me C** | 3, 3 | 0, 5 |
| **Me D** | 5, 0 | 1, 1 |

- T=5 > R=3 > P=1 > S=0; 2R > T+S.
- Match length: after each round, continue with probability **δ = 0.95** (≈20 rounds).
- Noise ε ∈ {0, 0.05, 0.10}: each player **observes** the opponent's move flipped with probability ε (independently per player).
  Payoffs always use the **actual** moves. Strategies and agents act only on what they observe.
- **Training opponents:** AllC, AllD, Random(0.5), TitForTat, GrimTrigger, Pavlov (win-stay-lose-shift: repeat after CC or DC, switch after CD or DD), TitForTwoTats.
- **Held-out opponents (evaluation only):** GenerousTFT (forgives an observed D with prob 0.1), SuspiciousTFT (opens with D).
- All headline numbers: mean ± std over **5 seeds** (3 seeds is acceptable for the neural networks if time is short — say so in the report).

## 5. Project structure (keep it this simple)

```
ML_proj_Insper/
├── CLAUDE.md
├── <paper>.pdf, <proposal>.docx      # already here, do not move or rename
├── requirements.txt
├── .gitignore                        # .venv/, __pycache__/, .pytest_cache/, *.pt
├── README.md                         # 5 lines max: title, install, `python run_all.py`. No logs, no explanations.
├── run_all.py                        # runs every experiment, writes results/ and figures/
├── src/
│   ├── game.py                       # payoffs, play_match, noise
│   ├── strategies.py                 # fixed + held-out strategies
│   ├── agents.py                     # MemorylessQ, MemoryQ, MLP-DQN, GRU-DQN
│   ├── experiments.py                # one function per experiment
│   └── plots.py                      # all figures
├── tests/
│   └── test_core.py                  # fast sanity tests (< 30 s total)
├── results/                          # CSVs (committed: small)
├── figures/                          # PNGs (committed)
└── report/
    ├── report.md
    └── report.docx                   # final deliverable
```

No other documentation files, logs or notebooks.

## 6. Technical rules

- Python 3.10+, `.venv`. `requirements.txt`: numpy, pandas, matplotlib, torch (CPU), scikit-learn, pytest, python-docx.
- Run from the repo root; imports like `from src.game import play_match` (add `src/__init__.py`).
- Moves are `"C"`/`"D"`; joint state string `"CD"` = (my move, opponent's observed move).
- Player interface: `act(my_hist, opp_obs_hist) -> "C"|"D"`, optional `reset()` at match start. Learning agents have `update(...)`;
  experiment code calls `update`, the game engine does not.
- Every random function takes a seeded `rng`; set seeds for `random`, `numpy`, `torch` at the start of each run.
- **CPU budget:** `python run_all.py` must finish in **≤ 40 minutes** on a laptop CPU. `python run_all.py --quick` must finish in **≤ 3 minutes**
  (fewer seeds, shorter runs) and exercise every code path. Tune run lengths to meet this; tabular loops in plain Python/NumPy.
- `run_all.py` skips an experiment whose CSV already exists unless `--force` is given, so a crash can be resumed.
- Figures: matplotlib, readable at slide size (font ≥ 12), titled, axes labelled, saved at 200 dpi to `figures/`.
- Zero errors and zero warnings you could reasonably remove. Tests must pass.

## 7. Methods (what to implement)

**7.1 MemorylessQ (paper's agent).** `Q(a) ← (1−α)Q(a) + α·payoff`, no state. Exploration: ε-greedy (ties → C) or Boltzmann
`P(a) = exp(Q(a)/τ)/Σ exp(Q(b)/τ)` (subtract max Q first). Q-values persist across matches.

**7.2 Experiment A — Phase 1 sweep (RQ1, RQ2).** Two MemorylessQ agents in self-play, one continuous run (no match restarts —
memoryless agents ignore boundaries). Read the paper (Section 5, Figure 2, Corollaries 1–3) and **match Figure 2's axes and
parameterisation** as closely as possible; if the figure varies a payoff parameter, sweep it too. Default α grid:
{0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0}, both exploration rules, small exploration (e.g. ε = 0.05, τ chosen so exploration
is comparable), 5 seeds. Measure shares of CC / CD+DC / DD over the **last 20%** of rounds; choose run length so doubling it does
not change results noticeably. Output: `results/phase1.csv`, heatmap or line plot of cooperation share per rule
(`figures/phase1_*.png`), and a short comparison with the paper's prediction.

**7.3 MemoryQ (1-step memory).** States {start, CC, CD, DC, DD}, standard Q-learning
`Q(s,a) ← Q(s,a) + α[r + γ max Q(s',·) − Q(s,a)]`, target = r on the last round of a match. Methods: `act(state)`,
`update(s,a,r,s_next,done)`, `greedy_policy()`.

**7.4 Experiment B — memory and Tit-for-Tat (RQ3, tabular).** Matches with δ = 0.95, state from **observed** moves.
(a) MemoryQ vs each training opponent, (b) MemoryQ self-play. γ ∈ {0, 0.5, 0.9, 0.95, 0.99}, both rules, 5 seeds.
Classify the greedy policy over {CC, CD, DC, DD} among the 16 memory-1 policies (name TitForTat = CDCD order C,D,C,D for
CC,CD,DC,DD; Pavlov = C,D,D,C; AllD; AllC; else the 4-letter code). Compute TfT agreement (share of the 4 states equal to TfT).
Output: `results/memory_tabular.csv`, a policy-frequency figure for self-play and a TfT-agreement-vs-γ figure.

**7.5 DQN agents (the deep learning part).**
- Input encoding: each round = one-hot of the joint observed move (CC, CD, DC, DD) → 4 dims.
- **MLP-DQN:** input = last k rounds flattened (4k, zero-padded at match start), Linear(4k,64)–ReLU–Linear(64,64)–ReLU–Linear(64,2). k ∈ {1, 3}.
- **GRU-DQN (DRQN):** `nn.GRU(4, 64, batch_first=True)` + `Linear(64, 2)`; acts by stepping the hidden state round by round (reset each match);
  replay stores whole matches; training unrolls sampled matches with a padding mask and computes the loss at every round.
- Shared: γ = 0.95, Adam lr 1e-3, weight decay 1e-4, Huber loss, batch 64 (transitions or matches), target network synced every
  ~500 updates, ε decays 1.0 → 0.05, gradient clipping (max norm 10). Each match samples an opponent from the training pool.
  Pick the number of matches so training curves flatten within the CPU budget (log a smoothed payoff curve to check).
- Keep a small validation set of matches; keep the best checkpoint by validation payoff (early stopping — counts as regularisation).
- Sanity check: MLP with k = 1 should learn policies consistent with MemoryQ at γ = 0.95.

**7.6 Experiment C — neural agents (RQ3).** Train MLP(k=1), MLP(k=3), GRU, each with the seeds. Evaluate frozen (ε = 0) against
every training **and held-out** opponent: payoff per round, cooperation rate, TfT agreement (share of rounds where the agent's move
equals what TfT would play given the same observed history). Output: `results/dqn_eval.csv`, `figures/training_curves.png`,
`figures/dqn_vs_opponents.png` (grouped bars: agent × opponent, held-out marked).

**7.7 Experiment D — noise (RQ4).** Repeat the key settings at ε ∈ {0, 0.05, 0.10}: best Phase-1 configuration per rule,
MemoryQ self-play (γ = 0.95), and the trained MLP/GRU agents (evaluation under noise; retraining under noise for the GRU if time allows).
Also include TitForTat, Pavlov and GenerousTFT self-play as reference lines. Output: `results/noise.csv`,
`figures/noise.png` (cooperation rate vs noise, one line per agent, error bars).

**7.8 Experiment E — tournament and PCA.**
- Round-robin of all frozen agents and all fixed strategies (including held-out): average payoff per round, ranking table
  → `results/tournament.csv`, `figures/tournament.png`.
- PCA (scikit-learn, 2 components) on GRU hidden states collected while playing each opponent; scatter coloured by opponent,
  explained variance in the title → `figures/pca_gru.png`.

**7.9 Tests (`tests/test_core.py`).** TfT vs AllD = C then D; TfT vs TfT no noise = all C; mean match length ≈ 20;
payoffs use actual moves under noise; MemorylessQ learns D vs AllC and vs AllD; Boltzmann limits (τ→0 greedy, large τ ≈ 0.5,
no overflow); MemoryQ with γ = 0 learns all-D vs TitForTat; DQN forward shapes correct; one tiny DQN training run completes.

## 8. Report requirements (`report/report.md` → `report/report.docx`)

Length about 6–10 pages with figures. Sections:
1. **Context** — trade wars as a repeated prisoner's dilemma; why cooperation is hard; Dolgopolov's result.
2. **Goals** — the four research questions (as approved in the proposal).
3. **Methodology** — game, opponents, the three agent types (memoryless Q, memory-1 Q, MLP/GRU DQN), training details, evaluation metrics, seeds.
4. **Results** — one subsection per experiment (A–E), each with its figure(s), the key numbers (mean ± std) and 2–4 sentences of interpretation.
   Report honestly what did and did not match the paper or expectations.
5. **Discussion** — does memory produce Tit-for-Tat? does the GRU add value over the MLP? effect of noise; what PCA shows.
6. **Limitations** — finite runs approximate the paper's limit results; small opponent pool; neural results depend on hyperparameters; seeds.
7. **Conclusion** — 1 paragraph.
8. **References** — Dolgopolov (2022); Sutton & Barto (2018); Mnih et al. (2015); Hausknecht & Stone (2015); Axelrod (1984); Nowak & Sigmund (1993); Sandholm & Crites (1996).

Every number in the report comes from `results/`. Build the .docx with python-docx (headings, embedded figures from `figures/`, tables
for key results). Put author placeholders "Author 1, Author 2" on the title page and **tell the user to fill them in**. Add the GitHub
repo URL placeholder.

## 9. The four prompts

The user will send these one at a time. Do the whole prompt, verify, then report briefly and stop.

### Prompt 1 — "Build the project"
Read the paper PDF and the proposal. Create the structure (Section 5), all code (Sections 6–7), tests. Run `python -m pytest`
and `python run_all.py --quick` until both pass with no errors. Report: test results, quick-run time, any decision you made
that differs from this file (e.g. Figure 2 axes).

### Prompt 2 — "Run the experiments"
Run `python run_all.py` (full). If it would exceed the CPU budget, reduce run lengths sensibly first and say so. Check every
figure exists and looks correct (open the PNGs). Sanity-check the results (ε-greedy → defection; MLP k=1 consistent with MemoryQ;
noise lowers cooperation for TfT). If something is clearly a bug, fix it and rerun only what is affected. Report: a compact
table of the headline numbers per experiment and the list of figures.

### Prompt 3 — "Write the report and prepare the repo"
Write `report/report.md` and build `report/report.docx` (Section 8). Write the 5-line README. Initialise git, make a clean first
commit, and print the exact commands for the user to create the GitHub repo and push (`gh repo create ...` if `gh` is installed,
otherwise the manual steps). Do not push without the user's confirmation.

### Prompt 4 — "Prepare the video"
Create `report/video_kit.md` containing:
- a **5-minute script** split into timed sections (e.g. 0:00–0:30 hook and context, 0:30–1:15 goals, 1:15–2:15 method,
  2:15–4:00 results, 4:00–4:40 discussion/limitations, 4:40–5:00 conclusion), written as spoken sentences, ~650–700 words total,
  with lines split between **Speaker A** and **Speaker B** (pair project);
- a **slide plan** (8–10 slides): title, one-line message and which figure from `figures/` to show on each;
- the **5 key numbers** to remember;
- **likely professor questions** with short answers (e.g. why Q-learning, why a GRU, what "stochastic stability" means,
  why ε-greedy vs Boltzmann differ, what the PCA shows, limitations);
- recording tips (screen-record the slides, keep each speaker under 2.5 min, show the repo briefly).
Optionally also build `report/slides.pptx` from the slide plan with python-pptx using the figures.

## 10. Status (tick after each prompt)

- [x] Prompt 1 — project built, tests and quick run pass
- [x] Prompt 2 — full experiments run, figures checked
- [x] Prompt 3 — report.docx written, git repo ready
- [ ] Prompt 4 — video kit ready
