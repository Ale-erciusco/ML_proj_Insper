"""Run every experiment and draw every figure.

    python run_all.py            full run  -> results/, figures/
    python run_all.py --quick    smoke run -> results/quick/, figures/quick/
    python run_all.py --force    rerun experiments whose CSVs already exist
    python run_all.py --only A,C rerun only some experiments (A-F)
"""
import argparse
import os
import time
import warnings

import pandas as pd

from src import experiments as ex
from src import plots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", default="ABCDEF")
    args = ap.parse_args()
    mode = "quick" if args.quick else "full"
    cfg = ex.CONFIGS[mode]
    res = os.path.join("results", "quick") if args.quick else "results"
    fig = os.path.join("figures", "quick") if args.quick else "figures"
    models = os.path.join(res, "models")
    os.makedirs(res, exist_ok=True)
    only = set(args.only.replace(",", "").upper())
    t_all = time.time()

    def path(name):
        return os.path.join(res, name)

    def step(letter, title, files, fn):
        """Run fn() -> DataFrame(s) unless all CSVs exist (or --force); return the DataFrames."""
        exists = all(os.path.exists(path(f)) for f in files)
        if exists and not (args.force and letter in only):
            print(f"[{letter}] {title}: cached")
            return [pd.read_csv(path(f)) for f in files]
        t = time.time()
        print(f"[{letter}] {title} ...", flush=True)
        out = fn()
        out = list(out) if isinstance(out, tuple) else [out]
        for df, f in zip(out, files):
            df.to_csv(path(f), index=False)
        print(f"[{letter}] done in {time.time() - t:.0f} s", flush=True)
        return out

    (p1,) = step("A", "Phase 1 sweep (memoryless Q)", ["phase1.csv"], lambda: ex.exp_phase1(cfg))
    (mem,) = step("B", "MemoryQ and Tit-for-Tat", ["memory_tabular.csv"], lambda: ex.exp_memory(cfg))
    dqn, log = step("C", "MLP / GRU DQN agents", ["dqn_eval.csv", "training_curves.csv"],
                    lambda: ex.exp_dqn(cfg, models))
    sanity = ex.mlp_memoryq_sanity(cfg, mem, dqn)
    sanity.to_csv(path("sanity_mlp_vs_memoryq.csv"), index=False)
    (noise,) = step("D", "Noise", ["noise.csv"], lambda: ex.exp_noise(cfg, p1, models))
    (tourn,) = step("E", "Tournament", ["tournament.csv"], lambda: ex.exp_tournament(cfg, mem, models))
    (pca,) = step("E", "PCA of GRU hidden states", ["pca_gru.csv"], lambda: ex.exp_pca(cfg, models))
    summ, byr, conf = step("F", "Stage 1 supervised prediction",
                           ["supervised.csv", "supervised_by_round.csv", "supervised_confusion.csv"],
                           lambda: ex.exp_supervised(cfg))

    print("drawing figures ...", flush=True)
    paths = []
    paths += plots.plot_phase1(p1, fig)
    paths += plots.plot_memory(mem, fig)
    paths += plots.plot_training(log, fig)
    paths += plots.plot_dqn_eval(dqn, fig)
    paths += plots.plot_noise(noise, fig)
    paths += plots.plot_tournament(tourn, fig)
    paths += plots.plot_pca(pca, fig)
    paths += plots.plot_supervised(summ, byr, conf, fig)
    print(f"{len(paths)} figures in {fig}/")
    print(f"total time: {time.time() - t_all:.0f} s ({mode} mode)")


if __name__ == "__main__":
    warnings.simplefilter("default")
    main()
