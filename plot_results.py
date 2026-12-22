"""Figures for the model collapse replication.

Reads every runs/<condition>/seed*/ folder written by collapse.py and makes:
  test_ppl.png        test perplexity on real WikiText-2 per generation (mean ± std over seeds), one panel per condition
  test_ppl_all.png    all conditions on one axis (mean over seeds)
  ppl_hist_<cond>.png per-block perplexity of generated data, scored by model 0 (paper Fig. 1 left)
  diversity.png       distinct-2 of generated data per generation
  summary.csv         one row per condition and generation

    python plot_results.py --runs runs --out figures
"""
import argparse
import csv
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABELS = {
    "replace0_e5": "Replace, 0% real, 5 ep (paper 1b)",
    "replace10_e10": "Replace, 10% real, 10 ep (paper 1c)",
    "accumulate_e5": "Accumulate, 5 ep",
    "replace10_e5": "Replace, 10% real, 5 ep",
    "replace0_e5_continue": "Replace, 0% real, continued FT",
    "replace0_e5_sample": "Replace, 0% real, sampling T=1",
}


def read_results(runs):
    data = {}
    for f in sorted(glob.glob(os.path.join(runs, "*", "seed*", "results.csv"))):
        cond = f.split(os.sep)[-3]
        rows = list(csv.DictReader(open(f)))
        seed = int(rows[0]["seed"])
        data.setdefault(cond, {})[seed] = {int(r["model_gen"]): float(r["test_ppl"]) for r in rows}
    return data


def table(seeds):
    gens = sorted(set().union(*[s.keys() for s in seeds.values()]))
    mat = np.array([[s.get(g, np.nan) for g in gens] for s in seeds.values()])
    return gens, mat


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="figures")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = read_results(a.runs)
    if not data:
        raise SystemExit(f"no results found under {a.runs}")
    conds = [c for c in LABELS if c in data] + [c for c in data if c not in LABELS]

    # ---- test perplexity, one panel per condition, each seed a line (as in the paper)
    n = len(conds)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.4), squeeze=False)
    rows = []
    for ax, c in zip(axes[0], conds):
        gens, mat = table(data[c])
        for seed, s in data[c].items():
            ax.plot(gens, [s.get(g, np.nan) for g in gens], "x--", lw=1, label=f"seed {seed}")
        mu, sd = np.nanmean(mat, 0), np.nanstd(mat, 0)
        ax.fill_between(gens, mu - sd, mu + sd, alpha=0.15)
        ax.set_title(LABELS.get(c, c), fontsize=9)
        ax.set_xlabel("Trained on data from generation")
        ax.set_xticks(gens)
        ax.set_xticklabels(["Real" if g == 0 else str(g) for g in gens])
        ax.grid(alpha=0.3)
        for g, m, s_, k in zip(gens, mu, sd, np.sum(~np.isnan(mat), 0)):
            rows.append({"condition": c, "model_gen": g, "test_ppl_mean": round(m, 3),
                         "test_ppl_std": round(s_, 3), "n_seeds": int(k)})
    axes[0][0].set_ylabel("Test perplexity (real WikiText-2)")
    axes[0][-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "test_ppl.png"), dpi=150)
    plt.close(fig)

    # ---- all conditions together
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for c in conds:
        gens, mat = table(data[c])
        mu, sd = np.nanmean(mat, 0), np.nanstd(mat, 0)
        ax.errorbar(gens, mu, yerr=sd, marker="o", capsize=3, label=LABELS.get(c, c))
    ax.set_xlabel("Generation (0 = trained on real data)")
    ax.set_ylabel("Test perplexity (real WikiText-2)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "test_ppl_all.png"), dpi=150)
    plt.close(fig)

    with open(os.path.join(a.out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ---- histograms of generated-data perplexity under model 0 (first seed of each condition)
    for c in conds:
        seed_dir = sorted(glob.glob(os.path.join(a.runs, c, "seed*")))[0]
        files = sorted(glob.glob(os.path.join(seed_dir, "ppl_under_model0_gen*.npy")),
                       key=lambda s: int(s.split("gen")[-1].split(".")[0]))
        if not files:
            continue
        vals = [np.load(f) for f in files]
        lo = max(1.0, min(v.min() for v in vals))
        hi = max(v.max() for v in vals)
        bins = np.logspace(np.log10(lo), np.log10(hi), 120)
        fig, ax = plt.subplots(figsize=(6, 3.6))
        for f, v in zip(files, vals):
            g = int(f.split("gen")[-1].split(".")[0])
            ax.hist(v, bins=bins, weights=np.ones_like(v) / len(v), alpha=0.4, label=f"Generation {g}")
        ax.set_xscale("log")
        ax.set_xlabel("Perplexity of generated block, scored by model 0")
        ax.set_ylabel("Fraction of blocks")
        ax.set_title(LABELS.get(c, c), fontsize=9)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, f"ppl_hist_{c}.png"), dpi=150)
        plt.close(fig)

    # ---- diversity (distinct-2) of generated data
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for c in conds:
        per_seed = []
        for d in glob.glob(os.path.join(a.runs, c, "seed*", "diversity.csv")):
            per_seed.append({int(r[0]): float(r[1]) for r in csv.reader(open(d))})
        if not per_seed:
            continue
        gens = sorted(set().union(*per_seed))
        mu = [np.mean([s[g] for s in per_seed if g in s]) for g in gens]
        ax.plot(gens, mu, marker="o", label=LABELS.get(c, c))
    ax.set_xlabel("Data generated by model of generation")
    ax.set_ylabel("Distinct-2 (unique bigrams / all bigrams)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "diversity.png"), dpi=150)
    plt.close(fig)
    print(f"figures written to {a.out}")


if __name__ == "__main__":
    main()
