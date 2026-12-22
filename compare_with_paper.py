"""Figures of the talk, from the saved results (no GPU needed).

figures/perplexity_vs_paper.png   our two runs over the range of the paper's five runs (Fig. 1b, 1c)
figures/generated_text.png        perplexity of the generated blocks, scored by model 0 (Fig. 1b, left)
figures/beam_vs_sampling.png      extra test: beam search against sampling, 25% of the data

The paper's ranges in results/paper_fig1_ranges.csv were read off its figure, so they are approximate.
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
ORANGE, BLUE, INK, BAND = "#C93F20", "#1F5C99", "#2B2A2C", "#BDB5AA"


def summary(*path):
    out = {}
    with open(os.path.join(RES, *path)) as f:
        for r in csv.DictReader(f):
            out.setdefault(r["condition"], []).append((int(r["model_gen"]), float(r["test_ppl_mean"])))
    return {k: np.array(sorted(v)) for k, v in out.items()}


def paper_ranges():
    out = {}
    with open(os.path.join(RES, "paper_fig1_ranges.csv")) as f:
        for r in csv.DictReader(f):
            out.setdefault(r["setting"], []).append([float(r[k]) for k in ("generation", "low", "high")])
    return {k: np.array(v) for k, v in out.items()}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), dpi=180)
    plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 11})
    runs, paper = [summary("main", f"seed{s}", "summary.csv") for s in (0, 1)], paper_ranges()

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for i, p in enumerate(paper.values()):
        ax.fill_between(p[:, 0], p[:, 1], p[:, 2], color=BAND, lw=3, label="Paper, range of 5 runs" if i == 0 else None)
    for cond, color, name in (("replace0_e5", ORANGE, "no real data"), ("replace10_e10", BLUE, "10% real data")):
        for s, style in ((0, "-"), (1, "--")):
            ax.plot(*runs[s][cond].T, style, color=color, marker="o", ms=4, label=f"Ours, {name}, run {s}")
    ax.set(xlabel="Generation (0 = trained on real data)", ylabel="Perplexity on real test text", xticks=range(10), ylim=(30, 65))
    ax.legend(frameon=False, fontsize=9)
    save(fig, "perplexity_vs_paper.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.logspace(0, 2.2, 45)
    for g, color in ((0, INK), (1, "#8A8580"), (8, ORANGE)):
        v = np.load(os.path.join(RES, "main", "seed0", "replace0_e5", f"ppl_under_model0_gen{g}.npy"))
        ax.plot(np.sqrt(bins[1:] * bins[:-1]), np.histogram(v, bins)[0] / len(v), color=color, label=f"Text by model {g}")
        print(f"text by model {g}: {np.mean(v < 2.5):.1%} of blocks below 2.5, {np.mean(v > 10):.1%} above 10, median {np.median(v):.2f}")
    ax.set(xscale="log", xlabel="Perplexity of a generated block, scored by model 0", ylabel="Share of blocks", ylim=0)
    ax.legend(frameon=False)
    save(fig, "generated_text.png")

    ext = summary("extensions", "summary.csv")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for cond, color, name in (("replace0_e5", ORANGE, "Beam search"), ("replace0_e5_sample", BLUE, "Sampling")):
        ax.plot(*ext[cond].T, color=color, marker="o", label=name)
    ax.set(xlabel="Generation", ylabel="Perplexity on real test text", xticks=range(6), ylim=(30, 65))
    ax.legend(frameon=False)
    save(fig, "beam_vs_sampling.png")


if __name__ == "__main__":
    main()
