"""Collapse without any neural network: a discrete distribution re-estimated from its own samples.

counts ~ Multinomial(M, p_n),  p_{n+1} = counts / M

This is a Markov chain on distributions. A Dirac (one word has all the mass) is an absorbing state,
and the chain reaches one with probability 1: in each round, all M draws are the same word with
probability at least K^-M, so P(not absorbed after n rounds) <= (1 - K^-M)^n -> 0.
"""
import numpy as np


def run(p0, m, seed):
    rng, path = np.random.default_rng(seed), [np.asarray(p0, float)]
    while path[-1].max() < 1:
        path.append(rng.multinomial(m, path[-1]) / m)
    return np.array(path)


if __name__ == "__main__":
    print("Slide 5: 4 words, 10 draws per generation")
    for n, p in enumerate(run([.4, .3, .2, .1], 10, seed=489)):
        print(f"  p_{n} = {p}")

    zipf = 1 / np.arange(1, 17)
    path = run(zipf / zipf.sum(), 60, seed=0)
    left = (path > 0).sum(1)
    print("Slide 4: 16 words, 60 draws per generation")
    print("  words left at generations 0, 1, 5, 20:", left[[0, 1, 5, 20]], "| one word left at generation", len(path) - 1)

    ends = [run([.4, .3, .2, .1], 10, seed=s) for s in range(5000)]
    print("5000 runs with 4 words: median time to collapse", np.median([len(e) - 1 for e in ends]))
    print("  how often each word wins:", np.bincount([e[-1].argmax() for e in ends], minlength=4) / 5000, "(start: 0.4 0.3 0.2 0.1)")
