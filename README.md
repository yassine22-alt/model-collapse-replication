# Model collapse: a replication

Replication of one claim from Shumailov et al., "AI models collapse when trained on recursively generated data", *Nature* 631, 755–759 (2024), [doi:10.1038/s41586-024-07566-y](https://doi.org/10.1038/s41586-024-07566-y).

Yassine Blali and Mohamed Aymane Bourich, College of Computing, UM6P, December 2026.

## The claim

Fine-tune OPT-125m on WikiText-2, let it write a synthetic copy of the training set, fine-tune a fresh OPT-125m on that copy, and repeat for 9 generations.

- With no real data kept, perplexity on real test text rises by 20 to 28 points (Fig. 1b).
- With 10% real data kept, it rises only slightly (Fig. 1c).

## Result

The perplexity curves replicate. The generated text matches in direction, but not in size.

| Perplexity on real test text | Paper (5 runs, read off Fig. 1) | Ours, run 0 | Ours, run 1 |
|---|---|---|---|
| Model 0 (real data) | 34 | 34.0 | 34.0 |
| No real data, generation 1 | 60–62 | 61.9 | 61.1 |
| No real data, generation 9 | 52–53 | 54.1 | 52.7 |
| 10% real data, generation 1 | 40–42 | 40.7 | 40.4 |
| 10% real data, generation 9 | 37 | 37.1 | 37.2 |

![Our two runs over the range of the paper's five runs](figures/perplexity_vs_paper.png)

**What does not fully match.** As in the paper, the text of later generations moves towards very predictable text, and a tail of improbable text grows. Our tail is much larger: blocks with perplexity above 10 go from 4% (model 0) to 37% (model 8). We have not found the cause.

![Perplexity of the generated blocks, scored by model 0](figures/generated_text.png)

## Setup and differences

Kept from the paper: OPT-125m, full WikiText-2 (37,946 training blocks of 64 tokens), 5-beam search, 9 generations, a fresh pretrained model at every generation, 5 epochs (no real data) or 10 epochs (10% real data), best epoch chosen on real validation text. Learning rate (2e-5) and batch size (128) come from the [released code](https://github.com/Zakahler/curse_recurse).

| | Paper | Ours |
|---|---|---|
| Runs | 5 | 2 (GPU time) |
| Repetition penalty | not mentioned for Fig. 1; 3.0 in the released code | none |
| Prompts after the first round | real blocks in the text; the code can also use generated ones | real blocks |
| Number precision | not stated | 16-bit mixed precision |

## Extra runs (not part of the replication)

25% of the data, 5 generations, one run each, so compare them only with each other. Final perplexity (model 0: 35.9):

| Condition | Folder in `results/extensions/` | Generation 5 |
|---|---|---|
| Beam search, no real data | `replace0_e5` | 55.6 |
| Sampling instead of beam search | `replace0_e5_sample` | 57.9 |
| Continued fine-tuning instead of a fresh model | `replace0_e5_continue` | 45.7 |
| 10% real data, 5 epochs | `replace10_e5` | 38.8 |
| Accumulate all data | `accumulate_e5` | 38.5 |

With beam search, perplexity jumps once and then stays flat. With sampling, it gets worse at every generation. How much of the collapse comes from the loop, and how much from beam search, is our open question.

![Beam search against sampling](figures/beam_vs_sampling.png)

## Run it

```bash
pip install -r requirements.txt

python collapse.py --smoke                 # quick self-test on CPU, no downloads
python compare_with_paper.py               # figures above, from the saved results
python toy_markov_chain.py                 # word-counting example from the slides

# full replication, one run (GPU)
python collapse.py --condition replace0_e5   --seed 0 --gens 9 --out runs
python collapse.py --condition replace10_e10 --seed 0 --gens 9 --out runs
python plot_results.py --runs runs --out figures
```

We ran it on Kaggle (two T4 GPUs) with `model_collapse_kaggle.ipynb`, which contains the same code. Choose the run with `PLAN` in its first code cell.

## Files

| Path | Content |
|---|---|
| `collapse.py` | The experiment: fine-tune, generate, score, repeat |
| `plot_results.py` | Figures for a finished run |
| `compare_with_paper.py` | Our results next to the paper's |
| `toy_markov_chain.py` | Collapse of a discrete distribution, without a neural network |
| `results/main/` | Both runs: test perplexity and Kaggle logs; per-block perplexities for run 0 only |
| `results/extensions/` | The five extra runs |
| `results/paper_fig1_ranges.csv` | Range of the paper's five runs, read off Fig. 1 (approximate) |

## References

- X. Xie and B. Hu, "Reviewing Model Collapse and Countermeasures", [arXiv:2608.21366](https://arxiv.org/abs/2608.21366) (2026). Our review paper.
- J. Kazdan et al., "Collapse or Thrive?", [arXiv:2410.16713](https://arxiv.org/abs/2410.16713).
