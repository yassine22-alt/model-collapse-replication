"""Model collapse replication: Shumailov et al., Nature 2024 (OPT-125m on WikiText-2).

One run = one chain of generations for one condition and one seed:
    model 0  <- fine-tune pretrained OPT-125m on real WikiText-2
    for k = 0 .. G-1:
        S_k      <- model k continues every real training block (64 tokens -> 64 new tokens)
        D_{k+1}  <- replace:    S_k, with a random `preserve` fraction of blocks swapped back to real
                    accumulate: real + S_0 + ... + S_k
        model k+1 <- fine-tune pretrained OPT-125m on D_{k+1}

Settings follow the paper text and the authors' released code (github.com/Zakahler/curse_recurse):
64-token blocks, 5-beam search, exactly 64 new tokens, prompts = real training blocks, generated
continuation only (prompt dropped), each generation starts from pretrained OPT-125m, best epoch
selected on the real validation set, AdamW lr 2e-5, batch 128.

Every stage is saved, so a run killed by a Colab disconnect resumes where it stopped.

Examples
    python collapse.py --condition replace0_e5 --seed 0 --gens 5 --data-frac 0.25 --out runs
    python collapse.py --smoke            # CPU self-test with a tiny random model, no downloads
"""
import argparse
import csv
import json
import math
import os
import random
import time
from itertools import chain

import numpy as np
import torch

BLOCK = 64

# name: (mode, preserve fraction, epochs, decoding, init)
#   init "fresh":    every generation starts from the pretrained checkpoint (paper)
#   init "continue": generation k+1 starts from model k's weights
CONDITIONS = {
    "replace0_e5": ("replace", 0.0, 5, "beam", "fresh"),          # paper Fig. 1b
    "replace10_e10": ("replace", 0.1, 10, "beam", "fresh"),       # paper Fig. 1c
    "accumulate_e5": ("accumulate", 0.0, 5, "beam", "fresh"),     # Kazdan / Gerstgrasser counter-claim
    "replace10_e5": ("replace", 0.1, 5, "beam", "fresh"),         # ablation: separates 10% data from 10 epochs
    "replace0_e5_continue": ("replace", 0.0, 5, "beam", "continue"),  # ablation: continued fine-tuning
    "replace0_e5_sample": ("replace", 0.0, 5, "sample", "fresh"),     # ablation: sampling (T=1) instead of beam
}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


# ----------------------------------------------------------------------------- data

def load_blocks(args, tokenizer):
    """Real WikiText-2 as [N, 64] token blocks, tokenised as in the official code."""
    cache = os.path.join(args.out, "_data", f"blocks_frac{args.data_frac}.pt")
    if os.path.exists(cache):
        return torch.load(cache)
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    blocks = {}
    for split in ["train", "validation", "test"]:
        ids = tokenizer(list(ds[split]["text"]))["input_ids"]
        flat = list(chain.from_iterable(ids))
        n = len(flat) // BLOCK * BLOCK
        blocks[split] = torch.tensor(flat[:n], dtype=torch.int32).view(-1, BLOCK)
    if args.data_frac < 1:
        g = torch.Generator().manual_seed(1234)  # same subset for every seed and condition
        n = len(blocks["train"])
        keep = torch.randperm(n, generator=g)[: int(n * args.data_frac)].sort().values
        blocks["train"] = blocks["train"][keep]
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    torch.save(blocks, cache)
    return blocks


def smoke_blocks():
    g = torch.Generator().manual_seed(0)
    # low-entropy fake "language": a random Markov chain over 200 tokens
    trans = torch.softmax(torch.randn(200, 200, generator=g) * 3, dim=-1)

    def sample(n):
        x = torch.zeros(n, BLOCK, dtype=torch.long)
        x[:, 0] = torch.randint(3, 200, (n,), generator=g)
        for t in range(1, BLOCK):
            x[:, t] = torch.multinomial(trans[x[:, t - 1]], 1, generator=g).squeeze(1)
        return x.clamp(min=3).int()

    return {"train": sample(96), "validation": sample(32), "test": sample(32)}


# ----------------------------------------------------------------------------- model

class Env:
    def __init__(self, args):
        self.args = args
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            # native bf16 needs compute capability >= 8 (A100, L4, ...); T4 and P100 report bf16 as
            # "supported" through slow emulation, so use fp16 + loss scaling there
            native_bf16 = torch.cuda.get_device_capability()[0] >= 8
            self.amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
        else:
            self.amp_dtype = None
        from transformers import AutoTokenizer, OPTConfig, OPTForCausalLM, AutoModelForCausalLM

        if args.smoke:
            self.tokenizer = None
            self.pad_id, self.vocab = 1, 200
            cfg = OPTConfig(vocab_size=200, hidden_size=32, num_hidden_layers=2, ffn_dim=64,
                            num_attention_heads=2, max_position_embeddings=256,
                            word_embed_proj_dim=32, pad_token_id=1, bos_token_id=2, eos_token_id=2)
            torch.manual_seed(0)
            base = OPTForCausalLM(cfg)
            self._base_state = {k: v.clone() for k, v in base.state_dict().items()}
            self._cfg = cfg
            self._cls = OPTForCausalLM
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(args.model)
            self.pad_id = self.tokenizer.pad_token_id
            self.vocab = len(self.tokenizer)
            self._auto = AutoModelForCausalLM

    def fresh(self):
        """A new copy of the pretrained model (every generation starts here)."""
        if self.args.smoke:
            m = self._cls(self._cfg)
            m.load_state_dict(self._base_state)
        else:
            # recent transformers load in the checkpoint's dtype by default (float16 for OPT);
            # training float16 weights with AdamW gives NaN, so keep master weights in float32
            m = self._auto.from_pretrained(self.args.model, dtype=torch.float32)
        return m.to(self.device)

    def load(self, path):
        m = self.fresh()
        m.load_state_dict(torch.load(path, map_location=self.device))
        return m.eval()

    def autocast(self):
        if self.amp_dtype is None:
            return torch.autocast("cpu", enabled=False)
        return torch.autocast("cuda", dtype=self.amp_dtype)


def free_gpu(env):
    import gc
    gc.collect()
    if env.device == "cuda":
        torch.cuda.empty_cache()


def save_model(model, path):
    tmp = path + ".tmp"
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}, tmp)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- train / eval

@torch.no_grad()
def nll_per_block(env, model, blocks, bs):
    """Mean next-token NLL of each block (63 predicted tokens per block)."""
    model.eval()
    out = []
    for i in range(0, len(blocks), bs):
        x = blocks[i:i + bs].long().to(env.device)
        with env.autocast():
            logits = model(input_ids=x).logits[:, :-1].float()
        nll = torch.nn.functional.cross_entropy(
            logits.transpose(1, 2), x[:, 1:], reduction="none").mean(dim=1)
        out.append(nll.cpu())
    return torch.cat(out)


def corpus_ppl(env, model, blocks, bs):
    return math.exp(nll_per_block(env, model, blocks, bs).mean().item())


def train(env, train_blocks, val_blocks, epochs, seed, init_model=None):
    """Fine-tune on train_blocks; keep the epoch with the best loss on the REAL validation set.
    init_model=None starts from the pretrained checkpoint; otherwise from init_model's weights."""
    a = env.args
    set_seed(seed)
    model = env.fresh()
    if init_model is not None:
        model.load_state_dict(init_model.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=env.amp_dtype == torch.float16)
    best, best_state, best_ep = float("inf"), None, -1
    n = len(train_blocks)
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, a.batch_size):
            x = train_blocks[perm[i:i + a.batch_size]].long().to(env.device)
            with env.autocast():
                loss = model(input_ids=x, labels=x).loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(x)
        val = nll_per_block(env, model, val_blocks, a.eval_batch_size).mean().item()
        if not math.isfinite(val):
            raise RuntimeError(f"validation loss is {val} after epoch {ep + 1}: training diverged")
        log(f"    epoch {ep + 1}/{epochs}  train_loss {tot / n:.3f}  val_ppl {math.exp(val):.2f}  ({time.time() - t0:.0f}s)")
        if val < best:
            best, best_ep = val, ep + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    del opt
    model.load_state_dict(best_state)
    free_gpu(env)
    return model.eval(), math.exp(best), best_ep


@torch.no_grad()
def generate(env, model, prompts, decoding, seed):
    """Continue every real block by exactly 64 tokens; return only the continuations."""
    a = env.args
    set_seed(seed)
    model.eval()
    kw = dict(max_new_tokens=BLOCK, min_new_tokens=BLOCK, pad_token_id=env.pad_id,
              repetition_penalty=a.repetition_penalty)
    if decoding == "beam":
        kw.update(num_beams=a.num_beams, do_sample=False)
    else:
        kw.update(num_beams=1, do_sample=True, temperature=a.temperature, top_k=0, top_p=1.0)
    out, t0 = [], time.time()
    for i in range(0, len(prompts), a.gen_batch_size):
        x = prompts[i:i + a.gen_batch_size].long().to(env.device)
        with env.autocast():
            g = model.generate(input_ids=x, attention_mask=torch.ones_like(x), **kw)
        cont = g[:, BLOCK:]
        assert cont.shape[1] == BLOCK, f"expected {BLOCK} new tokens, got {cont.shape[1]}"
        out.append(cont.int().cpu())
        done = i + len(x)
        if (i // a.gen_batch_size) % 20 == 0:
            rate = done / (time.time() - t0)
            log(f"    generated {done}/{len(prompts)}  ({rate:.1f} blocks/s, ETA {(len(prompts) - done) / rate / 60:.1f} min)")
    return torch.cat(out)


def distinct_n(blocks, n, vocab):
    """Unique n-grams / total n-grams over a set of token blocks (a diversity measure)."""
    x = blocks.long().numpy()
    key = np.zeros((x.shape[0], x.shape[1] - n + 1), dtype=np.int64)
    for j in range(n):
        key = key * vocab + x[:, j:x.shape[1] - n + 1 + j]
    return len(np.unique(key)) / key.size


# ----------------------------------------------------------------------------- run one chain

def append_row(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def run_chain(env, blocks, condition, seed):
    a = env.args
    mode, preserve, epochs, decoding, init = CONDITIONS[condition]
    if a.preserve is not None:
        preserve = a.preserve
    if a.epochs is not None:
        epochs = a.epochs
    real, val, test = blocks["train"], blocks["validation"], blocks["test"]

    run_dir = os.path.join(a.out, condition, f"seed{seed}")
    os.makedirs(run_dir, exist_ok=True)
    shared = os.path.join(a.out, "_shared", f"seed{seed}_ep{epochs}_frac{a.data_frac}")  # model 0 is identical across conditions
    os.makedirs(shared, exist_ok=True)
    state_path = os.path.join(run_dir, "state.json")
    state = json.load(open(state_path)) if os.path.exists(state_path) else {"last_model": -1}
    results = os.path.join(run_dir, "results.csv")
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({"condition": condition, "mode": mode, "preserve": preserve, "epochs": epochs,
                   "decoding": decoding, "init": init, **{k: v for k, v in vars(a).items() if k != "conditions"}}, f, indent=1)

    # ---- model 0
    m0_path = os.path.join(shared, "model0.pt")
    if os.path.exists(m0_path):
        model0 = env.load(m0_path)
        info0 = json.load(open(m0_path + ".json"))
    else:
        log(f"[{condition} seed{seed}] training model 0 on real data ({len(real)} blocks, {epochs} epochs)")
        model0, val_ppl, best_ep = train(env, real, val, epochs, seed * 1000)
        info0 = {"val_ppl": val_ppl, "best_epoch": best_ep,
                 "test_ppl": corpus_ppl(env, model0, test, a.eval_batch_size)}
        save_model(model0, m0_path)
        json.dump(info0, open(m0_path + ".json", "w"))
    if state["last_model"] < 0:
        append_row(results, {"condition": condition, "seed": seed, "model_gen": 0, "train_blocks": len(real),
                             "real_frac": 1.0, "best_epoch": info0["best_epoch"], "val_ppl": round(info0["val_ppl"], 3),
                             "test_ppl": round(info0["test_ppl"], 3)})
        state["last_model"] = 0
        json.dump(state, open(state_path, "w"))
    log(f"[{condition} seed{seed}] model 0 test ppl {info0['test_ppl']:.2f}")

    current = model0 if state["last_model"] == 0 else env.load(os.path.join(run_dir, "model_latest.pt"))

    for k in range(state["last_model"], a.gens):
        # ---- S_k: data generated by model k (model 0's output is shared across conditions)
        s_path = (os.path.join(shared, f"synth0_{decoding}.pt") if k == 0
                  else os.path.join(run_dir, f"synth{k}.pt"))
        current.to(env.device)
        if os.path.exists(s_path):
            synth = torch.load(s_path)
        else:
            log(f"[{condition} seed{seed}] generating data with model {k} ({decoding})")
            synth = generate(env, current, real, decoding, seed * 1000 + 500 + k)
            torch.save(synth, s_path)
        if k == 0 and not os.path.exists(os.path.join(run_dir, "synth0.pt")):
            torch.save(synth, os.path.join(run_dir, "synth0.pt"))
        ppl_path = os.path.join(run_dir, f"ppl_under_model0_gen{k}.npy")
        if not os.path.exists(ppl_path):
            model0.to(env.device)
            np.save(ppl_path, torch.exp(nll_per_block(env, model0, synth, a.eval_batch_size)).numpy())
            with open(os.path.join(run_dir, "diversity.csv"), "a") as f:
                f.write(f"{k},{distinct_n(synth, 2, env.vocab):.5f},{distinct_n(synth, 3, env.vocab):.5f}\n")

        # park the previous models on the CPU so the GPU only holds the model being trained
        current.to("cpu")
        model0.to("cpu")
        free_gpu(env)

        # ---- D_{k+1}
        if mode == "replace":
            rng = torch.Generator().manual_seed(seed * 1000 + 700 + k)
            keep_real = torch.rand(len(real), generator=rng) < preserve
            data = torch.where(keep_real[:, None], real, synth)
            real_frac = keep_real.float().mean().item()
        else:
            parts = [real] + [torch.load(os.path.join(run_dir, f"synth{j}.pt")) for j in range(k + 1)]
            data = torch.cat(parts)
            real_frac = len(real) / len(data)

        # ---- model k+1
        log(f"[{condition} seed{seed}] training model {k + 1} on {len(data)} blocks (real share {real_frac:.2f})")
        model, val_ppl, best_ep = train(env, data, val, epochs, seed * 1000 + k + 1,
                                        init_model=current if init == "continue" else None)
        test_ppl = corpus_ppl(env, model, test, a.eval_batch_size)
        log(f"[{condition} seed{seed}] model {k + 1} test ppl {test_ppl:.2f}")
        save_model(model, os.path.join(run_dir, "model_latest.pt"))
        append_row(results, {"condition": condition, "seed": seed, "model_gen": k + 1, "train_blocks": len(data),
                             "real_frac": round(real_frac, 4), "best_epoch": best_ep, "val_ppl": round(val_ppl, 3),
                             "test_ppl": round(test_ppl, 3)})
        state["last_model"] = k + 1
        json.dump(state, open(state_path, "w"))
        if k + 1 < a.gens:
            if current is not model0:
                del current
            current = model
            free_gpu(env)
    log(f"[{condition} seed{seed}] done -> {results}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--condition", nargs="+", default=["replace0_e5"], choices=list(CONDITIONS))
    p.add_argument("--seed", nargs="+", type=int, default=[0])
    p.add_argument("--gens", type=int, default=5, help="number of models trained after model 0")
    p.add_argument("--data-frac", type=float, default=1.0, help="fraction of WikiText-2 train blocks to use")
    p.add_argument("--out", default="runs")
    p.add_argument("--model", default="facebook/opt-125m")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--gen-batch-size", type=int, default=128)
    p.add_argument("--num-beams", type=int, default=5)
    p.add_argument("--repetition-penalty", type=float, default=1.0,
                   help="1.0 = paper text; the released code hard-codes 3.0")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--preserve", type=float, default=None, help="override the condition's real-data fraction")
    p.add_argument("--epochs", type=int, default=None, help="override the condition's epochs")
    p.add_argument("--smoke", action="store_true", help="tiny random model + fake data on CPU, no downloads")
    a = p.parse_args()
    if a.smoke:
        a.gens, a.batch_size, a.eval_batch_size, a.gen_batch_size, a.lr = 2, 16, 32, 32, 1e-3
        a.condition = list(CONDITIONS)
        a.out = a.out if a.out != "runs" else "smoke_runs"
    env = Env(a)
    log(f"device {env.device}, amp {env.amp_dtype}")
    blocks = smoke_blocks() if a.smoke else load_blocks(a, env.tokenizer)
    log("blocks: " + ", ".join(f"{k} {len(v)}" for k, v in blocks.items()))
    for seed in a.seed:
        for cond in a.condition:
            if a.smoke:  # smoke test overrides epochs to keep it quick
                a.epochs = 2
            run_chain(env, blocks, cond, seed)


if __name__ == "__main__":
    main()
