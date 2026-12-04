"""Assignment 5, Part 1: post-train the Module 8 mini-GPT with reinforcement learning
so that every answer follows a fixed format.

Target format (the model is word-level, lower-case, no punctuation, so the format is
written the same way):

    that is a great question  <10 free words>  let me know if you have any other questions

The model has no end-of-sequence token, so a "response" is a fixed number of words
(RESP_LEN = 5 prefix + 10 free + 9 suffix = 24).

Pipeline
  1. Load the corpus and build the vocabulary exactly like the notebook.
  2. Pre-train the notebook GPT (or load app checkpoint) -> base policy.
  3. RL post-training with a GRPO-style policy gradient:
       - sample G responses per prompt from the current policy
       - reward = how well each response follows the format
       - advantage = (reward - group mean) / group std   (no value network needed)
       - loss = -advantage * log pi(response) + beta * KL(pi || pi_reference)
  4. Evaluate before / after (format reward, exact-match rate, validation perplexity)
     and save the weights, a metrics json and a learning-curve plot.

Run:
    python rl_post_train.py                       # downloads Monte Cristo from Gutenberg
    python rl_post_train.py --corpus my_text.txt  # use a local text file instead
"""
import argparse
import json
import math
import os
import re
import time
import urllib.request
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# ------------------------------------------------------------------ constants
SEED = 42
SEQ_LEN = 30
VOCAB_SIZE = 10_000
EMBED_DIM = 256
NUM_HEADS = 8
FF_DIM = 512
BATCH_SIZE = 64

PREFIX = "that is a great question".split()
SUFFIX = "let me know if you have any other questions".split()
MIDDLE_LEN = 10
RESP_LEN = len(PREFIX) + MIDDLE_LEN + len(SUFFIX)  # 24
PROMPT_LEN = 4                                      # PROMPT_LEN + RESP_LEN <= SEQ_LEN - 1 + 1
assert PROMPT_LEN + RESP_LEN <= SEQ_LEN

GUTENBERG_URLS = [
    "https://www.gutenberg.org/cache/epub/1184/pg1184.txt",
    "https://www.gutenberg.org/ebooks/1184.txt.utf-8",
    "https://www.gutenberg.org/files/1184/1184-0.txt",
]
N_REAL_WORDS = VOCAB_SIZE  # set in main(); equals VOCAB_SIZE for the full novel


# ------------------------------------------------------------------ model (from the notebook)
def causal_attention_mask(n_dest, n_src, device):
    """True where attention is ALLOWED (query i may look at key j iff j <= i)."""
    i = torch.arange(n_dest, device=device).unsqueeze(1)
    j = torch.arange(n_src, device=device).unsqueeze(0)
    return i >= j


class TokenAndPositionEmbedding(nn.Module):
    def __init__(self, max_len, vocab_size, embed_dim):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(max_len, embed_dim)

    def forward(self, x):
        positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        return self.token_emb(x) + self.pos_emb(positions)


class TransformerBlock(nn.Module):
    def __init__(self, num_heads, embed_dim, ff_dim, dropout_rate=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout_rate, batch_first=True)
        self.ln_1 = nn.LayerNorm(embed_dim)
        self.dropout_1 = nn.Dropout(dropout_rate)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_dim), nn.ReLU(), nn.Linear(ff_dim, embed_dim), nn.Dropout(dropout_rate)
        )
        self.ln_2 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        seq_len = x.size(1)
        allowed = causal_attention_mask(seq_len, seq_len, x.device)
        attn_output, attn_weights = self.attn(
            x, x, x, attn_mask=~allowed, need_weights=True, average_attn_weights=True
        )
        x = self.ln_1(x + self.dropout_1(attn_output))
        x = self.ln_2(x + self.ffn(x))
        return x, attn_weights


class GPT(nn.Module):
    def __init__(self, max_len, vocab_size, embed_dim, num_heads, ff_dim):
        super().__init__()
        self.embed = TokenAndPositionEmbedding(max_len, vocab_size, embed_dim)
        self.transformer = TransformerBlock(num_heads, embed_dim, ff_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size)

    def forward(self, x):
        x = self.embed(x)
        x, attn_weights = self.transformer(x)
        return self.lm_head(x), attn_weights


# ------------------------------------------------------------------ data (from the notebook)
def load_text(corpus_path):
    if corpus_path is None:
        corpus_path = "monte_cristo.txt"
        if not os.path.exists(corpus_path):
            raw = None
            for url in GUTENBERG_URLS:  # Gutenberg sometimes returns 503, so try several URLs
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=60) as resp:
                        raw = resp.read().decode("utf-8")
                    break
                except Exception as exc:
                    print(f"download failed for {url}: {exc}")
            if raw is None:
                raise SystemExit("Could not download the novel. Save it as monte_cristo.txt "
                                 "(https://www.gutenberg.org/ebooks/1184) and run again.")
            with open(corpus_path, "w", encoding="utf-8") as fh:
                fh.write(raw)
    with open(corpus_path, "r", encoding="utf-8") as fh:
        raw = fh.read()
    start, end = raw.find("Chapter 1"), raw.rfind("Chapter 5")
    return raw[start:end] if 0 <= start < end else raw  # strip Gutenberg boilerplate if present


def build_vocab(text):
    tokens = re.sub(r"[^a-zA-Z0-9\s]", "", text).lower().split()
    counter = Counter(tokens)
    vocab = {w: i + 2 for i, (w, _) in enumerate(counter.most_common(VOCAB_SIZE - 2))}
    vocab["<PAD>"], vocab["<UNK>"] = 0, 1
    inv_vocab = {i: w for w, i in vocab.items()}
    encoded = [vocab.get(w, 1) for w in tokens]
    missing = [w for w in set(PREFIX + SUFFIX) if w not in vocab]
    if missing:
        raise SystemExit(f"Format words missing from the vocabulary: {missing}")
    return vocab, inv_vocab, encoded


class TextDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data) - SEQ_LEN

    def __getitem__(self, idx):
        return (torch.tensor(self.data[idx: idx + SEQ_LEN], dtype=torch.long),
                torch.tensor(self.data[idx + 1: idx + SEQ_LEN + 1], dtype=torch.long))


@torch.no_grad()
def val_perplexity(model, val_ids, device, max_windows=3000):
    """Language-modelling perplexity on held-out text (checks RL did not wreck fluency)."""
    model.eval()
    ds = TextDataset(val_ids)
    n = min(len(ds), max_windows)
    idx = np.linspace(0, len(ds) - 1, n).astype(int)
    losses = []
    for s in range(0, n, 256):
        batch = [ds[i] for i in idx[s: s + 256]]
        x = torch.stack([b[0] for b in batch]).to(device)
        y = torch.stack([b[1] for b in batch]).to(device)
        logits, _ = model(x)
        losses.append(F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=0).item())
    return math.exp(float(np.mean(losses)))


def pretrain(model, train_ids, val_ids, device, steps, lr=3e-4):
    loader = DataLoader(TextDataset(train_ids), batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss(ignore_index=0)
    step, t0 = 0, time.time()
    while step < steps:
        for x, y in loader:
            model.train()
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits, _ = model(x)
            loss = crit(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 250 == 0 or step == steps:
                print(f"  pretrain step {step}/{steps}  loss {loss.item():.3f}  "
                      f"val ppl {val_perplexity(model, val_ids, device):.1f}  ({time.time() - t0:.0f}s)")
            if step >= steps:
                break


# ------------------------------------------------------------------ RL pieces
def mask_special(logits):
    """Never produce <PAD>/<UNK> (same rule as the notebook's TextGenerator)."""
    logits = logits.clone()
    logits[..., :2] = float("-inf")
    logits[..., N_REAL_WORDS:] = float("-inf")  # unused output slots if the corpus has < VOCAB_SIZE words
    return logits


@torch.no_grad()
def sample_responses(model, prompts, device, temperature=1.0, n_new=RESP_LEN):
    """Autoregressively sample n_new words after each prompt. Returns (B, prompt_len + n_new)."""
    model.eval()
    seq = prompts.to(device)
    for _ in range(n_new):
        logits, _ = model(seq[:, -SEQ_LEN:])
        probs = F.softmax(mask_special(logits[:, -1]) / temperature, dim=-1)
        seq = torch.cat([seq, torch.multinomial(probs, 1)], dim=1)
    return seq


def response_logprobs(model, seq):
    """log pi(token | context) for the RESP_LEN response tokens of every sequence. Shape (B, RESP_LEN)."""
    logits, _ = model(seq[:, :-1])
    logp = F.log_softmax(mask_special(logits[:, -RESP_LEN:]), dim=-1)
    return logp.gather(-1, seq[:, -RESP_LEN:].unsqueeze(-1)).squeeze(-1)


def format_reward(resp, prefix_ids, suffix_ids):
    """Dense reward in [0, 3].

    prefix score : fraction of the first 5 words equal to "that is a great question"
    suffix score : fraction of the last 9 words equal to "let me know if you have any other questions"
    bonus (+1)   : both parts exactly right
    Partial credit matters: with a 10k vocabulary the chance of sampling the exact format at
    random is ~0, so an all-or-nothing reward would give no learning signal at the start.
    """
    p = (resp[:, :len(prefix_ids)] == prefix_ids).float().mean(1)
    s = (resp[:, -len(suffix_ids):] == suffix_ids).float().mean(1)
    exact = ((p == 1) & (s == 1)).float()
    return p + s + exact, p, s, exact


def sft_warmup(policy, train_ids, vocab, device, steps, n_examples=512, lr=3e-4):
    """Optional cold start. Pure RL cannot discover words the model almost never says (here
    p("great" | "that is a") is ~1e-4), so a few supervised steps first teach the *shape* of the
    format. Training examples are: real 4-word prompt + PREFIX + 10 words written by the model
    itself + SUFFIX. The loss only covers the PREFIX and SUFFIX tokens; the free middle is left
    alone so the model keeps writing fluent text there. RL then does the real optimisation."""
    rng = np.random.default_rng(SEED + 1)
    arr = np.array(train_ids)
    starts = rng.integers(0, len(arr) - PROMPT_LEN, n_examples)
    prompts = torch.tensor(np.stack([arr[s: s + PROMPT_LEN] for s in starts]), dtype=torch.long)
    pre = torch.tensor([vocab[w] for w in PREFIX]).expand(n_examples, -1)
    suf = torch.tensor([vocab[w] for w in SUFFIX]).expand(n_examples, -1)
    with_mid = sample_responses(policy, torch.cat([prompts, pre], 1), device, n_new=MIDDLE_LEN).cpu()
    seq = torch.cat([with_mid, suf], 1).to(device)                      # (N, PROMPT_LEN + RESP_LEN)
    mask = torch.zeros(RESP_LEN, device=device)
    mask[:len(PREFIX)] = 1
    mask[-len(SUFFIX):] = 1
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    policy.eval()
    for step in range(1, steps + 1):
        idx = torch.randint(0, n_examples, (BATCH_SIZE,), device=device)
        logp = response_logprobs(policy, seq[idx])
        loss = -(logp * mask).sum() / (mask.sum() * BATCH_SIZE)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        if step % 20 == 0 or step == steps:
            print(f"  warm-up step {step}/{steps}  loss {loss.item():.3f}")


def rl_post_train(policy, ref, train_ids, val_ids, vocab, device, args):
    prefix_ids = torch.tensor([vocab[w] for w in PREFIX], device=device)
    suffix_ids = torch.tensor([vocab[w] for w in SUFFIX], device=device)
    opt = torch.optim.Adam(policy.parameters(), lr=args.rl_lr)
    train_arr = np.array(train_ids)
    rng = np.random.default_rng(SEED)
    hist = {"step": [], "reward": [], "exact": [], "kl": []}
    t0 = time.time()

    for step in range(1, args.rl_steps + 1):
        # 1) prompts: random 4-word windows from the training text, each repeated G times
        starts = rng.integers(0, len(train_arr) - PROMPT_LEN, args.prompts_per_step)
        prompts = torch.tensor(np.stack([train_arr[s: s + PROMPT_LEN] for s in starts]), dtype=torch.long)
        prompts = prompts.repeat_interleave(args.group_size, dim=0)

        # 2) sample a group of responses and score them
        seq = sample_responses(policy, prompts, device)
        reward, p, s, exact = format_reward(seq[:, -RESP_LEN:], prefix_ids, suffix_ids)

        # 3) group-relative advantage (GRPO): compare each sample with its own prompt's group
        r = reward.view(args.prompts_per_step, args.group_size)
        adv = ((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-6)).view(-1)

        # 4) policy-gradient loss + KL penalty to the frozen pre-trained model
        policy.eval()  # no dropout, so the log-probs match the ones the samples were drawn from
        logp = response_logprobs(policy, seq)
        with torch.no_grad():
            ref_logp = response_logprobs(ref, seq)
        log_ratio = ref_logp - logp
        kl = (torch.exp(log_ratio) - log_ratio - 1).mean()          # k3 estimator, always >= 0
        pg_loss = -(adv.unsqueeze(1) * logp).mean()
        loss = pg_loss + args.beta * kl

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()

        if step % 10 == 0 or step == 1:
            hist["step"].append(step)
            hist["reward"].append(reward.mean().item())
            hist["exact"].append(exact.mean().item())
            hist["kl"].append(kl.item())
            print(f"  rl step {step:4d}/{args.rl_steps}  reward {reward.mean():.2f}/3  "
                  f"prefix {p.mean():.2f}  suffix {s.mean():.2f}  exact {exact.mean():.0%}  "
                  f"kl {kl.item():.3f}  ({time.time() - t0:.0f}s)")
    return hist


@torch.no_grad()
def evaluate_format(model, val_ids, vocab, inv_vocab, device, n=300, show=4):
    prefix_ids = torch.tensor([vocab[w] for w in PREFIX], device=device)
    suffix_ids = torch.tensor([vocab[w] for w in SUFFIX], device=device)
    g = torch.Generator().manual_seed(123)
    arr = np.array(val_ids)
    starts = torch.randint(0, len(arr) - PROMPT_LEN, (n,), generator=g).numpy()
    prompts = torch.tensor(np.stack([arr[s: s + PROMPT_LEN] for s in starts]), dtype=torch.long)
    torch.manual_seed(123)
    seq = sample_responses(model, prompts, device)
    reward, p, s, exact = format_reward(seq[:, -RESP_LEN:], prefix_ids, suffix_ids)
    samples = [" ".join(inv_vocab[i] for i in row.tolist()) for row in seq[:show].cpu()]
    return {"reward": reward.mean().item(), "prefix_score": p.mean().item(), "suffix_score": s.mean().item(),
            "exact_match_rate": exact.mean().item(), "val_perplexity": val_perplexity(model, val_ids, device),
            "samples": samples}


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=None, help="local text file (default: download Monte Cristo)")
    ap.add_argument("--pretrain_steps", type=int, default=2000)
    ap.add_argument("--base_ckpt", default="gpt_base.pt")
    ap.add_argument("--out_ckpt", default="gpt_rl.pt")
    ap.add_argument("--warmup_steps", type=int, default=16, help="optional SFT cold start (0 = pure RL)")
    ap.add_argument("--rl_steps", type=int, default=300)
    ap.add_argument("--rl_lr", type=float, default=3e-4)
    ap.add_argument("--prompts_per_step", type=int, default=8)
    ap.add_argument("--group_size", type=int, default=16)
    ap.add_argument("--beta", type=float, default=0.02, help="KL penalty weight")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"device: {device}")

    text = load_text(args.corpus)
    vocab, inv_vocab, encoded = build_vocab(text)
    global N_REAL_WORDS
    N_REAL_WORDS = len(vocab)
    split = int(0.95 * len(encoded))
    train_ids, val_ids = encoded[:split], encoded[split:]
    print(f"tokens: {len(encoded):,}  vocab: {len(vocab):,}")

    policy = GPT(SEQ_LEN, VOCAB_SIZE, EMBED_DIM, NUM_HEADS, FF_DIM).to(device)
    if os.path.exists(args.base_ckpt):
        policy.load_state_dict(torch.load(args.base_ckpt, map_location=device))
        print(f"loaded base model from {args.base_ckpt}")
    else:
        print(f"pre-training base model for {args.pretrain_steps} steps (same recipe as the notebook)")
        pretrain(policy, train_ids, val_ids, device, args.pretrain_steps)
        torch.save(policy.state_dict(), args.base_ckpt)

    before = evaluate_format(policy, val_ids, vocab, inv_vocab, device)
    print("\nBASE MODEL:", {k: round(v, 3) for k, v in before.items() if k != "samples"})

    if args.warmup_steps > 0:
        print("\nSFT warm-up (cold start)")
        sft_warmup(policy, train_ids, vocab, device, args.warmup_steps)
        warm = evaluate_format(policy, val_ids, vocab, inv_vocab, device)
        print("AFTER WARM-UP:", {k: round(v, 3) for k, v in warm.items() if k != "samples"})
    else:
        warm = None

    # the frozen reference for the KL penalty is the model RL starts from
    ref = GPT(SEQ_LEN, VOCAB_SIZE, EMBED_DIM, NUM_HEADS, FF_DIM).to(device)
    ref.load_state_dict(policy.state_dict())
    ref.eval()
    for q in ref.parameters():
        q.requires_grad_(False)

    print("\nRL post-training")
    hist = rl_post_train(policy, ref, train_ids, val_ids, vocab, device, args)
    torch.save(policy.state_dict(), args.out_ckpt)

    after = evaluate_format(policy, val_ids, vocab, inv_vocab, device)
    print("\nAFTER RL:", {k: round(v, 3) for k, v in after.items() if k != "samples"})
    print("\nsample responses after RL (prompt = first 4 words):")
    for s in after["samples"]:
        print("  ", s)

    with open("rl_metrics.json", "w") as fh:
        json.dump({"base": before, "after_warmup": warm, "after_rl": after, "history": hist, "args": vars(args)}, fh, indent=2)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
        ax[0].plot(hist["step"], hist["reward"]); ax[0].set_title("mean format reward (max 3)")
        ax[1].plot(hist["step"], hist["exact"]); ax[1].set_title("exact-format rate")
        ax[2].plot(hist["step"], hist["kl"]); ax[2].set_title("KL to pre-trained model")
        for a in ax:
            a.set_xlabel("RL step")
        plt.tight_layout(); plt.savefig("rl_curve.png", dpi=130)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
