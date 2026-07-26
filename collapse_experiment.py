"""재귀 붕괴 실험 본체.

실험군(arm):
  E1: EN:KO=9:1 프롬프트로 합성 코퍼스 생성 → 재학습 반복 (직접 붕괴, RQ1)
  E2: 영어 프롬프트로만 합성 코퍼스 생성 → 재학습 반복 (간접 붕괴, RQ2)
  C1: 매 세대 실데이터로 새로 학습 (통제군 — 학습 노이즈 바닥선)

각 세대: 새 모델을 무작위 초기화 후 해당 세대 코퍼스로 학습("replace" 방식,
Shumailov et al. 2023 프로토콜) → 평가 → 다음 세대 코퍼스 생성.
프롬프트 풀은 실데이터에서 뽑아 전 세대 고정: 프롬프트 분포를 상수로 두고
모델 분포의 이동만 측정한다.

사용법: python collapse_experiment.py [E1|E2|C1|all]
중단돼도 재실행하면 완료된 세대는 건너뛰고 이어서 진행한다.
"""
import json
import math
import os
import sys
import time
import random
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import ByteLevelBPETokenizer

# ---------------- config ----------------
import os as _os
DATA_DIR = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "collapse_data")
RUN_DIR = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "collapse_runs")
SEED = 42
N_GENERATIONS = 8          # Gen-0(실데이터) 포함 총 9회 학습
EN_TRAIN_BYTES = 90 * 1024 * 1024
KO_TRAIN_BYTES = 10 * 1024 * 1024
SYN_TOKENS = 15_000_000    # 세대당 합성 코퍼스 크기(토큰)
PROMPT_LEN = 32
GEN_LEN = 256              # 프롬프트당 생성 토큰 수
TOP_P = 0.9                # 실제 서비스와 유사한 샘플링 (붕괴 가속 변수, 보고서에 명시)
EPOCHS = 2
BLOCK = 512
BATCH = 24
LR = 6e-4
EVAL_TOKENS = 1_000_000    # 언어별 held-out PPL 평가 토큰 수
N_EVAL_PROMPTS = 400       # 언어별 다양성/언어이탈 평가용 생성 수
EVAL_GEN_LEN = 128         # 평가용 생성 길이

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEV == "cuda" else torch.float32


# ---------------- model ----------------
class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.h = h

    def forward(self, x, cache=None):
        B, T, D = x.shape
        q, k, v = self.attn(self.ln1(x)).split(D, dim=2)
        q, k, v = (t.view(B, T, self.h, D // self.h).transpose(1, 2) for t in (q, k, v))
        if cache is not None:
            if cache["k"] is not None:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        # 캐시 사용 시 과거 토큰이 앞에 붙으므로 신규 토큰(T==1)에는 마스크 불필요
        y = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1))
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab, d=512, layers=8, heads=8, block=BLOCK):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d)
        self.pos_emb = nn.Embedding(block, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok_emb.weight
        self.block = block

    def forward(self, idx, caches=None, pos_offset=0):
        pos = torch.arange(pos_offset, pos_offset + idx.size(1), device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for i, b in enumerate(self.blocks):
            x = b(x, cache=caches[i] if caches is not None else None)
        return self.head(self.ln_f(x))


# ---------------- helpers ----------------
def get_tokenizer():
    return ByteLevelBPETokenizer(f"{DATA_DIR}/tokenizer/vocab.json",
                                 f"{DATA_DIR}/tokenizer/merges.txt")


def encode_file(tok, path, max_bytes=None):
    with open(path) as f:
        text = f.read(max_bytes) if max_bytes else f.read()
    ids = []
    step = 1 << 20
    for i in range(0, len(text), step):
        ids.extend(tok.encode(text[i:i + step]).ids)
    return np.array(ids, dtype=np.uint16)


def train_model(tokens: np.ndarray, vocab: int, seed: int) -> GPT:
    torch.manual_seed(seed)
    model = GPT(vocab).to(DEV, dtype=DTYPE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.1)
    data = torch.from_numpy(tokens.astype(np.int64))
    n_steps = max(1, (len(data) - BLOCK - 1) // (BATCH * BLOCK)) * EPOCHS
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=n_steps, pct_start=0.05)
    g = torch.Generator().manual_seed(seed)
    model.train()
    t0 = time.time()
    for step in range(n_steps):
        ix = torch.randint(0, len(data) - BLOCK - 1, (BATCH,), generator=g)
        x = torch.stack([data[i:i + BLOCK] for i in ix]).to(DEV)
        y = torch.stack([data[i + 1:i + 1 + BLOCK] for i in ix]).to(DEV)
        loss = F.cross_entropy(model(x).view(-1, vocab).float(), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 200 == 0:
            print(f"  step {step}/{n_steps} loss {loss.item():.3f} "
                  f"({(step+1)*BATCH*BLOCK/(time.time()-t0)/1e3:.0f}k tok/s)", flush=True)
    return model


@torch.no_grad()
def ppl_on(model, tokens: np.ndarray) -> float:
    model.eval()
    data = torch.from_numpy(tokens[:EVAL_TOKENS].astype(np.int64))
    losses, n = 0.0, 0
    for i in range(0, len(data) - BLOCK - 1, BLOCK * 8):
        chunk = data[i:i + BLOCK * 8 + 1]
        xs = chunk[:-1][: (len(chunk) - 1) // BLOCK * BLOCK].view(-1, BLOCK).to(DEV)
        ys = chunk[1:][: (len(chunk) - 1) // BLOCK * BLOCK].view(-1, BLOCK).to(DEV)
        if len(xs) == 0:
            break
        loss = F.cross_entropy(model(xs).view(-1, model.head.weight.size(0)).float(),
                               ys.reshape(-1), reduction="sum")
        losses += loss.item()
        n += ys.numel()
    return math.exp(losses / max(n, 1))


@torch.no_grad()
def generate(model, prompts: torch.Tensor, gen_len: int, batch: int = 512) -> torch.Tensor:
    """prompts: (N, PROMPT_LEN) → (N, PROMPT_LEN+gen_len). KV 캐시 사용."""
    assert prompts.size(1) + gen_len <= model.block
    model.eval()
    out = []
    for i in range(0, len(prompts), batch):
        x = prompts[i:i + batch].to(DEV)
        caches = [{"k": None, "v": None} for _ in model.blocks]
        logits = model(x, caches=caches)[:, -1]
        toks = [x]
        for t in range(gen_len):
            probs = F.softmax(logits.float(), dim=-1)
            sp, si = torch.sort(probs, descending=True)
            sp[sp.cumsum(-1) - sp > TOP_P] = 0.0
            nxt = si.gather(-1, torch.multinomial(sp, 1))
            toks.append(nxt)
            if t < gen_len - 1:
                logits = model(nxt, caches=caches, pos_offset=x.size(1) + t)[:, -1]
        out.append(torch.cat(toks, dim=1).cpu())
        print(f"  gen {min(i + batch, len(prompts))}/{len(prompts)}", flush=True)
    return torch.cat(out)


def hangul_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum("가" <= c <= "힣" for c in letters) / len(letters)


def diversity_metrics(texts: list[str]) -> dict:
    words, bigrams = [], []
    for t in texts:
        w = t.split()
        words.extend(w)
        bigrams.extend(zip(w, w[1:]))
    if not words:
        return {"distinct2": 0.0, "unigram_entropy": 0.0, "zipf_slope": 0.0}
    d2 = len(set(bigrams)) / max(len(bigrams), 1)
    cnt = Counter(words)
    p = np.array(list(cnt.values()), dtype=float)
    p /= p.sum()
    ent = float(-(p * np.log2(p)).sum())
    freqs = np.array(sorted(cnt.values(), reverse=True)[:2000], dtype=float)
    ranks = np.arange(1, len(freqs) + 1)
    slope = float(np.polyfit(np.log(ranks), np.log(freqs), 1)[0]) if len(freqs) > 10 else 0.0
    return {"distinct2": d2, "unigram_entropy": ent, "zipf_slope": slope}


# ---------------- experiment ----------------
def sample_prompts(tok, rng, lang: str, n: int) -> torch.Tensor:
    ids = np.load(f"{RUN_DIR}/prompt_pool_{lang}.npy")
    starts = rng.integers(0, len(ids) - PROMPT_LEN, size=n)
    return torch.stack([torch.from_numpy(ids[s:s + PROMPT_LEN].astype(np.int64)) for s in starts])


def evaluate(model, tok, eval_sets, rng) -> dict:
    m = {}
    for lang, tokens in eval_sets.items():
        m[f"ppl_{lang}"] = ppl_on(model, tokens)
    for lang in ("en", "ko"):
        prompts = sample_prompts(tok, rng, lang, N_EVAL_PROMPTS)
        outs = generate(model, prompts, EVAL_GEN_LEN)
        texts = [tok.decode(o[PROMPT_LEN:].tolist()) for o in outs]
        m[f"hangul_ratio_{lang}_prompt"] = float(np.mean([hangul_ratio(t) for t in texts]))
        m.update({f"{k}_{lang}": v for k, v in diversity_metrics(texts).items()})
    return m


def build_syn_corpus(model, tok, rng, ko_frac: float, gen_idx: int, arm: str) -> np.ndarray:
    n_prompts = SYN_TOKENS // GEN_LEN
    n_ko = int(n_prompts * ko_frac)
    parts = []
    for lang, n in (("en", n_prompts - n_ko), ("ko", n_ko)):
        if n == 0:
            continue
        prompts = sample_prompts(tok, rng, lang, n)
        outs = generate(model, prompts, GEN_LEN)
        parts.append(outs[:, PROMPT_LEN:].numpy().astype(np.uint16).reshape(-1))
    corpus = np.concatenate(parts)
    np.save(f"{RUN_DIR}/{arm}_gen{gen_idx}_corpus.npy", corpus)
    return corpus


def run_arm(arm: str, tok, real_tokens, eval_sets):
    ko_frac = {"E1": 0.1, "E2": 0.0, "C1": None}[arm]
    metrics_path = f"{RUN_DIR}/{arm}_metrics.json"
    metrics = json.load(open(metrics_path)) if os.path.exists(metrics_path) else {}
    vocab = tok.get_vocab_size()

    for gen in range(N_GENERATIONS + 1):
        if str(gen) in metrics:
            continue
        print(f"=== [{arm}] generation {gen} ===", flush=True)
        rng = np.random.default_rng(SEED + gen)
        if gen == 0 or arm == "C1":
            corpus = real_tokens
        else:
            corpus = np.load(f"{RUN_DIR}/{arm}_gen{gen}_corpus.npy")
        model = train_model(corpus, vocab, seed=SEED + gen)
        m = evaluate(model, tok, eval_sets, rng)
        m["train_tokens"] = int(len(corpus))
        metrics[str(gen)] = m
        json.dump(metrics, open(metrics_path, "w"), indent=1)
        print(f"[{arm}] gen {gen}: " + " ".join(f"{k}={v:.4g}" for k, v in m.items()), flush=True)
        if gen < N_GENERATIONS and arm != "C1":
            build_syn_corpus(model, tok, rng, ko_frac, gen + 1, arm)
        del model
        torch.cuda.empty_cache()


def main():
    arms = sys.argv[1:] or ["all"]
    if arms == ["all"]:
        arms = ["E1", "E2", "C1"]
    os.makedirs(RUN_DIR, exist_ok=True)
    tok = get_tokenizer()
    random.seed(SEED)

    print("encoding real corpora...", flush=True)
    cache = f"{RUN_DIR}/real_mix.npy"
    if os.path.exists(cache):
        real = np.load(cache)
    else:
        en = encode_file(tok, f"{DATA_DIR}/en_train.txt", EN_TRAIN_BYTES)
        ko = encode_file(tok, f"{DATA_DIR}/ko_train.txt", KO_TRAIN_BYTES)
        np.save(f"{RUN_DIR}/prompt_pool_en.npy", en[:2_000_000])
        np.save(f"{RUN_DIR}/prompt_pool_ko.npy", ko[:2_000_000])
        # 프롬프트 풀과 학습 데이터가 겹치지 않게 앞부분은 프롬프트 전용으로 뺀다.
        # 언어 순서는 섞지 않아도 학습 시 랜덤 윈도 샘플링이 균일하게 섞어준다.
        real = np.concatenate([en[2_000_000:], ko[2_000_000:]])
        np.save(cache, real)
    eval_sets = {lang: encode_file(tok, f"{DATA_DIR}/{lang}_heldout.txt")
                 for lang in ("en", "ko")}
    print(f"real={len(real)/1e6:.1f}M tokens, eval en={len(eval_sets['en'])/1e6:.1f}M "
          f"ko={len(eval_sets['ko'])/1e6:.1f}M, device={DEV}", flush=True)

    for arm in arms:
        run_arm(arm, tok, real, eval_sets)
    print("ALL DONE")


if __name__ == "__main__":
    main()
