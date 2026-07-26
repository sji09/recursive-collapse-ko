"""재귀 붕괴 실험 0단계: 데이터 다운로드 + 분할 + BPE 토크나이저 학습.

위키피디아(영어/한국어)를 스트리밍으로 받아 원문 코퍼스를 만들고,
EN:KO=9:1 혼합으로 BPE 토크나이저를 학습한다. GPU 불필요.
"""
import os
import random
from datasets import load_dataset
from tokenizers import ByteLevelBPETokenizer

import os as _os
DATA_DIR = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "collapse_data")
EN_BYTES = 120 * 1024 * 1024   # 학습 90MB + 평가 여유
KO_BYTES = 60 * 1024 * 1024    # 9:1 혼합에 10MB만 쓰지만 E1b(5:5)·평가용으로 넉넉히
HELDOUT_ARTICLES = 500         # 언어당 held-out 평가 기사 수
VOCAB_SIZE = 16000
SEED = 42


def download(lang: str, budget: int) -> list[str]:
    ds = load_dataset("wikimedia/wikipedia", f"20231101.{lang}", split="train", streaming=True)
    articles, total = [], 0
    for ex in ds:
        text = ex["text"].strip()
        if len(text) < 500:  # 목차·리다이렉트 수준의 짧은 문서 제외
            continue
        articles.append(text)
        total += len(text.encode("utf-8"))
        if total >= budget:
            break
        if len(articles) % 2000 == 0:
            print(f"[{lang}] {len(articles)} articles, {total/1e6:.0f}MB", flush=True)
    print(f"[{lang}] done: {len(articles)} articles, {total/1e6:.0f}MB", flush=True)
    return articles


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    rng = random.Random(SEED)
    for lang, budget in [("en", EN_BYTES), ("ko", KO_BYTES)]:
        train_path = f"{DATA_DIR}/{lang}_train.txt"
        held_path = f"{DATA_DIR}/{lang}_heldout.txt"
        if os.path.exists(train_path) and os.path.exists(held_path):
            print(f"[{lang}] already prepared, skip")
            continue
        articles = download(lang, budget)
        rng.shuffle(articles)
        held, train = articles[:HELDOUT_ARTICLES], articles[HELDOUT_ARTICLES:]
        with open(held_path, "w") as f:
            f.write("\n\n".join(held))
        with open(train_path, "w") as f:
            f.write("\n\n".join(train))

    tok_dir = f"{DATA_DIR}/tokenizer"
    if not os.path.exists(f"{tok_dir}/vocab.json"):
        # 토크나이저는 실험 전체에서 고정. 실제 LLM처럼 영어 우세(9:1) 혼합으로 학습해
        # 한국어의 토큰 비효율(높은 fertility)까지 조건에 포함시킨다.
        mix_path = f"{DATA_DIR}/tok_mix.txt"
        with open(f"{DATA_DIR}/en_train.txt") as f:
            en = f.read(90 * 1024 * 1024)
        with open(f"{DATA_DIR}/ko_train.txt") as f:
            ko = f.read(10 * 1024 * 1024)
        with open(mix_path, "w") as f:
            f.write(en + "\n\n" + ko)
        tok = ByteLevelBPETokenizer()
        tok.train([mix_path], vocab_size=VOCAB_SIZE, min_frequency=2,
                  special_tokens=["<|endoftext|>"])
        os.makedirs(tok_dir, exist_ok=True)
        tok.save_model(tok_dir)
        os.remove(mix_path)
        print("tokenizer trained")

    # 토큰 통계(fertility 비교용)
    tok = ByteLevelBPETokenizer(f"{tok_dir}/vocab.json", f"{tok_dir}/merges.txt")
    for lang in ("en", "ko"):
        with open(f"{DATA_DIR}/{lang}_heldout.txt") as f:
            sample = f.read(2 * 1024 * 1024)
        n_tok = len(tok.encode(sample).ids)
        print(f"[{lang}] bytes/token = {len(sample.encode('utf-8'))/n_tok:.2f}")
    print("PREP DONE")


if __name__ == "__main__":
    main()
