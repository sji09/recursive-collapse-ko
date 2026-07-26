"""재귀 붕괴 실험 결과 그래프 생성.

collapse_runs/{E1,E2,C1}_metrics.json → collapse_results_*.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import os as _os
RUN_DIR = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "collapse_runs")
OUT_DIR = _os.path.dirname(_os.path.abspath(__file__))
ARMS = {"E1": "E1: EN:KO=9:1 재귀", "E2": "E2: 영어만 재귀", "C1": "C1: 실데이터 통제"}
COLORS = {"E1": "#d62728", "E2": "#9467bd", "C1": "#7f7f7f"}

plt.rcParams["font.family"] = next(
    (f for f in ("NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP", "UnDotum") if f in
     {x.name for x in matplotlib.font_manager.fontManager.ttflist}), "DejaVu Sans")
plt.rcParams["axes.unicode_minus"] = False


def load():
    data = {}
    for arm in ARMS:
        p = f"{RUN_DIR}/{arm}_metrics.json"
        if os.path.exists(p):
            m = json.load(open(p))
            data[arm] = {int(k): v for k, v in m.items()}
    return data


def series(m, key):
    gens = sorted(m)
    return gens, [m[g][key] for g in gens]


def main():
    data = load()

    # 1) 퍼플렉시티 곡선 (log)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, lang, title in zip(axes, ("en", "ko"), ("영어 (고자원)", "한국어 (저자원)")):
        for arm, m in data.items():
            g, v = series(m, f"ppl_{lang}")
            ax.plot(g, v, "o-", color=COLORS[arm], label=ARMS[arm])
        ax.set_yscale("log")
        ax.set_title(f"Held-out 퍼플렉시티 — {title}")
        ax.set_xlabel("세대")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("퍼플렉시티 (log)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/collapse_results_ppl.png", dpi=150)

    # 2) 언어별 붕괴 속도 비교 (같은 축, EN vs KO)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, arm in zip(axes, ("E1", "E2")):
        if arm not in data:
            continue
        m = data[arm]
        for lang, c, lb in (("en", "#1f77b4", "영어"), ("ko", "#d62728", "한국어")):
            g, v = series(m, f"ppl_{lang}")
            ax.plot(g, np.log10(v), "o-", color=c, label=lb)
        ax.set_title(ARMS[arm])
        ax.set_xlabel("세대")
        ax.set_ylabel("log10 퍼플렉시티")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle("언어별 붕괴 속도: 기울기 차이가 곧 '한국어가 더 빨리 무너지는 정도'", y=1.02)
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/collapse_results_speed.png", dpi=150, bbox_inches="tight")

    # 3) 언어 이탈: 한국어 프롬프트에 대한 한글 응답 비율
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for arm, m in data.items():
        g, v = series(m, "hangul_ratio_ko_prompt")
        ax.plot(g, [x * 100 for x in v], "o-", color=COLORS[arm], label=ARMS[arm])
    ax.set_xlabel("세대")
    ax.set_ylabel("한글 응답 비율 (%)")
    ax.set_title("한국어 프롬프트에 대한 한글 출력 비율 (언어 이탈)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/collapse_results_drift.png", dpi=150)

    # 4) 다양성 지표
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, title in zip(axes, ("distinct2_ko", "unigram_entropy_ko"),
                              ("distinct-2 (한국어 프롬프트 생성)", "유니그램 엔트로피 (한국어 프롬프트 생성)")):
        for arm, m in data.items():
            g, v = series(m, key)
            ax.plot(g, v, "o-", color=COLORS[arm], label=ARMS[arm])
        ax.set_xlabel("세대")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/collapse_results_diversity.png", dpi=150)

    # 수치 요약표
    print(f"{'arm':4} {'gen':>3} {'ppl_en':>10} {'ppl_ko':>10} {'ko/en':>8} {'hangul%':>7}")
    for arm, m in data.items():
        for g in sorted(m):
            r = m[g]
            print(f"{arm:4} {g:3d} {r['ppl_en']:10.3g} {r['ppl_ko']:10.3g} "
                  f"{r['ppl_ko']/r['ppl_en']:8.1f} {r['hangul_ratio_ko_prompt']*100:7.2f}")
    print("saved: collapse_results_{ppl,speed,drift,diversity}.png")


if __name__ == "__main__":
    main()
