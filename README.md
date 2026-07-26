# 다국어 재귀 학습 붕괴 실험: 한국어는 영어보다 먼저 무너지는가?

다국어 언어모델이 자기 출력으로 재귀 학습(self-consuming loop)될 때,

- **RQ1**: 저자원 언어(한국어)가 고자원 언어(영어)보다 먼저·더 빨리 붕괴하는가?
- **RQ2**: 영어 합성 데이터로만 재귀 학습해도 한국어 능력이 '간접 붕괴'하는가?

를 통제 실험으로 검증한 프로젝트입니다. **두 질문 모두 "예"로 확인되었습니다.**

## 핵심 결과 (8세대 재귀 학습)

| | 영어 | 한국어 |
|---|---|---|
| E1 (EN:KO=9:1 재귀) PPL 악화 | 20만 배 | **2.0억 배** (log 기울기 1.6배) |
| E2 (영어만 재귀) PPL 악화 | 17만 배 | **9.0억 배** (간접 붕괴) |
| C1 (실데이터 통제군) | 평탄 | 평탄 |

- 한국어는 전체 붕괴 이전에 **생성 분포에서 먼저 밀려남**: 한국어 프롬프트에 대한 한글 응답률 12% → 2세대 만에 4.6% → 최종 1%
- 영어로만 재귀 학습한 E2에서 한국어 붕괴가 오히려 **가장 심함** — 합성 루프에서 저자원 언어가 완전히 배제되면 간접 붕괴가 가속됨

자세한 내용: [실험 계획서](RECURSIVE_COLLAPSE_PLAN.md) · [결과 보고서](RECURSIVE_COLLAPSE_RESULTS.md)

![언어별 붕괴 속도](collapse_results_speed.png)
![언어 이탈](collapse_results_drift.png)

## 재현 방법

```bash
pip install torch numpy matplotlib datasets tokenizers   # GPU: cu128 이상 권장
python collapse_prep.py         # 위키피디아 다운로드 + BPE 토크나이저 학습
python collapse_experiment.py   # E1/E2/C1 × 9세대 (RTX 5060 Ti 기준 약 6시간)
python collapse_plot.py         # 그래프 생성
```

- 모델: 35M 파라미터 GPT(8층, d=512, ctx 512), from-scratch, bf16
- 데이터: 위키피디아 EN 90MB + KO 10MB (실제 웹 자원 불균형 모사)
- 세대별 지표는 `collapse_runs/*_metrics.json`, 생성 텍스트 샘플은 `collapse_samples.txt`
- 중단해도 재실행하면 완료된 세대는 건너뛰고 이어짐

## 선행 연구와의 관계

이 질문은 [Model Collapse is a Threat to Low-Resource Communities](https://arxiv.org/abs/2605.04127)가 명시적으로 open question으로 지목한 부분이며, 특히 RQ2(간접 붕괴)를 Shumailov식 재귀 프레임에서 다룬 선행 실험은 조사 시점(2026-07) 기준 확인되지 않았습니다. 관련: [The Curse of Recursion](https://arxiv.org/abs/2305.17493), [Cross-lingual Collapse](https://arxiv.org/abs/2506.05850), [Model Collapse as Cultural Evolution](https://arxiv.org/abs/2605.23054).
