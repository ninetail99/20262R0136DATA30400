# 최종 파이프라인: 학습 흐름과 추론 흐름 (2026-12-17 기준, Kaggle 0.85094)

- 목적: 데이터 입력부터 제출 CSV까지를 **학습(오프라인에서 모델을 만드는 과정)**과 **추론(test query 하나에 10개 상품을 내는 과정)**으로 나눠 이해한다.
- 구현: `src/multi_stage_ver6.ipynb`(ver5와 같은 계산 + CE backbone 앙상블), 문서 확장은 `src/llm_expand_ver1.ipynb`
- 단계별 상세 수치는 `report/pipeline_설명_12_6.md`, 시도 순서와 근거는 `report/trial_and_error_12_17.md`에 있다.
- **[추가 예정]** 표시는 12-17에 학습 중인 CE backbone 앙상블이 들어갈 자리다.

---

## 0. 입력 데이터와 나눔

| 파일 | 내용 | 어디에 쓰나 |
|---|---|---|
| `catalog.json` | 상품 50,000개 (title, store, features, description) | 모든 단계의 "문서" |
| `train_gold.json` | 리뷰 5개 + 정답 상품 + 카테고리, 20,000개 | 학습 18,000 / val 2,000으로 나눔 (시드 42) |
| `test_queries.json` | 리뷰 5개, 19,858개 (정답 없음) | 추론 대상. SSL에서는 라벨 없이 리뷰만 씀 |
| `category_taxonomy.txt` | 카테고리 경로 500개 | 학습 배치 구성(mixed 배치)에서 train 정답의 카테고리를 씀 |

- **val 2,000의 역할이 둘이다**: (1) 1단계·CE의 epoch 선택과 평가, (2) **LTR과 MLP ranker의 학습 데이터**(train query는 bi-encoder가 이미 외워서 점수 분포가 test와 다르기 때문). 그래서 val은 bi-encoder와 CE 학습에는 넣지 않는다.
- 리뷰 메타(rating, helpful_vote, verified_purchase, timestamp)는 증거 매처와 MLP 특징에만 쓴다.

---

## 1. 학습 흐름 (한 번만 하는 준비, 순서대로)

```
catalog ──► [T1] LLM 문서 확장 (GPT-4o mini, 메타데이터만) ──► expansions.json ──► 문서 twksfd
train 18,000 ─┬─► [T2] bi-encoder 4개 학습 ─────────────────────► best.pt × 4
              ├─► [T3] crossfit 반쪽 모델 2개 ─► CE용 negative 풀
              └─► [T5] cross-encoder 학습 (리뷰 1개 × 문서) ◄────┘   ──► CE best.pt (+ beta는 val로)
val 2,000 ────┬─► [T4] LTR (LambdaMART) 학습 (5-fold)  ──► model.txt
              ├─► [T6] 증거 매처 가중치 고르기 (학습 없음)
              └─► [T7] MLP ranker 학습 (겹침 흉내 시뮬레이션) ──► 최종 재순위기
```

### T1. 상품 문서 만들기 (LLM 문서 확장)
- 입력: 상품마다 title, store, features 앞 300토큰, description 앞 200토큰. 리뷰는 넣지 않는다.
- GPT-4o mini(`gpt-4o-mini-2024-07-18`, temperature 0)에 한 번에 상품 60개씩 보내서, 상품마다 일상어 설명 1문장(`what`)과 키워드 10~15개(`keywords`)를 받는다.
- 총 866회 호출(상한 1,000), 약 $4.33. 프롬프트와 출력은 `results/llm/`에 저장해 두고, 재현할 때는 API를 부르지 않고 `expansions.json`을 읽는다.
- 출력 문서 형식 **twksfd** = title → what → keywords → store → features → description을 공백으로 이은 글. 확장이 제목 바로 뒤에 있어서 512토큰에서 잘리지 않는다.
- 왜: 리뷰는 일상어("this knife is sharp"), 상품 설명은 사양 위주라 단어가 잘 겹치지 않는다. 확장 문서로 학습하면 val R@10 +1.35%p.

### T2. 1단계 bi-encoder 4개 (`DO["s1_train"]`, 멤버당 약 50~65분)
- 모델: `facebook/contriever-msmarco`(BERT-base). query 쪽과 문서 쪽을 **같은 인코더**로 따로 벡터(768차원)로 만들고, cosine으로 비교한다.
- **리뷰 5개 사용법**
  - attn 멤버: 리뷰를 하나씩 인코딩(각 256토큰)하고, 작은 층 `Linear(768→1)`이 리뷰마다 가중치를 내서 가중 평균한다.
  - concat 멤버: 리뷰 5개를 이어붙여 한 번에 인코딩한다(512토큰에서 잘림).
- **손실**: in-batch negative 대조 손실(MNRL). batch의 query 64개 각각에 대해 정답 문서 1개를 나머지 63개 문서와 softmax로 구분한다(scale 20).
- **배치 구성 (mixed 75%)**: batch의 75%를 같은 리프 카테고리 상품끼리 채워, 비슷한 상품끼리 구분하는 연습을 시킨다.
- **리뷰 증강**: epoch마다 리뷰 3~5개를 무작위로 골라 순서를 섞는다.
- **SSL**(concat 멤버만): 같은 instance의 리뷰 2개 묶음과 3개 묶음을 가깝게 하는 대조 손실(가중치 0.5)을 더한다. train·val·test 리뷰를 라벨 없이 쓴다.
- 설정: AdamW lr 2e-5, 6 epoch(warmup 6% 뒤 선형 감소), 매 epoch val R@10이 가장 높은 체크포인트를 쓴다.
- 멤버(F4): mixed+attn(twksfd), mixed+attn(tsfdwk), random+attn(twksfd), mixed+concat+SSL(twksfd)
- 출력: `results/runs/<멤버>/best.pt`, 문서 벡터 캐시(5만 × 768)

### T3. crossfit 반쪽 모델 2개 (`DO["crossfit"]`, 각 약 30분)
- train 18,000을 반으로 나눠 반쪽씩 bi-encoder를 학습한다. 모델 A가 B쪽 query를, 모델 B가 A쪽 query를 검색해 상위 31개를 낸다.
- 왜: 모든 train query가 "자기를 본 적 없는 모델"의 후보를 받는다. 그래서 CE가 학습 때 보는 오답이 test 때의 후보와 비슷해진다. 최종 멤버는 train을 외워서 이 용도로 쓸 수 없다.
- 출력: `results/cache/crossfit_pool_..._k31.npy`(18,000 × 31). 앙상블에는 넣지 않는다.

### T4. LTR: LightGBM LambdaMART (`DO["ltr"]`, 약 5분)
- val query마다 후보 200개를 만든다: z(4개 멤버 cosine 평균) + 0.1·z(BM25) 상위 200개. 이 구간은 학습이 아니라 계산이다.
- 후보마다 특징 27개: 멤버별 cosine과 z, BM25(전체·필드별), 제목 단어가 리뷰에 나온 비율, 숫자 일치, 리뷰별 cosine 최대·평균·최소, 허브 점수, 문서 길이 등.
- 학습: val 2,000으로 lambdarank. 평가는 5-fold out-of-fold(0.7305), test에는 val 전체로 학습한 모델을 쓴다.
- 출력: `results/runs/ltr_.../`(`val.npz`, `test.npz` = 후보 200개와 LTR 점수, `model.txt`)

### T5. cross-encoder (`DO["ce"]`, 로컬 약 6시간)
- 입력 한 쌍 = (리뷰 1개, 상품 문서 twksfd)를 한 줄로 BERT에 넣는다(512토큰). 문서와 리뷰가 서로를 보며(attention) 점수 하나를 낸다. 리뷰 5개 → 점수 5개 → log-mean-exp(lse)로 상품 점수 하나.
- 학습: train 18,000. query마다 정답 1개 + crossfit 풀에서 뽑은 오답 15개를 softmax cross-entropy로 구분한다. 2 epoch(best epoch 1), lr 2e-5.
- val에서 LTR 상위 50개를 재순위해 융합 가중치를 고른다: 최종 점수 = z(CE) + **2**·z(LTR). val 0.7305 → 0.743.
- 출력: `results/runs/ce_B_crossfit_n15_lse_e2_twksfd/`(`best.pt`, `history.json`(beta), `val_ce_pairs.npy`)
- **[추가 예정] CE backbone 앙상블 (ver6 ⑥·⑦)**: 같은 방식으로 ELECTRA-base(ms-marco), MiniLM-L12(ms-marco), RoBERTa-base를 1 epoch씩 더 학습한다. 멤버마다 리뷰별 점수를 query 안에서 표준화해 평균하고, 앙상블의 beta를 val에서 다시 고른다.

### T6. 증거 매처 가중치 (학습 없음)
- 매처 = SSL 멤버(mixed+concat+SSL)의 query 벡터로 "test query와 가장 닮은 train 리뷰 묶음"을 찾는 것.
- 점수 = z(cosine) − 0.5·z(리뷰 작성 시각 차, log 일수) − 0.75·z(평균 helpful 차, log).
- 가중치 0.5, 0.75는 val에서 "리뷰 3개로 같은 instance의 나머지 리뷰 2개 찾기" 지표로 골랐다(top-3 0.4165 → 0.539).

### T7. MLP ranker (`DO["ranker"]`, 캐시가 있으면 수 분)
- 문제: val 정답은 train 상품이 아니라서, val 그대로는 "증거 상품이 정답"인 경우를 배울 수 없다.
- **겹침 흉내 시뮬레이션**: val query마다 리뷰를 3개(A)와 2개(B)로 나눈다. A가 query다. 40%의 query에서만 B를 가짜 train 묶음으로 증거 풀에 넣는다(test에서 겹침 약 40%로 추정). 풀의 진짜 train 묶음도 리뷰 2개로 줄인다. 시드를 바꿔 3번 나눴다(`sim`, `sim1`, `sim2`, 학습 데이터 약 6,000 query).
- 후보: CE 후보(LTR 상위 50) + 증거 상위 10개 묶음의 상품(query당 약 56개).
- 특징 47개: LTR(점수·순위), CE(리뷰별 점수의 lse·평균·최대·최소·표준편차·1위 투표), 융합 점수, 증거(묶음 순위, 점수 차, 유사도·시각·helpful 성분), 상품 메타, query 메타. A query의 LTR·CE 점수는 그 query를 보지 않은 fold 모델이 낸다.
- 모델: 은닉층 없음(선형) / 32 / 64-64 MLP 세 가지 × 시드 5개. 손실은 후보 목록 안 softmax cross-entropy(정답의 확률을 최대화, listwise).
- **[추가 예정]** CE 앙상블이 들어가면 CE 특징을 앙상블 쌍 점수로 만들고 멤버별 점수 특징을 더한 뒤 다시 학습한다(CPU 수 분).

---

## 2. 추론 흐름 (test query 하나 → 상품 10개)

```
test query (리뷰 5개 + 메타)
  │
  ├─[I1] bi-encoder 4개: query 벡터 → 5만 문서 벡터와 cosine → 평균 ─┐
  │      BM25 (리뷰 이어붙임 vs B3 문서) ─────────────────────────┴─► z(dense)+0.1·z(BM25) → 후보 200
  ├─[I2] LTR: 후보 200 × 특징 27 → LambdaMART 점수 → 상위 50
  ├─[I3] CE: 상위 50 × 리뷰 5 = 250쌍 채점 → lse → z(CE)+2·z(LTR)        [추가 예정: CE 멤버 4개 앙상블]
  ├─[I4] 증거 매처: SSL query 벡터 vs train_gold 20,000 리뷰 묶음 → 시각·helpful 감점 → 상위 10 묶음의 상품
  └─[I5] MLP ranker: (CE 50 ∪ 증거 상품) × 특징 47 → MLP 3개 점수의 z 평균 → 상위 10 → CSV
```

| 단계 | 입력 | 하는 일 | 출력 | 시간 (19,858 query, 5070 Ti) |
|---|---|---|---|---|
| I1 후보 생성 | 리뷰 5개 | 멤버마다 query 벡터를 만들어 미리 계산한 문서 벡터 5만 개와 cosine, 4개 평균. BM25 점수와 z-score로 섞음 | 후보 200개 | 수 분 (문서 벡터는 캐시) |
| I2 LTR | 후보 200 | 특징 27개 → LambdaMART(val 전체로 학습한 모델) | 순위, 상위 50 | 수 분 (CPU) |
| I3 CE | 상위 50 | (리뷰, 문서) 250쌍을 cross-encoder로 채점 → 상품 점수 → LTR과 융합 | 리뷰별 점수 (50 × 5) | 약 3.5시간 (CE 1개) |
| I4 증거 | 리뷰 5개 + 메타 | train_gold 20,000 묶음과 매처 점수(test는 val 2,000 묶음도 train 데이터로 포함) | 닮은 묶음 상위 10과 성분 | 수 분 |
| I5 MLP | CE 50 + 증거 ≤10 | 특징 47개 → MLP 3개 × 시드 5개 → 목록 안 z 평균 | **top-10 상품 → 제출 CSV** | 수 분 (CPU) + 새 후보 CE 채점 약 20분 |

- I3 CE는 비싼 단계라 후보 50개만 본다. I4 증거는 리뷰↔리뷰 비교라 어휘 간극이 없지만, test 정답이 train 상품일 때만 도움이 된다. I5 MLP가 query마다 "증거를 믿을지"를 정한다. 증거 점수 차가 크면 넣고, 작으면 CE 순서를 지킨다.
- 최종 제출 `results/submitted/2026-12-06_0.85094_mlp-v2-ens.csv`는 ver6에서 `CE_ENS=["contriever"]`, `DO`는 ranker만, `RANKER["cv"]=False`로 다시 만들 수 있다(md5 일치 확인 2026-12-17).

---

## 3. 학습과 추론에서 리뷰 5개를 쓰는 방법 (보고서 "Training process" 요약)

| 위치 | 리뷰 5개 사용법 |
|---|---|
| bi-encoder attn | 리뷰마다 벡터 → 학습된 가중치로 평균 (정보 많은 리뷰에 무게) |
| bi-encoder concat | 이어붙여 한 번에 (512토큰에서 뒤쪽 리뷰가 잘림) |
| 학습 증강 | epoch마다 3~5개 부분집합, 순서 섞기 |
| SSL | 같은 instance의 리뷰 2개 vs 3개를 가깝게 (test 리뷰 포함, 라벨 없음) |
| BM25 | 이어붙인 글 하나 |
| LTR 특징 | 리뷰별 cosine의 최대·평균·최소 |
| cross-encoder | 리뷰마다 (리뷰, 문서) 쌍 점수 → log-mean-exp |
| 증거 매처 | 리뷰 5개 묶음 vs train 리뷰 묶음, 리뷰 메타(작성 시각, helpful) |
| MLP 학습 | 리뷰를 3개(query)와 2개(가짜 train 묶음)로 나눠 겹침을 흉내 |

## 4. 손실 함수 요약

| 모델 | 손실 | 정답 1개 대 |
|---|---|---|
| bi-encoder | softmax cross-entropy(scale 20 cosine) = MNRL / InfoNCE | batch 안 다른 문서 63개 |
| SSL 보조 | 같은 형태의 대조 손실, 리뷰 묶음끼리 | batch 안 다른 instance 묶음 |
| LTR | LambdaRank(NDCG 기반 pairwise) | 같은 query 후보 200개 |
| cross-encoder | softmax cross-entropy | crossfit 오답 15개 |
| MLP ranker | 후보 목록 안 softmax cross-entropy (listwise) | 같은 query 후보 약 56개 |
