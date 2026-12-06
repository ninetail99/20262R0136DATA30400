# 전체 파이프라인 정리 (2026-12-06 기준)

- 과제: 같은 상품의 리뷰 5개(query 1개)를 보고 카탈로그 50,000개 상품 중 해당 상품일 가능성이 높은 순서로 서로 다른 상품 10개를 낸다. 지표는 Recall@10.
- **현재 최고 Kaggle(public) Recall@10: 0.85094** (`results/submitted/2026-12-06_0.85094_mlp-v2-ens.csv`)
- 구현 노트북: `src/multi_stage_ver5.ipynb` (ver4를 복사해 MLP ranker를 더함). 문서 확장은 `src/llm_expand_ver1.ipynb`
- 수치 출처: `results/experiments.md`, `results/runs/<실행 이름>/`, `results/submitted/index.md`

![pipeline](pipeline_12_6.png)

## 0. 한눈에 보기

| 단계 | 하는 일 | 학습 데이터 | val R@10 | Kaggle |
|---|---|---|---|---|
| 문서 만들기 | 카탈로그 필드 + GPT-4o mini가 만든 설명 문장·키워드 | (LLM, 메타데이터만 입력) | – | – |
| 1단계 후보 생성 | bi-encoder 4개 앙상블 + BM25 → 후보 200개 | train 18,000 | 0.736 (앙상블) | – |
| 2단계 LTR | LightGBM LambdaMART, 특징 27개 → 상위 50개 | val 2,000 (5-fold) | 0.7305 | – |
| 3단계 cross-encoder | 리뷰 1개 × 상품 문서 쌍 채점, LTR과 융합 | train 18,000 | 0.743 | 0.76432 |
| train 리뷰 증거 | test query와 비슷한 train 리뷰 묶음 찾기 (작성 시각·helpful 반영) | (학습 없음, 가중치 2개만 val로) | (val로는 손해만 잼) | 규칙형 0.81820 |
| 4단계 MLP ranker | CE 후보 + 증거 후보를 특징 47개로 최종 재순위 | val 겹침 흉내 시뮬레이션 | 0.734 (겹침 없는 val) | **0.85094** |

- val R@10은 `train_gold`에서 떼어 낸 val 2,000개 기준이다. val 정답은 train 상품이 아니라서 "train 상품과 겹치는 test 정답"(약 40%로 추정)의 효과는 val로 재지 못한다. 그래서 증거와 MLP의 val 숫자는 test 효과보다 낮게 나오고, 최종 판단은 Kaggle로 했다.

## 1. 데이터와 평가

- `catalog.json`: 상품 50,000개 (title, store, features, description, 빈 필드 있음). 리뷰와 카테고리 없음
- `train_gold.json`: instance 20,000개. 각각 리뷰 5개(텍스트 + rating, helpful_vote, verified_purchase, timestamp), 정답 상품, 카테고리 경로. train 정답 상품은 모두 서로 다르다
- `test_queries.json`: instance 19,858개 (정답 없음)
- 검증 분할: `train_gold`를 시드 42로 섞어 앞 2,000개를 val, 나머지 18,000개를 train으로 쓴다. 후보는 test와 같이 카탈로그 50,000개 전체
- 지표: Recall@10 (정답이 top-10 안에 있으면 1). R@1, R@50, R@100은 보조. 비교는 같은 val query끼리 짝지은 bootstrap 1,000회의 95% 구간으로 했다 (val 2,000개의 표준오차는 약 1.1%p)
- 시드: Python, NumPy, PyTorch 모두 42

## 2. 상품 문서 만들기 (LLM 문서 확장)

- 문제: 리뷰는 일상어("이 칼 잘 들어요"), 상품 설명은 사양 위주라 어휘가 잘 안 겹친다. 정답 제목 단어가 리뷰에 거의 안 나오는 query는 R@10이 0.31, 많이 나오는 query는 0.84였다(2026-11-27 분석)
- 방법: GPT-4o mini(`gpt-4o-mini-2024-07-18`, temperature 0, seed 42)에 **카탈로그 필드만** 보내고, 상품마다 일상어 한 문장(`what`)과 키워드 10~15개(`keywords`)를 받았다
  - 호출 1회에 상품 60개, features 앞 300토큰, description 앞 200토큰. 응답은 상품 ID를 필수 키로 둔 JSON 스키마로 받았다
  - 총 866회(상한 1,000회), 5만 개 전부, 비용 약 $4.33. 프롬프트와 출력은 `results/llm/`(`prompts.jsonl`, `outputs.jsonl`, `expansions.json`, `meta.json`)에 저장했다
  - 리뷰 텍스트, 리뷰 요약, 리뷰에서 뽑은 단어는 보내지 않았다
- 문서 형식 **twksfd** = title, what, keywords, store, features, description 순서. 확장이 제목 바로 뒤에 있어 512토큰에서 잘리지 않는다
- 효과(같은 학습 설정, val R@10): 기존 B3 문서(title + store + features + description) 0.7015 → twksfd 0.7155 (+1.35 [+0.10, +2.65])
- BM25에 확장을 넣어 LTR 특징으로 쓰는 것은 이득이 없었다(아래 9절)

## 3. 1단계: 후보 생성 (bi-encoder 4개 + BM25)

### 3.1 bi-encoder 학습 (공통 레시피)
- 출발 모델: `facebook/contriever-msmarco` (BERT-base). Wikipedia/CCNet 비지도 학습 + MS MARCO 미세조정이고 Amazon 데이터로 학습되지 않았다
- 손실: in-batch negative를 쓰는 대조 학습(MultipleNegativesRankingLoss, scale 20). 한 batch(query 64개) 안에서 정답 문서 1개를 나머지 63개와 softmax로 구분한다
- 설정: AdamW lr 2e-5(attention 층 1e-3), weight decay 0.01, warmup 6% 뒤 선형 감소, bf16, gradient checkpointing, query·문서 512토큰, **6 epoch**, epoch마다 val R@10이 가장 높은 체크포인트를 쓴다
- **mixed 배치(75%)**: batch의 75%를 같은 리프 카테고리 상품끼리 묶어 채운다. in-batch negative가 비슷한 상품이 되어 "같은 카테고리 안 구분"을 배운다. 3 epoch 비교에서 random 0.635 → mixed 75% 0.6755
- **리뷰 증강(aug)**: epoch마다 리뷰 3~5개를 무작위로 골라 순서를 섞는다(val/test는 5개 그대로). 긴 학습의 과적합을 늦춘다(15 epoch 곡선에서 epoch 7: 0.700 vs 0.642)
- **query 표현**
  - attn: 리뷰를 하나씩 인코딩(각 256토큰)하고 `Linear(768→1)`이 낸 가중치(softmax)로 가중 평균한다. 512토큰 잘림이 없어지고 정보가 많은 리뷰에 무게를 준다. 3 epoch 비교에서 +2.00 [+0.40, +3.35]
  - concat + SSL: 리뷰 5개를 이어붙인 표현에, 같은 instance의 리뷰 부분집합(2개 vs 3개)을 가깝게 두는 대조 손실(가중치 0.5)을 더한다. train·val·test 리뷰를 라벨 없이 쓴다. 이 모델은 "같은 상품의 다른 리뷰 찾기"를 가장 잘해서 증거 매처로도 쓴다

### 3.2 앙상블 멤버 (F4)

| 멤버 | 배치 | query 표현 | 문서 | val R@10 |
|---|---|---|---|---|
| `mix75_e6_aug_twksfd_attn` | mixed 75% | attn | twksfd | 0.7155 |
| `mix75_e6_aug_tsfdwk_attn` | mixed 75% | attn | tsfdwk(확장을 뒤에) | 0.709 |
| `rand_e6_aug_twksfd_attn` | random | attn | twksfd | 0.6795 |
| `mix75_e6_aug_twksfd_ssl0.5` | mixed 75% | concat + SSL 0.5 | twksfd | 0.713 |

- 점수는 네 모델 cosine의 같은 가중치 평균이다. 앙상블 val R@10 0.736, R@100 0.9575. 단일 모델보다 약한 멤버(random)도 다양성 때문에 넣었다

### 3.3 BM25와 융합
- Okapi BM25(k1 1.5, b 0.75), 필드는 title, store, features, description, 토크나이저는 NLTK(소문자, 영숫자, 불용어 제거)
- 후보 점수 = z(앙상블 cosine) + 0.1 × z(BM25) (z는 query마다 5만 개 안에서 표준화) → **상위 200개**. 정답이 200개 안에 있는 비율 0.9775

## 4. 2단계: learning to rank (LightGBM LambdaMART)

- 특징 27개 (후보 200개마다)
  - 멤버별 cosine과 그 z-score(8), 평균 cosine과 z, 후보 생성 점수와 순위
  - BM25 전체와 z, 필드별 BM25(title, features, description)
  - 제목 단어 중 리뷰에 나온 비율, store 단어 비율, 숫자가 든 단어 일치 수
  - 리뷰별 cosine의 최대·평균·최소 (`mix75_e3` 모델이 리뷰를 하나씩 인코딩)
  - 허브 점수(그 상품이 val+test query 전체에서 받은 상위 20개 점수 평균), 문서 길이, 설명 유무, query 길이
- 학습: **val 2,000으로만** 학습한다. train query는 bi-encoder가 이미 외워서 특징 분포가 test와 다르기 때문이다. 평가는 5-fold out-of-fold, test에는 val 전체로 학습한 모델을 쓴다. lambdarank, lr 0.05, leaves 31, 300회
- 결과: val OOF R@10 0.7305, 정답이 상위 50개 안에 있는 비율 0.9175 → 3단계 후보 50개를 넘긴다
- 정직한 기록: 지금 멤버(F4)에서는 LTR(0.7305)이 BM25를 섞은 선형 융합 순서(0.7355)보다 낫지 않다(잡음 범위). 예전 3개 멤버에서도 BM25 없는 앙상블 대비는 +1.65 [+0.1, +3.0]였지만 선형 융합 대비는 +0.6 [−0.9, +1.9]로 잡음 범위였다. 이득의 대부분은 BM25 융합에서 나왔다. 3단계 CE가 LTR 후보로 학습되어 있어 순서를 유지했다

## 5. 3단계: cross-encoder 재순위

- 구조: (리뷰 1개, 상품 문서 twksfd)를 한 입력(512토큰)으로 BERT에 넣고 평균 풀링 + 선형층으로 점수를 낸다. 상품 점수는 리뷰 5개 점수의 log-mean-exp(lse)다. 리뷰 5개를 이어붙이면 문서와 합쳐 512토큰을 크게 넘어서(73.7%) 리뷰별로 나눴다
- 학습: train 18,000, query마다 정답 1개 + hard negative 15개를 softmax로 구분, 2 epoch(best epoch 1), lr 2e-5(점수층 1e-4), 로컬 RTX 5070 Ti 368분
- **cross-fitting negative**: train을 반으로 나눠 반쪽씩 학습한 bi-encoder 2개가 반대쪽 query의 상위 30개를 낸다. 모든 train query가 "처음 보는 모델의 후보"로 negative를 받아 test 때의 후보 분포와 맞는다(최종 멤버는 train을 외워서 이 용도로 못 쓴다)
- 융합: 최종 점수 = z(CE) + 2 × z(LTR) (beta 2는 val에서 0~5 중 선택). LTR 상위 50개만 재순위
- 결과: val 0.7305 → **0.743** (+1.25 [+0.30, +2.15]), Kaggle 0.76432. LTR 11~20위 정답의 27.5%를 top-10으로 올린다
- test 재순위는 로컬 약 3.5시간이다. 쌍 점수는 `results/runs/ce_B_crossfit_n15_lse_e2_twksfd/test_ce_pairs_*.npy`에 저장해 다시 쓴다

## 6. train 리뷰 증거 (매처 v3)

- 발견: test 정답의 상당 부분(약 40% 추정)이 train 정답 상품과 겹친다. 근거: 확신 높은 test top-1 중 train 상품 비율이 test 43.9%인데 val은 2.0%였다(val 정답은 train 상품일 수 없음). 이런 상품은 train에 **같은 상품의 다른 리뷰 5개**가 있어서, 리뷰끼리 비교하면 어휘 간극 없이 찾을 수 있다
- 매처: test query와 train 리뷰 묶음 20,000개(val은 train 18,000개)의 점수
  - 점수 = z(SSL 모델 cosine) − 0.5 × z(log(1 + |두 묶음 리뷰 작성 시각 중앙값 차(일)|)) − 0.75 × z(|평균 log(1 + helpful_vote) 차|)
  - 같은 상품의 리뷰는 비슷한 시기에 쓰이고 helpful 수준도 비슷하다. 글만으로는 구분 안 되는 "같은 카테고리의 비슷한 상품"을 시각이 갈라 준다
  - 가중치는 val의 "리뷰 3개로 같은 instance 리뷰 2개 찾기" 지표로 골랐다: top-3 0.4165 → 0.539. rating은 이득이 없어 뺐다
  - 실제 test↔train 쌍에서도 성립하는지 확인: CE 1위와 매처 1위가 같은 test query 3,095개에서 리뷰 시각 차 중앙값 201일, val(모두 다른 상품) 714일
- 규칙형 사용(MLP 이전 최고): CE 융합 top-10의 10, 9, 8위 자리를 매처 상위 3개 묶음의 상품으로 바꾼다(이미 top-10에 있으면 건너뜀). 이미 top-10에 있는 증거 상품의 자리는 덮어쓰지 않는다(자리 보호)

| 증거 설정 (CE 위) | Kaggle |
|---|---|
| 증거 없음 (CE만) | 0.76432 |
| v2: 글 유사도만 (TF-IDF + SSL) | 0.77772 |
| v3: + 시각·helpful (fuse) | 0.80380 |
| v3: + 시각·helpful (SSL 모델만) | 0.81095 |
| v3 SSL + 자리 보호, 3자리 | **0.81820** |
| 4자리 / 5자리 | 0.81720 / 0.80884 |

- 한계: 규칙은 모든 query에 같은 수(3개)를 넣어서, 겹침이 없는 query에서는 정답을 밀어낸다(val −3.65%p). 이것을 query마다 판단하게 한 것이 4단계다

## 7. 4단계: MLP ranker (최종)

### 7.1 후보
- CE 후보(LTR 상위 50개) + 증거 매처 상위 10개 묶음의 상품(이미 있으면 제외) → query당 약 56개

### 7.2 특징 47개 (후보마다, 점수형은 후보 목록 안 z-score)

| 묶음 | 특징 |
|---|---|
| LTR (3) | LTR 점수 z, LTR 순위(log), 후보 생성 순위 |
| 표시 (2) | LTR 200개 안에 있는지, CE 후보 50개 안에 있는지 |
| CE (6) | 리뷰별 CE 점수의 lse·평균·최대·최소 z, 리뷰 간 표준편차, 리뷰별 1위 투표 비율 |
| 융합 (2) | z(CE) + 2 z(LTR) 점수 z, 그 순위 |
| 증거 (8) | 상위 10개 묶음에 있는지, 묶음 순위, 11번째 묶음과의 점수 차, 1위 묶음과의 점수 차, 유사도 z, 시각 거리 z, helpful 거리 z, 규칙이 넣을 자리(상위 3)인지 |
| 상품 메타 (3) | 허브 점수, 문서 길이(log), 설명 유무 |
| LTR 특징 (16) | 멤버별 cosine과 평균, 후보 생성 점수, BM25(전체·필드별), 제목·store 단어 비율, 숫자 일치, 리뷰별 cosine 최대·평균·최소 (모두 200개 안 z) |
| query (7) | 증거 1·2위 차, 증거 1·11위 차, LTR 1·2위 차, 융합 1·2위 차, 평균 별점, 평균 helpful(log), 구매 인증 비율 |

- 쓰지 않은 것: 실제 카테고리(train 상품에만 있어 "train 상품" 표시가 됨), 묶음의 리뷰 수와 길이, query 길이(시뮬레이션과 test에서 크기가 달라서)

### 7.3 학습 데이터: 겹침 흉내 시뮬레이션
- 문제: val 정답은 train 상품이 아니라서, val 그대로는 "증거 상품이 정답"인 경우를 배울 수 없다
- 방법: val query마다 리뷰 5개를 3개(A)와 2개(B)로 나눈다
  - A가 query다. LTR 점수는 같은 5-fold로 다시 학습한 LTR 중 그 query를 보지 않은 모델이 낸다(재학습 결과가 원래 LTR과 같은지 확인)
  - CE 점수는 이미 계산한 리뷰별 점수에서 A의 3개만 쓰고, 새 후보만 새로 채점한다
  - 40%의 query에서만 B를 가짜 train 묶음으로 증거 풀에 넣는다(test에서 겹침 약 40%로 추정)
  - 풀의 train 묶음도 리뷰 2개로 줄여, 묶음 크기로 정답이 드러나지 않게 한다
- 데이터 늘리기: 같은 val을 시드를 바꿔 3번 나눴다(리뷰 나눔, 겹침 query, train 묶음 표본이 분할마다 다름). 같은 query의 분할은 같은 fold에 둔다

### 7.4 모델과 학습
- MLP: 은닉층 없음(선형) / 32 / 64-64 세 가지. ReLU, dropout 0.1. 출력은 후보 점수 1개
- 손실: 후보 목록 안 softmax cross-entropy(listwise, 정답 확률 최대화)
- AdamW lr 1e-3, weight decay 1e-4, batch 64 query, 20 epoch, 시드 42~46 다섯 개의 점수 평균. 특징은 학습 데이터 평균·표준편차로 표준화. CPU로 수 초~수 분
- 앙상블: 세 크기의 점수를 후보 목록 안 z-score로 맞춘 뒤 평균한다

### 7.5 결과 (val 5-fold OOF, epoch 20)
- sim: 시뮬레이션 평가(리뷰 3개, 겹침 40%) / val: 리뷰 5개, 겹침 없음(손해만 보임)

| 방법 | sim (겹침 / 겹침 없음) | val | Kaggle |
|---|---|---|---|
| CE 융합만 | 0.629 | 0.743 | 0.76432 |
| 규칙 (증거 3자리 + 보호) | 0.656 (0.749 / 0.594) | 0.7065 | 0.81820 |
| MLP 선형, 분할 1개 | 0.681 (0.755 / 0.632) | 0.7365 | 0.84157 |
| MLP 32, 분할 1개 | 0.6895 (0.7725 / 0.634) | 0.732 | 0.84630 |
| MLP 앙상블, 분할 1개 | 0.690 (0.770 / 0.637) | 0.732 | 0.84751 |
| MLP 32, 분할 3개 | 0.6945 (0.7825 / 0.636) | 0.7295 | 0.84933 |
| **MLP 앙상블, 분할 3개 (최종)** | **0.6955** (0.780 / 0.639) | 0.734 | **0.85094** |

- 이득의 대부분은 겹침이 없어 보이는 query에서 증거를 덜 넣는 데서 나온다(val 손해 −3.65 → −0.9%p). test에서 CE top-10 밖 증거 상품을 넣는 수가 query당 규칙 2.08개, 최종 MLP 0.90개다
- 128-128은 더 낫지 않고 epoch 40에서 내려가(과적합) 뺐다. 크기 차이는 OOF에서 잡음 범위였고 Kaggle에서는 32와 앙상블이 선형보다 나았다

## 8. Kaggle 점수 변천 (주요 단계)

| 날짜 | 변경 | Kaggle |
|---|---|---|
| 11-13 | BM25 / dense(학습 없음) / fine-tuned bi-encoder 3 epoch | 0.4086 / 0.40819 / 0.63702 |
| 11-24 | bi-encoder 15 epoch → + cross-encoder A(리뷰 이어붙임) | 0.671 → 0.689 |
| 11-27 | 3개 멤버 앙상블 + BM25 + LTR → + train 리뷰 증거(3자리) | 0.71366 → 0.74317 |
| 11-28 | attn 멤버 추가 + SSL 매처 | 0.75173 |
| 12-04 | LLM 확장 문서(twksfd) 멤버, 6개 멤버 LTR + 증거 | 0.76130 |
| 12-05 | F4 멤버 + 새 SSL 매처 | 0.76926 |
| 12-06 | + cross-encoder B(crossfit) + 증거 v2 | 0.77772 |
| 12-06 | 증거 매처 v3(시각·helpful) → 자리 보호 | 0.81095 → 0.81820 |
| 12-06 | MLP ranker (32) → 분할 3개 + 앙상블 | 0.84630 → **0.85094** |

- 모든 제출 CSV와 점수는 `results/submitted/index.md`에 있다

## 9. 시도했지만 채택하지 않은 것 (보고서 ablation 후보)

| 시도 | 결과 (val R@10, 기준 대비 %p) | 판단 |
|---|---|---|
| hard negative 1개 추가 (학습 전 순위 3~31위) | −1.65 [−2.95, −0.40] | 기각. mixed 배치가 이미 같은 카테고리 negative를 줌 |
| 리뷰별 점수 log-mean-exp query 표현(lse) | −6.65 | 기각 |
| 카테고리 MTL(0.2) | +0.10 (잡음) | 검색 효과 없음 |
| 수도라벨 1라운드(test 2,498쌍) | −0.15 (잡음) | 기각 |
| features 200토큰 제한 | −1.05 | 기각 |
| 허브 보정(CSLS) | +0.70 [−0.0, +1.45] (격자에서 고름) | 낙관적이라 기각 |
| LLM 확장 BM25를 LTR 특징으로 | −0.7 [−1.8, +0.4] | 기각 (어휘 이득이 dense와 겹침) |
| GNN 관문 점검 (문서 벡터 + 이웃 평균) | store 이웃 −2.85, kNN +0.3~0.6(잡음) | 학습 GNN 진행 안 함 |
| 15 epoch 학습 (attn) | epoch 3 0.6965 → 15 0.588 | 과적합 → 6 epoch + aug |
| 증거 4자리 / 5자리 | Kaggle −0.10 / −0.94 | 3자리 유지 → MLP로 대체 |

## 10. 재현 방법 (현재 상태)

- 환경: 프로젝트 `.venv` (Python 3.14, torch 2.14.1+cu130, transformers, lightgbm 4.7.0 등 `requirements.txt`), GPU RTX 5070 Ti 16GB. 일부 1단계 학습은 AWS SageMaker L4에서 돌렸다
- `src/multi_stage_ver5.ipynb`: 정의 셀(§0~§7)을 실행한 뒤 설정 셀의 `DO` 스위치로 실행 셀을 고른다

| 순서 | 실행 셀 (`DO`) | 내용 | 시간 (5070 Ti) |
|---|---|---|---|
| 1 | ① `s1_train` | bi-encoder 4개 (`S1_RUNS`) | 멤버당 약 50~65분 |
| 2 | ① `crossfit` | CE negative용 반쪽 모델 2개 + negative 풀 | 각 약 30분 (AWS L4 약 64분) |
| 3 | ①-d `ltr` | BM25 + LTR, 후보 200개 | 약 5분 |
| 4 | ③ `ce` | cross-encoder 학습 + val 재순위 | 약 6시간 |
| 5 | ④ `submit` | CE test 재순위 (쌍 점수 저장) | 약 3.5시간 |
| 6 | ⑤ `ranker` | MLP ranker (시뮬레이션 view 3개, 크기 비교, test 제출 CSV) | 처음 약 1시간, 캐시가 있으면 수 분 |

- LLM 문서 확장은 API를 다시 부르지 않고 저장된 `results/llm/expansions.json`을 읽는다
- ⑤는 `RANKER["cv"]=False`면 크기 비교를 건너뛰고 바로 test CSV를 만든다(현재 설정: 분할 3개, 32 단일 CSV와 앙상블 CSV를 함께 씀). 다시 만든 CSV가 Kaggle에 낸 파일과 md5까지 같다는 것을 확인했다(분할 1개 32, 분할 3개 앙상블)
- 아직 안 한 것: 전체를 실행하는 `.sh`, README 갱신, 체크포인트 외부 업로드, 노트북 출력 정리

## 11. 규칙 점검

- 제공된 데이터만 사용했다. test 리뷰는 라벨 없이 SSL과 수도라벨 실험에만 썼다(지시사항 허용)
- 사전학습 모델은 `facebook/contriever-msmarco` 하나(Amazon 데이터로 학습되지 않음)
- 외부 LLM은 GPT-4o mini만, 866회(1,000회 이하), 카탈로그 메타데이터만 보냈다. 모든 프롬프트와 출력은 `results/llm/`에 저장했다. 리뷰 텍스트와 요약은 보내지 않았다
- 시드 42 고정

## 12. 한계와 남은 질문

- 겹침 비율 40%는 추정이다. 시뮬레이션 비율을 Kaggle에 맞춰 고르면 public 리더보드에 과하게 맞출 위험이 있어 바꾸지 않았다
- Kaggle은 test의 50%(public)만 보여 준다. 최종 채점은 나머지 50%다
- 시뮬레이션(리뷰 3개 대 2개)은 test(5개 대 5개)보다 증거가 약하다. MLP가 증거를 아끼는 쪽으로 학습되었을 수 있다
- 2단계 LTR은 지금 멤버에서 선형 융합보다 낫지 않다. 파이프라인을 단순화할 여지가 있다
