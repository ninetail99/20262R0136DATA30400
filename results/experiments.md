| 날짜 | 방법 | 핵심 설정 | 로컬 Recall@10 | Kaggle Recall@10 | 비고 |
|---|---|---|---|---|---|
| 2026-11-13 | BM25 | A1 concat / B1 title only / k1=1.5,b=0.75 | 0.3275 | - | val 2000 |
| 2026-11-13 | BM25 | A1 concat / B2 title+features (no store) / k1=1.5,b=0.75 | 0.3410 | - | val 2000 |
| 2026-11-13 | BM25 | A1 concat / B2 title+store+features / k1=1.5,b=0.75 | 0.3490 | - | val 2000 |
| 2026-11-13 | BM25 | A1 concat / B2 store only if not in title / k1=1.5,b=0.75 | 0.3445 | - | val 2000 |
| 2026-11-13 | BM25 | A1 concat / B3 title+store+features+desc / k1=1.5,b=0.75 | 0.3795 | 0.4086 | val 2000 |
| 2026-11-13 | BM25 | A1 concat + strip placeholder / B3 title+store+features+desc / k1=1.5,b=0.75 | 0.3790 | - | val 2000 |
| 2026-11-13 | Dense (contriever-msmarco, no FT) | A1 / B1 title only / cosine | 0.3545 | - | val 2000 |
| 2026-11-13 | Dense (contriever-msmarco, no FT) | A1 / B2 title+features (no store) / cosine | 0.3500 | - | val 2000 |
| 2026-11-13 | Dense (contriever-msmarco, no FT) | A1 / B2 title+store+features / cosine | 0.3495 | - | val 2000 |
| 2026-11-13 | Dense (contriever-msmarco, no FT) | A1 / B2 store only if not in title / cosine | 0.3460 | - | val 2000 |
| 2026-11-13 | Dense (contriever-msmarco, no FT) | A1 / B3 title+store+features+desc / cosine | 0.3790 | 0.40819 | val 2000 |
| 2026-11-13 | Dense (contriever-msmarco, no FT) | A3 / B2 title+store+features / cosine | 0.3565 | - | val 2000 |
| 2026-11-13 | Fine-tuned bi-encoder (contriever-msmarco, MNRL) | A1 / B3 title+store+features+desc / MNRL bs64 lr2e-05 ep3/3 q512 d512 | 0.6375 | 0.63702 | val 2000; epoch은 val로 선택 |
| 2026-11-23 | Fine-tuned bi-encoder (contriever-msmarco, MNRL, random batches, 15 epoch) | A1 / B3 / MNRL bs64 lr2e-05 ep11/15 q512 d512 batching=random | 0.6600 | 0.671 | val 2000; epoch은 val로 선택(best epoch 11, R@1 0.329, R@100 0.944); GPU NVIDIA L4(AWS); 제출 `sub_ft15_stage1.csv`; 총 201분 |
| 2026-11-24 | Multi-stage: ft15 1단계 top-100 + cross-encoder A 재순위 | A(리뷰 5개 이어붙임 + 문서 한 쌍, 512) / K=100 / N_NEG=7 / K_NEG=50(학습 전 contriever 순위) / 3 epoch / 초기값 contriever-msmarco / 점수 z(CE)+beta*z(1단계), beta=2.0 | 0.6735 | 0.689 | val 2000(진단 노트북 재계산 기준, AWS 기록 0.674); 1단계 단독 대비 val +1.4%p, Kaggle +1.8%p; 후보 상한 R@100 0.944; CE 단독 val R@10 epoch별 0.330/0.408/0.394; beta 그리드 끝값 2.0 선택, 2~3 평탄(확장 이득 없음); GPU NVIDIA L4(AWS); 제출 `sub_ft15_ce_A.csv`; 셀 총 309분 |
| 2026-11-25 | Fine-tuned bi-encoder (contriever-msmarco, MNRL, category batches) | A1 / B3 / MNRL bs64 lr2e-05 ep2/3 q512 d512 batching=category | 0.6575 | - | val 2000; epoch은 val로 선택; GPU NVIDIA GeForce RTX 5070 Ti; 기준 random 3 epoch 로컬 0.6375 |
| 2026-11-25 | Fine-tuned bi-encoder (contriever-msmarco, MNRL, mixed batches) | A1 / B3 / MNRL bs64 lr2e-05 ep2/3 q512 d512 batching=mixed | 0.6665 | - | val 2000; epoch은 val로 선택; GPU NVIDIA GeForce RTX 5070 Ti; 기준 random 3 epoch 로컬 0.6375 |
| 2026-11-25 | Fine-tuned bi-encoder (contriever-msmarco, MNRL, random batches) | A1 / B3 / MNRL bs64 lr2e-05 ep3/3 q512 d512 batching=random | 0.6350 | - | val 2000; epoch은 val로 선택; GPU NVIDIA GeForce RTX 5070 Ti; 기준 random 3 epoch 로컬 0.6375 |
| 2026-11-25 | Fine-tuned bi-encoder (contriever-msmarco, MNRL, mixed:0.25 batches) | A1 / B3 / MNRL bs64 lr2e-05 ep3/3 q512 d512 batching=mixed:0.25 | 0.6580 | - | val 2000; epoch은 val로 선택; GPU NVIDIA GeForce RTX 5070 Ti; 기준 random 3 epoch 로컬 0.6375 |
| 2026-11-25 | Fine-tuned bi-encoder (contriever-msmarco, MNRL, mixed:0.75 batches) | A1 / B3 / MNRL bs64 lr2e-05 ep3/3 q512 d512 batching=mixed:0.75 | 0.6755 | - | val 2000; epoch은 val로 선택; GPU NVIDIA GeForce RTX 5070 Ti; 기준 random 3 epoch 로컬 0.6375 |
| 2026-11-25 | Fine-tuned bi-encoder (contriever-msmarco, MNRL, mixed batches) | A1 / B3 / MNRL bs64 lr2e-05 ep3/6 q512 d512 batching=mixed | 0.6830 | - | val 2000; epoch은 val로 선택; GPU NVIDIA GeForce RTX 5070 Ti; 기준 random 3 epoch 로컬 0.6375 |
| 2026-11-26 | Fine-tuned bi-encoder v3 (contriever-msmarco, MNRL) | A1 / B3 / bs64 lr2e-05 ep2/3 batching=mixed:0.75 hn=1 aug=False pseudo=None | 0.6585 | - | val 2000; epoch은 val로 선택; GPU NVIDIA GeForce RTX 5070 Ti; 기준 mix75_e3 0.6755 |
| 2026-11-26 | Fine-tuned bi-encoder v3 (contriever-msmarco, MNRL) | A1 / B3 / bs64 lr2e-05 ep3/3 batching=mixed:0.75 hn=0 aug=True pseudo=None | 0.6780 | - | val 2000; epoch은 val로 선택; GPU NVIDIA GeForce RTX 5070 Ti; 기준 mix75_e3 0.6755 |
| 2026-11-26 | Fine-tuned bi-encoder v3 (contriever-msmarco, MNRL) | A1 / B3 / bs64 lr2e-05 ep3/3 batching=mixed:0.75 hn=1 aug=True pseudo=None | 0.6630 | - | val 2000; epoch은 val로 선택; GPU NVIDIA GeForce RTX 5070 Ti; 기준 mix75_e3 0.6755 |
| 2026-11-26 | Fine-tuned bi-encoder v3 (contriever-msmarco, MNRL) | A1 / tsfd_f200 / bs64 lr2e-05 ep3/3 batching=mixed:0.75 hn=0 aug=False pseudo=None | 0.6645 | - | val 2000; epoch은 val로 선택; GPU NVIDIA GeForce RTX 5070 Ti; 기준 mix75_e3 0.6755 |
| 2026-11-26 | Fine-tuned bi-encoder v3 (contriever-msmarco, MNRL) | A1 / B3 / bs64 lr2e-05 ep3/3 batching=mixed:0.75 hn=0 aug=False pseudo=mix75_e3 | 0.6735 | - | val 2000; epoch은 val로 선택; GPU NVIDIA GeForce RTX 5070 Ti; 기준 mix75_e3 0.6755 |
| 2026-11-26 | Multi-stage v3 (mix75_e3 -> CE B) | K=50 / neg 7 from zeroshot top50 / ep3/3 / beta 2.0 | 0.6875 | - | val 2000; epoch, beta는 val로 선택; GPU NVIDIA GeForce RTX 5070 Ti |
| 2026-11-27 | LTR v4 (LambdaMART over mix75_e3+mix50_e6+ft15 + BM25) | 후보 z(dense)+0.1z(BM25) top200 / 특징 25개 / lambdarank 300회 lr0.05 leaves31 | 0.7055 | 0.7136 | val 2000 5-fold OOF; 앙상블 단독 0.689 대비 {'diff': 0.0165, 'lo': 0.001, 'hi': 0.03}; 제출 sub_v4_ltr_mix75_e3+mix50_e6+ft15_k200_w0.1.csv |
| 2026-11-27 | LTR v4 + train 리뷰 증거 v2 (TF-IDF, 10위 자리 교체, 항상) | 가장 닮은 train 리뷰 묶음 1개의 상품을 top-10에 없으면 10위에 넣음 | 0.6930 | 0.73038 | val은 손해만 측정(val 정답은 train 상품이 아님); 넣은 query val 78.3% / test 64.3%; LTR 단독 Kaggle 0.71366 대비 +1.67%p |
| 2026-11-27 | LTR v4 + train 리뷰 증거 v2 (TF-IDF, 10위, margin 상위 10%) | 1·2위 유사도 차이 >= 0.0501 (val 90% 분위수)일 때만 | 0.7045 | 0.71930 | 넣은 query val 5.5% / test 5.2%; +0.56%p |
| 2026-11-27 | LTR v4 + train 리뷰 증거 v2 (TF-IDF, 9·10위 2자리, 항상) | 닮은 train 묶음 상위 2개 | 0.6815 | 0.73401 | 넣은 query val 94.3% / test 89.0%; +2.03%p |
| 2026-11-27 | LTR v4 + train 리뷰 증거 v2 (dense mix75_e3, 10위, 항상) | query 벡터끼리 cosine | 0.6930 | 0.73280 | 넣은 query val 65.2% / test 55.2%; +1.91%p |
| 2026-11-27 | LTR v4 + train 리뷰 증거 v2 (dense mix75_e3, 9·10위, 항상) | 상위 2개 | 0.6835 | 0.73451 | 넣은 query val 88.3% / test 83.6%; LTR 단독 대비 +2.09%p |
| 2026-11-27 | LTR v4 + train 리뷰 증거 v2 (fuse = z(TF-IDF)+z(dense), 10위, 항상) | query별 풀 안 z-score 합 | 0.6950 | 0.73783 | 넣은 query val 69.8% / test 55.8%; LTR 단독 대비 +2.42%p |
| 2026-11-27 | LTR v4 + train 리뷰 증거 v2 (fuse, 9·10위, 항상) | 상위 2개 | 0.6835 | 0.74247 | 넣은 query val 90.6% / test 84.4%; LTR 단독 대비 +2.88%p |
| 2026-11-27 | LTR v4 + train 리뷰 증거 v2 (fuse, 8~10위, 항상) | 상위 3개 | 0.6700 | 0.74317 | 넣은 query val 97.3% / test 94.8%; LTR 단독 대비 +2.95%p, 현재 최고 |
