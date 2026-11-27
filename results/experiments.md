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
