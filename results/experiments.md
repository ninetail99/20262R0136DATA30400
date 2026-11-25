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
| 2026-11-25 | Fine-tuned bi-encoder (contriever-msmarco, MNRL, category batches) | A1 / B3 / MNRL bs64 lr2e-05 ep2/3 q512 d512 batching=category | 0.6575 | - | val 2000; epoch은 val로 선택; GPU NVIDIA GeForce RTX 5070 Ti; 기준 random 3 epoch 로컬 0.6375 |
| 2026-11-25 | Fine-tuned bi-encoder (contriever-msmarco, MNRL, mixed batches) | A1 / B3 / MNRL bs64 lr2e-05 ep2/3 q512 d512 batching=mixed | 0.6665 | - | val 2000; epoch은 val로 선택; GPU NVIDIA GeForce RTX 5070 Ti; 기준 random 3 epoch 로컬 0.6375 |
| 2026-11-25 | Fine-tuned bi-encoder (contriever-msmarco, MNRL, random batches) | A1 / B3 / MNRL bs64 lr2e-05 ep3/3 q512 d512 batching=random | 0.6350 | - | val 2000; epoch은 val로 선택; GPU NVIDIA GeForce RTX 5070 Ti; 기준 random 3 epoch 로컬 0.6375 |
| 2026-11-25 | Fine-tuned bi-encoder (contriever-msmarco, MNRL, mixed:0.25 batches) | A1 / B3 / MNRL bs64 lr2e-05 ep3/3 q512 d512 batching=mixed:0.25 | 0.6580 | - | val 2000; epoch은 val로 선택; GPU NVIDIA GeForce RTX 5070 Ti; 기준 random 3 epoch 로컬 0.6375 |
| 2026-11-25 | Fine-tuned bi-encoder (contriever-msmarco, MNRL, mixed:0.75 batches) | A1 / B3 / MNRL bs64 lr2e-05 ep3/3 q512 d512 batching=mixed:0.75 | 0.6755 | - | val 2000; epoch은 val로 선택; GPU NVIDIA GeForce RTX 5070 Ti; 기준 random 3 epoch 로컬 0.6375 |
| 2026-11-25 | Fine-tuned bi-encoder (contriever-msmarco, MNRL, mixed batches) | A1 / B3 / MNRL bs64 lr2e-05 ep3/6 q512 d512 batching=mixed | 0.6830 | - | val 2000; epoch은 val로 선택; GPU NVIDIA GeForce RTX 5070 Ti; 기준 random 3 epoch 로컬 0.6375 |
