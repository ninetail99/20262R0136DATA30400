# DATA304 2026 Fall 최종 프로젝트: Which Product Are These Reviews About?

같은 상품의 리뷰 5개가 주어지면, 카탈로그 50,000개 상품 중 해당 상품일 가능성이 높은 순서로 서로 다른 상품 ID 10개를 반환한다. 평가 지표는 Recall@10이다.

> **초안 (2026-12-17)**: 최종 제출 전에 CE 앙상블 결과, Google Drive 링크, 최종 CSV를 채운다. `TODO` 표시가 남은 항목이다.

## 1. 최종 방법 요약

리뷰 5개 → 후보 생성 → 학습형 재순위 3단계 → 상위 10개. 자세한 설명은 보고서와 `report/pipeline_train_infer_12_17.md`에 있다.

| 단계 | 방법 | 학습 데이터 |
|---|---|---|
| 상품 문서 | 카탈로그 필드 + GPT-4o mini가 메타데이터만 보고 만든 설명 1문장과 키워드(`results/llm/expansions.json`) | – |
| 1단계 후보 생성 | bi-encoder 4개(`facebook/contriever-msmarco` 대조 학습) cosine 평균 + 0.1·BM25 → 상위 200개 | train 18,000 |
| 2단계 LTR | LightGBM LambdaMART, 특징 27개 → 상위 50개 | val 2,000 (5-fold) |
| 3단계 cross-encoder | (리뷰 1개, 상품 문서) 쌍 점수 → log-mean-exp → z(CE) + β·z(LTR). TODO: CE backbone 앙상블 구성 | train 18,000 |
| train 리뷰 증거 | test query와 비슷한 train 리뷰 묶음(작성 시각·helpful 반영)의 상품을 후보에 추가 | 학습 없음 |
| 4단계 MLP ranker | 후보(CE 50 + 증거 10)마다 특징 약 50개 → listwise MLP 3개의 앙상블 → 상위 10 | val 2,000 겹침 흉내 시뮬레이션 |

## 2. 결과 (Kaggle public Recall@10)

| 방법 | 로컬 val R@10 | Kaggle |
|---|---|---|
| BM25 | 0.3795 | 0.4086 |
| Dense retrieval (contriever-msmarco, 학습 없음) | 0.3790 | 0.40819 |
| Fine-tuning with learning-to-rank (bi-encoder MNRL, 3 epoch) | 0.6375 | 0.63702 |
| 1단계 앙상블 + BM25 + LTR + cross-encoder | 0.743 | 0.76432 |
| + train 리뷰 증거 (매처 v3, 자리 보호) | – | 0.81820 |
| + MLP ranker (분할 3개, 크기 앙상블) | 0.734 | 0.85094 |
| TODO: + CE backbone 앙상블 (최종) | | |

- 로컬 val은 `train_gold.json`을 시드 42로 섞은 앞 2,000개이고, 후보는 카탈로그 50,000개 전체다. 증거·MLP의 효과는 test 정답이 train 상품과 겹칠 때 생기므로 val로는 잴 수 없다(val 정답은 train 상품이 아님).
- 모든 실험 기록: `results/experiments.md`. Kaggle 점수를 받은 CSV 목록: `results/submitted/index.md`

## 3. 폴더 구조

```
src/multi_stage_ver6.ipynb   최종 파이프라인 (설정 셀의 DO 스위치로 단계 선택)
src/llm_expand_ver1.ipynb    GPT-4o mini 문서 확장 (재현 때는 API를 다시 부르지 않음)
src/three_base.ipynb         EDA와 baseline 3종 (BM25, dense, fine-tuning)
src/multi_stage_ver1~5.ipynb 이전 버전 기록 (ver5 = Kaggle 0.85094 재현본)
src/tools/nbrun.py           노트북 코드 셀을 차례로 실행하고 설정을 덮어쓰는 도구 (run_all.sh가 사용)
src/archive_submission.py    Kaggle 점수를 받은 CSV 보관
run_all.sh                   전체 재현 스크립트
results/llm/                 LLM 프롬프트·출력 전체 (제출 규칙에 따라 보관)
results/experiments.md       실험 기록
report/                      파이프라인 설명, 흐름도, 시도 정리
```

Git에 올리지 않는 것: `project_release/`(과제 데이터), `results/runs/`(체크포인트, 점수), `results/cache/`(벡터 캐시), `results/*.csv`(제출 파일). 큰 파일은 아래 Google Drive에 둔다.

## 4. 환경 설정

Windows 11, Python 3.14, NVIDIA RTX 5070 Ti(16GB)에서 개발했다. 일부 학습은 AWS SageMaker(L4 24GB, Python 3.10, torch 2.10)에서 돌렸다. **torch는 CUDA 빌드를 먼저 설치해야 한다.** `requirements.txt`의 `torch==2.14.1+cu130`은 PyPI에 없어서 `pip install -r`만으로는 설치되지 않는다.

```bash
python -m venv .venv
source .venv/Scripts/activate          # Linux: source .venv/bin/activate
python -m pip install -U pip
pip install torch --index-url https://download.pytorch.org/whl/cu130
grep -v '^torch' requirements.txt > req_no_torch.txt
pip install -r req_no_torch.txt --upgrade-strategy only-if-needed
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # +cu130, True
```

## 5. 데이터 배치

과제 파일(`catalog.json`, `train_gold.json`, `test_queries.json`, `category_taxonomy.txt`)을 프로젝트 루트의 `project_release/`에 둔다. 노트북은 위로 올라가며 `project_release/catalog.json`을 찾으므로 경로를 고칠 필요가 없다(다른 위치는 환경변수 `DATA_DIR`).

## 6. 재현 방법

```bash
bash run_all.sh            # 기본: Google Drive에서 받은 체크포인트·점수를 다시 쓰고, 없는 단계만 계산
MODE=full bash run_all.sh  # 모든 모델을 처음부터 학습 (RTX 5070 Ti 기준 약 40시간, TODO 확정)
```

| 순서 | 단계 (`DO` 스위치) | 내용 | 시간 (5070 Ti) |
|---|---|---|---|
| 1 | `s1_train`, `crossfit` | bi-encoder 5개(앙상블 4개 + LTR 리뷰 특징용 1개) + crossfit 반쪽 2개 | 약 6시간 |
| 2 | `ltr` | BM25 + LTR, 후보 200 | 약 5분 |
| 3 | `ce`, `ce_members` | cross-encoder 학습, val·test 재순위 (멤버마다) | 멤버당 약 3~7시간 |
| 4 | `ce_ens` | CE 앙상블 val 비교와 β 선택 | 수 분 |
| 5 | `ranker` | MLP ranker 학습과 test 제출 CSV | 약 25분 |

- 최종 CSV: TODO `results/sub_v6_mlp-...csv` → `2022140050_final.csv`
- LLM 문서 확장은 다시 호출하지 않고 `results/llm/expansions.json`을 읽는다. 생성 과정은 `src/llm_expand_ver1.ipynb`, 보낸 프롬프트와 받은 출력은 `results/llm/prompts.jsonl`, `outputs.jsonl`에 있다.
- 재현 확인: ver6에서 기존 CE 하나로 돌린 결과가 0.85094 제출 파일과 md5까지 같았다(2026-12-17).

## 7. 외부 저장소 (Google Drive)
- TODO: 링크와 내려받을 위치(`results/runs/...`, `results/cache/...`)
- 올릴 것(예정): bi-encoder 5개와 crossfit 2개의 `best.pt`(각 약 420MB), cross-encoder 멤버들의 `best.pt`와 val/test 쌍 점수, LTR 결과(`val.npz`, `test.npz`, `model.txt`), MLP view 캐시

## 8. 재현성과 규칙
- 시드: Python, NumPy, PyTorch 모두 42 (`set_seed()`). GPU 연산은 완전히 결정적이지 않아 학습을 다시 하면 소수점 단위로 달라질 수 있다.
- 데이터: 과제에서 제공한 파일만 사용했다. test 리뷰는 라벨 없이 자기지도 학습(SSL)에만 썼다(지시사항 허용).
- 외부 LLM API: GPT-4o mini(`gpt-4o-mini-2024-07-18`)만, 총 866회(상한 1,000회). **카탈로그 메타데이터만** 보냈고 리뷰 텍스트, 요약, 리뷰에서 뽑은 단어는 보내지 않았다. 모든 입력 프롬프트와 출력은 `results/llm/`에 있다.

## 9. 사용한 사전학습 모델 (Amazon 상품 데이터로 파인튜닝되지 않음을 확인)

| 모델 | 사전학습 / 파인튜닝 데이터 | 쓰임 |
|---|---|---|
| `facebook/contriever-msmarco` | Wikipedia, CCNet 비지도 + MS MARCO | bi-encoder, 기존 cross-encoder 초기값 |
| `cross-encoder/ms-marco-electra-base` | ELECTRA-Base++(XLNet 사전학습 데이터) + MS MARCO passage 재순위 | cross-encoder 멤버 |
| `cross-encoder/ms-marco-MiniLM-L12-v2` | MiniLM(Wikipedia, BookCorpus 증류) + MS MARCO | cross-encoder 멤버 |
| `FacebookAI/roberta-base` | BookCorpus, Wikipedia, CC-News, OpenWebText, Stories (파인튜닝 없음) | cross-encoder 멤버 |

- 근거: 각 모델 카드와 논문(Contriever, ELECTRA, MiniLM, RoBERTa). `thenlper/gte-*`는 Amazon 리뷰·QA로 학습되어 쓰지 않았다.
