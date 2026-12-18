# DATA304 2026 Fall 최종 프로젝트: Which Product Are These Reviews About?

같은 상품의 리뷰 5개가 주어지면, 카탈로그 50,000개 상품 중 해당 상품일 가능성이 높은 순서로 서로 다른 상품 ID 10개를 반환하는 Search task다. 평가 지표는 Recall@10이다.

**최종 제출: Kaggle public Recall@10 0.86010**

## 1. 최종 방법 요약

리뷰 5개 → 후보 생성 → 학습형 재순위 → 상위 10개.

| 단계 | 방법 | 학습 데이터 |
|---|---|---|
| 상품 문서 | 카탈로그 필드 + GPT-4o mini가 **메타데이터만 보고** 만든 설명 1문장과 키워드. 필드 순서 title → what → keywords → store → features → description | – |
| 1단계 후보 생성 | bi-encoder 4개(`facebook/contriever-msmarco`에서 대조 학습, 리뷰별 인코딩 + attention pooling) cosine 평균 + 0.1·BM25 → 상위 200개 | train 18,000 |
| 2단계 LTR | LightGBM LambdaMART, 특징 27개 → 상위 50개 | val 2,000 (5-fold) |
| 3단계 cross-encoder 앙상블 | (리뷰 1개, 상품 문서) 쌍 점수 → log-mean-exp. backbone 4개(contriever, ELECTRA, MiniLM-L12, RoBERTa)의 점수를 query 안에서 표준화해 평균 → z(CE) + β·z(LTR) | train 18,000 (crossfit negative) |
| train 리뷰 증거 | test query와 비슷한 train 리뷰 묶음(SSL 학습한 bi-encoder 유사도 + 작성 시각·helpful 거리)의 상품을 후보에 추가 | 학습 없음 |
| 4단계 MLP ranker | 후보(CE 50 + 증거 10)마다 특징 51개 → listwise MLP(선형, 32, 64-64) 3개의 점수를 후보 목록 안 z-score로 평균 → 상위 10 | val 2,000으로 만든 겹침 흉내 분할 5개 |

- test 정답의 일부가 train 정답 상품과 겹치는 것으로 추정했다. 그래서 같은 상품의 train 리뷰를 증거로 쓰고, val 리뷰를 3개(query)와 2개(가짜 train 묶음)로 나눠 이 상황을 흉내 낸 데이터로 MLP를 학습한다.

## 2. 결과 (Kaggle public Recall@10)

| 방법 | 로컬 val R@10 | Kaggle |
|---|---|---|
| BM25 (Okapi, k1=1.5, b=0.75) | 0.3795 | 0.4086 |
| Dense retrieval (contriever-msmarco, 학습 없음) | 0.3790 | 0.40819 |
| Fine-tuning with learning-to-rank (bi-encoder MNRL, 3 epoch) | 0.6375 | 0.63702 |
| 1단계 앙상블 + BM25 + LTR | 0.7305 | – |
| + cross-encoder (contriever) | 0.743 | 0.76432 |
| + train 리뷰 증거 (매처 v3, 자리 보호) | – | 0.81820 |
| + MLP ranker (분할 3개, 크기 앙상블) | 0.734 | 0.85094 |
| + cross-encoder backbone 앙상블 4개 (MLP 분할 3개, h32) | 0.751 | 0.85980 |
| **+ MLP 학습 분할 5개 (최종)** | **0.753** | **0.86010** |

- 로컬 val은 `train_gold.json`을 시드 42로 섞은 앞 2,000개이고, 후보는 카탈로그 50,000개 전체다.
- 증거와 MLP의 이득은 test 정답이 train 상품과 겹칠 때 생기는데, val 정답은 train 상품이 아니라서 val R@10으로는 잘 드러나지 않는다(MLP 행의 val 값은 겹침 없는 val 5-fold OOF).

## 3. 저장소 구성

```
src/multi_stage_ver6.ipynb   최종 파이프라인 (설정 셀 c02의 DO 스위치로 단계 선택, 기본값 = 최종 CSV 재현)
src/llm_expand_ver1.ipynb    GPT-4o mini 문서 확장 (재현 때는 API를 다시 부르지 않고 저장된 결과를 읽음)
results/llm/expansions.json  GPT-4o mini 문서 확장 결과 (상품 5만 개의 설명 1문장과 키워드, 14MB). 두 스크립트가 읽는다
src/tools/nbrun.py           노트북 코드 셀을 차례로 실행하고 설정을 덮어쓰는 도구 (두 스크립트가 사용)
setup.sh                     환경 설정: 프로젝트 안 .venv에 torch CUDA 빌드와 패키지 설치
reproduce.sh                 빠른 재현: Drive의 학습 결과로 Kaggle 제출 CSV를 다시 만들고 md5 확인 (약 3분)
train_all.sh                 전체 과정: 모든 모델 학습 -> 추론 -> 제출 CSV (약 40시간)
requirements.txt             패키지 버전 (pip freeze)
```

Git에 올리지 않은 것: `project_release/`(과제 데이터), `results/`(체크포인트, 점수, 캐시, LLM 프롬프트·출력 기록, 제출 파일. 단 `results/llm/expansions.json`은 저장소에 있다). 재현에 필요한 결과물은 아래 Google Drive에 있다.

## 4. 환경 설정

| | 로컬 (주 환경) | AWS SageMaker (일부 학습) |
|---|---|---|
| GPU | NVIDIA RTX 5070 Ti 16GB | NVIDIA L4 24GB |
| OS / Python | Windows 11 / 3.14.6 | Amazon Linux / 3.10 (conda pytorch) |
| torch | 2.14.1+cu130 | 2.10.0+cu128 |
| 주요 패키지 | transformers 5.22.2, sentence-transformers 6.3.0, lightgbm 4.7.0, scikit-learn 1.9.1, nltk 3.10.4 | 같은 노트북을 그대로 실행 |

위 표는 이 프로젝트를 학습·추론한 환경이다. 재현할 때는 아래 `setup.sh`가 프로젝트 안에 가상환경을 만들어 같은 버전을 설치한다.

```bash
bash setup.sh                     # 프로젝트 안에 .venv를 만들고 torch 2.14.1 CUDA 13.0 빌드 -> requirements.txt 순서로 설치
TORCH_CUDA=cu128 bash setup.sh    # NVIDIA 드라이버가 CUDA 13을 지원하지 않으면(약 580 미만) 다른 CUDA 빌드
PYTHON=python3.14 bash setup.sh   # 가상환경을 만들 파이썬 지정 (개발·확인 환경 Python 3.14.6)
```

- `reproduce.sh`와 `train_all.sh`는 `.venv`가 없으면 `setup.sh`를 먼저 자동으로 실행하고, 있으면 설치 없이 그 `.venv`를 쓴다. 그래서 따로 실행하지 않아도 된다. 다른 파이썬을 쓰려면 `PY=<파이썬 경로> bash reproduce.sh`
- torch를 먼저 따로 설치하는 이유: `requirements.txt`의 `torch==2.14.1+cu130`은 PyPI에 없고 PyTorch 저장소(`https://download.pytorch.org/whl/cu130`)에만 있다.
- 처음 실행할 때 Hugging Face 모델(토크나이저 등)과 NLTK 데이터(`punkt`, `stopwords`)를 자동으로 내려받으므로 인터넷 연결이 필요하다.

## 5. 데이터 배치

과제 데이터(`catalog.json`, `train_gold.json`, `test_queries.json`, `category_taxonomy.txt`)는 강의에서 제공된 파일이다. 받은 파일 그대로 프로젝트 루트의 `project_release/`에 둔다. 편의를 위해 7절 [Google Drive](https://drive.google.com/drive/folders/1aLvtoYNZ3nBciu0cYY5x0DPKPyepyqNI?usp=sharing)에도 `project_release.tar.gz`로 올려 두었다(저장소 루트에서 `tar -xzf project_release.tar.gz`를 통해 다른 스크립트 실행 이전에 배치 필요).

```
<프로젝트 루트>/
  project_release/catalog.json, train_gold.json, test_queries.json, category_taxonomy.txt
  results/        (Drive 묶음을 풀면 생기고, 실행 결과도 여기에 쓴다)
  src/ ...
```

- 경로는 자동으로 찾는다: 노트북(또는 스크립트)을 실행한 폴더에서 시작해 상위 폴더로 올라가며 `project_release/catalog.json`이 있는 폴더를 찾고, 그 폴더를 프로젝트 루트로 삼는다. 결과는 그 아래 `results/`에 쓴다. 그래서 노트북 안의 경로를 고칠 필요가 없다.
- 데이터를 다른 곳에 두려면 환경변수 `DATA_DIR`에 데이터 폴더를 지정한다. 이때 결과는 실행한 폴더 아래 `results/`에 쓴다.

## 6. 재현 방법

두 가지 스크립트가 있다. Kaggle 제출용 csv를 재현하려면 A(reproduce.sh), 학습부터 전부 다시 돌리려면 B(train_all.sh)를 사용한다.

**실행 위치**: 저장소를 clone한 폴더(이 README가 있는 루트)에서 터미널을 열고 `bash reproduce.sh`처럼 실행한다.
- 스크립트는 시작할 때 자기 폴더로 이동하므로 다른 폴더에서 `bash <저장소 경로>/reproduce.sh`로 실행해도 된다. 단 Drive 묶음(tar)은 반드시 저장소 루트에서 푼다.
- Linux, macOS: 기본 터미널. Windows: **Git Bash**(PowerShell과 cmd에는 `bash`가 없다). WSL에서 실행하면 Windows와 다른 리눅스 환경이므로 그 안에서 `setup.sh`부터 새로 설치된다.

### A. 빠른 재현: `bash reproduce.sh` (최종 단계 약 3~5분 + 처음 한 번 환경 설치, 제출 CSV와 md5 일치 확인)
0. 환경: 따로 하지 않아도 된다. 3번에서 `.venv`가 없으면 `setup.sh`가 자동으로 먼저 실행된다(처음 한 번, 10~30분). 미리 설치하거나 torch CUDA 빌드를 바꾸려면 먼저 `bash setup.sh`(4절).
1. 5절의 과제 데이터를 `project_release/`에 둔다.
2. 7절의 [Google Drive](https://drive.google.com/drive/folders/1aLvtoYNZ3nBciu0cYY5x0DPKPyepyqNI?usp=sharing)에서 `repro_final.tar`를 받아 **프로젝트 루트에서** `tar -xf repro_final.tar`로 푼다. `results/` 아래에 학습된 cross-encoder 4개, 그 쌍 점수, LTR 결과, MLP 후보·특징 캐시, LLM 확장 문서가 생긴다.
   - 반드시 tar로 푼다. 캐시 파일 이름에 체크포인트의 수정 시각이 들어 있어서 수정 시각이 바뀌면 캐시를 못 찾는다. `reproduce.sh`가 묶음 목록(`results/repro_manifest.json`)과 크기·수정 시각을 먼저 확인한다.
3. `bash reproduce.sh` (Windows는 Git Bash)
   - 하는 일: 저장된 쌍 점수로 cross-encoder 앙상블의 β를 val에서 고르고 → MLP ranker를 학습(CPU) → MLP로 test 추론 → `results/2022140050_final.csv`
   - 다시 계산하는 것과 저장된 값을 쓰는 것 (추론 시간의 대부분인 cross-encoder 채점은 저장된 점수를 쓴다):

     | 단계 | `reproduce.sh` | 처음부터 할 때 시간 (5070 Ti) |
     |---|---|---|
     | 1단계 bi-encoder 인코딩 (리뷰, 상품 5만 개) | 저장된 결과 사용 | 모델당 수 분~수십 분 |
     | BM25 + LTR 순위 | 저장된 결과 사용 (`test.npz`) | 약 5분 |
     | cross-encoder 채점 (test 19,858 query × 후보 50 × 리뷰 5 ≈ 쌍 500만 개, 멤버 4개) | 저장된 쌍 점수 사용 (`test_ce_pairs_*.npy`) | 멤버당 2~5시간 |
     | cross-encoder 앙상블: 멤버 점수 표준화·평균, val에서 β 선택 | **다시 계산** | 수 초 |
     | MLP 후보·특징 51개 만들기 | 저장된 캐시 사용 | 수십 분 |
     | MLP ranker 학습 (크기 3개 × 시드 5개, CPU) | **다시 학습** | 약 2분 |
     | MLP test 추론 → 상위 10개 → CSV | **다시 계산** | 수 초 |

   - 그래서 이 경로가 보장하는 것은 "Drive의 학습 결과에서 제출 CSV가 정확히 나온다"는 것이다. 체크포인트로 cross-encoder 채점부터 다시 하려면 B의 해당 단계를 실행한다(멤버당 수 시간, GPU 비결정성으로 소수점 단위 차이 가능).
   - 노트북 `src/multi_stage_ver6.ipynb`를 기본 설정 그대로 Run All 해도 같다(설정 셀 `DO`의 기본값이 이 단계만 켜 둔다).
4. 결과 CSV의 md5가 Kaggle에 낸 파일과 같은지 스크립트가 확인한다: `c1934e2c71d7ca3eede9bd81fde5a76a`
   - 스크립트는 이 값(`reproduce.sh`의 `EXPECT_MD5`)과 비교한다. Kaggle에 낸 파일 자체는 Drive의 `2022140050_final.csv`에 있으므로 직접 비교할 수도 있다: `md5sum results/2022140050_final.csv <받은 2022140050_final.csv>` 또는 `cmp` 두 파일
   - 확인한 환경: 저장소를 새로 clone한 폴더에서 위 순서대로 실행(2026-12-18, 로컬 5070 Ti, Python 3.14.6).

### B. 전체 과정: `bash train_all.sh` (RTX 5070 Ti 기준 약 40시간)
저장소를 clone하고 5절의 과제 데이터만 두면 된다(LLM 문서 확장 결과 `results/llm/expansions.json`은 저장소에 들어 있다). 그 밖의 `results/`는 비어 있는 상태에서 시작한다. CUDA GPU가 필요하다. 환경은 A와 같다(`.venv`가 없으면 `setup.sh`가 자동으로 먼저 실행된다).

| 순서 | 단계 (`DO` 스위치) | 내용 | 시간 (5070 Ti, 어림) |
|---|---|---|---|
| 1 | `s1_train`, `crossfit` | bi-encoder 5개(1단계 앙상블 4개 + LTR 리뷰 특징용 1개) + crossfit 반쪽 모델 2개 | 약 6시간 |
| 2 | `ltr` | BM25 + LTR, 후보 200 | 약 5분 |
| 3 | `ce`, `submit` | cross-encoder contriever 학습(2 epoch), val·test 재순위 | 약 9시간 |
| 4 | `ce_members` | cross-encoder ELECTRA, MiniLM-L12, RoBERTa (각 1 epoch, val·test 재순위) | 약 20시간 |
| 5 | `ce_ens`, `ranker` | CE 앙상블 β 선택 + MLP ranker 학습과 최종 CSV | 약 1시간 |

- GPU 연산은 완전히 결정적이지 않아서 다시 학습하면 점수가 소수점 단위로 달라질 수 있다. 제출 CSV를 그대로 확인하려면 A를 쓴다.
- 실제 학습에서는 이 스크립트를 처음부터 끝까지 한 번에 돌리지 않았다. 로컬과 AWS에서 병렬로 작업하느라 각 단계를 같은 노트북 코드로 따로 실행해 최종 모델을 만들었다(학습 장소는 아래 표).
- LLM 문서 확장은 다시 호출하지 않고, 저장소에 있는 `results/llm/expansions.json`을 읽는다. 생성 과정은 `src/llm_expand_ver1.ipynb`에 있다.
- 최종 CSV 파일 이름은 A와 같다(아래 "출력 파일"). 이 스크립트는 중간 단계(LTR, cross-encoder contriever)의 비교용 CSV도 `results/`에 몇 개 더 쓴다.

### 출력 파일 (A, B 공통)

`results/`에 CSV가 여러 개 생긴다. **Kaggle 최종 제출 파일은 `results/2022140050_final.csv`** 하나이고, 나머지는 같은 실행이 함께 쓰는 비교용이다.

| 파일 (`results/` 아래) | 내용 | Kaggle |
|---|---|---|
| **`2022140050_final.csv`** | **최종 제출 파일.** 스크립트가 아래 앙상블 CSV를 이 이름으로 복사하고 md5를 확인한다 | **0.86010** |
| `sub_v6_mlp-v3-all4-s5-ens-lin+h32+h64-64-e20_ceens-contriever+electra+minilm12+roberta.csv` | 노트북이 쓰는 원본 이름 (MLP 선형+32+64-64 앙상블). 위 파일과 내용이 같다 | 0.86010 |
| `sub_v6_mlp-v3-all4-s5-h32-e20_ceens-contriever+electra+minilm12+roberta.csv` | 비교용: MLP 은닉층 32 하나만 | 0.85960 |
| `sub_v6_ltr_..._ceens-contriever+electra+minilm12+roberta.csv` | 비교용: MLP 앞 단계(LTR + cross-encoder 앙상블 융합 순서) | – |

- 노트북을 Run All로 직접 돌리면 복사 단계가 없으므로 `sub_v6_mlp-v3-all4-s5-ens-...csv`가 최종 파일이다.

### 최종 모델을 학습한 곳

| 모델 | 학습 장소 |
|---|---|
| bi-encoder `mix75_e6_aug_twksfd_attn`, `mix75_e6_aug_tsfdwk_attn`, `mix75_e3` | 로컬 5070 Ti |
| bi-encoder `rand_e6_aug_twksfd_attn`, `mix75_e6_aug_twksfd_ssl0.5`, crossfit `..._cfA`, `..._cfB` | AWS L4 |
| cross-encoder contriever, ELECTRA, MiniLM-L12 | 로컬 5070 Ti |
| cross-encoder RoBERTa | AWS L4 |
| LTR, MLP ranker | 로컬 CPU |

## 7. 외부 저장소 (Google Drive)
- 링크: https://drive.google.com/drive/folders/1aLvtoYNZ3nBciu0cYY5x0DPKPyepyqNI?usp=sharing
- 필요한 파일을 받아 저장소 루트에 두고 그 자리에서 푼다: `tar -xf repro_final.tar`, `tar -xf models_stage1.tar`, `tar -xzf llm_logs.tar.gz`, `tar -xzf project_release.tar.gz`. 각각 `results/`, `project_release/` 아래 제자리에 들어간다.

| 파일 | 크기 | 내용 | 쓰는 곳 |
|---|---|---|---|
| `repro_final.tar` | 2.0 GB | 최종 단계가 읽는 파일 31개: cross-encoder 4개의 `best.pt`·`history.json`·val/test 쌍 점수, LTR 결과(`val.npz`, `test.npz`), MLP 후보·특징 캐시, `results/llm/expansions.json`, 목록 `results/repro_manifest.json`(크기·수정 시각·md5) | `reproduce.sh` |
| `models_stage1.tar` | 2.9 GB | 1단계 bi-encoder 5개와 crossfit 반쪽 모델 2개의 `best.pt`·`history.json`·`log.txt` | 학습된 모델 공개용 (`reproduce.sh`에는 필요 없음) |
| `2022140050_final.csv` | 1.5 MB | Kaggle에 낸 최종 제출 파일 (public Recall@10 0.86010, md5 `c1934e2c71d7ca3eede9bd81fde5a76a`) | `reproduce.sh` 결과와 직접 비교 |
| `project_release.tar.gz` | 60 MB | 과제 데이터 4개(수업 Kaggle 대회 공개 데이터, 편의용 사본) | 5절 |
| `llm_logs.tar.gz` | 33 MB | GPT-4o mini에 보낸 프롬프트와 받은 출력 전체(`prompts.jsonl`, `outputs.jsonl`), 호출 기록(`log.txt`, `meta.json`), 확장 결과(`expansions.json`) | 규칙 확인, `train_all.sh` |

## 8. 재현성과 규칙
- 시드: Python, NumPy, PyTorch 모두 42 (`random.seed`, `np.random.seed`, `torch.manual_seed`, `torch.cuda.manual_seed_all`). MLP ranker는 CPU에서 시드 5개(42~46)의 점수를 평균한다.
- 데이터: 과제에서 제공한 파일만 사용했다. test 리뷰는 라벨 없이 자기지도 학습(SSL)에만 썼다(지시사항 허용).
- 외부 LLM API: GPT-4o mini(`gpt-4o-mini-2024-07-18`)만, 총 866회(상한 1,000회). **카탈로그 메타데이터만** 보냈고 리뷰 텍스트, 요약, 리뷰에서 뽑은 단어는 보내지 않았다. 모든 입력 프롬프트와 출력은 Drive의 `llm_logs.tar.gz`에 있다.

## 9. 사용한 사전학습 모델 (Amazon 상품 데이터로 파인튜닝되지 않음을 확인)

| 모델 | 사전학습 / 파인튜닝 데이터 | 쓰임 |
|---|---|---|
| `facebook/contriever-msmarco` | Wikipedia, CCNet 비지도 + MS MARCO | bi-encoder, cross-encoder 초기값 |
| `cross-encoder/ms-marco-electra-base` | ELECTRA-Base++(XLNet 사전학습 데이터) + MS MARCO passage 재순위 | cross-encoder 멤버 |
| `cross-encoder/ms-marco-MiniLM-L12-v2` | MiniLM(Wikipedia, BookCorpus 증류) + MS MARCO | cross-encoder 멤버 |
| `FacebookAI/roberta-base` | BookCorpus, Wikipedia, CC-News, OpenWebText, Stories (파인튜닝 없음) | cross-encoder 멤버 |

- 근거: 각 모델 카드와 논문(Contriever, ELECTRA, MiniLM, RoBERTa). `thenlper/gte-*`는 Amazon 리뷰·QA로 학습되어 쓰지 않았다.
