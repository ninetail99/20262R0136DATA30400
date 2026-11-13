# DATA304 2026 Fall 최종 프로젝트: Which Product Are These Reviews About?

같은 상품에 대한 리뷰 5개가 주어지면, 카탈로그 50,000개 상품 중 해당 상품일 가능성이 높은 순서로 서로 다른 product ID 10개를 반환한다. 평가 지표는 Recall@10이다.

> 이 README는 초안이다. 현재는 비교용 baseline 3종(BM25, dense, fine-tuning)만 구현되어 있고, 최종 모델이 정해지면 재현 방법을 갱신한다. `TODO` 표시는 아직 채우지 못한 항목이다.

## 1. 현재 구현 (baseline 3종)

| 방법 | 설명 | 로컬 검증 Recall@10 | Kaggle Recall@10 |
|---|---|---|---|
| BM25 | sparse 행렬로 구현한 Okapi BM25 (k1=1.5, b=0.75) | 0.3795 | 0.4086 |
| Dense (학습 없음) | `facebook/contriever-msmarco`, mean pooling, cosine | 0.3790 | 0.40819 |
| Fine-tuning (MNRL) | 위 모델을 (리뷰 5개, 정답 상품) 쌍으로 contrastive 학습 | 0.6375 | 0.63702 |

- query: 리뷰 5개를 순서대로 이어 붙인다. 문서: `title + store + features + description`.
- 검증: `train_gold.json`을 시드 42로 18,000/2,000으로 나눠 측정하고, 후보는 카탈로그 50,000개 전체를 쓴다.
- ablation(문서 구성, query 구성 등)을 포함한 모든 실험은 `results/experiments.md`에 기록한다.

## 2. 폴더 구조

```
src/three_base.ipynb      EDA, BM25, dense, fine-tuning, 제출 CSV 생성 (전체 파이프라인)
results/experiments.md    실험 기록 (방법, 설정, 로컬/Kaggle 점수)
results/figures/          EDA와 학습 곡선 그림
results/ft_history.json   fine-tuning 학습 loss와 epoch별 검증 점수
requirements.txt          패키지 버전 (pip freeze)
```

Git에 올리지 않는 것: `project_release/`(과제 데이터), `context/`, `spec/`, `.venv/`, `results/models/`(체크포인트), `results/cache/`(토큰화·임베딩 캐시), `results/*.csv`(제출 파일).

## 3. 환경 설정

Windows, Python 3.14, NVIDIA RTX 5070 Ti(16GB)에서 개발했다. **torch는 CUDA 빌드를 먼저 설치해야 한다.** `requirements.txt`의 `torch==...+cu130`은 PyPI에 없어서 `pip install -r`만으로는 설치되지 않는다.

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -U pip
pip install torch --index-url https://download.pytorch.org/whl/cu130
# torch 줄을 제외한 나머지 패키지 설치 (torch가 CPU 빌드로 덮어써지지 않게 only-if-needed 사용)
Get-Content requirements.txt | Where-Object { $_ -notmatch '^torch' } | Set-Content req_no_torch.txt
pip install -r req_no_torch.txt --upgrade-strategy only-if-needed
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # +cu130, True 확인
```

노트북 첫 셀에도 `%pip install`이 들어 있어서, 환경이 없어도 노트북만 실행하면 필요한 패키지가 설치된다(단 GPU용 torch는 위처럼 먼저 설치).

## 4. 데이터 배치

과제에서 제공한 파일(`catalog.json`, `train_gold.json`, `test_queries.json`, `category_taxonomy.txt`)을 프로젝트 루트의 `project_release/` 폴더에 둔다. 다른 위치에 두면 환경변수 `DATA_DIR`로 지정한다. 노트북이 프로젝트 루트를 자동으로 찾으므로 경로를 고칠 필요는 없다.

## 5. 실행 방법

```powershell
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 src/three_base.ipynb
```

또는 VS Code에서 `src/three_base.ipynb`를 열고 위에서 아래로 순서대로 실행한다. 대략적인 소요 시간(RTX 5070 Ti 기준): 토큰화 약 1분, BM25 수 분, dense 문서 인코딩 수 분, fine-tuning 3 epoch 약 20분(epoch당 약 6.5분).

- 빠른 점검: 노트북의 `DEBUG_N = 200`으로 두면 검증 query를 200개만 쓴다.
- fine-tuning 체크포인트가 `results/models/`에 있으면 다시 학습하지 않는다. 처음부터 학습하려면 `RETRAIN = True`로 두거나 해당 파일을 삭제한다.

### 출력 파일
- `results/sub_bm25.csv`, `results/sub_dense.csv`, `results/sub_ft.csv`: Kaggle 형식(`query_id,item_id_1..item_id_10`)의 test 예측
- Kaggle에 제출할 때는 파일 이름을 `<studentID>_final.csv`로 바꾼다.
- `results/experiments.md`: 실험 기록이 자동으로 갱신된다(같은 방법·설정은 덮어씀).

## 6. 재현성
- Python, NumPy, PyTorch 시드를 모두 42로 고정한다 (`random.seed`, `np.random.seed`, `torch.manual_seed`, `torch.cuda.manual_seed_all`). 노트북 `set_seed()` 참고.
- GPU 연산은 완전히 결정적이지 않아서 fine-tuning 결과가 소수점 단위로 달라질 수 있다.

## 7. 사용한 모델과 데이터
- 사전학습 모델: `facebook/contriever-msmarco` (BERT 기반). 논문상 Wikipedia와 CCNet으로 비지도 학습한 뒤 MS MARCO로 파인튜닝되었고, Amazon 상품 데이터로 파인튜닝되었다는 근거는 찾지 못했다. 모델 카드에는 학습 데이터가 적혀 있지 않아 논문과 모델 이름으로 판단했다.
- 데이터: 과제에서 제공한 파일만 사용했다. 외부 데이터 수집은 없다.
- 외부 LLM API: 사용하지 않았다.

## 8. 외부 저장소
- fine-tuning 체크포인트(`ft_contriever_B3.pt`): TODO (Google Drive 링크를 여기에 적는다)

## 9. TODO
- 최종 모델 선정 후 전체 파이프라인을 `.sh` 하나로 실행하도록 정리
- 체크포인트 외부 링크 추가 (Kaggle 점수는 기입 완료)
