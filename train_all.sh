#!/usr/bin/env bash
# 전체 과정: 처음부터 모든 모델을 학습하고 -> 추론 -> 제출 CSV를 만든다 (RTX 5070 Ti 16GB 기준 약 40시간)
# 준비: README 5절의 과제 데이터를 project_release/에 둔다. LLM 문서 확장 결과 results/llm/expansions.json은 저장소에 들어 있다 (API는 다시 부르지 않는다)
#       results/runs, results/cache는 비어 있어야 한다 (이미 있는 결과는 단계에 따라 건너뛰거나 다시 쓴다)
# 각 단계는 src/multi_stage_ver6.ipynb의 코드 셀을 src/tools/nbrun.py로 차례로 실행하고, 설정 셀(c02) 뒤에서 DO 스위치만 바꾼다
# GPU 연산이 완전히 결정적이지 않아서 결과가 제출 CSV와 소수점 단위로 다를 수 있다. 제출 CSV를 그대로 확인하려면 reproduce.sh
set -euo pipefail
cd "$(dirname "$0")"
# 파이썬: PY를 주지 않으면 프로젝트 가상환경 .venv를 쓴다 (없으면 setup.sh로 먼저 만든다)
if [ -z "${PY:-}" ]; then
  if [ ! -x .venv/bin/python ] && [ ! -x .venv/Scripts/python.exe ]; then
    echo "=== 가상환경 .venv가 없어서 setup.sh로 먼저 설치해요"; bash setup.sh
  fi
  PY=.venv/bin/python; [ -x .venv/Scripts/python.exe ] && PY=.venv/Scripts/python.exe
fi
NB=src/multi_stage_ver6.ipynb
OFF='DO = {k: False for k in DO}; '
FINAL="results/sub_v6_mlp-v3-all4-s5-ens-lin+h32+h64-64-e20_ceens-contriever+electra+minilm12+roberta.csv"
OUT=results/2022140050_final.csv

run() {   # run <이름> <설정 덮어쓰기 파이썬, 빈 문자열이면 노트북 기본값 그대로>
  echo "=== [$(date '+%F %T')] $1"
  "$PY" src/tools/nbrun.py "$NB" --after c02 --code "$2"
}

for f in catalog.json train_gold.json test_queries.json category_taxonomy.txt; do
  test -f "project_release/$f" || { echo "project_release/$f 가 없어요: 과제 데이터를 project_release/에 두세요 (README 5절, Google Drive https://drive.google.com/drive/folders/1aLvtoYNZ3nBciu0cYY5x0DPKPyepyqNI?usp=sharing 의 project_release.tar.gz)"; exit 1; }
done
test -f results/llm/expansions.json || { echo "results/llm/expansions.json 이 없어요: 저장소에 들어 있는 파일이에요 (git clone을 확인하거나 Google Drive https://drive.google.com/drive/folders/1aLvtoYNZ3nBciu0cYY5x0DPKPyepyqNI?usp=sharing 의 llm_logs.tar.gz를 tar -xzf로 푸세요)"; exit 1; }
"$PY" -c "import torch; assert torch.cuda.is_available(), 'CUDA GPU가 필요해요'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"

# 1) bi-encoder 5개 + crossfit 반쪽 모델 2개 (약 6시간)
#    mix75_e3: LTR의 리뷰별 cosine 특징 / 나머지 4개: 1단계 앙상블 (마지막 ssl0.5는 train 리뷰 증거 매처도 겸함)
S1='S1_RUNS = [dict(), dict(qrep="attn", epochs=6, aug=True, fields=TWKSFD), dict(qrep="attn", epochs=6, aug=True, fields=B3 + ("what", "keywords")), dict(batching="random", qrep="attn", epochs=6, aug=True, fields=TWKSFD), dict(qrep="concat", ssl=0.5, epochs=6, aug=True, fields=TWKSFD)]; '
run "1단계 bi-encoder + crossfit" "$OFF$S1"'DO["s1_train"] = True; DO["crossfit"] = True'

# 2) BM25 + LTR (val 5-fold OOF, test 예측, 약 5분)
run "LTR" "$OFF"'DO["ltr"] = True'

# 3) cross-encoder contriever (학습 2 epoch + val 재순위, 그다음 test 재순위, 약 9시간)
run "CE contriever 학습" "$OFF"'DO["ce"] = True'
run "CE contriever test 재순위" "$OFF"'DO["submit"] = True; EVIDENCE = []'

# 4) cross-encoder ELECTRA, MiniLM-L12, RoBERTa (각 1 epoch, 학습 + val·test 재순위, 약 20시간). MLP용 추가 쌍은 5)에서 필요할 때 채점한다
run "CE 멤버" "$OFF"'DO["ce_members"] = True; CE_RUN = ["electra", "minilm12", "roberta"]'

# 5) 최종: 노트북 기본 설정 = CE 앙상블 4개 β 선택 + MLP ranker (분할 5개, 선형+32+64-64 앙상블) -> 제출 CSV (약 1시간)
run "최종 (CE 앙상블 + MLP ranker)" ""
cp "$FINAL" "$OUT"
echo "끝: $OUT"
