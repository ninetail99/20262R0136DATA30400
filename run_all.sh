#!/usr/bin/env bash
# 전체 파이프라인 재현 (초안 2026-12-17, TODO: CE 앙상블 구성과 Drive 내려받기를 확정)
#   bash run_all.sh            MODE=reuse(기본): results/에 있는 체크포인트·점수를 다시 쓰고 없는 단계만 계산
#   MODE=full bash run_all.sh  모든 모델을 처음부터 학습 (results/runs, results/cache를 비운 상태에서)
# 각 단계는 src/multi_stage_ver6.ipynb의 코드 셀을 src/tools/nbrun.py로 차례로 실행하고, 설정 셀(c02) 뒤에서 DO 스위치만 바꾼다
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
NB=src/multi_stage_ver6.ipynb
MODE=${MODE:-reuse}
OFF='DO = {k: False for k in DO}; '

run() {   # run <이름> <설정 덮어쓰기 파이썬>
  echo "=== [$(date '+%F %T')] $1"
  "$PY" src/tools/nbrun.py "$NB" --after c02 --code "$2"
}

# 0) 데이터와 LLM 확장 문서 (API를 다시 부르지 않는다)
for f in catalog.json train_gold.json test_queries.json category_taxonomy.txt; do test -f "project_release/$f"; done
test -f results/llm/expansions.json
"$PY" -c "import torch; assert torch.cuda.is_available(), 'CUDA GPU가 필요해요'; print('torch', torch.__version__)"

# 1) bi-encoder 5개 + crossfit 반쪽 2개 (best.pt가 있으면 건너뜀)
#    mix75_e3: LTR 리뷰별 cosine 특징 / 나머지 4개: 1단계 앙상블 F4 (마지막 ssl0.5는 증거 매처도 겸함)
S1='S1_RUNS = [dict(), dict(qrep="attn", epochs=6, aug=True, fields=TWKSFD), dict(qrep="attn", epochs=6, aug=True, fields=B3 + ("what", "keywords")), dict(batching="random", qrep="attn", epochs=6, aug=True, fields=TWKSFD), dict(qrep="concat", ssl=0.5, epochs=6, aug=True, fields=TWKSFD)]; '
run "1단계 bi-encoder + crossfit" "$OFF$S1"'DO["s1_train"] = True; DO["crossfit"] = True'

# 2) BM25 + LTR (val 5-fold OOF, test 예측)
run "LTR" "$OFF"'DO["ltr"] = True'

# 3) cross-encoder: 기존 contriever 멤버 (학습 + val 재순위, 그다음 test 재순위)
run "CE contriever 학습" "$OFF"'DO["ce"] = True'
run "CE contriever test 재순위" "$OFF"'DO["submit"] = True; EVIDENCE = []'
# TODO: MODE=full이면 contriever 기준 MLP view를 먼저 만들어 추가 쌍 목록(ce_extra_*) 지문을 정한 뒤 CE_EXTRA_FROM으로 넘겨야 한다

# 4) cross-encoder backbone 멤버 (TODO: 최종 CE_ENS에 들어간 멤버만)
run "CE 멤버" "$OFF"'DO["ce_members"] = True; CE_RUN = ["electra", "minilm12", "roberta"]'

# 5) CE 앙상블 β 선택 + MLP ranker 최종 CSV (TODO: CE_ENS와 RANKER 이름 확정)
ENS='CE_ENS = ["contriever", "electra", "minilm12", "roberta"]; RANKER["name"] = "v3"; RANKER["cv"] = False; '
run "CE 앙상블" "$OFF$ENS"'DO["ce_ens"] = True'
run "MLP ranker" "$OFF$ENS"'DO["ranker"] = True'

echo "끝: results/sub_v6_mlp-v3-ens-*.csv 를 2022140050_final.csv 로 제출 (TODO 확정)"
