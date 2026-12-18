#!/usr/bin/env bash
# 최종 파이프라인 재현 (Kaggle public Recall@10 0.86010)
#   bash run_all.sh            MODE=fast(기본): Google Drive의 repro_final.tar를 프로젝트 루트에서 푼 뒤 실행.
#                              저장된 cross-encoder 점수와 캐시로 최종 단계(CE 앙상블 β 선택 + MLP ranker)만 돌려 제출 CSV를 다시 만든다 (약 3분)
#   MODE=full bash run_all.sh  모든 모델을 처음부터 학습한다 (results/runs, results/cache가 빈 상태, RTX 5070 Ti 기준 약 40시간)
# 각 단계는 src/multi_stage_ver6.ipynb의 코드 셀을 src/tools/nbrun.py로 차례로 실행하고, 설정 셀(c02) 뒤에서 DO 스위치만 바꾼다
# 노트북 c02의 기본값이 최종 단계 설정이므로, 노트북을 그대로 Run All 해도 MODE=fast와 같다
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
NB=src/multi_stage_ver6.ipynb
MODE=${MODE:-fast}
OFF='DO = {k: False for k in DO}; '
FINAL="results/sub_v6_mlp-v3-all4-s5-ens-lin+h32+h64-64-e20_ceens-contriever+electra+minilm12+roberta.csv"
OUT=results/2022140050_final.csv
EXPECT_MD5=c1934e2c71d7ca3eede9bd81fde5a76a          # Kaggle에 낸 최종 CSV의 md5

run() {   # run <이름> <설정 덮어쓰기 파이썬, 빈 문자열이면 노트북 기본값 그대로>
  echo "=== [$(date '+%F %T')] $1"
  "$PY" src/tools/nbrun.py "$NB" --after c02 --code "$2"
}

# 0) 입력 확인: 과제 데이터와 LLM 확장 문서 (API를 다시 부르지 않는다)
for f in catalog.json train_gold.json test_queries.json category_taxonomy.txt; do
  test -f "project_release/$f" || { echo "project_release/$f 가 없어요 (README 5절)"; exit 1; }
done
test -f results/llm/expansions.json || { echo "results/llm/expansions.json 이 없어요: README 7절의 Drive 묶음을 먼저 푸세요"; exit 1; }
"$PY" -c "import torch; print('torch', torch.__version__, '| CUDA', torch.cuda.is_available())"

if [ "$MODE" = full ]; then
  "$PY" -c "import torch; assert torch.cuda.is_available(), 'MODE=full은 CUDA GPU가 필요해요'"

  # 1) bi-encoder 5개 + crossfit 반쪽 2개 (best.pt가 있으면 건너뜀)
  #    mix75_e3: LTR 리뷰별 cosine 특징 / 나머지 4개: 1단계 앙상블 F4 (마지막 ssl0.5는 증거 매처도 겸함)
  S1='S1_RUNS = [dict(), dict(qrep="attn", epochs=6, aug=True, fields=TWKSFD), dict(qrep="attn", epochs=6, aug=True, fields=B3 + ("what", "keywords")), dict(batching="random", qrep="attn", epochs=6, aug=True, fields=TWKSFD), dict(qrep="concat", ssl=0.5, epochs=6, aug=True, fields=TWKSFD)]; '
  run "1단계 bi-encoder + crossfit" "$OFF$S1"'DO["s1_train"] = True; DO["crossfit"] = True'

  # 2) BM25 + LTR (val 5-fold OOF, test 예측)
  run "LTR" "$OFF"'DO["ltr"] = True'

  # 3) cross-encoder contriever 멤버 (학습 + val 재순위, 그다음 test 재순위)
  run "CE contriever 학습" "$OFF"'DO["ce"] = True'
  run "CE contriever test 재순위" "$OFF"'DO["submit"] = True; EVIDENCE = []'

  # 4) cross-encoder backbone 멤버 3개 (학습 + val·test 재순위). MLP용 추가 쌍은 5)에서 필요할 때 채점한다
  run "CE 멤버" "$OFF"'DO["ce_members"] = True; CE_RUN = ["electra", "minilm12", "roberta"]'
fi

# 5) 최종: 노트북 기본 설정 = ⑦ CE 앙상블 4개 β 선택 + ⑤ MLP ranker (분할 5개, 선형+32+64-64 앙상블)
run "최종 (CE 앙상블 + MLP ranker)" ""
cp "$FINAL" "$OUT"
GOT=$("$PY" -c "import hashlib,sys; print(hashlib.md5(open(sys.argv[1],'rb').read()).hexdigest())" "$OUT")
echo "끝: $OUT  md5 $GOT"
if [ "$GOT" = "$EXPECT_MD5" ]; then echo "제출 파일과 같아요"; else echo "제출 파일($EXPECT_MD5)과 달라요 (MODE=full이면 GPU 비결정성 때문에 다를 수 있어요)"; fi
