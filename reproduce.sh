#!/usr/bin/env bash
# 빠른 재현: Kaggle 제출 CSV(public Recall@10 0.86010)를 Google Drive의 학습 결과로 다시 만든다 (약 3분)
# 준비: README 5절의 과제 데이터를 project_release/에, README 7절의 repro_final.tar를 프로젝트 루트에서 `tar -xf repro_final.tar`로 푼다
#       Google Drive: https://drive.google.com/drive/folders/1aLvtoYNZ3nBciu0cYY5x0DPKPyepyqNI?usp=sharing
# 하는 일: 저장된 cross-encoder 4개의 쌍 점수로 CE 앙상블 β를 고르고 -> MLP ranker를 학습(CPU) -> test 추론 -> 제출 CSV와 md5 비교
# 노트북 src/multi_stage_ver6.ipynb를 기본 설정 그대로 Run All 해도 같다. 처음부터 전부 학습하려면 train_all.sh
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
FINAL="results/sub_v6_mlp-v3-all4-s5-ens-lin+h32+h64-64-e20_ceens-contriever+electra+minilm12+roberta.csv"
OUT=results/2022140050_final.csv
EXPECT_MD5=c1934e2c71d7ca3eede9bd81fde5a76a          # Kaggle에 낸 최종 CSV의 md5

for f in catalog.json train_gold.json test_queries.json category_taxonomy.txt; do
  test -f "project_release/$f" || { echo "project_release/$f 가 없어요: 과제 데이터를 project_release/에 두세요 (README 5절, Google Drive https://drive.google.com/drive/folders/1aLvtoYNZ3nBciu0cYY5x0DPKPyepyqNI?usp=sharing 의 project_release.tar.gz)"; exit 1; }
done
test -f results/repro_manifest.json || { echo "results/repro_manifest.json 이 없어요: Google Drive(https://drive.google.com/drive/folders/1aLvtoYNZ3nBciu0cYY5x0DPKPyepyqNI?usp=sharing)의 repro_final.tar를 프로젝트 루트에서 tar -xf로 푸세요"; exit 1; }

# 묶음 파일이 모두 있고 수정 시각이 보존됐는지 확인 (캐시 이름에 체크포인트 수정 시각이 들어 있다)
"$PY" - <<'PYEOF'
import json, os, sys
m = json.load(open("results/repro_manifest.json", encoding="utf-8"))
bad = [f["path"] for f in m["files"] if not os.path.isfile(f["path"]) or os.path.getsize(f["path"]) != f["size"]]
moved = [f["path"] for f in m["files"] if os.path.isfile(f["path"]) and int(os.path.getmtime(f["path"])) != f["mtime"]]
if bad: sys.exit(f"묶음 파일이 없거나 크기가 달라요 ({len(bad)}개): {bad[:3]}")
if moved: print(f"경고: 수정 시각이 바뀐 파일 {len(moved)}개 (tar로 풀지 않은 듯). 캐시를 다시 계산해 시간이 오래 걸리고 결과가 달라질 수 있어요: {moved[:3]}")
print(f"묶음 확인: 파일 {len(m['files'])}개")
PYEOF

echo "=== [$(date '+%F %T')] 최종 단계 (CE 앙상블 + MLP ranker, 노트북 기본 설정)"
"$PY" src/tools/nbrun.py "$NB"
cp "$FINAL" "$OUT"
GOT=$("$PY" -c "import hashlib,sys; print(hashlib.md5(open(sys.argv[1],'rb').read()).hexdigest())" "$OUT")
echo "끝: $OUT  md5 $GOT"
if [ "$GOT" = "$EXPECT_MD5" ]; then echo "Kaggle 제출 파일과 같아요"; else echo "Kaggle 제출 파일($EXPECT_MD5)과 달라요"; exit 1; fi
