# 제출 CSV 보관: Kaggle 점수를 받은 CSV를 results/submitted/에 복사하고 목록(index.json, index.md)을 갱신한다
# 이유: 노트북의 make_submission은 실행할 때마다 같은 이름의 CSV를 다시 쓴다. 점수를 받은 내용 그대로를 따로 남겨 둔다
# 사용 (프로젝트 루트에서):
#   .venv\Scripts\python.exe src\archive_submission.py <원본 CSV> <Kaggle 점수> <짧은 이름> "<설명>" [--date 2026-12-06] [--check "<확인 방법>"]
# - 보관 파일 이름: <날짜>_<점수>_<짧은 이름>.csv (예: 2026-12-06_0.81820_ce_ev-dense-v3-n3-p.csv)
# - 복사 후 원본과 보관 파일의 md5가 같은지 확인한다. 같은 보관 파일이 이미 있으면 내용이 같을 때만 넘어가고, 다르면 멈춘다
import argparse
import datetime
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]                 # src/의 부모 = 프로젝트 루트
SUB_DIR = ROOT / "results" / "submitted"
INDEX_JSON = SUB_DIR / "index.json"
INDEX_MD = SUB_DIR / "index.md"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_index():
    return json.loads(INDEX_JSON.read_text(encoding="utf-8")) if INDEX_JSON.exists() else []


def write_index(entries):
    # index.json(원본)과 index.md(사람이 읽는 표)를 날짜, 점수 순으로 다시 쓴다
    entries = sorted(entries, key=lambda e: (e["date"], float(e["kaggle"])))
    INDEX_JSON.write_text(json.dumps(entries, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    lines = ["# Kaggle 제출 CSV 보관 목록",
             "",
             "- `src/archive_submission.py`가 만든다. 점수를 받은 CSV를 그대로 복사해 둔 것이며, 원본(`results/sub_*.csv`)은 노트북을 다시 실행하면 같은 이름으로 다시 써질 수 있다",
             "- 날짜는 `results/experiments.md` 기록 날짜. 확인 열: 제출 당시 내용과 같은지 확인한 방법",
             "",
             "| 보관 파일 | Kaggle | 날짜 | 설명 | 원본 파일 | md5 | 확인 |",
             "|---|---|---|---|---|---|---|"]
    lines += [f"| {e['file']} | {e['kaggle']} | {e['date']} | {e['note']} | {e['source']} | {e['md5'][:8]} | {e['check']} |" for e in entries]
    INDEX_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def archive(src, kaggle, label, note="", date=None, check="", entries=None):
    # src를 results/submitted/<날짜>_<점수>_<label>.csv로 복사하고 목록에 추가한다 (entries를 주면 목록 쓰기는 호출한 쪽이 한다)
    src = Path(src)
    if not src.is_absolute():
        src = ROOT / src
    assert src.exists(), f"원본이 없어요: {src}"
    float(kaggle)                                            # 점수 형식 확인
    date = date or datetime.date.today().isoformat()
    name = f"{date}_{kaggle}_{label}.csv"
    dst = SUB_DIR / name
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    h = md5(src)
    own = entries is None
    entries = load_index() if own else entries
    if dst.exists():
        assert md5(dst) == h, f"같은 이름의 보관 파일이 이미 있고 내용이 달라요: {dst.name}"
        print(f"이미 보관됨 (내용 같음): {name}")
    else:
        shutil.copy2(src, dst)                               # copy2: 수정 시각도 원본 그대로
        assert md5(dst) == h, f"복사 후 md5가 달라요: {name}"
        print(f"보관: {name}")
    entries = [e for e in entries if e["file"] != name]
    entries.append(dict(file=name, kaggle=str(kaggle), date=date, label=label, note=note, source=src.name, md5=h, check=check))
    if own:
        write_index(entries)
    return entries


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Kaggle 점수를 받은 제출 CSV를 results/submitted/에 보관한다")
    ap.add_argument("src"); ap.add_argument("kaggle"); ap.add_argument("label"); ap.add_argument("note", nargs="?", default="")
    ap.add_argument("--date", default=None); ap.add_argument("--check", default="")
    a = ap.parse_args()
    archive(a.src, a.kaggle, a.label, a.note, a.date, a.check)
