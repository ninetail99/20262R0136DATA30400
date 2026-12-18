# 노트북의 코드 셀을 한 이름공간에서 차례로 실행하는 스크립트 (run_all.sh가 사용, 노트북 파일은 바꾸지 않는다)
# 사용: python src/tools/nbrun.py <노트북> [--after <셀id> --code "<설정 덮어쓰기 파이썬>"] [--upto <셀id>] [--post <파이썬 파일>]
#   - '%'로 시작하는 줄(%pip 등)은 건너뛴다
#   - --after 셀을 실행한 직후 --code를 실행한다 (예: c02 뒤에 DO, CE_SMOKE 바꾸기)
#   - --upto 셀까지만 실행한다 (정의 셀만 실행하고 멈출 때)
#   - --post 파일을 같은 이름공간에서 마지막에 실행한다 (분석 스크립트)
import argparse, json, sys, traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("notebook"); ap.add_argument("--after", default=None); ap.add_argument("--code", default="")
ap.add_argument("--upto", default=None); ap.add_argument("--post", default=None)
a = ap.parse_args()
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True); sys.stderr.reconfigure(encoding="utf-8")
nb = json.loads(Path(a.notebook).read_text(encoding="utf-8"))
ns = {"__name__": "__main__"}
for c in nb["cells"]:
    if c["cell_type"] != "code": continue
    cid = c.get("id"); src = "".join(c["source"])
    src = "\n".join(("pass" if l.lstrip().startswith("%") else l) for l in src.splitlines())
    print(f"##### run {cid}", flush=True)
    try:
        exec(compile(src, f"<cell {cid}>", "exec"), ns)
        if cid == a.after and a.code:
            print(f"##### override after {cid}: {a.code}", flush=True); exec(compile(a.code, "<override>", "exec"), ns)
    except Exception:
        traceback.print_exc(); sys.exit(1)
    if cid == a.upto: break
if a.post:
    exec(compile(Path(a.post).read_text(encoding="utf-8"), a.post, "exec"), ns)
print("##### done", flush=True)
