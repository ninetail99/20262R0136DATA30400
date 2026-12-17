# 노트북 셀 소스를 id로 출력/추출하는 보조 스크립트 (Claude 작업용)
# 사용: python src/tools/nbcell.py <노트북> <셀id> [<셀id> ...]   (id 대신 all 이면 전체 목록)
import json, sys
sys.stdout.reconfigure(encoding="utf-8")
nb = json.load(open(sys.argv[1], encoding="utf-8"))
ids = sys.argv[2:]
for i, c in enumerate(nb["cells"]):
    if "all" in ids:
        print(i, c["cell_type"], c.get("id"), len("".join(c["source"]).splitlines()))
    elif c.get("id") in ids:
        print(f"##### cell {i} id={c.get('id')} ({c['cell_type']})")
        print("".join(c["source"]))
