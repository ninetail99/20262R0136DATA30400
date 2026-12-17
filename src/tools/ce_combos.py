# CE 멤버의 모든 부분집합을 val에서 비교하는 참고용 분석 (Claude 작업용, 읽기만 함)
# ⑦(ce_ens_run)은 단독 멤버와 "contriever + 부분집합"만 비교하므로, contriever가 빠진 조합까지 본다
# 사용: python src/tools/nbrun.py src/multi_stage_ver6.ipynb --after c02 --code 'DO = {k: False for k in DO}' --post src/tools/ce_combos.py
from itertools import combinations

avail = [m for m in CE_MEMBERS if member_ready(m)]
print(f"val 쌍 점수가 있는 멤버: {avail}")
V = {m: member_pairs(m, "val") for m in avail}
cand, s1, _ = V["contriever"]
hit = lambda top: (top[:, :10] == gold_val[:, None]).any(1)

def evaluate(mem):
    # ⑦과 같은 계산: 쌍 점수를 query 안에서 표준화해 평균 -> lse -> z(CE) + beta * z(LTR), beta는 val R@10 최고(같으면 작은 값)
    with use_member(mem[0]):
        sc = ens_score([V[m][2] for m in mem])
        tab = {b: recall_from_ranked(fuse(cand, s1, sc, b), gold_val)["R@10"] for b in BETAS}
        b = max(BETAS, key=lambda x: (tab[x], -x))
        return b, tab[b], tab[0.0], hit(fuse(cand, s1, sc, b))

ref = {m: evaluate([m]) for m in ("contriever", "electra")}
rows = []
for k in range(1, len(avail) + 1):
    for mem in combinations(avail, k):
        b, f, c, h = evaluate(list(mem))
        rows.append((f, "+".join(mem), c, b, paired_bootstrap(ref["contriever"][3], h), paired_bootstrap(ref["electra"][3], h)))
for f, name, c, b, vc, ve in sorted(rows, reverse=True):
    print(f"{name:<38} CE 단독 {c:.4f} | 융합 {f:.4f} (beta {b}) | contriever 대비 {vc} | electra 대비 {ve}")
