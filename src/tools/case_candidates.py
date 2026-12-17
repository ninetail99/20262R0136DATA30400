# 보고서 성공·실패 사례 후보 고르기 (val 2,000, 학습 없음). nbrun --post로 노트북 정의 셀 뒤에 실행한다
# 단계별 정답 순위: BM25(B3) / 학습 전 contriever(B3) / 1단계 앙상블 F4(twksfd) / LTR(상위 200) / CE 융합(상위 50)
# 출력: docs/cases_12_17.md (리뷰 일부를 인용하므로 Git 제외 폴더), results/runs/cases/ranks_val.npz
import re, pickle
OUT_MD = ROOT / "docs" / "cases_12_17.md"; OUT_DIR = RUNS_DIR / "cases"; OUT_DIR.mkdir(parents=True, exist_ok=True)
n = len(val); rows = np.arange(n); gv = gold_val

def gold_rank(S, gold):                                                  # S (m, N_DOC) 점수 -> 정답 순위 (1부터)
    return (S > S[np.arange(len(S)), gold][:, None]).sum(1) + 1

# 1) BM25 (B3, CPU)
_qt = query_tokens("val"); S = lex().bm25([_qt[i] for i in rows]); r_bm25 = gold_rank(np.asarray(S), gv); del S
print("BM25 R@10", (r_bm25 <= 10).mean())

# 2) 학습 전 contriever (A1 이어붙임 512, mean pooling, B3 문서 벡터는 three_base 캐시)
D0 = pickle.load(open(CACHE_DIR / "docemb_contriever_B3_title_store_features_desc.pkl", "rb"))
D0 = torch.as_tensor(np.asarray(D0), dtype=torch.float32)
tok0 = AutoTokenizer.from_pretrained(MODEL_NAME); m0 = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE).eval(); Q0 = []
with torch.no_grad():
    for s in range(0, n, 32):
        b = tok0([build_query(q) for q in val[s:s + 32]], padding=True, truncation=True, max_length=512, return_tensors="pt").to(DEVICE)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = m0(**b).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).float(); Q0.append(((h.float() * m).sum(1) / m.sum(1)).cpu())
del m0; torch.cuda.empty_cache()
Q0 = torch.cat(Q0); r_zs = gold_rank((Q0 @ D0.T).numpy(), gv); del D0
print("zero-shot dense R@10", (r_zs <= 10).mean(), "(three_base 기록 0.3790, 정규화 차이로 조금 다를 수 있음)")

# 3) 1단계 앙상블 F4 (cosine 평균, twksfd)
st = Stage1(**STAGE1); r_s1 = np.zeros(n, np.int64)
for s in range(0, n, 250):
    rr = rows[s:s + 250]; S = st.scores("val", rr).float()
    g = torch.as_tensor(gv[rr], device=S.device)
    r_s1[rr] = ((S > S.gather(1, g[:, None])).sum(1) + 1).cpu().numpy()
free_emb(); print("F4 앙상블 R@10", (r_s1 <= 10).mean(), "(기록 0.736)")

# 4) LTR 상위 200 (OOF), 5) CE 융합 (z(lse) + beta z(LTR), 상위 50)
z = np.load(RUNS_DIR / ltr_tag(STAGE1["runs"]) / "val.npz"); cl, sl = z["cand"], z["score"]
pos = lambda C: np.array([int(np.flatnonzero(C[i] == gv[i])[0]) + 1 if (C[i] == gv[i]).any() else 10 ** 6 for i in range(n)])
r_ltr = pos(cl)
with use_member("contriever"):
    beta = json.loads((ce_dir() / "history.json").read_text(encoding="utf-8"))["beta"]; P = np.load(ce_dir() / "val_ce_pairs.npy")
sc = ce_agg(P, CE["agg"]); top_ce = fuse(cl[:, :CE["K"]], sl[:, :CE["K"]], sc, beta); r_ce = pos(top_ce)
print("LTR R@10", (r_ltr <= 10).mean(), "(기록 0.7305) | CE 융합 R@10", (r_ce <= 10).mean(), "(기록 0.743)")
np.savez(OUT_DIR / "ranks_val.npz", bm25=r_bm25, zeroshot=r_zs, stage1=r_s1, ltr=r_ltr, ce=r_ce, top_ce=top_ce[:, :10])

# 정답 제목 단어가 리뷰에 나온 비율, 카테고리
STOP = set(stopwords.words("english"))
words = lambda t: set(w for w in re.findall(r"[a-z0-9]+", (t or "").lower()) if w not in STOP and len(w) > 1)
cov = np.array([len(words(catalog[gv[i]]["title"]) & words(build_query(val[i]))) / max(1, len(words(catalog[gv[i]]["title"]))) for i in range(n)])
cat_of = {id2idx[q["item_id"]]: q["category_path"] for q in train_all}       # train_gold 상품만 카테고리가 있다
leaf = lambda p: (p or "").split(" > ")[-1] if isinstance(p, str) else (p[-1] if p else "")
show = lambda x: "-" if x >= 10 ** 6 else (f">{x - 1}" if False else str(x))

def block(i, why):
    q = val[i]; g = gv[i]; out = [f"### val {i} (query_id {q['query_id']}) — {why}",
        f"- 정답: **{catalog[g]['title'][:120]}** (store: {catalog[g].get('store') or '-'}) | 리프 카테고리 `{leaf(q['category_path'])}`",
        f"- 정답 순위: BM25 {r_bm25[i]} → 학습 전 dense {r_zs[i]} → 1단계 앙상블 {r_s1[i]} → LTR {show(r_ltr[i]) if r_ltr[i] < 10**6 else '200 밖'} → CE 융합 {show(r_ce[i]) if r_ce[i] < 10**6 else '50 밖'}",
        f"- 정답 제목 단어 중 리뷰에 나온 비율 {cov[i]:.2f}"]
    out.append("- CE 융합 top-3: " + " / ".join(f"{k + 1}. {catalog[c]['title'][:70]}" + (" ✅" if c == g else (f" [`{leaf(cat_of[c])}`]" if c in cat_of else "")) for k, c in enumerate(top_ce[i, :3])))
    out.append("- 리뷰 (앞 160자): " + " | ".join(f"({r['rating']:.0f}★) {r['text'][:160].replace(chr(10), ' ')}" for r in q["reviews"]))
    return "\n".join(out) + "\n"

sel = []
# 성공 A: 어휘 간극을 넘음 (BM25·학습 전 dense는 못 찾고, 최종은 1위)
a = np.flatnonzero((r_ce == 1) & (r_bm25 > 500) & (r_zs > 100))
a = a[np.argsort(-r_bm25[a])][:6]; sel += [(i, "성공 A: BM25·학습 전 dense는 못 찾았는데 최종 1위 (어휘 간극)") for i in a]
# 성공 B: CE가 끌어올림 (LTR 11~30위 -> CE 1~3위)
b = np.flatnonzero((r_ltr >= 11) & (r_ltr <= 30) & (r_ce <= 3)); b = b[np.argsort(-r_ltr[b])][:5]
sel += [(i, f"성공 B: CE 재순위가 끌어올림 (LTR {r_ltr[i]}위 → {r_ce[i]}위)") for i in b]
# 실패 A: 같은 리프 카테고리의 비슷한 상품과 혼동 (정답이 top-10 밖, top-1이 같은 리프의 train 상품)
f = [i for i in range(n) if r_ce[i] > 10 and top_ce[i, 0] in cat_of and leaf(cat_of[top_ce[i, 0]]) == leaf(val[i]["category_path"])]
f = sorted(f, key=lambda i: cov[i])[:6]; sel += [(i, "실패 A: 같은 리프 카테고리의 다른 상품을 1위로 (top-10 밖)") for i in f]
# 실패 B: 후보 생성에서 놓침 (LTR 200 밖)
fb = np.flatnonzero(r_ltr >= 10 ** 6); fb = fb[np.argsort(-r_s1[fb])][:4]; sel += [(i, f"실패 B: 후보 200개에 못 들어감 (1단계 {r_s1[i]}위)") for i in fb]

stat = [f"# 성공·실패 사례 후보 (val 2,000, 2026-12-17)", "",
        "- 리뷰 일부를 인용하므로 Git 제외 폴더(`docs/`)에 둔다. 보고서에는 짧게 인용한다.",
        "- val에는 train 상품과 겹치는 정답이 없어서 증거·MLP의 효과(겹침)는 이 사례에 나오지 않는다. val에서 최종 MLP는 CE 융합과 거의 같다(0.734 vs 0.743).",
        f"- 단계별 val R@10: BM25 {(r_bm25 <= 10).mean():.4f} / 학습 전 dense {(r_zs <= 10).mean():.4f} / 1단계 F4 {(r_s1 <= 10).mean():.4f} / LTR {(r_ltr <= 10).mean():.4f} / CE 융합 {(r_ce <= 10).mean():.4f}",
        f"- 후보 수: 성공 A 조건 {int(((r_ce == 1) & (r_bm25 > 500) & (r_zs > 100)).sum())}개, 성공 B 조건 {int(((r_ltr >= 11) & (r_ltr <= 30) & (r_ce <= 3)).sum())}개, "
        f"CE 융합 top-10 밖 {int((r_ce > 10).sum())}개 중 top-1이 같은 리프 train 상품 {len([i for i in range(n) if r_ce[i] > 10 and top_ce[i, 0] in cat_of and leaf(cat_of[top_ce[i, 0]]) == leaf(val[i]['category_path'])])}개, LTR 200 밖 {int((r_ltr >= 10 ** 6).sum())}개", ""]
OUT_MD.write_text("\n".join(stat) + "\n" + "\n".join(block(i, w) for i, w in sel), encoding="utf-8")
print("written", OUT_MD, len(sel), "cases")
