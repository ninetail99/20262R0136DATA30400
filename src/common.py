"""로컬과 AWS에서 같이 쓰는 공용 함수 (three_base.ipynb의 같은 부분을 옮겼다).

- 의존성은 torch, numpy, transformers뿐이다(AWS에 nltk, pandas가 없어도 동작).
- three_base.ipynb는 baseline 기록으로 그대로 두었고, 이 파일과 코드가 일부 겹친다.
"""
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

SEED = 42
MODEL_NAME = "facebook/contriever-msmarco"
VAL_SIZE = 2000


def set_seed(seed=SEED):
    """파이썬, NumPy, PyTorch 시드를 모두 고정한다(과제 재현성 규칙)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_stdout():
    """윈도우 콘솔(cp949)에서 한글이 깨지지 않게 한다."""
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


# ----------------------------------------------------------------------------- 데이터
def find_data_dir(data_dir=None):
    """데이터 폴더(project_release)를 찾는다. 인자 > DATA_DIR 환경변수 > 현재 폴더에서 위로 탐색 순서."""
    if data_dir:
        return Path(data_dir)
    if os.environ.get("DATA_DIR"):
        return Path(os.environ["DATA_DIR"])
    start = Path.cwd().resolve()
    for cand in [start, *start.parents]:
        if (cand / "project_release" / "catalog.json").exists():
            return cand / "project_release"
    raise FileNotFoundError("project_release/catalog.json을 찾지 못했어요. 프로젝트 폴더에서 실행하거나 --data-dir를 지정하세요.")


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_data(data_dir):
    """catalog와 train_gold를 읽고 train/validation으로 나눈다. (시드 42, 앞 2,000개가 validation)"""
    catalog = load_json(Path(data_dir) / "catalog.json")
    train_all = load_json(Path(data_dir) / "train_gold.json")
    id2idx = {c["item_id"]: i for i, c in enumerate(catalog)}   # 카탈로그 순서 = 인덱스 번호
    perm = np.random.RandomState(SEED).permutation(len(train_all))
    val = [train_all[i] for i in perm[:VAL_SIZE]]
    train = [train_all[i] for i in perm[VAL_SIZE:]]
    return catalog, id2idx, train, val


def build_query(q):
    """A1: 리뷰 5개를 순서 그대로 공백으로 이어 붙인다."""
    return " ".join(r["text"] for r in q["reviews"])


def doc_texts(catalog, fields=("title", "store", "features", "description")):
    """B3: 필드를 순서대로 공백으로 잇고 빈 필드는 건너뛴다."""
    out = []
    for c in catalog:
        parts = [c[f].strip() for f in fields if c[f].strip()]
        out.append(" ".join(parts))
    return out


# ----------------------------------------------------------------------------- 모델
class BiEncoder:
    """BERT + mean pooling + L2 정규화. 학습(embed)과 평가(encode)가 같은 경로를 쓴다."""

    def __init__(self, name=MODEL_NAME, device="cuda"):
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(device)
        self.dim = self.model.config.hidden_size

    def embed(self, texts, max_len):
        b = self.tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(self.device)
        h = self.model(**b).last_hidden_state                          # (batch, 토큰 수, 768)
        m = b["attention_mask"].unsqueeze(-1).to(h.dtype)              # 패딩 제외하고 평균 내기 위한 마스크
        return F.normalize(((h * m).sum(1) / m.sum(1)).float(), dim=-1)

    @torch.no_grad()
    def encode(self, texts, max_len, batch_size=128):
        self.model.eval()
        order = np.argsort([len(t) for t in texts])                    # 길이 비슷한 것끼리 묶어 패딩 낭비를 줄임
        out = torch.zeros(len(texts), self.dim, device=self.device)
        for s in range(0, len(texts), batch_size):
            idx = order[s:s + batch_size]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out[torch.as_tensor(idx, device=self.device)] = self.embed([texts[i] for i in idx], max_len)
        return out


# ----------------------------------------------------------------------------- 평가 (정답 1개, Recall@k)
def topk_from_scores(scores, k=10):
    """scores: (n_query, n_items). 점수가 큰 순서로 상위 k개의 인덱스를 돌려준다."""
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]                     # 상위 k개를 빠르게 추리고
    order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1)     # 그 k개만 정렬
    return np.take_along_axis(part, order, axis=1)


def dense_score_chunks(qemb, demb, chunk=500):
    for s in range(0, len(qemb), chunk):
        yield s, (qemb[s:s + chunk] @ demb.T).cpu().numpy()


def rank_summary(score_chunks, gold_idx, top_k=10):
    """정답의 순위(정답보다 점수 높은 상품 수 + 1)와 top-k를 구한다."""
    ranks = np.zeros(len(gold_idx), dtype=np.int64)
    top = np.zeros((len(gold_idx), top_k), dtype=np.int64)
    for start, sc in score_chunks:
        n = len(sc)
        g = gold_idx[start:start + n]
        gold_score = sc[np.arange(n), g]
        ranks[start:start + n] = (sc > gold_score[:, None]).sum(1) + 1
        top[start:start + n] = topk_from_scores(sc, top_k)
    return ranks, top


def recall_table(ranks, ks=(1, 5, 10, 50, 100, 500)):
    return {f"R@{k}": round(float((ranks <= k).mean()), 4) for k in ks}


def evaluate(enc, eval_doc_text, val_q_text, gold_pos, q_len=512, d_len=512):
    """문서 벡터와 query 벡터를 만들어 정답 순위와 Recall 표를 돌려준다."""
    demb = enc.encode(eval_doc_text, d_len, 128)
    qemb = enc.encode(val_q_text, q_len, 64)
    ranks, _ = rank_summary(dense_score_chunks(qemb, demb), gold_pos, top_k=min(10, len(eval_doc_text)))
    return recall_table(ranks), ranks
