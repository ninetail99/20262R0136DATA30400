"""1단계 bi-encoder(contriever-msmarco) contrastive fine-tuning.

three_base.ipynb의 3 epoch 학습과 같은 설정(MNRL, batch 64, lr 2e-5, A1 query, B3 문서)에서 epoch만 늘린다.
매 epoch 끝에 검증 Recall을 재고, best.pt(검증 R@10 최고)와 last.pt(이어 학습용), history.json을 저장한다.

실행 예:
    python src/train_biencoder.py --name ft15 --epochs 15
    python src/train_biencoder.py --name dbg --debug-n 256 --epochs 2      # 빠른 점검
    python src/train_biencoder.py --name ft15 --epochs 15 --resume         # 중단된 학습 이어서

AWS 밤샘 실행(터미널):
    nohup python src/train_biencoder.py --name ft15 --epochs 15 > ft15.log 2>&1 &
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import get_linear_schedule_with_warmup

from common import (SEED, BiEncoder, build_query, doc_texts, evaluate, find_data_dir, load_data,
                    set_seed, setup_stdout)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="ft", help="실행 이름. 결과는 out-dir/이름 폴더에 저장")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=float, default=0.06, help="warmup 비율")
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--scale", type=float, default=20.0, help="MNRL의 cosine 배율")
    ap.add_argument("--q-len", type=int, default=512)
    ap.add_argument("--d-len", type=int, default=512)
    ap.add_argument("--no-ckpt", action="store_true", help="gradient checkpointing을 끈다")
    ap.add_argument("--resume", action="store_true", help="out-dir/이름/last.pt에서 이어서 학습")
    ap.add_argument("--data-dir", default=None, help="project_release 폴더 (생략하면 자동 탐색)")
    ap.add_argument("--out-dir", default=None, help="결과 폴더 (기본: 프로젝트 루트의 results/runs)")
    ap.add_argument("--debug-n", type=int, default=0, help="0보다 크면 train 쌍 N개, 검증 최대 200개, 후보 문서를 줄여서 점검용으로 돌린다")
    ap.add_argument("--stop-after", type=int, default=0, help="이 epoch를 끝낸 뒤 멈춘다(이어 학습 테스트용)")
    args, _ = ap.parse_known_args()
    return args


class Logger:
    """화면과 파일에 같이 쓰고 바로 flush한다(nohup 실행 중 tail -f로 진행을 보기 위해)."""

    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, *a):
        msg = " ".join(str(x) for x in a)
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()


def atomic_save(obj, path):
    """저장 도중 꺼져도 기존 파일이 깨지지 않도록 임시 파일에 쓰고 바꿔치기한다."""
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    setup_stdout()
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU를 찾지 못했어요.")
    set_seed()

    data_dir = find_data_dir(args.data_dir)
    root = data_dir.parent
    out_dir = Path(args.out_dir) if args.out_dir else root / "results" / "runs"
    run_dir = out_dir / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    log = Logger(run_dir / "log.txt")
    last_path, best_path, hist_path = run_dir / "last.pt", run_dir / "best.pt", run_dir / "history.json"

    # ---- 데이터 ----
    catalog, id2idx, train, val = load_data(data_dir)
    all_docs = doc_texts(catalog)
    if args.debug_n:
        train = train[:args.debug_n]
        val = val[:min(200, len(val))]
        # 점검용: 후보 문서를 (train+val 정답 + 무작위 2,000개)로 줄여서 평가를 빠르게 한다
        rng = np.random.RandomState(SEED)
        cand = sorted({id2idx[q["item_id"]] for q in train + val} | set(rng.choice(len(catalog), 2000, replace=False).tolist()))
    else:
        cand = list(range(len(catalog)))
    pos = {c: i for i, c in enumerate(cand)}
    eval_docs = [all_docs[c] for c in cand]
    gold_pos = np.array([pos[id2idx[q["item_id"]]] for q in val])
    val_q = [build_query(q) for q in val]
    q_text = [build_query(q) for q in train]
    d_text = [all_docs[id2idx[q["item_id"]]] for q in train]

    bs = args.batch
    steps_per_epoch = len(train) // bs
    total = steps_per_epoch * args.epochs
    gpu = torch.cuda.get_device_name(0)
    log(f"=== {args.name} | GPU {gpu} | torch {torch.__version__} | train {len(train):,} val {len(val):,} 후보 {len(cand):,}")
    log(f"설정: {vars(args)}")

    # ---- 모델, optimizer, scheduler ----
    enc = BiEncoder()
    if not args.no_ckpt:
        enc.model.gradient_checkpointing_enable()
    opt = torch.optim.AdamW(enc.model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = get_linear_schedule_with_warmup(opt, int(total * args.warmup), total)

    hist = {"config": vars(args), "env": {"gpu": gpu, "torch": torch.__version__}, "step_loss": [], "val": [], "best_epoch": None}
    best, start_epoch = -1.0, 1
    if args.resume:
        ck = torch.load(last_path, map_location="cuda", weights_only=False)
        enc.model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        hist, best, start_epoch = ck["hist"], ck["best"], ck["epoch"] + 1
        log(f"이어 학습: epoch {start_epoch}부터 (best {best:.4f})")
    else:
        r, _ = evaluate(enc, eval_docs, val_q, gold_pos, args.q_len, args.d_len)
        hist["val"].append({"epoch": 0, **r})
        log(f"epoch 0 (학습 전): {r}")
        hist_path.write_text(json.dumps(hist), encoding="utf-8")

    # ---- 학습 ----
    t_start = time.time()
    for ep in range(start_epoch, args.epochs + 1):
        enc.model.train()
        set_seed(SEED + ep)                                            # 이어 학습해도 같은 epoch는 같은 난수를 쓰게 한다
        perm = np.random.RandomState(SEED + ep).permutation(len(train))
        t0 = time.time()
        for s in range(steps_per_epoch):
            idx = perm[s * bs:(s + 1) * bs]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                qe = enc.embed([q_text[i] for i in idx], args.q_len)
                de = enc.embed([d_text[i] for i in idx], args.d_len)
            logits = qe @ de.T * args.scale                             # 대각선이 정답, 나머지는 in-batch negative
            loss = F.cross_entropy(logits, torch.arange(len(idx), device="cuda"))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enc.model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            hist["step_loss"].append(loss.item())
            if (s + 1) % 50 == 0:
                log(f"  epoch {ep} step {s + 1}/{steps_per_epoch} loss(최근 50) {np.mean(hist['step_loss'][-50:]):.4f} | {time.time() - t0:.0f}s")
        t_train = time.time() - t0
        r, _ = evaluate(enc, eval_docs, val_q, gold_pos, args.q_len, args.d_len)
        hist["val"].append({"epoch": ep, "train_loss": float(np.mean(hist["step_loss"][-steps_per_epoch:])),
                            "train_sec": round(t_train), "total_sec": round(time.time() - t0), **r})
        log(f"epoch {ep}: train loss {hist['val'][-1]['train_loss']:.4f} | val {r} | 학습 {t_train:.0f}s 전체 {time.time() - t0:.0f}s")
        if r["R@10"] > best:
            best = r["R@10"]
            hist["best_epoch"] = ep
            atomic_save(enc.model.state_dict(), best_path)
            log(f"  -> best 갱신 (R@10 {best:.4f}), best.pt 저장")
        hist_path.write_text(json.dumps(hist), encoding="utf-8")
        atomic_save({"model": enc.model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "epoch": ep, "hist": hist, "best": best}, last_path)
        if args.stop_after and ep >= args.stop_after:
            log(f"--stop-after {args.stop_after}: 여기서 멈춥니다. --resume으로 이어서 학습할 수 있어요.")
            return

    b = hist["best_epoch"]
    bv = next(v for v in hist["val"] if v["epoch"] == b)
    log(f"RESULT: {args.name} | gpu={gpu} | best epoch {b}/{args.epochs} | R@1 {bv['R@1']} R@10 {bv['R@10']} R@100 {bv['R@100']} | 학습 시간 {(time.time() - t_start) / 60:.0f}분")


if __name__ == "__main__":
    main()
