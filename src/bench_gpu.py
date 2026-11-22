"""GPU 속도 점검: three_base.ipynb의 fine-tuning 스텝과 같은 학습을 합성 입력으로 돌려 시간을 잰다.

로컬(RTX 5070 Ti)과 AWS(L4)에서 같은 명령으로 돌려 스텝당 시간을 비교하는 용도다.
데이터 파일이 필요 없고, 입력은 길이 512 고정의 무작위 토큰이다(실제 데이터는 대부분 512보다 짧으므로 가장 무거운 경우의 속도).

실행:
    python bench_gpu.py                      # batch 64, gradient checkpointing 켬 (기본)
    python bench_gpu.py --no-ckpt --batch 32 # checkpointing 끄고 batch 32
"""
import argparse
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel

# 윈도우 콘솔(cp949)에서 한글이 깨지는 것을 막는다
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

SEED = 42
MODEL = "facebook/contriever-msmarco"
SEQ_LEN = 512
SCALE = 20.0                 # three_base.ipynb의 MNRL scale
TRAIN_PAIRS = 18000          # train 쌍 수 (epoch당 스텝 수 계산용)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def embed(model, ids, mask):
    """BERT + mean pooling + L2 정규화 (BiEncoder.embed와 같은 계산)."""
    h = model(input_ids=ids, attention_mask=mask).last_hidden_state
    m = mask.unsqueeze(-1).to(h.dtype)               # 패딩 제외 평균용 마스크
    return F.normalize(((h * m).sum(1) / m.sum(1)).float(), dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--steps", type=int, default=20, help="시간을 재는 스텝 수")
    ap.add_argument("--warmup", type=int, default=3, help="시간에서 제외하는 워밍업 스텝 수")
    ap.add_argument("--no-ckpt", action="store_true", help="gradient checkpointing을 끈다")
    # parse_known_args: 노트북 셀에서 직접 실행할 때 커널이 붙이는 인자(-f ...json)는 무시한다
    args, _ = ap.parse_known_args()

    if not torch.cuda.is_available():
        sys.exit("CUDA GPU를 찾지 못했어요. GPU가 있는 환경에서 실행하세요.")
    dev = "cuda"
    set_seed()

    gpu = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    use_ckpt = not args.no_ckpt
    print(f"GPU: {gpu} ({vram:.1f} GB) | torch {torch.__version__} | CUDA {torch.version.cuda}")
    print(f"batch {args.batch} | seq {SEQ_LEN} | gradient checkpointing {'켬' if use_ckpt else '끔'} | bf16 autocast")

    model = AutoModel.from_pretrained(MODEL).to(dev)
    if use_ckpt:
        model.gradient_checkpointing_enable()
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)

    # 합성 입력: 어휘 범위 안의 무작위 토큰 id (특수 토큰 영역 1000 미만은 피한다)
    vocab = model.config.vocab_size
    g = torch.Generator(device="cpu").manual_seed(SEED)

    def batch():
        q = torch.randint(1000, vocab, (args.batch, SEQ_LEN), generator=g).to(dev)
        d = torch.randint(1000, vocab, (args.batch, SEQ_LEN), generator=g).to(dev)
        return q, d, torch.ones_like(q)

    def step():
        q, d, mask = batch()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qe = embed(model, q, mask)
            de = embed(model, d, mask)
        logits = qe @ de.T * SCALE                   # 대각선이 정답, 나머지는 in-batch negative
        loss = F.cross_entropy(logits, torch.arange(args.batch, device=dev))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        return loss.item()

    try:
        torch.cuda.reset_peak_memory_stats()
        for _ in range(args.warmup):
            step()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(args.steps):
            loss = step()
        torch.cuda.synchronize()
        sec = (time.time() - t0) / args.steps
    except torch.cuda.OutOfMemoryError:
        print("메모리 부족(OOM)이에요. --batch를 줄이거나 gradient checkpointing을 켜서 다시 실행하세요.")
        print(f"RESULT: gpu={gpu} | torch={torch.__version__} | batch={args.batch} | ckpt={use_ckpt} | OOM")
        return

    peak = torch.cuda.max_memory_allocated() / 1024**3
    steps_per_epoch = TRAIN_PAIRS // args.batch
    epoch_min = sec * steps_per_epoch / 60
    print(f"스텝당 {sec:.3f}초 | 최대 GPU 메모리 {peak:.1f} GB | 마지막 loss {loss:.3f}")
    print(f"추정 epoch 시간: {epoch_min:.1f}분 (스텝 {steps_per_epoch}개 기준, 검증 평가 시간은 제외)")
    print("참고: 로컬 5070 Ti 실측은 batch 64 + checkpointing에서 epoch당 약 6.5분(검증 포함)이에요.")
    print(f"RESULT: gpu={gpu} | torch={torch.__version__} | batch={args.batch} | ckpt={use_ckpt} | "
          f"{sec:.3f} s/step | peak {peak:.1f} GB | est {epoch_min:.1f} min/epoch")


if __name__ == "__main__":
    main()
