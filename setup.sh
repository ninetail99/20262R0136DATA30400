#!/usr/bin/env bash
# 환경 설정: 프로젝트 안에 가상환경 .venv를 만들고 torch CUDA 빌드 -> 나머지 패키지 순서로 설치한다 (처음 한 번, 네트워크에 따라 10~30분)
#   bash setup.sh                     torch 2.14.1 CUDA 13.0 빌드 (cu130, NVIDIA 드라이버 580 이상 필요)
#   TORCH_CUDA=cu128 bash setup.sh    드라이버가 오래됐으면 다른 CUDA 빌드 (cu128, cu126 등. 그 빌드에 2.14.1이 없으면 TORCH_VERSION도 바꾼다)
#   PYTHON=python3.14 bash setup.sh   가상환경을 만들 파이썬 지정 (개발·확인 환경 3.14.6)
# 시스템이나 다른 가상환경의 패키지는 건드리지 않는다. reproduce.sh, train_all.sh는 .venv가 없으면 이 스크립트를 먼저 실행한다
set -euo pipefail
cd "$(dirname "$0")"
TORCH_CUDA=${TORCH_CUDA:-cu130}
TORCH_VERSION=${TORCH_VERSION:-2.14.1}

# 가상환경을 만들 파이썬 찾기 (Windows의 python3는 Microsoft Store 바로가기일 수 있어 실제로 실행되는지 확인)
if [ -z "${PYTHON:-}" ]; then
  for c in python3.14 python3 python; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 10))' >/dev/null 2>&1; then PYTHON=$c; break; fi
  done
fi
test -n "${PYTHON:-}" || { echo "Python 3.10 이상을 찾지 못했어요. PYTHON=<파이썬 경로> bash setup.sh 로 지정하세요"; exit 1; }
echo "가상환경을 만들 파이썬: $PYTHON ($("$PYTHON" --version 2>&1))"

if [ ! -x .venv/bin/python ] && [ ! -x .venv/Scripts/python.exe ]; then "$PYTHON" -m venv .venv; fi
VPY=.venv/bin/python; [ -x .venv/Scripts/python.exe ] && VPY=.venv/Scripts/python.exe

"$VPY" -m pip install -q --upgrade pip
# 1) torch CUDA 빌드 (requirements.txt의 torch==2.14.1+cu130은 PyPI에 없어서 PyTorch 저장소에서 먼저 설치한다)
"$VPY" -m pip install "torch==$TORCH_VERSION" --index-url "https://download.pytorch.org/whl/$TORCH_CUDA"
# 2) 나머지 패키지 (torch 줄은 빼고, 이미 맞는 버전이 있으면 건너뛴다)
grep -v '^torch==' requirements.txt > .venv/requirements_no_torch.txt
"$VPY" -m pip install -r .venv/requirements_no_torch.txt --upgrade-strategy only-if-needed
# 3) 확인
"$VPY" -c "import torch, transformers, lightgbm; print('torch', torch.__version__, '| CUDA', torch.cuda.is_available(), '| transformers', transformers.__version__, '| lightgbm', lightgbm.__version__)"
"$VPY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else print('경고: CUDA GPU를 쓸 수 없어요. train_all.sh는 GPU가 필요해요 (드라이버와 TORCH_CUDA 빌드를 확인하세요)'))" || true
echo "설치 끝: $VPY"
