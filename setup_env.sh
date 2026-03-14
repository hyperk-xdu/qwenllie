#!/usr/bin/env bash
set -euo pipefail

# Usage: ./setup_env.sh [conda_env_name]
# Defaults:
ENV_NAME=${1:-gppllie}
PY_VERSION=${PY_VERSION:-3.8}
TORCH_VERSION=${TORCH_VERSION:-1.13.0+cu117}
TORCHVISION_VERSION=${TORCHVISION_VERSION:-0.14.0+cu117}
TORCHAUDIO_VERSION=${TORCHAUDIO_VERSION:-0.13.0+cu117}
TB_NIGHTLY_VERSION=${TB_NIGHTLY_VERSION:-2.14.0a20230808}

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CUDA_EXT_DIR="$REPO_ROOT/defor_cuda_ext"
OPS_DCN_DIR="$REPO_ROOT/ops/dcn"

info() { printf '\033[1;34m[INFO]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[WARN]\033[0m %s\n' "$*"; }
err()  { printf '\033[1;31m[ERR ]\033[0m %s\n' "$*"; }

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    err "Required command '$1' not found in PATH."
    exit 1
  fi
}

ensure_env() {
  if conda env list | awk '{print $1}' | grep -Fxq "$ENV_NAME"; then
    info "Conda environment '$ENV_NAME' already exists."
  else
    info "Creating conda environment '$ENV_NAME' (python=$PY_VERSION)..."
    conda create -y -n "$ENV_NAME" "python=$PY_VERSION"
  fi
}

pip_install() {
  local desc=$1
  shift
  info "Installing $desc..."
  conda run -n "$ENV_NAME" pip install "$@"
}

pip_install_official() {
  local desc=$1
  shift
  info "Installing $desc from pypi.org..."
  conda run -n "$ENV_NAME" env PIP_INDEX_URL=https://pypi.org/simple pip install "$@"
}

install_python_deps() {
  pip_install "core torch stack" "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" "torchaudio==$TORCHAUDIO_VERSION" --extra-index-url https://download.pytorch.org/whl/cu117
  pip_install_official "tb-nightly (pin $TB_NIGHTLY_VERSION)" "tb-nightly==$TB_NIGHTLY_VERSION"
  pip_install "aux packages" pyiqa==0.1.4 pytorch-lightning==1.9.0 natsort lpips opencv-python
  pip_install "ninja (optional but faster builds)" ninja
  info "Installing repo requirements.txt..."
  conda run -n "$ENV_NAME" pip install -r "$REPO_ROOT/requirements.txt"
}

get_nvcc_version() {
  if command -v nvcc >/dev/null 2>&1; then
    nvcc --version | awk -F'release ' 'NF>1 {print $2}' | awk '{print $1}' | tr -d ,
  else
    echo ""
  fi
}

get_torch_cuda_version() {
  conda run -n "$ENV_NAME" python - <<'PY'
import torch
print(torch.version.cuda or "")
PY
}

check_cuda_match() {
  local nvcc_ver torch_cuda_ver
  nvcc_ver=$(get_nvcc_version)
  torch_cuda_ver=$(get_torch_cuda_version | tr -d '\r\n ')

  if [[ -z "$torch_cuda_ver" ]]; then
    warn "PyTorch build does not report a CUDA version; nothing to compare."
    return 0
  fi

  if [[ -z "$nvcc_ver" ]]; then
    err "nvcc not found. Install CUDA Toolkit $torch_cuda_ver (per README) before building extensions."
    return 1
  fi

  info "Detected nvcc CUDA $nvcc_ver vs PyTorch CUDA $torch_cuda_ver."
  if [[ "$nvcc_ver" != "$torch_cuda_ver" ]]; then
    err "CUDA mismatch detected. Install CUDA Toolkit $torch_cuda_ver (README expects CUDA 11.7) before continuing."
    return 1
  fi
  return 0
}

build_cuda_extension() {
  info "Building CUDA extension via setup.py..."
  conda run -n "$ENV_NAME" bash -c "cd '$CUDA_EXT_DIR' && BASICSR_EXT=True python setup.py develop"
  mkdir -p "$OPS_DCN_DIR"
  local so_file
  so_file=$(ls "$CUDA_EXT_DIR"/basicsr/ops/dcn/deform_conv_ext*.so 2>/dev/null | head -n1 || true)
  if [[ -z "$so_file" ]]; then
    err "Failed to locate built deform_conv_ext*.so under defor_cuda_ext/basicsr/ops/dcn/."
    exit 1
  fi
  info "Copying $(basename "$so_file") into ops/dcn/."
  cp "$so_file" "$OPS_DCN_DIR/"
}

main() {
  require_cmd conda
  ensure_env
  install_python_deps

  if check_cuda_match; then
    build_cuda_extension
    info "CUDA extension built successfully."
  else
    err "Skipping CUDA extension build due to issues above."
    exit 1
  fi

  info "Environment setup complete. Remember to conda activate $ENV_NAME before running test scripts."
}

main "$@"
