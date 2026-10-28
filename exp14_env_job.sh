#!/usr/bin/env bash
# Exp14 Stage 1, job 1-env (CPU): per-user uv venv on scratch for Wong et al.'s rl-rewardhacking (verl 0.6.1 vendored)
# from the repo's frozen uv.lock (torch 2.8.0+cu128, vllm 0.11.0, flash-attn 2.8.3 as a prebuilt wheel because
# FLASH_ATTENTION_SKIP_CUDA_BUILD=TRUE). Everything (uv binary, uv cache, uv-managed python, venv) lives under
# /scratch/USER/exp14; nothing global. Ends with import checks (CUDA itself is checked later, on a GPU node).
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=16g
#SBATCH -J "exp14_env"
#SBATCH -p short
#SBATCH -t 2:00:00

set -euo pipefail
ROOT=/scratch/USER/exp14
export UV_INSTALL_DIR=$ROOT/uv_bin UV_NO_MODIFY_PATH=1
export UV_CACHE_DIR=$ROOT/uv_cache UV_PYTHON_INSTALL_DIR=$ROOT/uv_python
export UV_PROJECT_ENVIRONMENT=$ROOT/venv
export UV_CONCURRENT_DOWNLOADS=4
mkdir -p "$UV_INSTALL_DIR"
if [ ! -x "$UV_INSTALL_DIR/uv" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
UV=$UV_INSTALL_DIR/uv
$UV --version
cd $ROOT/rl-rewardhacking
git rev-parse HEAD 2>/dev/null || true
$UV sync --dev --frozen --python 3.12
$UV pip install --python $ROOT/venv/bin/python --no-deps -e verl/
$ROOT/venv/bin/python - <<'EOF'
import importlib
for m in ["torch", "transformers", "vllm", "peft", "ray", "verl", "flash_attn"]:
    try:
        mod = importlib.import_module(m)
        print(f"[env] {m} {getattr(mod, '__version__', '?')}")
    except Exception as e:
        print(f"[env] {m} IMPORT FAILED: {type(e).__name__}: {e}")
import torch
print("[env] torch cuda build", torch.version.cuda)
EOF
du -sh $ROOT/venv $UV_CACHE_DIR 2>/dev/null || true
echo "[env] DONE"
