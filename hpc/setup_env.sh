#!/bin/bash
# One-time environment setup for OrdinalDiffusionModels on the DAU Tyrone cluster.
# Run on the master node (login node):   bash ~/BMP-project/OrdinalDiffusionModels/hpc/setup_env.sh
#
# Creates a private conda env under $HOME because the shared env tree
# (/apps/compilers/anaconda3-2025-12-2/envs) is not writable, and the shared
# "pytorch" env is Python 3.9 with no torch installed -- unusable for this
# project, which needs Python >= 3.11 and torch >= 2.6.
set -euo pipefail

ENV_PREFIX="$HOME/envs/ori"
PROJECT="$HOME/BMP-project/OrdinalDiffusionModels"

module load anaconda3-2025-12-2
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh

# Keep conda/pip caches off the small root fs and inside /home.
export CONDA_PKGS_DIRS="$HOME/.conda/pkgs"
export PIP_CACHE_DIR="$HOME/.cache/pip"

if [ ! -d "$ENV_PREFIX" ]; then
  echo "==> Creating conda env at $ENV_PREFIX (Python 3.11)"
  conda create -y -p "$ENV_PREFIX" python=3.11
else
  echo "==> Reusing existing env at $ENV_PREFIX"
fi

conda activate "$ENV_PREFIX"
python -V

# --- PyTorch -----------------------------------------------------------------
# The cluster has two different GPU generations:
#   gpunode1: NVIDIA RTX PRO 6000 Blackwell, compute capability 12.0 (sm_120)
#   gpunode2: NVIDIA H200 NVL,               compute capability  9.0 (sm_90)
# pyproject.toml pins torch==2.6.0, but that wheel ships CUDA 12.4 kernels which
# top out at sm_90 -- it CANNOT run on the Blackwell node. The cu128 wheels from
# torch 2.7+ cover sm_90 and sm_120, so one env works on both partitions.
echo "==> Installing PyTorch (cu128 build: supports both sm_90 and sm_120)"
pip install --upgrade pip
pip install torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu128

# --- Remaining dependencies --------------------------------------------------
# Taken from pyproject.toml, minus the torch pins handled above. Installed
# explicitly so pip never tries to "fix" the torch version.
echo "==> Installing project dependencies"
pip install \
  "lightning>=2.5.1.post0" \
  "matplotlib>=3.8.0" \
  "numpy>=1.26.0" \
  "omegaconf>=2.3.0" \
  "pandas>=2.2.0" \
  "Pillow>=10.0.0" \
  "pyyaml>=6.0.2" \
  "rich>=14.0.0" \
  "scikit-learn>=1.4.0" \
  "tensorboard>=2.19.0" \
  "timm>=1.0.0" \
  "torchmetrics>=1.7.1" \
  "tqdm>=4.66.0" \
  "clean-fid>=0.1.35" \
  "lpips>=0.1.4" \
  "requests" \
  "huggingface_hub"

# NOTE: `fundus-image-toolbox` from pyproject.toml is deliberately NOT installed.
# It is imported only by src/ori/data/image_quality.py (a standalone data-prep
# helper, not used by any training entry point) and it drags in conflicting
# torch pins. If you need image_quality.py, install it in a separate env.

# --- The project itself ------------------------------------------------------
# --no-deps so the carefully chosen torch build above is left alone.
echo "==> Installing project in editable mode"
cd "$PROJECT"
pip install -e . --no-deps

echo
echo "==> Verifying"
python - <<'PY'
import torch, lightning, timm
print("torch        :", torch.__version__, "| bundled CUDA:", torch.version.cuda)
print("lightning    :", lightning.__version__)
print("timm         :", timm.__version__)
print("arch list    :", torch.cuda.get_arch_list())
import ori
print("ori package  : importable")
PY

echo
echo "Setup complete. Environment: $ENV_PREFIX"
echo "Activate with:"
echo "  module load anaconda3-2025-12-2"
echo "  source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh"
echo "  conda activate $ENV_PREFIX"
