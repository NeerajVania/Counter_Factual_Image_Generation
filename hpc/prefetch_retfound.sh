#!/bin/bash
# Prefetch the gated RETFound-DINOv2 weights on the MASTER node.
# Compute nodes sit behind a TLS-intercepting proxy and cannot do HTTPS, so the
# download must happen here; the training job then runs with HF_HUB_OFFLINE=1.
#
#   1) request access: https://huggingface.co/YukunZhou/RETFound_dinov2_meh
#   2) read token:     https://huggingface.co/settings/tokens
#   3) printf '%s' 'hf_xxx' > ~/.hf_token && chmod 600 ~/.hf_token
#   4) bash hpc/prefetch_retfound.sh
set -euo pipefail

if [ ! -f "$HOME/.hf_token" ]; then
  echo "ERROR: ~/.hf_token not found."
  echo "Create it with:  printf '%s' 'hf_yourtoken' > ~/.hf_token && chmod 600 ~/.hf_token"
  exit 1
fi

module load anaconda3-2025-12-2
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate "$HOME/envs/ori"

export HF_HOME="$HOME/.cache/huggingface"
export HF_TOKEN="$(cat "$HOME/.hf_token")"
export TORCH_HOME="$HOME/.cache/torch"

cd "$HOME/BMP-project/OrdinalDiffusionModels"

python - <<'PY'
import os
from huggingface_hub import hf_hub_download

name = "RETFound_dinov2_meh"
repo = f"YukunZhou/{name}"
print(f"downloading {repo}/{name}.pth ...")
p = hf_hub_download(repo_id=repo, filename=f"{name}.pth")
print("cached at :", p)
print("size      :", f"{os.path.getsize(p)/1e6:.1f} MB")

# Build the encoder for real so the weights are proven loadable offline and
# the key remapping in _load_retfound_weights is exercised now, not in the job.
import torch
from ori.models.retfound_encoder import RETFoundDINOv2Encoder
enc = RETFoundDINOv2Encoder(model_name=name)
enc.eval()
with torch.no_grad():
    out = enc(torch.randn(2, 3, 256, 256))
print("encoder out:", tuple(out.shape))
PY

echo "RETFound prefetch complete -- hpc/train_rf.sbatch can now run offline."
