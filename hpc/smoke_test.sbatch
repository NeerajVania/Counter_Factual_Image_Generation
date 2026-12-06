#!/bin/bash
# Quick GPU sanity check -- run this BEFORE the real training job.
# Submit with:  sbatch ~/BMP-project/OrdinalDiffusionModels/hpc/smoke_test.sbatch
#SBATCH --job-name=ori-smoke
#SBATCH --account=f202691001
#SBATCH --partition=h200-fullgpu
#SBATCH --gres=gpu:h200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:10:00
#SBATCH --output=smoke-%j.out
#SBATCH --error=smoke-%j.err

set -euo pipefail

echo "host      : $(hostname)"
echo "job id    : $SLURM_JOB_ID"
echo "submit dir: $SLURM_SUBMIT_DIR"
nvidia-smi

module load anaconda3-2025-12-2
module load cuda-13.0
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate "$HOME/envs/ori"

cd "$HOME/BMP-project/OrdinalDiffusionModels"

python - <<'PY'
import torch
print("torch           :", torch.__version__)
print("cuda available  :", torch.cuda.is_available())
print("device count    :", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  [{i}] {p.name}  sm_{p.major}{p.minor}  {p.total_memory/1e9:.0f} GB")

# Confirm the installed wheel actually has kernels for this GPU.
cap = torch.cuda.get_device_capability(0)
print("device capability:", cap)
print("compiled archs   :", torch.cuda.get_arch_list())

# Real matmul + a bf16 pass, since training uses bf16-mixed precision.
x = torch.randn(4096, 4096, device="cuda")
print("fp32 matmul ok  :", (x @ x).sum().item() is not None)
with torch.autocast("cuda", dtype=torch.bfloat16):
    print("bf16 autocast ok:", (x @ x).dtype)

# Project imports (these pull in lightning, timm, the DiT model, etc.)
from ori.rf_training import RFLightningWrapper
from ori.models.DiT import DiT
print("ori imports ok")
PY

echo "SMOKE TEST PASSED"
