#!/bin/bash
# Rectified Flow / DiT training on the DAU Tyrone cluster.
#   cd ~/BMP-project/OrdinalDiffusionModels
#   sbatch hpc/train_rf.sbatch
#   tail -f rf-<jobid>.out
#
# REQUIRES: a HuggingFace token in ~/.hf_token with access to the gated repo
# YukunZhou/RETFound_dinov2_meh, AND the weights already prefetched on the
# master node (compute nodes cannot do HTTPS -- see README_HPC.md).
# Prefetch first with:  bash hpc/prefetch_retfound.sh
#
# h200-fullgpu gives 141 GB, the most headroom for DiT-L at 1024 latent tokens
# plus a frozen VAE and a frozen ViT-L/14 resident on the same card.
#SBATCH --job-name=ori-rf
#SBATCH --account=f202691001
#SBATCH --partition=h200-fullgpu
#SBATCH --gres=gpu:h200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output=rf-%j.out
#SBATCH --error=rf-%j.err

set -euo pipefail

echo "=== job $SLURM_JOB_ID start $(date '+%F %T') ==="
echo "node : $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

module load anaconda3-2025-12-2
module load cuda-13.0
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate "$HOME/envs/ori"

cd "$SLURM_SUBMIT_DIR"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PROGRESS_EVERY=20

# Checkpoint writing goes through a temp file and then shutil.move(). With the
# default TMPDIR=/tmp that rename crosses a filesystem boundary (EXDEV), so
# shutil falls back to COPYING the multi-GB checkpoint into /home -- slow, and
# it briefly doubles disk usage against the 25 GB quota. Pointing TMPDIR at the
# same filesystem as the output makes os.rename() atomic and free.
export TMPDIR="$HOME/tmp"
mkdir -p "$TMPDIR"

# Fail early with a clear message rather than dying mid-save on quota.
avail_mb=$(( 25600 - $(du -sm "$HOME" 2>/dev/null | cut -f1) ))
echo "home quota headroom: ${avail_mb} MB"
if [ "$avail_mb" -lt 8000 ]; then
  echo "ERROR: need ~8 GB free for DiT checkpoints; only ${avail_mb} MB available." >&2
  echo "Free space with: rm -rf out_rf_dryrun out_rf  (and old lightning_logs versions)" >&2
  exit 1
fi

# Caches populated on the master node: VGG16 (LPIPS), InceptionV3 (FID),
# RETFound-DINOv2 (structural encoder).
export TORCH_HOME="$HOME/.cache/torch"
export HF_HOME="$HOME/.cache/huggingface"
# Fail fast and loudly if the RETFound weights were not prefetched, instead of
# hanging on a TLS handshake that can never succeed from a compute node.
export HF_HUB_OFFLINE=1

python hpc/train_rf_hpc.py \
  --cfg configs/rectified_flow_hpc.yaml \
  --data/num_workers "$SLURM_CPUS_PER_TASK"

echo "=== job $SLURM_JOB_ID end $(date '+%F %T') ==="
