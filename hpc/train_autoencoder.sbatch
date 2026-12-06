#!/bin/bash
# VAE / autoencoder training on the DAU Tyrone cluster.
#
# Submit from the project root so $SLURM_SUBMIT_DIR resolves the relative
# paths in configs/autoencoder_hpc.yaml (./dataset/..., ./out/...):
#   cd ~/BMP-project/OrdinalDiffusionModels
#   sbatch hpc/train_autoencoder.sbatch
#
# Then watch it live:
#   tail -f ae-<jobid>.out
#SBATCH --job-name=ori-ae
#SBATCH --account=f202691001
#SBATCH --partition=h200-fullgpu
#SBATCH --gres=gpu:h200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output=ae-%j.out
#SBATCH --error=ae-%j.err

set -euo pipefail

echo "=== job $SLURM_JOB_ID start $(date '+%F %T') ==="
echo "node : $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

module load anaconda3-2025-12-2
module load cuda-13.0
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate "$HOME/envs/ori"

cd "$SLURM_SUBMIT_DIR"

# Unbuffered stdout is what makes `tail -f` show progress as it happens rather
# than in 8 KB bursts whenever the pipe buffer fills.
export PYTHONUNBUFFERED=1

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export TORCH_HOME="$HOME/.cache/torch"   # LPIPS/VGG16 cache from prefetch_weights.py

# How often the progress line is printed, in steps.
export PROGRESS_EVERY=20

python hpc/train_autoencoder_hpc.py \
  --cfg configs/autoencoder_hpc.yaml \
  --data/num_workers "$SLURM_CPUS_PER_TASK"

echo "=== job $SLURM_JOB_ID end $(date '+%F %T') ==="
