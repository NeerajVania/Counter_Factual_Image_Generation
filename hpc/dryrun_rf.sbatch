#!/bin/bash
# RF dry run: exercises the entire rectified-flow path WITHOUT RETFound, so the
# dataloader, frozen-VAE encode, DiT shapes, velocity loss, val loop and
# checkpointing are all validated before committing to the long job.
#   cd ~/BMP-project/OrdinalDiffusionModels && sbatch hpc/dryrun_rf.sbatch
#SBATCH --job-name=ori-rf-dry
#SBATCH --account=f202691001
#SBATCH --partition=h200-fullgpu
#SBATCH --gres=gpu:h200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:30:00
#SBATCH --output=rfdry-%j.out
#SBATCH --error=rfdry-%j.err

set -euo pipefail

echo "=== dry run $SLURM_JOB_ID start $(date '+%F %T') on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

module load anaconda3-2025-12-2
module load cuda-13.0
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate "$HOME/envs/ori"

cd "$SLURM_SUBMIT_DIR"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export TORCH_HOME="$HOME/.cache/torch"
export HF_HOME="$HOME/.cache/huggingface"
export HF_HUB_OFFLINE=1

# Small but real: enough steps to measure throughput and hit every code path.
export PROGRESS_EVERY=5
export LIMIT_TRAIN_BATCHES=20
export LIMIT_VAL_BATCHES=5

python hpc/train_rf_hpc.py \
  --cfg configs/rectified_flow_dryrun.yaml \
  --data/num_workers "$SLURM_CPUS_PER_TASK"

echo "=== dry run $SLURM_JOB_ID end $(date '+%F %T') ==="
