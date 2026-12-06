#!/bin/bash
# Build the conda environment as a batch job instead of on the login node.
# Keeps a ~10 minute compile/download off the shared master node.
#   cd ~/BMP-project/OrdinalDiffusionModels && sbatch hpc/setup_env.sbatch
#SBATCH --job-name=ori-setup
#SBATCH --account=f202691001
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=setup-%j.out
#SBATCH --error=setup-%j.err

echo "=== setup start $(date '+%F %T') on $(hostname) ==="
bash "$HOME/BMP-project/OrdinalDiffusionModels/hpc/setup_env.sh"
echo "=== env build done, prefetching LPIPS weights ==="

module load anaconda3-2025-12-2
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate "$HOME/envs/ori"
cd "$HOME/BMP-project/OrdinalDiffusionModels"
python hpc/prefetch_weights.py

echo "=== setup end $(date '+%F %T') ==="
