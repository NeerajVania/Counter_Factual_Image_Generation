#!/bin/bash
# Follow the most recent autoencoder run.
#   bash hpc/watch.sh          # tail the newest ae-*.out
#   bash hpc/watch.sh 517      # tail a specific job id
#
# Ctrl-C only stops the tail; the Slurm job keeps running.
cd "$(dirname "$0")/.."

if [ -n "${1:-}" ]; then
  log="ae-$1.out"
else
  log=$(ls -t ae-*.out 2>/dev/null | head -1)
fi

if [ -z "$log" ] || [ ! -f "$log" ]; then
  echo "No ae-*.out found in $(pwd). Is the job queued yet? Check: squeue -u $USER"
  exit 1
fi

echo "=== queue ==="
squeue -u "$USER"
echo "=== following $log (Ctrl-C to stop watching) ==="
tail -f -n 40 "$log"
