#!/usr/bin/env bash
# Submit one command as a one-GPU Slurm job.
#   scripts/slurm.sh <job-name> <command...>
# Environment: PARTITION (required), NODE (optional), CPUS (default 8), MEM (default 24G)
set -euo pipefail
name=$1; shift
mkdir -p logs
sbatch -p "${PARTITION:?set PARTITION}" ${NODE:+-w "$NODE"} --gres=gpu:1 --cpus-per-task="${CPUS:-8}" \
  --mem="${MEM:-24G}" -t 04:00:00 -J "$name" -o "logs/%x-%j.out" \
  --wrap "cd $PWD && source .venv/bin/activate && export WANDB_MODE=offline SDL_VIDEODRIVER=dummy && $*"
