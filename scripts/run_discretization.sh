#!/usr/bin/env bash
# Does the gap between adjoint matching and p* come from the number of sampler steps?
# Memoryless adjoint matching at beta = 1 with N = 50 and N = 100 steps (the sweep uses N = 20).
# The prediction is recomputed from base samples of the same N-step sampler.
set -euo pipefail
CONFIG=${CONFIG:-configs/steer.yaml}
STEPS=${STEPS:-"50 100"}
SEEDS=${SEEDS:-"0"}
for seed in $SEEDS; do
  for n in $STEPS; do
    out="results/discretization/N=$n/am_memoryless/beta=1/seed=$seed/metrics.json"
    if [[ -f "$out" ]]; then echo "skip $out"; continue; fi
    python scripts/steer.py --config "$CONFIG" --method am_memoryless --beta 1 --seed "$seed" \
      --experiment "discretization/N=$n" --no-rollouts "sampler.num_steps=$n"
  done
done
