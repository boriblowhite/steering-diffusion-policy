#!/usr/bin/env bash
# Is the fine-tuning converged? Adjoint matching at beta = 1, seed 0, with other learning
# rates and run lengths, for the memoryless sampler and for eta = 0.3.
# The main sweep uses lr = 1e-4 and 450 iterations.
set -euo pipefail
CONFIG=${CONFIG:-configs/steer.yaml}
RUNS=${RUNS:-"am_memoryless:5e-6:450 am_memoryless:1e-5:450 am_memoryless:2e-5:450 am_memoryless:4e-5:450 am_memoryless:1e-4:450 am_memoryless:2e-4:450 am_memoryless:4e-4:450 am_memoryless:2e-5:900 am_memoryless:1e-4:900 am_non_memoryless:1e-6:450 am_non_memoryless:3e-6:450 am_non_memoryless:1e-5:450 am_non_memoryless:1e-4:450 am_non_memoryless:2e-4:450 am_non_memoryless:1e-6:900 am_non_memoryless:1e-4:900"}
for run in $RUNS; do
  IFS=: read -r method lr iters <<< "$run"
  exp="convergence/lr=${lr}_it=${iters}"
  if [[ -f "results/$exp/$method/beta=1/seed=0/metrics.json" ]]; then echo "skip $exp $method"; continue; fi
  python scripts/steer.py --config "$CONFIG" --method "$method" --beta 1 --seed 0 \
    --experiment "$exp" --no-rollouts "adjoint_matching.lr=$lr" "adjoint_matching.iterations=$iters"
done

# The same without gradient clipping, and with 50 sampler steps instead of 20.
for run in ${NOCLIP_RUNS:-"3e-6 1e-5 3e-5 1e-4"}; do
  exp="convergence_noclip/lr=${run}_it=450"
  if [[ -f "results/$exp/am_memoryless/beta=1/seed=0/metrics.json" ]]; then echo "skip $exp"; continue; fi
  python scripts/steer.py --config "$CONFIG" --method am_memoryless --beta 1 --seed 0 \
    --experiment "$exp" --no-rollouts "adjoint_matching.lr=$run" adjoint_matching.grad_clip=1e9
done
STEPS=50 bash scripts/run_discretization.sh
