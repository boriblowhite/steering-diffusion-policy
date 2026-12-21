#!/usr/bin/env bash
# Non-linear reward sweep (5 methods x 4 beta x 5 seeds) and SMC under the linear reward.
#   SHARD=k NUM_SHARDS=6 bash scripts/run_nonlinear.sh     (one GPU each)
set -euo pipefail
export SHARD=${SHARD:-0} NUM_SHARDS=${NUM_SHARDS:-1}
CONFIG=configs/steer_quad.yaml EXPERIMENT=steer_quad \
  METHODS="am_memoryless am_non_memoryless guidance best_of_n smc" bash scripts/run_sweep.sh
CONFIG=configs/steer.yaml EXPERIMENT=steer METHODS="smc" bash scripts/run_sweep.sh
