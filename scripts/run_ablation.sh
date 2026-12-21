#!/usr/bin/env bash
# Memoryless ablation: adjoint matching under samplers with different noise factors eta, at
# beta = 1. eta = 1 (memoryless) and eta = 0.3 are already part of the main sweep.
set -euo pipefail
CONFIG=${CONFIG:-configs/steer.yaml}
ETAS=${ETAS:-"0.1 0.5 0.7"}
SEEDS=${SEEDS:-"0 1 2"}
BETA=${BETA:-1}
for seed in $SEEDS; do
  for eta in $ETAS; do
    out="results/ablation_eta/eta=$eta/am_non_memoryless/beta=$BETA/seed=$seed/metrics.json"
    if [[ -f "$out" ]]; then echo "skip $out"; continue; fi
    python scripts/steer.py --config "$CONFIG" --method am_non_memoryless --beta "$BETA" \
      --seed "$seed" --experiment "ablation_eta/eta=$eta" --no-rollouts \
      "adjoint_matching.non_memoryless_eta=$eta"
  done
done
