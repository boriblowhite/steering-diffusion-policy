#!/usr/bin/env bash
# All steering runs in the report: 4 methods x 4 beta x 5 seeds.
# Finished runs are skipped, so the sweep can be restarted.
#
#   bash scripts/run_sweep.sh                 run everything here, one after another
#   SHARD=2 NUM_SHARDS=5 bash scripts/run_sweep.sh    run every 5th job, offset 2 (one GPU each)
set -euo pipefail

CONFIG=${CONFIG:-configs/steer.yaml}
EXPERIMENT=${EXPERIMENT:-steer}
METHODS=${METHODS:-"am_memoryless am_non_memoryless guidance best_of_n"}
BETAS=${BETAS:-"4 2 1 0.5"}
SEEDS=${SEEDS:-"0 1 2 3 4"}
SHARD=${SHARD:-0}
NUM_SHARDS=${NUM_SHARDS:-1}
EXTRA=${EXTRA:-}

i=0
for seed in $SEEDS; do
  for beta in $BETAS; do
    for method in $METHODS; do
      i=$((i + 1))
      if (( i % NUM_SHARDS != SHARD )); then continue; fi
      out="results/$EXPERIMENT/$method/beta=$beta/seed=$seed/metrics.json"
      if [[ -f "$out" ]]; then
        echo "skip $out"
        continue
      fi
      python scripts/steer.py --config "$CONFIG" --method "$method" --beta "$beta" \
        --seed "$seed" --experiment "$EXPERIMENT" $EXTRA
    done
  done
done
