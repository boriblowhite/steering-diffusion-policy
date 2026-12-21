#!/usr/bin/env bash
# Public checkpoint, its config and training logs, and the Push-T demonstrations, from the
# Diffusion Policy authors. Index of everything they released:
# https://diffusion-policy.cs.columbia.edu/data/
set -euo pipefail

BASE=https://diffusion-policy.cs.columbia.edu/data
EXP=$BASE/experiments/low_dim/pusht/diffusion_policy_cnn   # state-based CNN policy, Push-T
CKPT="epoch=0550-test_mean_score=0.969.ckpt"

mkdir -p checkpoints/train_0 checkpoints/train_1 checkpoints/train_2 data third_party
wget -nc -O checkpoints/config.yaml "$EXP/config.yaml"
wget -nc -O "checkpoints/train_0/$CKPT" "$EXP/train_0/checkpoints/epoch%3D0550-test_mean_score%3D0.969.ckpt"
for t in 0 1 2; do
  wget -nc -O "checkpoints/train_$t/logs.json.txt" "$EXP/train_$t/logs.json.txt"
done
wget -nc -O data/pusht.zip "$BASE/training/pusht.zip"
unzip -n data/pusht.zip -d data

# The official code, pinned to the commit used for the report.
if [[ ! -d third_party/diffusion_policy ]]; then
  git clone https://github.com/real-stanford/diffusion_policy.git third_party/diffusion_policy
  git -C third_party/diffusion_policy checkout 5ba07ac6661db573af695b419a7947ecb704690f
fi
