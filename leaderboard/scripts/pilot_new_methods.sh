#!/usr/bin/env bash
# Pilot of the new-method leaderboard configs: 1 seed, budget 80, separate
# output folders (results/pilot-<config>), no GPU (ATLAS embeds on the CPU).
set -euo pipefail
cd "$(dirname "$0")/../.."
source leaderboard/scripts/env.sh
for c in ${CONFIGS:-leaderboard/configs/leaderboard-qwen3.8-27b-atlas-*.yml leaderboard/configs/leaderboard-qwen3.8-27b-hifo-prompt.yml}; do
  n=$(basename "$c" .yml)
  gpu=""
  CUDA_VISIBLE_DEVICES=$gpu setsid nohup uv run --no-sync iohblade run "$c" \
    --set experiment.runs=1 --set experiment.budget=80 \
    --set experiment.output_dir=../results/pilot-$n \
    > leaderboard/logs/pilot-$n-$(date +%Y%m%d-%H%M).log 2>&1 < /dev/null &
  echo "started $n (pid $!)"
done
