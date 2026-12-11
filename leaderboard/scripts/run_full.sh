#!/usr/bin/env bash
# Start (or resume) the full leaderboard experiment in the background.
# Usage: run_full.sh [CONFIG] (default leaderboard/configs/leaderboard-mistral-small-4.yml).
# Needs the vLLM server (scripts/start_vllm.sh) on GPUs 2,3, port 8436.
set -euo pipefail
cd "$(dirname "$0")/../.."
source leaderboard/scripts/env.sh
CONFIG="${1:-leaderboard/configs/leaderboard-mistral-small-4.yml}"
curl -sf localhost:8436/v1/models >/dev/null || { echo "vLLM is not running (leaderboard/scripts/start_vllm.sh, port 8436)"; exit 1; }
setsid nohup uv run --no-sync iohblade run "$CONFIG" \
  > leaderboard/logs/$(basename "$CONFIG" .yml)-$(date +%Y%m%d-%H%M).log 2>&1 < /dev/null &
echo "started $CONFIG (pid $!)"
