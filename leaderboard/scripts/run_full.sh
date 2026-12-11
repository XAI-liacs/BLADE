#!/usr/bin/env bash
# Start (or resume) the full leaderboard experiment in the background.
# Usage: run_full.sh [CONFIG] (default leaderboard/configs/leaderboard-mistral-small-4.yml).
# Needs the config's vLLM server (the port in its base_url) to be running.
set -euo pipefail
cd "$(dirname "$0")/../.."
source leaderboard/scripts/env.sh
CONFIG="${1:-leaderboard/configs/leaderboard-mistral-small-4.yml}"
PORT=$(grep -o 'localhost:[0-9]*' "$CONFIG" | head -1 | cut -d: -f2)
curl -sf "localhost:$PORT/v1/models" >/dev/null || { echo "vLLM is not running on port $PORT"; exit 1; }
setsid nohup uv run --no-sync iohblade run "$CONFIG" \
  > leaderboard/logs/$(basename "$CONFIG" .yml)-$(date +%Y%m%d-%H%M).log 2>&1 < /dev/null &
echo "started $CONFIG (pid $!)"
