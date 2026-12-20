#!/usr/bin/env bash
# Start a leaderboard experiment in the background on Neocortex (the
# Qwen3.5-9B/4B runs). Usage: run_full_neocortex.sh CONFIG [iohblade run args]
# e.g. --extend to continue after a crash (only after agreement).
# Needs the model's vLLM server (start_vllm_qwen3.5-4b.sh, port 8501;
# start_vllm_qwen3.5-9b.sh, port 8502); the port is read from the config.
set -euo pipefail
cd "$(dirname "$0")/../.."
source leaderboard/scripts/env_neocortex.sh
CONFIG="${1:?usage: run_full_neocortex.sh CONFIG [args]}"; shift
PORT=$(grep -oE 'localhost:[0-9]+' "$CONFIG" | head -1 | cut -d: -f2)
curl -sf "localhost:$PORT/v1/models" >/dev/null || {
  echo "vLLM is not running on port $PORT"; exit 1; }
mkdir -p leaderboard/logs
LOG=leaderboard/logs/$(basename "$CONFIG" .yml)-$(date +%Y%m%d-%H%M).log
# All BLADE processes (and the evaluated candidates) run in the user slice
# blade-qwen35.slice, capped with
#   systemctl --user set-property blade-qwen35.slice MemoryMax=64G \
#     MemoryHigh=60G MemorySwapMax=0
# so a runaway candidate is OOM-killed inside the slice rather than the
# kernel OOM-killing other processes (the vLLM servers) on the machine.
setsid nohup systemd-run --user --scope --quiet --slice=blade-qwen35.slice \
  uv run --no-sync iohblade run "$CONFIG" "$@" \
  > "$LOG" 2>&1 < /dev/null &
echo "started $CONFIG (pid $!), log $LOG"
