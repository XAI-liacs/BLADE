#!/usr/bin/env bash
# Qwen3.5-9B server for the leaderboard (see start_vllm_qwen3.5.sh).
exec "$(dirname "$0")/start_vllm_qwen3.5.sh" 9b "$@"
