#!/usr/bin/env bash
# vLLM server for the BLADE leaderboard: Mistral Small 4
# (mistralai/Mistral-Small-4-119B-2603-NVFP4, the official NVFP4 weights,
# 71 GB) with tensor parallelism over the two GPUs in GPUS (default 2,3),
# so the experiment never uses more than two GPUs. Flags as on the model
# card (NVFP4 version, no speculative decoding), with a
# 65,536-token context (as for Qwen).
#   GPUS=2,3 PORT=8436 ./start_vllm.sh
set -euo pipefail
GPUS=${GPUS:-2,3}
PORT=${PORT:-8436}
LOGDIR="$(cd "$(dirname "$0")/.." && pwd)/logs"
mkdir -p "$LOGDIR"
export HF_HOME=${HF_HOME:-/local/steinnvan/cache/huggingface}
export HF_HUB_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_CACHE_ROOT=/local/steinnvan/cache/vllm
export XDG_CACHE_HOME=/local/steinnvan/cache/xdg
export TRITON_CACHE_DIR=/local/steinnvan/cache/triton
export CUDA_VISIBLE_DEVICES=$GPUS
# The user slice allows only 2048 tasks (threads) in total: keep BLAS and
# OpenMP thread pools small.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-1}
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-2}
export TOKENIZERS_PARALLELISM=false
NTP=$(awk -F, '{print NF}' <<< "$GPUS")
if curl -s "localhost:$PORT/v1/models" >/dev/null; then
  echo "port $PORT already serving"; exit 0
fi
SPEC=()
# EAGLE is off by default: with vLLM 0.34 it fails for this multimodal
# target ("... is not a multimodal model"). EAGLE=1 enables it.
if [ "${EAGLE:-0}" = 1 ]; then
  # A local path: the EAGLE repo has only Mistral-format files (params.json,
  # no config.json), which vLLM does not accept as a repo id offline.
  EAGLE_DIR=$(ls -d "$HF_HOME"/hub/models--mistralai--Mistral-Small-4-119B-2603-eagle/snapshots/*/ | head -1)
  SPEC=(--speculative-config "{\"model\": \"$EAGLE_DIR\", \"method\": \"eagle\", \"num_speculative_tokens\": ${EAGLE_TOKENS:-3}}")
fi
setsid nohup /local/steinnvan/cache/vllm-venv/bin/vllm serve mistralai/Mistral-Small-4-119B-2603-NVFP4 \
  --served-model-name mistral-small-4 \
  --host 127.0.0.1 --port "$PORT" \
  --tensor-parallel-size "$NTP" \
  --attention-backend TRITON_MLA \
  --max-model-len 65536 \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization ${GPU_UTIL:-0.90} \
  --enable-prefix-caching \
  --max-num-seqs ${MAX_NUM_SEQS:-128} \
  --reasoning-parser mistral \
  "${SPEC[@]}" \
  > "$LOGDIR/vllm-$PORT.log" 2>&1 < /dev/null &
echo "started vLLM on GPUs $GPUS, port $PORT (pid $!), log $LOGDIR/vllm-$PORT.log"
