#!/usr/bin/env bash
# vLLM server for the BLADE leaderboard: Inkling 2 Mini
# (thinkingmachines/Inkling-2-Mini, 26B total / 3.5B active looped MoE,
# NVFP4 experts) on one GPU, with vLLM 0.35 (the first release that supports
# it) and the flags of the vLLM day-0 recipe: the inkling reasoning parser
# and DSpark speculative decoding (its MTP head). Context 65,536 tokens, as
# for Qwen and Mistral.
# With several GPUs (GPUS=0,2,3), one data-parallel replica per GPU.
#   GPUS=2 PORT=8437 ./start_vllm_inkling.sh
set -euo pipefail
GPUS=${GPUS:-2}
PORT=${PORT:-8437}
LOGDIR="$(cd "$(dirname "$0")/.." && pwd)/logs"
mkdir -p "$LOGDIR"
export HF_HOME=${HF_HOME:-/local/steinnvan/cache/huggingface}
export HF_HUB_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_CACHE_ROOT=/local/steinnvan/cache/vllm
export XDG_CACHE_HOME=/local/steinnvan/cache/xdg
export TRITON_CACHE_DIR=/local/steinnvan/cache/triton
export CUDA_VISIBLE_DEVICES=$GPUS
# The user slice allows only 2048 tasks (threads) in total, shared with
# every other job of this user, and BLAS/OpenMP otherwise start one thread
# per core (288) in every process: keep them small.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-1}
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-2}
export TOKENIZERS_PARALLELISM=false
NDP=$(awk -F, '{print NF}' <<< "$GPUS")
if curl -s "localhost:$PORT/v1/models" >/dev/null; then
  echo "port $PORT already serving"; exit 0
fi
setsid nohup /local/steinnvan/cache/vllm035-venv/bin/vllm serve thinkingmachines/Inkling-2-Mini \
  --served-model-name inkling-2-mini \
  --host 127.0.0.1 --port "$PORT" \
  --data-parallel-size "$NDP" \
  --max-model-len ${MAX_MODEL_LEN:-65536} \
  --gpu-memory-utilization ${GPU_UTIL:-0.90} \
  --enable-prefix-caching \
  --max-num-seqs ${MAX_NUM_SEQS:-128} \
  --reasoning-parser inkling \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}' \
  > "$LOGDIR/vllm-$PORT.log" 2>&1 < /dev/null &
echo "started vLLM on GPUs $GPUS, port $PORT (pid $!), log $LOGDIR/vllm-$PORT.log"
