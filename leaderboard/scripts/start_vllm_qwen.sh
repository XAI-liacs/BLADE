#!/usr/bin/env bash
# vLLM server for the BLADE leaderboard: Qwen/Qwen3.8-27B-FP8 with one
# data-parallel replica per GPU in GPUS, for the thinking-mode experiment.
# The same server as for the non-thinking runs (leaderboard.yml: MTP
# speculative decoding, qwen3 reasoning parser); thinking is switched on per
# request by the experiment config. The context is 98,304 tokens (65,536 for
# the non-thinking runs) to leave room for up to 32,768 output tokens.
# The model is also served as qwen3.8-27b-thinking, so the thinking runs are
# recorded under their own LLM name (BLADE names runs after the model).
#   GPUS=0,3 PORT=8438 ./start_vllm_qwen.sh   (GPU 0 by arrangement)
set -euo pipefail
GPUS=${GPUS:-0,3}
PORT=${PORT:-8438}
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
setsid nohup /local/steinnvan/cache/vllm-venv/bin/vllm serve Qwen/Qwen3.8-27B-FP8 \
  --served-model-name qwen3.8-27b qwen3.8-27b-thinking \
  --host 127.0.0.1 --port "$PORT" \
  --data-parallel-size "$NDP" \
  --max-model-len ${MAX_MODEL_LEN:-98304} \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --max-num-seqs ${MAX_NUM_SEQS:-128} \
  --reasoning-parser qwen3 \
  --speculative-config "{\"method\": \"qwen3_5_mtp\", \"num_speculative_tokens\": ${MTP_TOKENS:-3}}" \
  > "$LOGDIR/vllm-$PORT.log" 2>&1 < /dev/null &
echo "started vLLM on GPUs $GPUS, port $PORT (pid $!), log $LOGDIR/vllm-$PORT.log"
