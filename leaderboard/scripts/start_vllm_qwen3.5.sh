#!/usr/bin/env bash
# vLLM servers for the Qwen3.5 leaderboard experiments on Neocortex
# (NVIDIA Tesla T4, 16 GB, compute capability 7.5, no bf16):
#   start_vllm_qwen3.5.sh 4b   Qwen/Qwen3.5-4B, 4 replicas x 1 GPU (GPUs 0-3), port 8501
#   start_vllm_qwen3.5.sh 9b   Qwen/Qwen3.5-9B, 3 replicas x TP 2 (GPUs 4-9), port 8502
# Unquantised official weights at a fixed revision, cast to float16 by
# vLLM; text only (--language-model-only, the vision tower is not loaded).
# All replicas of a model are one vLLM server (--data-parallel-size) with
# one OpenAI-compatible endpoint, served as `qwen3.5-4b` / `qwen3.5-9b`.
# Thinking is switched off per request by the BLADE config
# (chat_template_kwargs: {enable_thinking: false}); the qwen3 reasoning
# parser only moves any <think> text out of the answer.
# Overrides: GPUS, PORT, DP, TP, MAX_NUM_SEQS, GPU_UTIL, PREFIX_CACHING=0|1.
set -euo pipefail
SIZE=${1:?usage: start_vllm_qwen3.5.sh 4b|9b}
W=/data/neocortex/blade-qwen35
case "$SIZE" in
  4b) MODEL=Qwen/Qwen3.5-4B REV=851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
      GPUS=${GPUS:-0,1,2,3} PORT=${PORT:-8501} TP=${TP:-1} ;;
  9b) MODEL=Qwen/Qwen3.5-9B REV=c202236235762e1c871ad0ccb60c8ee5ba337b9a
      GPUS=${GPUS:-4,5,6,7,8,9} PORT=${PORT:-8502} TP=${TP:-2} ;;
  *) echo "unknown size $SIZE (4b or 9b)"; exit 1 ;;
esac
NGPU=$(awk -F, '{print NF}' <<< "$GPUS")
DP=${DP:-$((NGPU / TP))}
LOGDIR="$(cd "$(dirname "$0")/.." && pwd)/logs"
mkdir -p "$LOGDIR"
export HF_HOME=$W/cache/huggingface HF_HUB_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_CACHE_ROOT=$W/cache/vllm XDG_CACHE_HOME=$W/cache/xdg
export TRITON_CACHE_DIR=$W/cache/triton FLASHINFER_WORKSPACE_BASE=$W/cache/xdg
export TMPDIR=$W/cache/tmp
export CUDA_VISIBLE_DEVICES=$GPUS
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
if curl -s "localhost:$PORT/v1/models" >/dev/null; then
  echo "port $PORT already serving"; exit 0
fi
if [ "${PREFIX_CACHING:-0}" = 1 ]; then PC=--enable-prefix-caching
else PC=--no-enable-prefix-caching; fi
CMD=("$W/venv-vllm035/bin/vllm" serve "$MODEL" --revision "$REV"
  --served-model-name "qwen3.5-$SIZE"
  --host 127.0.0.1 --port "$PORT"
  --dtype float16 --language-model-only
  --tensor-parallel-size "$TP" --data-parallel-size "$DP"
  --max-model-len 65536
  --max-num-seqs "${MAX_NUM_SEQS:-64}"
  --gpu-memory-utilization "${GPU_UTIL:-0.95}"
  "$PC"
  --reasoning-parser qwen3)
LOG="$LOGDIR/vllm-qwen3.5-$SIZE-$(date +%Y%m%d-%H%M).log"
echo "${CMD[*]}" > "$LOG"
setsid nohup "${CMD[@]}" >> "$LOG" 2>&1 < /dev/null &
echo "started qwen3.5-$SIZE on GPUs $GPUS (DP $DP x TP $TP), port $PORT (pid $!), log $LOG"
