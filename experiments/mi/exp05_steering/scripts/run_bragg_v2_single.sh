#!/bin/bash
# Bragg results with the prompt and interface of BLADE PR #271 (problem
# "bragg2"), replacing the ones with BLADE's original prompt:
#  1. transfer-bragg-v2: the single-generation dial screen (as transfer-bragg),
#     its activations and report (11_transfer_analyze.py);
#  2. the frozen failure probe on it (12_prescreen_transfer.py ->
#     results/prescreen-transfer-v2);
#  3. prescreen-bragg2: the in-loop pre-screen (17_prescreen_loop.py
#     --prompt v2), 3 shards, once llamea-fixed has finished.
# Each GPU job goes to the allowed GPU (default "0 2 3") with the most free
# memory.  setsid nohup bash scripts/run_bragg_v2_single.sh > $MI_CACHE/logs/exp05_bragg_v2_single.log 2>&1 &
set -u
GPUS=${1:-0 2 3}
cd "$(dirname "$0")/../../../.."  # BLADE root
export MI_CACHE=${MI_CACHE:-$HOME/.cache/blade-mi}
source experiments/mi/env.sh >/dev/null 2>&1
export MLFLOW_DISABLE_AGENT_HINT=1
S=experiments/mi/exp05_steering/scripts
L=$MI_CACHE/logs
gpu() {  # the allowed GPU with the most free memory, if >= 25 GB
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits |
    awk -F', ' -v ok=" $GPUS " 'index(ok, " " $1 " ") && $2 >= 25000' |
    sort -t, -k2 -nr | head -1 | cut -d, -f1
}
wait_gpu() { until g=$(gpu) && [ -n "$g" ]; do sleep 120; done; echo $g; }
step() { echo "$(date -u) $*"; }
g=$(wait_gpu); step "1. transfer-bragg-v2 on GPU $g"
CUDA_VISIBLE_DEVICES=$g .venv/bin/python -X faulthandler $S/10_transfer.py \
  --tag transfer-bragg-v2 --phase both --eval-workers 16 > $L/exp05_transfer-bragg-v2.log 2>&1 || { step "transfer failed"; exit 1; }
g=$(wait_gpu); step "1b. activations on GPU $g"
CUDA_VISIBLE_DEVICES=$g .venv/bin/python $S/11_transfer_analyze.py --tag transfer-bragg-v2 --stage acts \
  > $L/exp05_transfer-bragg-v2_acts.log 2>&1 || { step "acts failed"; exit 1; }
.venv/bin/python $S/11_transfer_analyze.py --tag transfer-bragg-v2 --stage report \
  > $L/exp05_transfer-bragg-v2_report.log 2>&1 || step "report failed"
step "2. probe transfer"
.venv/bin/python $S/12_prescreen_transfer.py --bragg-tag transfer-bragg-v2 --out prescreen-transfer-v2 \
  > $L/exp05_prescreen-transfer-v2.log 2>&1 || step "probe transfer failed"
running() { ps -eo args | grep -E '^\S*python\S* .*05_llamea\.py --tag llamea-fixed ' | grep -vq grep; }
while running; do sleep 300; done
for k in 0 1 2; do
  g=$(wait_gpu); step "3. prescreen-bragg2 shard $k on GPU $g"
  CUDA_VISIBLE_DEVICES=$g .venv/bin/python -X faulthandler $S/17_prescreen_loop.py --prompt v2 \
    --shard $k --n-shards 3 > $L/exp05_prescreen-bragg2_$k.log 2>&1 &
  sleep 180
done
wait
.venv/bin/python $S/17_prescreen_loop.py --prompt v2 --analyze > $L/exp05_prescreen-bragg2_analyze.log 2>&1
step "all done"
