#!/bin/bash
# Review follow-up (preregistration/PREREG_confirm.md): llamea-confirm,
# control / adaptive / adaptive_prompt / temp11 on seeds 316-339, budget
# 200, MA-BBOB. Starts the shards one by one, each on an allowed GPU
# (default "2 3") as soon as one has >= 25 GB free. Re-running resumes
# (finished runs are skipped). JOBS="tag:n_shards ..." selects the campaign.
#   setsid nohup bash scripts/run_confirm.sh \
#     > $MI_CACHE/logs/exp05_confirm.log 2>&1 &
set -u
GPUS=${1:-2 3}
cd "$(dirname "$0")/../../../.."  # BLADE root
export MI_CACHE=${MI_CACHE:-$HOME/.cache/blade-mi}
source experiments/mi/env.sh >/dev/null 2>&1
export MLFLOW_DISABLE_AGENT_HINT=1
S=experiments/mi/exp05_steering/scripts
JOBS=${JOBS:-"llamea-confirm:6"}  # e.g. JOBS="llamea-combo:4"
MIN_FREE_MB=${MIN_FREE_MB:-25000}  # e.g. 45000 for Qwen3-14B
free_gpu() {  # the allowed GPU with the most free memory, if >= MIN_FREE_MB
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits |
    awk -F', ' -v ok=" $GPUS " -v min="$MIN_FREE_MB" 'index(ok, " " $1 " ") && $2 >= min' |
    sort -t, -k2 -nr | head -1 | cut -d, -f1
}
for job in $JOBS; do
  TAG=${job%%:*}
  N=${job##*:}
  for k in $(seq 0 $((N - 1))); do
    until g=$(free_gpu) && [ -n "$g" ]; do sleep 120; done
    echo "$(date -u) $TAG shard $k on GPU $g"
    CUDA_VISIBLE_DEVICES=$g .venv/bin/python -X faulthandler $S/05_llamea.py \
      --tag $TAG --shard $k --n-shards $N > $MI_CACHE/logs/exp05_${TAG}_$k.log 2>&1 &
    sleep 180  # let the model load before measuring free memory again
  done
done
wait
echo "$(date -u) confirmation campaign done"
