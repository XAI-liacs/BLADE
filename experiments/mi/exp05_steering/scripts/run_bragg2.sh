#!/bin/bash
# Review follow-up (preregistration/PREREG_bragg2.md). Waits until no
# llamea-fixed shard runs, then stage A (single-generation screen
# transfer-bragg2) on the first allowed GPU, applies the registered rule
# (unsteered initial failure rate <= 40%) and, if it passes, stage B
# (llamea-bragg2, 6 shards, via run_confirm.sh on the allowed GPUs).
#   setsid nohup bash scripts/run_bragg2.sh > $MI_CACHE/logs/exp05_bragg2.log 2>&1 &
set -u
GPUS=${1:-2 3}
cd "$(dirname "$0")/../../../.."  # BLADE root
export MI_CACHE=${MI_CACHE:-$HOME/.cache/blade-mi}
source experiments/mi/env.sh >/dev/null 2>&1
export MLFLOW_DISABLE_AGENT_HINT=1
S=experiments/mi/exp05_steering/scripts
running() { ps -eo args | grep -E '^\S*python\S* .*05_llamea\.py --tag llamea-fixed ' | grep -vq grep; }
# WAIT=0 starts stage A at once on the first GPU of the list (a GPU the
# fixed campaign does not use).
if [ "${WAIT:-1}" = 1 ]; then while running; do sleep 300; done; fi
echo "$(date -u) stage A"
G=${GPUS%% *}
CUDA_VISIBLE_DEVICES=$G .venv/bin/python -X faulthandler $S/10_transfer.py \
  --tag transfer-bragg2 --phase both --eval-workers 16 \
  > $MI_CACHE/logs/exp05_transfer-bragg2.log 2>&1 || { echo "stage A failed"; exit 1; }
RATE=$(.venv/bin/python - <<'PY'
import json, sys
sys.path.insert(0, "experiments/mi")
from common.paths import data_dir
rows = [json.loads(l) for l in open(data_dir("exp05_steering", "raw", "transfer-bragg2") / "init.jsonl")]
rows = [r for r in rows if r["condition"] == "none" and not r.get("infra")]
print(f"{sum(bool(r['failed']) for r in rows) / len(rows):.4f} {len(rows)}")
PY
)
echo "$(date -u) stage A: unsteered initial failure rate and n: $RATE (rule: <= 0.40)"
if .venv/bin/python -c "import sys; sys.exit(0 if float('${RATE%% *}') <= 0.40 else 1)"; then
  echo "$(date -u) rule passed; stage B"
  JOBS="llamea-bragg2:6" bash $S/run_confirm.sh "$GPUS"
  echo "$(date -u) stage B done"
else
  echo "$(date -u) rule failed; stage B not started"
fi
