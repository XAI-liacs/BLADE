"""Main experiment (phase P2) of the MO algorithm-discovery study.

LLaMEA-MO on the 15 BBOB_Pair problems of set A (EXPERIMENTAL_PLAN.md,
Sect. 4.2), 5 runs per pair, 10-D, 200 LLM calls per run (the pilot
settings).

The pairs are split into two shards so that two vLLM servers can serve them
in parallel; each shard is one ``Experiment`` with its own results folder::

    uv run python papers/mo-algorithm-discovery/run_main.py --shard 0 \
        --base-url http://localhost:8000/v1 --n-jobs 8
    uv run python papers/mo-algorithm-discovery/run_main.py --shard 1 \
        --base-url http://localhost:8001/v1 --n-jobs 6

Results go to ``papers/mo-algorithm-discovery/results/main/shard-<k>``
(restartable: an existing folder is continued).
"""

import os

# One BLAS/OpenMP thread per evaluation: the server is shared and many
# evaluations run in parallel.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import multiprocessing

multiprocessing.set_start_method("spawn", force=True)

import argparse
from pathlib import Path

from iohblade.benchmarks.BBOB.bbob_pair import BBOB_Pair
from iohblade.experiment import Experiment
from iohblade.llm import OpenAI_LLM
from iohblade.loggers import ExperimentLogger
from iohblade.methods import LLaMEA

HERE = Path(__file__).resolve().parent

CROSS_GROUP = [
    (3, 8), (3, 10), (3, 15), (3, 21), (8, 10),
    (8, 15), (8, 21), (10, 15), (10, 21), (15, 21),
]  # fmt: skip
WITHIN_GROUP = [(10, 12), (15, 17), (21, 22)]
IDENTITY = [(10, 10), (21, 21)]
PAIRS = CROSS_GROUP + WITHIN_GROUP + IDENTITY

# Shard 0 (4-GPU server) gets the headline pairs first, shard 1 (2-GPU
# server) one pair fewer.
SHARDS = [
    [(10, 21), (10, 10), (3, 15), (8, 21), (3, 10), (15, 21), (10, 12), (21, 21)],
    [(3, 8), (3, 21), (8, 10), (8, 15), (10, 15), (15, 17), (21, 22)],
]
assert sorted(SHARDS[0] + SHARDS[1]) == sorted(PAIRS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, choices=range(len(SHARDS)), required=True)
    parser.add_argument("--model", default="qwen3.8-27b")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--budget", type=int, default=200)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--dim", type=int, default=10)
    parser.add_argument("--out", default=str(HERE / "results" / "main"))
    args = parser.parse_args()

    out = Path(args.out) / f"shard-{args.shard}"
    out.mkdir(parents=True, exist_ok=True)
    pairs = SHARDS[args.shard]
    problems = []
    for fid_a, fid_b in pairs:
        ioh_dir = out / "ioh" / f"f{fid_a}_f{fid_b}"
        ioh_dir.mkdir(parents=True, exist_ok=True)
        problems.append(
            BBOB_Pair(
                fid_a=fid_a,
                fid_b=fid_b,
                dims=[args.dim],
                budget_factor=2000,
                eval_timeout=600,
                ioh_dir=str(ioh_dir),
            )
        )
    llm = OpenAI_LLM(
        model=args.model,
        base_url=args.base_url,
        temperature=args.temperature,
        timeout=args.timeout,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    method = LLaMEA(llm, budget=args.budget, name="LLaMEA-MO", variant="mo")
    experiment = Experiment(
        methods=[method],
        problems=problems,
        runs=args.runs,
        budget=args.budget,
        exp_logger=ExperimentLogger(str(out)),
        n_jobs=args.n_jobs,
    )
    print(f"Main, shard {args.shard}: pairs {pairs}")
    print(f"{args.runs} runs, budget {args.budget}, {args.dim}-D, {args.base_url}")
    print(f"results in {out}")
    experiment()


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
