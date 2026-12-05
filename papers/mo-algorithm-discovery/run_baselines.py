"""Baselines (phase P2) of the MO algorithm-discovery study.

Same LLM, budget, dimension and evaluation as the main MO runs
(``run_main.py``), see EXPERIMENTAL_PLAN.md, Sect. 4.3:

* ``so``: single-objective LLaMEA, (5+10) elitist as LLaMEA-MO, on

  - each of the 8 functions alone (SO-a / SO-b, reused across pairs;
    ``BBOB_Pair(objective="a")``, problem ``BBOB_SO_f<fid>``) and
  - the mean of the two scores of each of the 10 cross-group pairs (SO-mean;
    ``objective="mean"``, problem ``BBOB_Mean_f<a>_f<b>``),

  5 runs each (90 runs);
* ``rs``: BLADE's RandomSearch (independent LLM samples) on the 10
  cross-group pairs with both objectives, 3 runs each (30 runs); its front is
  the non-dominated filter of all samples.

Usage (one process per part, both may share a vLLM server)::

    uv run python papers/mo-algorithm-discovery/run_baselines.py --part so \
        --base-url http://localhost:8000/v1 --n-jobs 6
    uv run python papers/mo-algorithm-discovery/run_baselines.py --part rs \
        --base-url http://localhost:8000/v1 --n-jobs 2

Results go to ``papers/mo-algorithm-discovery/results/baselines/<part>``
(restartable: an existing folder is continued).
"""

import os

# One BLAS/OpenMP thread per evaluation: the server is shared.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import multiprocessing

multiprocessing.set_start_method("spawn", force=True)

import argparse
import sys
from pathlib import Path

from iohblade.benchmarks.BBOB.bbob_pair import BBOB_Pair
from iohblade.experiment import Experiment
from iohblade.llm import OpenAI_LLM
from iohblade.loggers import ExperimentLogger
from iohblade.methods import LLaMEA, RandomSearch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_main import CROSS_GROUP  # noqa: E402

#: The functions of set A and of the within-group controls.
SO_FUNCTIONS = [3, 8, 10, 15, 21, 12, 17, 22]
PARTS = {"so": 5, "rs": 3}  # runs per problem


def make_problem(out: Path, dim: int, **kwargs) -> BBOB_Pair:
    problem = BBOB_Pair(dims=[dim], budget_factor=2000, eval_timeout=600, **kwargs)
    ioh_dir = out / "ioh" / problem.name
    ioh_dir.mkdir(parents=True, exist_ok=True)
    problem.ioh_dir = str(ioh_dir)
    return problem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=sorted(PARTS), required=True)
    parser.add_argument("--model", default="qwen3.8-27b")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--budget", type=int, default=200)
    parser.add_argument("--runs", type=int, default=None)
    parser.add_argument("--n-jobs", type=int, default=6)
    parser.add_argument("--dim", type=int, default=10)
    parser.add_argument("--out", default=str(HERE / "results" / "baselines"))
    args = parser.parse_args()
    runs = args.runs or PARTS[args.part]

    out = Path(args.out) / args.part
    out.mkdir(parents=True, exist_ok=True)
    llm = OpenAI_LLM(
        model=args.model,
        base_url=args.base_url,
        temperature=args.temperature,
        timeout=args.timeout,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    if args.part == "so":
        problems = [
            make_problem(out, args.dim, fid_a=f, fid_b=f, objective="a")
            for f in SO_FUNCTIONS
        ] + [
            make_problem(out, args.dim, fid_a=a, fid_b=b, objective="mean")
            for a, b in CROSS_GROUP
        ]
        # (5+10) elitist, as the "mo" preset of LLaMEA-MO.
        method = LLaMEA(
            llm,
            budget=args.budget,
            name="LLaMEA-SO",
            n_parents=5,
            n_offspring=10,
            elitism=True,
        )
    else:
        problems = [
            make_problem(out, args.dim, fid_a=a, fid_b=b) for a, b in CROSS_GROUP
        ]
        method = RandomSearch(llm, budget=args.budget, name="RandomSearch")

    experiment = Experiment(
        methods=[method],
        problems=problems,
        runs=runs,
        budget=args.budget,
        exp_logger=ExperimentLogger(str(out)),
        n_jobs=args.n_jobs,
    )
    print(f"Baselines '{args.part}': {[p.name for p in problems]}")
    print(f"{runs} runs, budget {args.budget}, {args.dim}-D, {args.base_url}")
    print(f"results in {out}")
    experiment()


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
