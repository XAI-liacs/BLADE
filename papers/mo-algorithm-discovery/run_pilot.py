"""Pilot (phase P1) of the MO algorithm-discovery study.

LLaMEA-MO on two BBOB_Pair problems in 10-D:

* (f10 Ellipsoid, f21 Gallagher 101 peaks): a cross-group pair, and
* (f10, f10'): an identity control (same function, disjoint instances),
  whose front measures the evaluation noise.

Usage (from the repository root)::

    uv run python papers/mo-algorithm-discovery/run_pilot.py \
        --backend ollama --model qwen3.8:27b

    uv run python papers/mo-algorithm-discovery/run_pilot.py \
        --backend vllm --model qwen3.8-27b \
        --base-url http://localhost:8000/v1

Results go to ``papers/mo-algorithm-discovery/results/pilot`` (restartable:
an existing folder is continued).
"""

import multiprocessing

multiprocessing.set_start_method("spawn", force=True)

import argparse
import os
from pathlib import Path

from iohblade.benchmarks.BBOB.bbob_pair import BBOB_Pair
from iohblade.experiment import Experiment
from iohblade.llm import Ollama_LLM, OpenAI_LLM
from iohblade.loggers import ExperimentLogger
from iohblade.methods import LLaMEA

HERE = Path(__file__).resolve().parent

PAIRS = [(10, 21), (10, 10)]


def make_llm(args):
    if args.backend == "ollama":
        return Ollama_LLM(args.model, port=args.port)
    return OpenAI_LLM(
        model=args.model,
        base_url=args.base_url,
        temperature=args.temperature,
        timeout=args.timeout,
        extra_body={"chat_template_kwargs": {"enable_thinking": args.thinking}},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["ollama", "vllm"], default="ollama")
    parser.add_argument("--model", default="qwen3.8:27b")
    parser.add_argument("--port", type=int, default=11434, help="Ollama port")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="vLLM: enable the model's thinking mode (off by default: with "
        "Qwen3.8-27B on T4s a thinking answer took > 10 min)",
    )
    parser.add_argument("--budget", type=int, default=200)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--dim", type=int, default=10)
    parser.add_argument("--out", default=str(HERE / "results" / "pilot"))
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    problems = []
    for fid_a, fid_b in PAIRS:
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
    llm = make_llm(args)
    method = LLaMEA(llm, budget=args.budget, name="LLaMEA-MO", variant="mo")
    logger = ExperimentLogger(str(out))
    experiment = Experiment(
        methods=[method],
        problems=problems,
        runs=args.runs,
        budget=args.budget,
        exp_logger=logger,
        n_jobs=args.n_jobs,
    )
    print(f"Pilot: {len(PAIRS)} pairs x {args.runs} runs, budget {args.budget},")
    thinking = f", thinking={args.thinking}" if args.backend == "vllm" else ""
    print(f"{args.dim}-D, LLM {args.backend}:{args.model}{thinking}")
    print(f"results in {out}")
    experiment()


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
