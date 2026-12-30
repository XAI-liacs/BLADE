"""Local 30D CEC2005 ELA or combined experiment with Qwen through Ollama."""

import argparse
import time
from pathlib import Path

# Import the original runner first so it sets thread limits before NumPy loads.
from run_rule_driven4 import CEC2005_FUNCTION_IDS, MUTATION_PROMPTS, build_problems

import ollama

from iohblade.experiment import Experiment
from iohblade.llm import Ollama_LLM
from iohblade.loggers import ExperimentLogger
from iohblade.methods import LLaMEA
from iohblade.problems.cec2005_rules import RULE_VARIANTS, load_ela

MODEL = "qwen3.8:27b"
RESULTS_PREFIX = "results/rule-driven-ollama-qwen3.8-27b-5seed-cec2005"


class LocalQwen(Ollama_LLM):
    """Keep thinking disabled without modifying the shared LLM adapter."""

    def _query(self, session_messages, max_retries=5, default_delay=10, **options):
        for attempt in range(max_retries + 1):
            try:
                response = self.client.chat(
                    model=self.model,
                    messages=session_messages,
                    think=False,
                    options=options,
                )
                return response["message"]["content"]
            except ollama.ResponseError as error:
                if attempt == max_retries or error.status_code not in (429, 500, 503):
                    raise
                time.sleep(default_delay * (attempt + 1))

    def get_config(self):
        config = super().get_config()
        config[0]["config"]["think"] = False
        return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-set", choices=("ela", "combined"), default="combined")
    parser.add_argument("--rules", choices=RULE_VARIANTS, default="main")
    parser.add_argument("--port", type=int, default=11434)
    parser.add_argument("--jobs", type=int, default=4, help="Parallel runs (default 4)")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")

    measurements = load_ela(
        Path(__file__).with_name("cec2005_ela.csv"), CEC2005_FUNCTION_IDS
    )
    llm = LocalQwen(model=MODEL, port=args.port)
    try:
        models = llm.client.list().models
    except (ConnectionError, ollama.ResponseError) as error:
        parser.error(f"Cannot reach local Ollama on port {args.port}: {error}")
    if not any(model.model == MODEL for model in models):
        parser.error(f"{MODEL} is missing from local Ollama on port {args.port}")

    budget = 100
    method = LLaMEA(
        llm,
        budget=budget,
        name="LLaMEA",
        mutation_prompts=MUTATION_PROMPTS,
        n_parents=4,
        n_offspring=16,
        elitism=False,
    )
    logger = ExperimentLogger(f"{RESULTS_PREFIX}-{args.feature_set}-{args.rules}")
    problems = build_problems(
        logger,
        debug=True,
        rule_variant=args.rules,
        feature_set=args.feature_set,
        measurements=measurements,
    )
    experiment = Experiment(
        methods=[method],
        problems=problems,
        seeds=[1, 2, 3, 4, 5],
        show_stdout=False,
        log_stdout=True,
        exp_logger=logger,
        budget=budget,
        n_jobs=args.jobs,
    )
    experiment()


if __name__ == "__main__":
    main()
