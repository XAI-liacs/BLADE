"""A scripted run shared by the original HiFo-Prompt and BLADE's port.

``data/hifo_parity.json`` holds what the original code did in this run. To
record it again, clone https://github.com/Challenger-XJTU/HiFo-Prompt, check
out the commit in ``COMMIT`` and run (joblib is needed)::

    uv run --with joblib python -m tests.unit.hifo_parity <clone>
"""

import hashlib
import json
import random
import sys
import tempfile
from pathlib import Path

import numpy as np

from iohblade.llm import LLM
from iohblade.problem import Problem

COMMIT = "e64ce9edbfb4c8ebffd652b785b0c87261785586"
FIXTURE = Path(__file__).parent / "data" / "hifo_parity.json"
SEED = 2024
POP_SIZE = 4
GENERATIONS = 6
BUDGET = 2 * POP_SIZE + GENERATIONS * 5 * POP_SIZE

EXAMPLE = """
```python
class RandomSearch:
    def __init__(self, budget, dim):
        self.budget = budget

    def __call__(self, func):
        return f_opt, x_opt
```
"""


def reply(i: int, prompt: str) -> str:
    """The ``i``-th reply: mostly new code, with some awkward cases."""
    if prompt.startswith("The following are"):
        return (
            f"Principles:\n- Principle{i} alpha{i} beta{i} gamma{i}\n- short\n"
            f"  - Another{i % 9} delta{i % 9} epsilon{i % 9} zeta{i}\n"
        )
    if i % 11 == 5:
        return "I cannot help with that."
    number = 3 if i % 7 == 3 else i  # sometimes the same code again
    # Few distinct descriptions in part of the run, for the diversity rule.
    text = "Same idea" if 60 < i < 110 else f"Idea {i % 13}"
    return (
        f"{{{text}}}\n```python\nimport numpy as np\n\nclass Algo{number}:\n"
        "    def __call__(self, func):\n        return f_opt, x_opt\n```"
    )


def score(j: int) -> float | None:
    """Objective (minimised) of the ``j``-th evaluation, None if it fails."""
    if j % 6 == 4:
        return None
    # Slowly improving, with plateaus and ties.
    return round(10 - (j // 25) * 1.5 + ((j * 7919) % 23) / 4, 6)


class ScriptedLLM(LLM):
    def __init__(self):
        super().__init__("", "scripted")
        self.prompts: list[str] = []

    def _query(self, session_messages, **kwargs):
        prompt = session_messages[-1]["content"]
        self.prompts.append(prompt)
        return reply(len(self.prompts), prompt)

    def get_config(self):
        return {}


class ScriptedProblem(Problem):
    def __init__(self, minimisation: bool = True):
        super().__init__(name="scripted")
        self.minimisation = minimisation
        self.task_prompt = "TASK"
        self.example_prompt = EXAMPLE
        self.format_prompt = "FORMAT"
        self.calls = 0

    def __call__(self, solution, logger=None):
        value = score(self.calls)
        self.calls += 1
        if value is None:
            return solution.set_scores(self.failure_fitness(), "failed", "error")
        return solution.set_scores(value if self.minimisation else -value)

    def evaluate(self, solution):
        return self(solution)

    def test(self, solution):
        return solution

    def to_dict(self):
        return {}

    def get_config(self):
        return {}


def digest(prompts: list[str]) -> list[str]:
    return [hashlib.sha256(p.encode()).hexdigest()[:16] for p in prompts]


def pool_state(pool) -> dict[str, list]:
    return {
        tip: [
            s["used_count"],
            round(s["effectiveness"], 9),
            s["last_used_generation"],
        ]
        for tip, s in pool.tip_stats.items()
    }


def record_original(clone: str) -> dict:
    """Run the original code on the script and record what it does."""
    from iohblade.methods.eoh import _BladePrompts

    sys.path.insert(0, str(Path(clone) / "hifo" / "src"))
    from hifo.methods.hifo import hifo, hifo_evolution, hifo_interface_EC
    from hifo.methods.management import pop_greedy
    from hifo.methods.selection import prob_rank
    from hifo.utils.getParas import Paras

    llm = ScriptedLLM()
    record: dict = {"commit": COMMIT, "seed": SEED}

    class Interface:
        def __init__(self, *args):
            pass

        def get_response(self, prompt):
            return llm.query([{"role": "user", "content": prompt}])

    class Prob:
        prompts = _BladePrompts(ScriptedProblem())
        calls = 0

        def evaluate(self, code):
            self.calls += 1
            return score(self.calls - 1)

    hifo_evolution.InterfaceLLM = Interface
    hifo_interface_EC.time.sleep = lambda seconds: None
    original = hifo_interface_EC.InterfaceEC.get_offspring

    def get_offspring(self, pop, operator):
        result = original(self, pop, operator)
        # The state after the last offspring (before the last extraction).
        record["pool"] = pool_state(self.insight_pool)
        record["counters"] = [
            self.navigator.stagnation_count,
            self.navigator.improvement_count,
        ]
        record["n_prompts"] = len(llm.prompts)
        return result

    hifo_interface_EC.InterfaceEC.get_offspring = get_offspring
    with tempfile.TemporaryDirectory() as out:
        for sub in ("pops", "pops_best"):
            (Path(out) / "results" / sub).mkdir(parents=True)
        paras = Paras()
        paras.set_paras(
            method="hifo",
            ec_pop_size=POP_SIZE,
            ec_n_pop=GENERATIONS,
            exp_n_proc=1,
            exp_output_path=out,
        )
        problem = Prob()
        method = hifo.HiFo(paras, problem, prob_rank, pop_greedy)
        random.seed(SEED)
        np.random.seed(SEED)
        method.run()
        last = f"population_generation_{GENERATIONS}.json"
        population = json.loads((Path(out) / "results" / "pops" / last).read_text())
    record["evaluations"] = problem.calls
    record["population"] = [ind["objective"] for ind in population]
    record["prompts"] = digest(llm.prompts[: record.pop("n_prompts")])
    return record


if __name__ == "__main__":
    data = record_original(sys.argv[1])
    FIXTURE.write_text(json.dumps(data, indent=1) + "\n")
    print(f"{FIXTURE}: {data['evaluations']} evaluations")
