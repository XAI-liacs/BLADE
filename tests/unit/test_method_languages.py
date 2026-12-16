"""Methods and the problem's language (multi-language Phase 3, issue #279).

No compilers are needed: the problems here only record what they get.
"""

import copy
import pickle

import pytest

from iohblade.benchmarks import BBOB_SBOX
from iohblade.config import ConfigError, load_plan
from iohblade.llm import LLM, LanguageLLM
from iohblade.method import check_languages, problem_language
from iohblade.methods import EoH, LLaMEA, RandomSearch

CPP = """\
#include "blade.hpp"
class Walk {
public:
    Walk(int budget, int dim) {}
    void operator()(blade::BlackBox& f) {}
};
BLADE_REGISTER(Walk)
"""


class ScriptedLLM(LLM):
    """Answers every query with a C++ algorithm; records the prompts."""

    def __init__(self):
        super().__init__("", "scripted")
        self.prompts = []

    def _query(self, session_messages, **kwargs):
        self.prompts.append(session_messages[-1]["content"])
        return f"# Description: A walk.\n# Code:\n```cpp\n{CPP}```\n"

    def get_config(self):
        return [{"model": self.model, "provider": "scripted"}]


class RecordingProblem:
    """A problem in C++ that scores every solution 0.5 (no compiling)."""

    language = "cpp"
    minimisation = False
    name = "recording"
    task_prompt = "Write a C++ optimiser.\n"
    example_prompt = f"An example:\n```cpp\n{CPP}```\n"
    format_prompt = "# Description: <text>\n# Code:\n```cpp\n<code>\n```\n"

    def __init__(self):
        self.solutions = []

    def get_prompt(self):
        return self.task_prompt + self.example_prompt + self.format_prompt

    def __call__(self, solution, logger=None):
        self.solutions.append(solution)
        solution.set_scores(0.5, f"{solution.name} scored 0.5")
        return solution


def test_problem_language_defaults_to_python():
    assert problem_language(object()) == "python"
    assert problem_language(BBOB_SBOX(name="x")) == "python"
    assert problem_language(BBOB_SBOX(name="x", language="golang")) == "go"


def test_random_search_asks_for_the_problem_language():
    llm, problem = ScriptedLLM(), RecordingProblem()
    best = RandomSearch(llm, budget=2)(problem)
    assert len(problem.solutions) == 2
    assert all(s.language == "cpp" for s in problem.solutions)
    assert best.name == "Walk" and "BLADE_REGISTER(Walk)" in best.code
    assert best.description == "A walk."


def test_llamea_asks_for_the_problem_language():
    llm, problem = ScriptedLLM(), RecordingProblem()
    LLaMEA(llm, budget=3, n_parents=1, n_offspring=1)(problem)
    assert len(problem.solutions) == 3
    assert all(s.language == "cpp" and s.name == "Walk" for s in problem.solutions)
    assert all("excellent C++ programmer" in p for p in llm.prompts)
    # LLaMEA shows the parent's code in a fence of the problem's language.
    mutation = llm.prompts[-1]
    assert "```cpp\n" + CPP.strip() in mutation
    assert "```python" not in mutation


def test_language_llm_passes_the_language_and_fixes_fences():
    llm = ScriptedLLM()
    wrapped = LanguageLLM(llm, "c++")
    assert wrapped.model == "scripted" and wrapped.language == "cpp"
    messages = [{"role": "user", "content": "Parent:\n```python\nx\n```\n"}]
    solution = wrapped.sample_solution(messages)
    assert solution.language == "cpp" and solution.name == "Walk"
    assert llm.prompts[-1] == "Parent:\n```cpp\nx\n```\n"
    assert messages[0]["content"].startswith("Parent:\n```python")  # not changed
    wrapped.query(messages)
    assert "```cpp" in llm.prompts[-1]
    # Python: the prompts are passed on unchanged.
    LanguageLLM(llm, "python").query(messages)
    assert llm.prompts[-1] == messages[0]["content"]
    # Copies and pickles keep working (LLaMEA pickles its state).
    assert copy.deepcopy(wrapped).language == "cpp"
    assert pickle.loads(pickle.dumps(wrapped)).llm.model == "scripted"


def test_check_languages_names_the_methods_that_can():
    llm = ScriptedLLM()
    problem = RecordingProblem()
    check_languages([RandomSearch(llm, 1), LLaMEA(llm, 1)], [problem])
    check_languages([EoH(llm, 1)], [BBOB_SBOX(name="py")])
    with pytest.raises(ValueError) as exc:
        check_languages([EoH(llm, 1)], [problem])
    message = str(exc.value)
    assert "asks for C++ code, but EoH only generates Python code" in message
    assert "LLaMEA" in message and "RandomSearch" in message


@pytest.mark.parametrize(
    "kwargs, reason",
    [
        ({"HPO": True}, "uses HPO"),
        ({"variant": "hpo"}, "uses HPO"),
        ({"variant": "bo"}, "Bayesian optimisation in Python"),
    ],
)
def test_llamea_options_that_need_python(kwargs, reason):
    method = LLaMEA(ScriptedLLM(), budget=2, **kwargs)
    assert method.supports_language("python")
    assert reason in method.language_error("rust")
    with pytest.raises(ValueError, match=reason):
        method(RecordingProblem())


def test_feature_guided_mutation_needs_python(monkeypatch):
    monkeypatch.setattr(
        "iohblade.methods.llamea.importlib.util.find_spec", lambda name: object()
    )
    method = LLaMEA(ScriptedLLM(), budget=2, feature_guided_mutation=True)
    assert "feature-guided mutation" in method.language_error("go")


def test_experiment_rejects_a_python_only_method(tmp_path):
    from iohblade.experiment import Experiment
    from iohblade.loggers import ExperimentLogger

    with pytest.raises(ValueError, match="EoH only generates Python"):
        Experiment(
            methods=[EoH(ScriptedLLM(), 1)],
            problems=[RecordingProblem()],
            runs=1,
            exp_logger=ExperimentLogger(str(tmp_path / "exp")),
        )


def test_yaml_points_at_the_language_parameter():
    data = {
        "experiment": {"output_dir": "results/x", "runs": 1, "budget": 2},
        "llms": {"a": {"provider": "dummy", "model": "m"}},
        "methods": [{"type": "eoh", "llm": "a"}, {"type": "random_search", "llm": "a"}],
        "problems": [
            {"type": "bbob_sbox", "name": "py"},
            {"type": "bbob_sbox", "name": "rs", "params": {"language": "rust"}},
        ],
    }
    with pytest.raises(ConfigError) as exc:
        load_plan(data, env={})
    issues = [str(i) for i in exc.value.issues]
    assert len(issues) == 1
    assert "problems[1].params.language" in issues[0]
    assert "EoH only generates Python code" in issues[0]
    data["methods"] = data["methods"][1:]
    plan = load_plan(data, env={})
    assert [p.language for p in plan.problems] == ["python", "rust"]
