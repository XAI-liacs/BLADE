"""LLaMEA and EoH keep the context a problem adds to its prompt in
``get_prompt()`` (the other methods are covered in test_prompt_utils.py)."""

from types import SimpleNamespace

from iohblade.methods.prompt_utils import task_prompt_with_context

# The photonics fixture stubs PyMoosh when it is missing.
from .test_benchmark_scores_bbob import photonics_module  # noqa: F401


def _problem_with_context():
    """A problem whose ``get_prompt()`` adds context to ``task_prompt``, as
    the photonics problems add their description and algorithmic insights."""
    return SimpleNamespace(
        name="p",
        task_prompt="TASK",
        example_prompt="EXAMPLE",
        format_prompt="FORMAT",
        get_prompt=lambda: "TASK DESCRIPTION EXAMPLE INSIGHTS FORMAT",
        minimisation=True,
        dependencies=["numpy>=2"],
        get_config=lambda: {"tags": []},
    )


def test_llamea_prompt_keeps_problem_context(monkeypatch):
    from iohblade.methods import LLaMEA

    seen = {}
    monkeypatch.setattr(
        "llamea.llamea.LLaMEA.run",
        lambda self: seen.setdefault("prompt", self.task_prompt),
    )
    LLaMEA(SimpleNamespace(model="m"), budget=5)(_problem_with_context())
    assert "DESCRIPTION" in seen["prompt"] and "INSIGHTS" in seen["prompt"]


def test_eoh_prompt_keeps_problem_context():
    from iohblade.methods.eoh import _BladePrompts

    prompts = _BladePrompts(_problem_with_context())
    assert "DESCRIPTION" in prompts.get_task()


def test_task_prompt_with_context(photonics_module):  # noqa: F811
    from iohblade.benchmarks import MA_BBOB

    problem = MA_BBOB(dims=[2], training_instances=[0])
    assert task_prompt_with_context(problem) is problem.task_prompt

    problem = photonics_module.Photonics(None, problem_type="bragg")
    prompt = task_prompt_with_context(problem)
    assert problem.task_prompt.strip() in prompt
    assert problem.description_prompt.strip() in prompt
    assert problem.extra_prompt.strip() in prompt
    assert problem.example_prompt.strip() not in prompt
