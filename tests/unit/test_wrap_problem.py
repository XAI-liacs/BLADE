from iohblade import Solution, wrap_problem
from iohblade.problem import WrappedProblem


def dummy_eval(problem, solution):
    solution.set_scores(1.23, "ok")
    return solution


def test_wrap_problem_creates_instance():
    p = wrap_problem(
        dummy_eval,
        name="Wrapped",
        eval_timeout=5,
        training_instances=[1],
        test_instances=[2],
        dependencies=["numpy"],
        imports="import numpy as np",
        task_prompt="Do task",
        example_prompt="Example code",
    )
    s = Solution()
    res = p.evaluate(s)
    assert res.fitness == 1.23
    assert p.name == "Wrapped"
    assert p.task_prompt == "Do task"
    assert p.example_prompt == "Example code"
    d = p.to_dict()
    assert d["name"] == "Wrapped"
    # the default timeout is the same for both ways of building one
    assert (
        wrap_problem(dummy_eval).eval_timeout == WrappedProblem(dummy_eval).eval_timeout
    )


def _score(solution, value):
    solution.set_scores(value, "ok")
    return solution


def test_wrapped_problem_signatures():
    def with_self(self, solution):
        assert isinstance(self, WrappedProblem)
        return _score(solution, 2.0)

    def with_defaults(problem, solution, extra=3.0):
        assert isinstance(problem, WrappedProblem)
        return _score(solution, extra)

    def only_solution(solution):
        return _score(solution, 4.0)

    def solution_with_optional_argument(solution, logger=None):
        assert logger is None
        return _score(solution, 5.0)

    for func, expected in [
        (with_self, 2.0),
        (with_defaults, 3.0),
        (only_solution, 4.0),
        (solution_with_optional_argument, 5.0),
    ]:
        assert wrap_problem(func).evaluate(Solution()).fitness == expected
