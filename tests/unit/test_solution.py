import math
import pickle
import traceback

import numpy as np
import pytest

from iohblade import Fitness, Solution


def test_solution_initialization_and_copy():
    s = Solution(code="print('Hello')", name="MyAlgo", description="A test algo")
    assert (s.code, s.name, s.description) == (
        "print('Hello')",
        "MyAlgo",
        "A test algo",
    )
    assert math.isnan(s.fitness)
    s2 = s.copy()
    assert s2.name == s.name and s2.code == s.code
    assert s2.id != s.id
    assert s2.parent_ids == [s.id]
    assert s2.generation == s.generation + 1


@pytest.mark.parametrize(
    "fitness",
    [1.5, Fitness({"speed": 0.8, "quality": -0.95})],
    ids=["scalar", "multiobjective"],
)
def test_solution_dict_and_pickle_round_trip(fitness):
    s = Solution(
        code="x = 1",
        name="A",
        description="D",
        task_prompt="Solve it",
        parent_ids=["p"],
    )
    s.set_scores(fitness, "fine", "")
    s.add_metadata("key", "value")
    d = s.to_dict()
    if isinstance(fitness, Fitness):
        # serialised as a plain dict, rebuilt as a Fitness
        assert d["fitness"] == {"speed": 0.8, "quality": -0.95}

    from_dict = Solution()
    from_dict.from_dict(d)
    # Problem.__call__ pickles solutions for the evaluation subprocess.
    unpickled = pickle.loads(pickle.dumps(s))
    for restored in (from_dict, unpickled):
        assert restored.to_dict() == d
        assert restored.task_prompt == "Solve it"
        assert restored.get_metadata("key") == "value"
        assert type(restored.fitness) is type(fitness)
        if isinstance(fitness, Fitness):
            # Pareto comparisons must work, not fail on a plain dict.
            assert not (restored.fitness < restored.fitness)


def test_fitness_is_valid():
    s = Solution()
    assert not s.fitness_is_valid()
    for fitness, valid in [
        (0.5, True),
        (float("inf"), False),
        (float("-inf"), False),
        (Fitness({"distance": 788, "fuel": 917}), True),
        (Fitness({"distance": 788, "fuel": float("inf")}), False),
        (Fitness({"distance": 788, "fuel": float("nan")}), False),
    ]:
        s.set_scores(fitness, "feedback")
        assert s.fitness_is_valid() is valid, fitness


# --------------------------------------------------------------------------
# set_scores error messages
# --------------------------------------------------------------------------


def _raise_in_candidate(code, name="Candidate"):
    """Run ``code`` like a benchmark does and return the raised exception."""
    ns = {"np": np}
    try:
        exec(compile(code, name, "exec"), ns, ns)
    except Exception as e:  # noqa: BLE001 - we want the exception itself
        return e
    raise AssertionError("code did not raise")


def test_set_scores_error_points_at_the_candidate_line():
    # The last frame is in numpy, the candidate frame is further up.
    code = "import numpy as np\nnp.linalg.inv(np.zeros((2, 2)))\n"
    err = _raise_in_candidate(code)
    assert traceback.extract_tb(err.__traceback__)[-1].filename != "Candidate"
    s = Solution(code=code, name="Candidate")
    s.set_scores(-np.inf, "bad", err)
    assert s.error.startswith("LinAlgError: Singular matrix")
    assert "On line 2: np.linalg.inv(np.zeros((2, 2)))" in s.error

    # code compiled as "<string>" by a nameless solution
    code = "a = 1\nb = a / 0\n"
    s = Solution(code=code, name="")
    s.set_scores(-np.inf, "bad", _raise_in_candidate(code, name="<string>"))
    assert s.error.startswith("ZeroDivisionError: division by zero")
    assert "On line 2: b = a / 0" in s.error


def test_set_scores_error_outside_the_candidate_and_stale_errors():
    # A validity check of the benchmark itself, not candidate code (raised
    # explicitly: pytest rewrites assert statements in test modules).
    try:
        raise AssertionError("colouring is invalid")
    except AssertionError as e:
        err = e
    s = Solution(code="x = 1\n", name="Candidate")
    s.set_scores(-np.inf, "bad", err)
    assert s.error == "AssertionError: colouring is invalid"

    s.set_scores(-np.inf, "bad", ValueError("not a number"))  # no traceback
    assert s.error == "ValueError: not a number"
    s.set_scores(1.0, "good")
    assert s.error == ""
    s.set_scores(-np.inf, "bad", "a message")
    assert s.error == "a message"
    s.set_scores(2.0, "good", "")
    assert s.error == ""


# --------------------------------------------------------------------------
# set_operator
# --------------------------------------------------------------------------


def test_set_operator_stores_plain_text_and_id():
    from llamea.operator import Operator

    # LLaMEA passes (Operator, *parent_ids).
    op = Operator(prompt="Refine the algorithm.", name="refine")
    s = Solution()
    s.set_operator((op, "p1", "p2"))
    assert s.operator.endswith("with parents: ('p1', 'p2').")
    assert s.operator_id == op.id
    # Only plain data is left, so the evaluation subprocess (which has no
    # llamea installed) can unpickle it.
    assert b"llamea" not in pickle.dumps(s)
    assert pickle.loads(pickle.dumps(s)).operator_id == op.id
    assert s.copy().operator_id == op.id
    # a plain operator set later does not keep the old id
    s.set_operator("crossover")
    assert s.operator_id is None

    plain = Solution()
    plain.set_operator("crossover")
    assert plain.operator == "crossover"
    assert plain.operator_id is None

    # a state pickled before operator_id existed
    state = Solution().to_dict()
    del state["operator_id"]
    old = Solution.__new__(Solution)
    old.__setstate__(state)
    assert old.operator_id is None
