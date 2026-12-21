import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from iohblade.utils import (
    OverBudgetException,
    aoc_logger,
    bootstrap_ci,
    class_info,
    cliffs_delta,
    code_compare,
    compare_auc,
    convert_to_serializable,
    correct_aoc,
    first_class_name,
    is_jsonable,
    paired_cohens_d,
)


def test_code_helpers():
    distance = code_compare("print('Hello')", "print('Hello')\nprint('One more')")
    assert 0.0 <= distance <= 1.0
    code = """
class my_class:
    \"\"\"A simple class example.\"\"\"
    def __init__(self):
        pass
"""
    assert first_class_name(code) == "my_class"
    assert class_info(code)[1] == "A simple class example."
    # Code that does not parse falls back to a regular expression.
    broken = 'class Algo:\n    """Doc line."""\n    def f(:\n'
    assert class_info(broken) == ("Algo", "Doc line.")
    assert class_info("def f(:") == (None, None)


def test_serialisation_helpers():
    assert is_jsonable({"a": 1})
    assert not is_jsonable({1, 2, 3})
    data = {
        "a": np.int32(5),
        "b": np.float64(3.14),
        "arr": np.array([1, 2, 3]),
        "normal": "string",
    }
    assert convert_to_serializable(data) == {
        "a": 5,
        "b": 3.14,
        "arr": [1, 2, 3],
        "normal": "string",
    }
    assert convert_to_serializable({"s": {1}}) == {"s": "{1}"}


def test_aoc_logger_and_correct_aoc():
    assert aoc_logger(10).transform(100.0) == pytest.approx(2.0)  # log scale
    with pytest.raises(OverBudgetException):
        aoc_logger(5)(SimpleNamespace(evaluations=6, raw_y_best=0.0))

    log = aoc_logger(10, lower=0.0, upper=10.0, scale_log=False)
    assert log.transform(5.0) == 5.0
    log(SimpleNamespace(evaluations=1, raw_y_best=5.0))
    assert log.aoc == pytest.approx(0.5)
    func = SimpleNamespace(
        state=SimpleNamespace(
            current_best_internal=SimpleNamespace(y=2.0), evaluations=1
        )
    )
    # 1 logged evaluation at 0.5, 9 remaining evaluations at 2/10
    assert correct_aoc(func, log, 10) == pytest.approx(1 - (0.5 + 9 * 0.2) / 10)
    pickle.loads(pickle.dumps(log.transform))  # no lambda


def test_statistics():
    assert cliffs_delta([1, 2], [3, 4]) == -1.0
    assert paired_cohens_d([2, 4, 7], [1, 3, 5]) == pytest.approx(2.309, rel=1e-3)
    diff = np.array([1.0, 2.0, 3.0])
    ci_low, ci_high = bootstrap_ci(diff, n_boot=1000, alpha=0.1, rng=123)
    assert ci_low < diff.mean() < ci_high


def _auc_logger(rows, minimisation=None):
    class Logger:
        def get_methods_problems(self):
            return ["a", "b"], ["p"]

        def get_problem_data(self, problem_name):
            return pd.DataFrame(rows)

        if minimisation is not None:

            def get_minimisation(self, problem_name):
                return minimisation

    return Logger()


def test_compare_auc_follows_direction_and_ignores_failures():
    # Minimisation (#202): method a reaches 1.0, method b stays at 5.0; a
    # failed evaluation (inf) must not count as 0, the best value.
    rows = []
    for seed in (1, 2, 3):
        for idx, (fa, fb) in enumerate([(5.0, 5.0), (1.0, np.inf), (1.0, 5.0)]):
            rows.append({"method_name": "a", "seed": seed, "_id": idx, "fitness": fa})
            rows.append({"method_name": "b", "seed": seed, "_id": idx, "fitness": fb})
    result = compare_auc(
        _auc_logger(rows, minimisation=True),
        "a",
        "b",
        budget=3,
        test="ttest",
        n_boot=50,
    )
    row = result.iloc[0]
    assert bool(row["minimisation"])
    # a: 5,1,1 -> trapezoid 4.0 ; b: 5,5,5 -> 10.0 (lower is better)
    assert row["mean_auc_a"] == pytest.approx(4.0)
    assert row["mean_auc_b"] == pytest.approx(10.0)


def test_compare_auc_carries_last_value_to_budget():
    rows = [
        {"method_name": "a", "seed": 1, "_id": 0, "fitness": 2.0},
        {"method_name": "b", "seed": 1, "_id": 0, "fitness": 1.0},
        {"method_name": "b", "seed": 1, "_id": 1, "fitness": 1.0},
        {"method_name": "b", "seed": 1, "_id": 2, "fitness": 1.0},
        {"method_name": "a", "seed": 2, "_id": 0, "fitness": 2.0},
        {"method_name": "b", "seed": 2, "_id": 0, "fitness": 1.0},
    ]
    result = compare_auc(_auc_logger(rows), "a", "b", budget=3, test="ttest", n_boot=50)
    # a stopped after one evaluation: its 2.0 is carried to evaluation 3.
    assert result.iloc[0]["mean_auc_a"] == pytest.approx(4.0)


def test_compare_auc_pairs_by_seed_with_several_llms():
    # Method a ran seed 1 with two LLMs; method b ran seeds 1 and 2. The
    # paired comparison must use seed 1 only, with a's two LLM runs averaged.
    rows = [
        {"method_name": "a", "llm_name": "x", "seed": 1, "_id": 0, "fitness": 2.0},
        {"method_name": "a", "llm_name": "y", "seed": 1, "_id": 0, "fitness": 4.0},
        {"method_name": "b", "llm_name": "x", "seed": 1, "_id": 0, "fitness": 1.0},
        {"method_name": "b", "llm_name": "x", "seed": 2, "_id": 0, "fitness": 9.0},
    ]
    result = compare_auc(_auc_logger(rows), "a", "b", budget=2, test="ttest", n_boot=50)
    row = result.iloc[0]
    assert row["n_seeds"] == 1
    assert row["mean_auc_a"] == pytest.approx(3.0)  # mean of 2.0 and 4.0 over 1 step
    assert row["mean_auc_b"] == pytest.approx(1.0)
