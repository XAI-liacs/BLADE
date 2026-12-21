"""Tests for iohblade.fitness.Fitness."""

import math
import pickle

import pytest

from iohblade.fitness import Fitness


def test_construction_access_and_round_trip():
    empty = Fitness()
    assert list(empty.keys()) == []
    assert math.isnan(float(empty))
    assert repr(empty) == "Fitness()"

    data = {"b": 2.0, "a": 1.0}
    f = Fitness(data)
    data["a"] = 99.0  # the input dict is copied
    assert f["a"] == 1.0 and f["b"] == 2.0
    assert math.isnan(f["missing"])
    assert f.to_vector() == [1.0, 2.0]  # sorted by objective name
    assert "a" in repr(f) and "1.0" in repr(f)
    f["c"] = 3.0
    assert f["c"] == 3.0

    assert Fitness.from_dict(f.to_dict()) == f
    assert pickle.loads(pickle.dumps(f)) == f


def test_float_and_equality():
    assert float(Fitness({"f1": 2.0, "f2": 4.0})) == pytest.approx(3.0)
    assert math.isnan(float(Fitness({"f1": 1.0, "f2": float("nan")})))
    assert Fitness({"f1": 1.0, "f2": 2.0}) == Fitness({"f1": 1.0, "f2": 2.0})
    assert Fitness({"f1": 1.0}) != Fitness({"f1": 2.0})
    assert Fitness({"f1": 1.0}) != 1.0


# a < b: a strictly dominates b under minimisation; a > b under maximisation.
BETTER = Fitness({"f1": 1.0, "f2": 1.0})
WORSE = Fitness({"f1": 2.0, "f2": 2.0})
LEFT = Fitness({"f1": 1.0, "f2": 3.0})
RIGHT = Fitness({"f1": 3.0, "f2": 1.0})


@pytest.mark.parametrize(
    "a, b, lt, le",
    [
        (BETTER, WORSE, True, True),
        (WORSE, BETTER, False, False),
        (BETTER, Fitness(BETTER.to_dict()), False, True),  # equal
        # Incomparable: neither dominates, but __le__ holds both ways (each
        # is strictly better on some objective).
        (LEFT, RIGHT, False, True),
        (RIGHT, LEFT, False, True),
    ],
    ids=["dominates", "dominated", "equal", "incomparable", "incomparable-rev"],
)
def test_pareto_dominance_minimisation(a, b, lt, le):
    assert (a < b) is lt
    assert (a <= b) is le


def test_pareto_dominance_maximisation():
    assert WORSE > BETTER and not BETTER > WORSE
    assert not LEFT > RIGHT and not RIGHT > LEFT
    assert BETTER >= BETTER
