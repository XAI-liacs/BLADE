"""Scoring of the Euclidean Steiner tree and graph colouring benchmarks.

Invalid outputs must get the worst fitness, and scores must reflect what
the harness itself computed (issue #203). Erdős minimum overlap is covered
in test_benchmark_seeds.py, the toy multi-objective problem in
test_toy_multiobjective.py.
"""

import math
import textwrap

import pytest

from iohblade.benchmarks.combinatorics.euclidian_steiner_tree import (
    EuclidianSteinerTree,
    Location,
)
from iohblade.benchmarks.combinatorics.graph_coloring import GraphColoring
from iohblade.solution import Solution

# ---------------------------------------------------------------- Steiner


@pytest.fixture
def triangle_steiner():
    problem = EuclidianSteinerTree(20)
    problem.points = {
        0: [
            Location(0, 0.0, 0.0),
            Location(1, 1.0, 0.0),
            Location(2, 0.5, math.sqrt(3) / 2),
        ]
    }
    return problem


def _steiner(points_expr: str) -> Solution:
    code = textwrap.dedent(f"""
        class Steiner:
            def __init__(self, points, tolerance):
                self.points = points

            def __call__(self):
                return {points_expr}
        """)
    return Solution(code=code, name="Steiner")


def test_steiner_scores_relative_to_minimum_spanning_tree(triangle_steiner):
    assert triangle_steiner.minimisation
    # The centroid of an equilateral triangle is its Fermat point.
    centroid = triangle_steiner.evaluate(_steiner(f"[[0.5, {math.sqrt(3) / 6!r}]]"))
    none = triangle_steiner.evaluate(_steiner("[]"))
    far = triangle_steiner.evaluate(_steiner("[[1e9, 1e9]]"))
    for result in (centroid, none, far):
        assert not result.error, result.feedback
    assert centroid.fitness == pytest.approx(math.sqrt(3) / 2)
    assert none.fitness == pytest.approx(1.0)
    assert far.fitness > 1  # minimisation: higher is worse


def test_steiner_non_finite_point_is_invalid(triangle_steiner):
    result = triangle_steiner.evaluate(_steiner("[[float('nan'), 0.5]]"))
    assert result.error
    assert result.fitness == math.inf


# --------------------------------------------------------- Graph colouring


def _coloring(body: str) -> Solution:
    code = "class GraphColoring:\n"
    code += "    def __init__(self, nodes, edges):\n"
    code += "        self.nodes = nodes\n"
    code += "        self.edges = edges\n\n"
    code += "    def __call__(self):\n"
    code += textwrap.indent(textwrap.dedent(body), " " * 8)
    return Solution(code=code, name="GraphColoring")


@pytest.mark.parametrize(
    "body",
    [
        # Adjacent nodes with the same colour.
        "return {n: 1 for n in self.nodes}\n",
        # One shared NaN object: passes `!=` on every edge in the old code.
        "nan = float('nan')\nreturn {n: nan for n in self.nodes}\n",
        # A missing node.
        "return {n: i + 1 for i, n in enumerate(self.nodes[1:])}\n",
        # Booleans are ints in Python but not colours.
        "return {n: i % 2 == 0 for i, n in enumerate(self.nodes)}\n",
        # Colours must be >= 1.
        "return {n: -i for i, n in enumerate(self.nodes)}\n",
        "return [1] * len(self.nodes)\n",
    ],
    ids=["conflict", "shared-nan", "missing-node", "bool", "zero-neg", "list"],
)
def test_coloring_invalid_outputs(body):
    problem = GraphColoring("1")
    result = problem.evaluate(_coloring(body))
    assert result.error, result.feedback
    assert result.fitness == math.inf


def test_coloring_valid_greedy_scores_number_of_colours():
    problem = GraphColoring("1")
    body = """
        import numpy as np
        neighbours = {n: set() for n in self.nodes}
        for u, v in self.edges:
            neighbours[u].add(v)
            neighbours[v].add(u)
        colours = {}
        for n in self.nodes:
            used = {colours[m] for m in neighbours[n] if m in colours}
            c = 1
            while c in used:
                c += 1
            colours[n] = np.int64(c)  # numpy integers are accepted
        return colours
        """
    result = problem.evaluate(_coloring(body))
    assert not result.error, result.feedback
    # Recompute the greedy colouring here to know the expected count.
    neighbours = {n: set() for n in problem.nodes}
    for u, v in problem.edges:
        neighbours[u].add(v)
        neighbours[v].add(u)
    colours = {}
    for n in problem.nodes:
        used = {colours[m] for m in neighbours[n] if m in colours}
        c = 1
        while c in used:
            c += 1
        colours[n] = c
    assert result.fitness == float(len(set(colours.values())))
