import inspect
import textwrap
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from iohblade.misc.prepare_namespace import prepare_namespace, run_as_module
from iohblade.problem import Problem
from iohblade.solution import Solution


class GraphColoring(Problem):
    def __init__(self, benchmark_id: str, logger=None, eval_timeout: int = 300):
        """
        A Graph Colouring Benchmark focuses on assigning colours to all the nodes in undirected graph G(V,E), such that no two connecting
        nodes have the same colour.

        ## Args:
        - `benchmark_id: str` A string defining which benchmark to use from `./Graph_Coloring_Benchmarks`.
        - `logger: object`: An instance of one of the logger classes from `iohblade/loggers`.
        - `eval_timeout: int`: Seconds before an evaluation is stopped (default 300).
        """
        self.nodes: list[int] = []
        self.edges: list[tuple[int, int]] = []
        self.benchmark = ""
        self._load_data(benchmark_id)
        Problem.__init__(
            self,
            name=f"graph_coloring-gcol{self.benchmark}",
            logger=logger,
            eval_timeout=eval_timeout,
        )
        self.dependencies += ["scipy>=1.10"]
        self.minimisation = True

        self.task_prompt = textwrap.dedent(f"""
Write a python class with function `__call__`, that generates optimal Graph Coloring for a given set of vertices and edges.
- The class must initialise with 2 positional parameter:
    1. `nodes: list[int]`: A list of nodes id'd 1...{len(self.nodes)}.
    2. `edges: list[tuple[int, int]]`: A list of edges in the undirected graph denotes as (u, v) where u and v are one of the `nodes`.
- The `__call__` method must return:
    - `color_mapping : dict[int, int]`: A node -> color mapping, i.e. `color_mapping[node_id] = color_id.
        - Where color_id is `int`, in 1...n.
        - Every node must be coloured; a missing node or a non-integer colour makes the solution invalid.
- The optimisation goal is to minimise `n`, number of colours used, such that:
    - The assertion of color_mapping[u] != color_mapping[v] for all (u,v) pairs in `edges` stands.
- The returned fitness is going to be `len(set(color_mapping.values()))`.
""")
        self.example_prompt = textwrap.dedent("""
An example response can be
---
# Description:
Greedy colouring: give each node the smallest colour not used by its neighbours.
# Code:
```python
class GraphColoring:
    def __init__(self, nodes: list[int], edges: list[tuple[int, int]]):
        self.nodes = nodes
        self.edges = edges

    def __call__(self):
        neighbours = {node: set() for node in self.nodes}
        for u, v in self.edges:
            neighbours[u].add(v)
            neighbours[v].add(u)

        color_mapping = {}
        for node in self.nodes:
            used = {color_mapping[n] for n in neighbours[node] if n in color_mapping}
            color = 1
            while color in used:
                color += 1
            color_mapping[node] = color
        return color_mapping
```
""")
        self.format_prompt = textwrap.dedent("""
Give an excellent and novel algorithm to solve this task and also give it a
one-line description, describing the main idea. Give the response in the format:
# Description: <short-description>
# Code:
```python
<code>
```
""")

    def _load_data(self, benchmark_id: str):
        path = (
            Path(__file__)
            .resolve()
            .parent.joinpath(f"Graph_Coloring_Benchmarks/gcol{benchmark_id}.txt")
        )
        self.benchmark = benchmark_id
        data = []
        with open(path) as f:
            data = f.readlines()
        for datum in data:
            datum = datum.split()
            if len(datum) == 4:
                self.nodes = list(range(1, int(datum[2]) + 1))
            if len(datum) == 3:
                assert datum[0] == "e"
                u = int(datum[1])
                v = int(datum[2])
                self.edges.append((u, v))

    def _validate_coloring(self, coloring) -> None:
        """Check that `coloring` maps every node to an integer colour >= 1.

        Raises:
            ValueError: If the mapping is not a dict, misses a node, or has
                a colour that is not an integer (bool excluded) of at least 1.
        """
        if not isinstance(coloring, Mapping):
            raise ValueError(
                f"Expected a dict node -> colour, got {type(coloring).__name__}."
            )
        missing = [node for node in self.nodes if node not in coloring]
        if missing:
            raise ValueError(
                f"{len(missing)} node(s) have no colour, e.g. {missing[:5]}."
            )
        for node in self.nodes:
            color = coloring[node]
            if isinstance(color, (bool, np.bool_)) or not isinstance(
                color, (int, np.integer)
            ):
                raise ValueError(
                    f"Colour of node {node} must be an int, got {color!r} "
                    f"({type(color).__name__})."
                )
            if color < 1:
                raise ValueError(f"Colour of node {node} must be >= 1, got {color}.")

    def evaluate(self, solution: Solution, logger=None):
        code = solution.code
        name = solution.name if solution.name else "GraphColoring"
        try:
            compiled_code = compile(code, name, "exec")
            ns = prepare_namespace(code, self.dependencies)
            run_as_module(compiled_code, ns)
            cls = ns[name]
            coloring = cls(self.nodes, self.edges)()

            self._validate_coloring(coloring)
            for u, v in self.edges:
                colorU = coloring[u]
                colorV = coloring[v]
                if colorU == colorV:
                    raise ValueError(
                        f"Colours on nodes {u}, and {v} are same, while edge "
                        f"({u}, {v}) exists."
                    )

            score = float(len({int(coloring[node]) for node in self.nodes}))
            solution = solution.set_scores(
                score, f"Got score {score}, try minimising further."
            )
        except Exception as e:
            solution = solution.set_scores(
                self.failure_fitness(), f"Encountered error {e}", e
            )
        return solution

    def test(self, solution: Solution):
        return self.evaluate(solution)

    def to_dict(self):
        return self.__dict__

    def get_config(self) -> dict[str, Any]:
        from iohblade.tags import (
            Benchmark,
            ComplexityTag,
            NoiseType,
            ObjectiveType,
            PrimaryCategories,
            StructureTag,
            VariableType,
        )

        tags: list[Any] = [PrimaryCategories.CO]
        tags.append(Benchmark.GRAPH_COLOURING)
        tags.append(NoiseType.NOISELESS)
        tags.append(ObjectiveType.SINGLE_OBJECTIVE)
        tags.append(VariableType.DISCRETE)
        tags.append(StructureTag.GRAPH)
        tags.append(ComplexityTag.NP_COMPLETE)

        config = {
            "tags": tags,
            "name": "Graph Coloring",
            "prompt": self.get_prompt(),
            "minimisation": self.minimisation,
            "evaluator": inspect.getsource(self.evaluate),
            "config": {
                "benchmark": f"https://github.com/XAI-liacs/BLADE/tree/main/iohblade/benchmarks/combinatorics/Graph_Coloring_Benchmarks/gcol{self.benchmark}.txt",
                "dependencies": self.dependencies,
            },
        }
        return config


if __name__ == "__main__":
    gc = GraphColoring(benchmark_id="1")
    for key, value in gc.get_config().items():
        print(f"------------------------------{key}------------------------------")
        print(value)
