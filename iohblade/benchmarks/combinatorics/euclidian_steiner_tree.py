import inspect
import math
import textwrap
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from iohblade.misc.prepare_namespace import prepare_namespace, run_as_module
from iohblade.problem import Problem
from iohblade.solution import Solution


@dataclass
class Location:
    id: int
    x: float
    y: float

    def vectorise(self) -> list[float]:
        return [self.x, self.y]

    def __repr__(self) -> str:
        return f"Point(id: {self.id}, x: {self.x}, y: {self.y})"

    def distance_to(self, other: "Location"):
        return math.hypot(self.x - other.x, self.y - other.y)


class EuclidianSteinerTree(Problem):

    def __init__(self, benchmark_id: int, tolerance=1e-6, eval_timeout: int = 300):
        """
        ## Euclidian Steiner Tree Benchmark:
            Implements a Eucldian Steiner Tree Algorithm, which optimises the mimimum spanning tree, but with extra points.
            Adding these points allows for shorts MST connecting each of the nodes. This benchmarks takes the set of points,
            runs mst on it and on points + steiner_points, and return their ratio. Optimisation goal: min mst(steiner_points + points)/mst(points).

        ## Args:
        `benchmark_id: int` A benchmark id, selects a benchmark from the available instances in [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 250, 500, 1000, 10000]
        `tolerance: float (10^-6)`: A tolerance to limit how close two points can be, stops algorithms from generating optimisers that may generate float-overflow.
        """
        self.benchmark = (
            Path(__file__)
            .resolve()
            .parent.joinpath(f"Euclidian_Steiner_Benchmarks/estein{benchmark_id}.txt")
        )
        self.points = {}
        self.tolerance = tolerance
        self._read_file()
        Problem.__init__(
            self,
            name=f"EuclidianSteinerTree-n{benchmark_id}",
            eval_timeout=eval_timeout,
        )
        self.dependencies += ["scipy>=1.10"]
        self.best_so_far = [float("nan")] * len(self.points)
        self.minimisation = True

        self.task_prompt = textwrap.dedent(f"""
Write a python class with function `__call__`, that generates optimal Steiner Points for a given set of point, in order to optimise their Minimum Spanning Tree distance.
- The class must initialise with 2 positional parameter:
    1. `points: list[list[float][:2]]`: A list of locations, representing 2-D coordinates of nodes that needs to be connected using Minimum Spanning Tree using Steiner Points.
    2. `tolerance: float (10^-6)`: A numerical tolerance (e.g. the minimum useful distance between points).
- The `__call__` method must return:
    - `steiner_points : list[list[float][:2]]`: A list of steiner points.
        - Each steiner point must be 2-D vector.
- The optimisation goal is to minimise `steiner_mst/normal_mst` ratio where:
    - `steiner_mst` is minimum spanning tree found using the provided points + returned `steiner_points`
    - `normal_mst` is a mimumum spanning tree found using the only the provided points.
    - A ratio below 1 means the Steiner points shortened the tree; useless points give a ratio of 1 or more.
    - Every Steiner point must have finite coordinates, otherwise the solution is invalid.
- The returned fitness is going to be average fitness across {len(self.points)} distinct benchmarks.
""")
        self.example_prompt = textwrap.dedent("""
An example response can be
---
# Descripition:
A novel algorithm for finding steiner points to optimise MST.
# Code:
```python
import random

class SteinerPointGenerator:
    def __init__(self, points: list[list[float]], tolerance: float):
        self.points = points[:]
        self.steiner_points = []
        self.tolerance = tolerance

    def __call__(self):
        # Find steiner points.
        return self.steiner_points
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

    def _read_file(self):
        with open(self.benchmark) as f:
            data = f.readlines()
            count = int(data.pop(0))
            for i in range(count):
                points_count = int(data.pop(0))
                points = []
                for j in range(points_count):
                    datum = data.pop(0).split()
                    location = Location(j, float(datum[0]), float(datum[1]))
                    points.append(location)
                self.points[i] = points
        return

    def compute_mst_length(self, points: list[Location]):
        n = len(points)
        if n == 0:
            return 0.0
        in_mst = [False] * n
        min_dist = [float("inf")] * n
        min_dist[0] = 0.0
        total = 0.0
        for _ in range(n):
            u = -1
            best = float("inf")
            for i in range(n):
                if not in_mst[i] and min_dist[i] < best:
                    best = min_dist[i]
                    u = i
            if u == -1:
                break
            in_mst[u] = True
            total += best
            for v in range(n):
                if not in_mst[v]:
                    d = points[u].distance_to(points[v])
                    if d < min_dist[v]:
                        min_dist[v] = d
        return total

    def evaluate(self, solution: Solution, logger=None):
        code = solution.code
        name = solution.name if solution.name else "EuclidianSteinerSolver"
        try:
            ns = prepare_namespace(code, self.dependencies)
            compiled_code = compile(code, name, "exec")
            run_as_module(compiled_code, ns)
            cls = ns[name]
            fitness = {}
            for bench_id, points in self.points.items():
                steiner_pts = cls(
                    [point.vectorise() for point in points], self.tolerance
                )()
                steiner_points = []
                for index, steiner_point in enumerate(steiner_pts):
                    if len(steiner_point) != 2:
                        raise ValueError(
                            f"Steiner point {index} must be a 2-D point, got "
                            f"{steiner_point!r}."
                        )
                    x, y = float(steiner_point[0]), float(steiner_point[1])
                    if not (math.isfinite(x) and math.isfinite(y)):
                        raise ValueError(
                            f"Steiner point {index} has non-finite coordinates "
                            f"({x}, {y})."
                        )
                    steiner_points.append(Location(len(points) + index + 1, x, y))
                normal_mst = self.compute_mst_length(points)
                steiner_mst = self.compute_mst_length(points + steiner_points)
                if not (math.isfinite(steiner_mst) and normal_mst > 0):
                    raise ValueError(
                        f"Could not compute a valid MST ratio (Steiner MST "
                        f"{steiner_mst}, normal MST {normal_mst})."
                    )
                # Lower is better: < 1 means the Steiner points shortened
                # the tree, >= 1 means they did not help.
                fitness[bench_id] = steiner_mst / normal_mst

            solution = solution.set_scores(
                mean(fitness.values()),
                f"Got steiner_mst/normal_mst ratios {fitness} across "
                f"{len(self.points)} benchmarks (lower is better, below 1 "
                "means the Steiner points shortened the tree).",
            )
        except Exception as e:
            solution = solution.set_scores(self.failure_fitness(), f"Got error {e}", e)
        return solution

    def test(self, solution: Solution):
        return self.evaluate(solution)

    def to_dict(self):
        return self.__dict__

    def get_config(self) -> dict[str, Any]:
        from pathlib import Path

        from iohblade.tags import (
            Benchmark,
            ComplexityTag,
            NoiseType,
            ObjectiveType,
            PrimaryCategories,
            StructureTag,
            VariableType,
        )

        base = Path(__file__).parent.resolve()
        print(base)
        path = self.benchmark.relative_to(base)

        path = (
            "https://github.com/XAI-liacs/BLADE/tree/main/iohblade/benchmarks/combinatorics/"
            + path.as_posix()
        )

        tags: list[Any] = [PrimaryCategories.CO]
        tags.append(Benchmark.EUCLIDEAN_STEINER_TREE)
        tags.append(NoiseType.NOISELESS)
        tags.append(ObjectiveType.SINGLE_OBJECTIVE)
        tags.append(VariableType.CONTINUOUS)
        tags.extend([StructureTag.GRAPH, StructureTag.GEOMETRIC])
        tags.append(ComplexityTag.NP_HARD)

        config = {
            "tags": tags,
            "name": "Euclidean Steiner Tree",
            "prompt": self.get_prompt(),
            "minimisation": self.minimisation,
            "evaluator": inspect.getsource(self.compute_mst_length)
            + inspect.getsource(self.evaluate),
            "config": {
                "benchmark": path,
                "tolerance": self.tolerance,
                "dependencies": self.dependencies,
            },
        }
        return config


if __name__ == "__main__":
    est = EuclidianSteinerTree(20)
    for key, value in est.get_config().items():
        print(f"------------------------------{key}------------------------------")
        print(value)
