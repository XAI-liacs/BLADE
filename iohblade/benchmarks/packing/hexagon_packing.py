import inspect
import math
from typing import Any, Optional, Tuple

import numpy as np

from iohblade.benchmarks.suite_utils import log_instantiated
from iohblade.misc.prepare_namespace import (
    clean_local_namespace,
    prepare_namespace,
    run_as_module,
)
from iohblade.problem import Problem
from iohblade.solution import Solution

try:
    from .packing_base import PackingBase
except:
    from iohblade.benchmarks.packing.packing_base import PackingBase


class HexagonPacking(PackingBase, Problem):
    """
    Pack n disjoint unit regular hexagons (side length = 1) inside a regular outer hexagon.
    Candidate returns an array with shape (n,3): rows [x, y, theta] for each inner hex.
    Score (to minimise) = side length of the smallest outer hexagon, in a fixed
    orientation (vertices at 30 + k*60 degrees) and with an optimally placed
    centre, that contains all inner hexes.
    Boundary contact allowed; interiors must be disjoint.
    """

    def __init__(
        self,
        n_hex: int,
        best_known: Optional[float] = None,
        tolerance: float = 1e-12,
        best_solution: list[Any] | None = None,
        eval_timeout: int = 600,
    ):
        task_name = f"hexagon_packing-n{n_hex}"
        self.best_known = best_known
        PackingBase.__init__(self, name=task_name, best_solution=best_solution)
        Problem.__init__(self, name=task_name, eval_timeout=eval_timeout)
        self.n_hex = int(n_hex)
        log_instantiated(
            f"Instantiated Hexagon Packing Problem with number of hexagons: {self.n_hex}, and best solution: {self.best_known}."
        )
        self.tolerance = float(tolerance)
        self.minimisation = True
        self.dependencies += ["scipy"]

        self.task_prompt = self.make_hexagon_task_prompt(tolerance=self.tolerance)
        self.example_prompt = self.make_hexagon_example_prompt(
            "HexagonPackingSolver", self.n_hex
        )
        self.format_prompt = self.make_format_prompt()

    # ---------- geometry ----------
    def _unit_hex_vertices(
        self, center: Tuple[float, float], theta: float
    ) -> np.ndarray:
        cx, cy = float(center[0]), float(center[1])
        ang = float(theta)
        verts = []
        # Regular hexagon with side length = circumradius = 1
        for k in range(6):
            a = ang + k * (math.pi / 3.0)
            verts.append([cx + math.cos(a), cy + math.sin(a)])
        return np.asarray(verts, dtype=np.float64)

    def _support_values(self, V: np.ndarray) -> np.ndarray:
        # h_k = max_v n_k . v for the six outward edge normals of the outer
        # hexagon, n_k = (cos(k*60deg), sin(k*60deg)), k = 0..5.
        angles = np.arange(6) * (math.pi / 3.0)
        normals = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        return (V @ normals.T).max(axis=0)

    def _outer_side_from_vertices(self, V: np.ndarray) -> float:
        """Exact side of the smallest enclosing outer hexagon.

        The outer hexagon has a fixed orientation (edge normals at
        k * 60 degrees, so vertices at 30 + k * 60 degrees) and its centre c
        is free. It contains every point v iff n_k . (v - c) <= a for all k,
        with apothem a = s * sqrt(3) / 2. Writing t_k = n_k . c and using
        n_1 = n_0 + n_2, n_{k+3} = -n_k, a centre exists iff
        t_k in [h_k - a, a - h_{k+3}] (k = 0, 1, 2) has a solution with
        t_1 = t_0 + t_2, which gives the exact minimal apothem
        a* = max(max_k (h_k + h_{k+3}) / 2, (h_0 + h_2 + h_4) / 3,
        (h_1 + h_3 + h_5) / 3).
        """
        h = self._support_values(V)
        a = max(
            0.5 * (h[0] + h[3]),
            0.5 * (h[1] + h[4]),
            0.5 * (h[2] + h[5]),
            (h[0] + h[2] + h[4]) / 3.0,
            (h[1] + h[3] + h[5]) / 3.0,
        )
        return 2.0 * float(a) / math.sqrt(3.0)

    def _intervals_overlap_strict(
        self, a_min, a_max, b_min, b_max, tolerance: float
    ) -> bool:
        # strict interior overlap; touching allowed
        return not (a_max <= b_min + tolerance or b_max <= a_min + tolerance)

    def _overlap_strict(
        self, poly1: np.ndarray, poly2: np.ndarray, tolerance: float
    ) -> bool:
        # SAT for convex polygons; treat boundary contact as non-overlap
        def edges(poly):
            return np.roll(poly, -1, axis=0) - poly

        def axes(poly):
            E = edges(poly)
            N = np.stack([np.array([-e[1], e[0]]) for e in E], axis=0)
            L = np.linalg.norm(N, axis=1, keepdims=True)
            mask = L[:, 0] > 0
            N[mask] /= L[mask]
            return N

        for N in (axes(poly1), axes(poly2)):
            for n in N:
                p1 = poly1 @ n
                p2 = poly2 @ n
                if not self._intervals_overlap_strict(
                    p1.min(), p1.max(), p2.min(), p2.max(), tolerance
                ):
                    return False
        return True  # interior overlap

    # ---------- evaluation ----------
    def evaluate(self, solution, explogger=None):
        code = solution.code
        name = solution.name if solution.name else "HexagonPackingSolver"

        try:
            safe = prepare_namespace(code, self.dependencies)
            compiled_code = compile(code, name, "exec")
            local_ns = run_as_module(compiled_code, safe)
            cls = local_ns[name]
            if self.best_solution is not None:
                arr = cls(self.n_hex, best_known_configuration=self.best_solution)()
            else:
                arr = cls(self.n_hex)()
        except Exception as e:
            solution.set_scores(float("inf"), f"exec-error {e}", e)
            return solution

        try:
            A = np.asarray(arr, dtype=np.float64)
            if A.ndim != 2 or A.shape != (self.n_hex, 3):
                raise ValueError(f"expected shape (n={self.n_hex}, 3)")
            if not np.isfinite(A).all():
                raise ValueError("non-finite values")

            # The score is invariant under translation and under rotating a
            # hexagon by a multiple of 60 degrees. Move the centres around
            # the origin and reduce the angles first: at coordinates or
            # angles around 1e17 the vertices round to the centre, so the
            # hexagons collapse to points and overlapping ones pass.
            A = A.copy()
            A[:, :2] -= A[:, :2].mean(axis=0)
            A[:, 2] = np.fmod(A[:, 2], math.pi / 3.0)

            polys = []
            for i in range(self.n_hex):
                x, y, th = A[i]
                poly = self._unit_hex_vertices((x, y), th)
                sides = np.linalg.norm(np.roll(poly, -1, axis=0) - poly, axis=1)
                if not np.allclose(sides, 1.0, rtol=0.0, atol=1e-9):
                    raise ValueError(
                        f"hexagon {i} at ({x:.6g}, {y:.6g}) is not a unit "
                        "hexagon in floating point; use coordinates of "
                        "moderate size"
                    )
                polys.append(poly)

            # Interiors must be disjoint
            for i in range(self.n_hex):
                for j in range(i + 1, self.n_hex):
                    if self._overlap_strict(polys[i], polys[j], self.tolerance):
                        raise ValueError(
                            f"hexagons {i} @ {polys[i]} and {j} @ {polys[j]} overlap"
                        )

            V = np.vstack(polys)
            side = self._outer_side_from_vertices(V)
            score = float(side)
            if not np.isfinite(score):
                raise ValueError(f"non-finite outer side length {score}")
            solution.set_scores(
                score,
                f"outer_side_length={side:.6g}"
                + self.best_known_feedback(self.best_known, "best known side length"),
            )
        except Exception as e:
            solution.set_scores(float("inf"), f"calc-error {e}", e)
        return solution

    def test(self, solution: Solution):
        return self.evaluate(solution)

    def to_dict(self):
        return self.__dict__

    def get_config(self) -> dict[str, Any]:
        from iohblade.tags import Benchmark, StructureTag, VariableType

        evaluator = "\n\n".join(
            [
                inspect.getsource(self._unit_hex_vertices),
                inspect.getsource(self._support_values),
                inspect.getsource(self._outer_side_from_vertices),
                inspect.getsource(self._intervals_overlap_strict),
                inspect.getsource(self._overlap_strict),
                inspect.getsource(self.evaluate),
            ]
        )

        self.tags.extend(
            [
                Benchmark.HEXAGONAL_PACKING,
                VariableType.CONTINUOUS,
                StructureTag.PACKING,
                StructureTag.GEOMETRIC,
            ]
        )
        config = {
            "tags": self.tags,
            "name": "Hexagon Packing",
            "prompt": self.get_prompt(),
            "minimisation": self.minimisation,
            "evaluator": evaluator,
            "config": {
                "n_hexagons": self.n_hex,
                "tolerance": self.tolerance,
                "depencencies": self.dependencies,
                "imports": self.imports,
            },
        }
        return config


if __name__ == "__main__":
    hex = HexagonPacking(11, 1.167)
    for key, value in hex.get_config().items():
        print(f"------------------------------{key}------------------------------")
        print(value)
