import copy
import platform
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

import iohblade.problem as problem_module
from iohblade import Problem, Solution
from iohblade.problem import evaluate_in_subprocess, simplify_subprocess_error


class _BaseProblem(Problem):
    def get_prompt(self):
        return "Problem prompt"

    def test(self, s):
        return s

    def to_dict(self):
        return {}

    def get_config(self) -> dict[str, Any]:
        return {}


class HangingProblem(_BaseProblem):
    def evaluate(self, s):
        time.sleep(5)
        return s


def _run_eval_processes(env_path):
    try:
        if platform.system() == "Windows":
            output = subprocess.check_output(["tasklist", "/v"], text=True)
        else:
            output = subprocess.check_output(["ps", "-eo", "pid,cmd"], text=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return []
    return [line for line in output.splitlines() if str(env_path) in line]


def test_timeout_reports_and_cleans_child_processes():
    problem = HangingProblem(eval_timeout=1)
    problem.env_cache = False  # a private env: other processes do not use it
    sol = problem(Solution())
    assert "timed out" in str(sol.feedback)
    time.sleep(0.5)
    assert _run_eval_processes(problem._env_path) == []
    problem.cleanup()


class EchoProblem(_BaseProblem):
    """Scores a solution with the number in its name, after a short wait."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Large state makes each problem pickle slow to write, which made
        # concurrent evaluations read each other's half-written files.
        self.payload = np.zeros(2_000_000)

    def evaluate(self, s):
        time.sleep(0.5)
        s.set_scores(float(s.name), f"echo {s.name}")
        return s


def test_parallel_evaluations_do_not_share_files():
    problem = EchoProblem(eval_timeout=120)
    problem._ensure_env()

    def run(i):
        # Experiment deep-copies the problem per run; copies share the env.
        p = copy.deepcopy(problem)
        return p(Solution(name=str(i)))

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run, range(4)))

    for i, sol in enumerate(results):
        assert sol.error == "", sol.error
        assert sol.fitness == float(i), (i, sol.fitness, sol.feedback)
    leftovers = [
        f.name
        for f in problem._env_path.iterdir()
        if f.suffix == ".pkl" or f.name.endswith("run_eval.py")
    ]
    assert leftovers == []
    problem.cleanup()


# --------------------------------------------------------------------------
# Errors reported by the evaluation subprocess
# --------------------------------------------------------------------------

_NUMPY_STDERR = """Traceback (most recent call last):
  File "/tmp/env/abc_run_eval.py", line 40, in <module>
    result=problem.evaluate(solution)
  File "/repo/iohblade/benchmarks/foo.py", line 120, in evaluate
    exec(code, ns)
  File "<string>", line 3, in <module>
  File "<string>", line 7, in __call__
  File "/env/numpy/linalg/_linalg.py", line 104, in _raise_linalgerror_singular
    raise LinAlgError("Singular matrix")
numpy.linalg.LinAlgError: Singular matrix
"""


def test_simplify_error_uses_last_candidate_frame():
    code = "\n".join(f"line{i}" for i in range(1, 10))
    sol = Solution(code=code, name="Algo")
    msg = simplify_subprocess_error(_NUMPY_STDERR, sol)
    assert "line 7, in __call__" in msg
    assert "On line: line7" in msg
    assert "numpy.linalg.LinAlgError: Singular matrix" in msg
    # code compiled with the solution name as file name
    stderr = _NUMPY_STDERR.replace('"<string>"', '"Algo"')
    assert "On line: line7" in simplify_subprocess_error(stderr, sol)


def test_simplify_error_without_candidate_frame():
    stderr = """Traceback (most recent call last):
  File "/tmp/env/abc_run_eval.py", line 2, in <module>
    result=problem.evaluate(solution)
  File "/env/numpy/linalg/_linalg.py", line 1, in inv
    raise LinAlgError("Singular matrix")
numpy.linalg.LinAlgError: Singular matrix
"""
    sol = Solution(code="def __call__(self):\n    pass\n", name="Algo")
    assert simplify_subprocess_error(stderr, sol) == (
        "numpy.linalg.LinAlgError: Singular matrix"
    )
    assert simplify_subprocess_error("") == "Unknown error."
    assert simplify_subprocess_error("Killed\n") == "Killed"


class _Conn:
    def __init__(self):
        self.sent = []

    def send(self, item):
        self.sent.append(item)

    def close(self):
        pass


def test_error_after_the_script_is_not_mapped_on_candidate_code(monkeypatch):
    from .harness_problems import GoodProblem

    problem = GoodProblem()
    problem._ensure_env()
    problem.eval_timeout = 120

    def broken_load(f):
        raise EOFError("Ran out of input")

    # The evaluation script succeeds, reading its result fails.
    monkeypatch.setattr(problem_module.cloudpickle, "load", broken_load)
    conn = _Conn()
    code = "\n".join(f"candidate line {i}" for i in range(1, 400))
    evaluate_in_subprocess(problem, conn, Solution(code=code, name="Algo"))
    assert conn.sent == [
        {"error": "EOFError: Ran out of input", "stdout": "", "stderr": ""}
    ]
