"""Native (C++, Rust, Go) candidates for BBOB.

The first tests need no compiler. The integration tests need Linux, g++,
rustc/cargo and go, and set up the native cache once per session (about a
minute, with network access). They use the session's temporary cache
unless ``IOHBLADE_NATIVE_CACHE`` is set; point it at a cache to reuse it.
"""

import os
import sys
import uuid
from pathlib import Path

import ioh
import pytest

from iohblade.benchmarks import BBOB_SBOX
from iohblade.native import (
    DriverResult,
    NativeSetupError,
    api_description,
    build_feedback,
)
from iohblade.native import cache as native_cache
from iohblade.native import (
    ensure_language,
    evaluate_bbob,
    example_solution,
    find_toolchain,
    ioh_version_from,
    run_feedback,
    run_seed,
    toolchains,
)
from iohblade.native.build import BuildResult
from iohblade.solution import Solution

DATA = Path(__file__).parent / "data" / "native"
SOURCE = {"cpp": "parity.cpp", "rust": "parity.rs", "go": "parity.go"}


# --- without compilers -------------------------------------------------------


def test_ioh_version_from_dependencies():
    assert ioh_version_from(["pandas==2.2.3", "ioh==0.4.2", "scipy>=1.10"]) == "0.4.2"
    assert ioh_version_from(["ioh>=0.3"]) == native_cache.DEFAULT_IOH_VERSION
    assert ioh_version_from(None) == native_cache.DEFAULT_IOH_VERSION
    assert ioh_version_from(BBOB_SBOX(name="x").dependencies) == "0.4.2"


def test_missing_tool_is_a_setup_error(monkeypatch):
    monkeypatch.setattr(toolchains.sys, "platform", "linux")  # also on Windows CI
    real = toolchains.tool_path
    monkeypatch.setattr(
        toolchains, "tool_path", lambda tool: None if tool == "go" else real(tool)
    )
    chain = find_toolchain("golang")
    assert "go" in chain.missing and not chain.ok
    assert "install Go" in chain.problem()
    with pytest.raises(NativeSetupError, match="Cannot evaluate Go code"):
        chain.require()
    with pytest.raises(ValueError):
        find_toolchain("python")


def test_native_root_override(monkeypatch, tmp_path):
    monkeypatch.setenv("IOHBLADE_NATIVE_CACHE", str(tmp_path / "n"))
    assert native_cache.native_root() == tmp_path / "n"
    monkeypatch.delenv("IOHBLADE_NATIVE_CACHE")
    monkeypatch.setenv("IOHBLADE_CACHE_DIR", str(tmp_path / "c"))
    assert native_cache.native_root() == tmp_path / "c" / "native"


def test_materialise_is_atomic(monkeypatch, tmp_path):
    monkeypatch.setenv("IOHBLADE_NATIVE_CACHE", str(tmp_path))
    target = tmp_path / "part"

    def fails(tmp):
        (tmp / "half").write_text("x")
        raise NativeSetupError("network down")

    with pytest.raises(NativeSetupError):
        native_cache._materialise(target, fails, {})
    assert not target.exists()
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".tmp-")]

    calls = []

    def works(tmp):
        calls.append(1)
        (tmp / "file").write_text("ok")

    assert native_cache._materialise(target, works, {"v": 1}) == target
    assert native_cache._materialise(target, works, {"v": 1}) == target
    assert calls == [1] and (target / "file").read_text() == "ok"


def test_run_seed_is_reproducible_and_per_run():
    assert run_seed(0, 1, 1, 2) == run_seed(0, 1, 1, 2)
    seeds = {
        run_seed(s, f, i, d)
        for s in (0, 1)
        for f in (1, 2)
        for i in (1, 2)
        for d in (2, 5)
    }
    assert len(seeds) == 16
    assert all(0 <= x < 2**64 for x in seeds)
    assert run_seed(2**64 + 3, 1, 1, 2) == run_seed(3, 1, 1, 2)


def test_api_description_mentions_seed():
    assert "f.seed()" in api_description("c++")
    assert "f.seed() -> u64" in api_description("rust")
    assert "f.Seed() uint64" in api_description("golang")
    assert "blade_register!" in api_description("rust")
    assert "do not declare them" in api_description("go")
    with pytest.raises(ValueError, match="not a native language"):
        api_description("python")


def test_bbob_sbox_native_prompt_and_config():
    python = BBOB_SBOX(name="py", dims=[2], training_instances=[(1, 1)])
    assert "You are a Python expert" in python.get_prompt()
    assert "language" not in python.to_dict() and not python.native
    problem = BBOB_SBOX(name="n", dims=[2], training_instances=[(1, 1)], language="c++")
    assert problem.language == "cpp" and problem.native
    prompt = problem.get_prompt()
    assert "You are a C++ expert" in prompt and "```cpp\n#include" in prompt
    assert "f.seed()" in prompt and prompt.rstrip().endswith("```")
    assert problem.to_dict()["language"] == "cpp"
    assert "IOHBLADE_NATIVE_CACHE" in problem.eval_env_passthrough
    with pytest.raises(ValueError, match="only supported for Python"):
        problem.enable_hpo()
    with pytest.raises(ValueError, match="only supported for Python"):
        BBOB_SBOX(language="go", hpo=True)
    with pytest.raises(ValueError, match="not supported for language 'rust'"):
        BBOB_SBOX(language="rust", ioh_dir="logs")
    with pytest.raises(ValueError, match="Unknown language"):
        BBOB_SBOX(language="java")


def test_check_uses_the_problem_language():
    from iohblade.config.check import ReplayLLM, reference_solution

    problem = BBOB_SBOX(name="n", dims=[2], training_instances=[(1, 1)], language="go")
    code, origin = reference_solution(problem, None)
    assert code.strip() == example_solution("go").strip() and "example" in origin
    response = ReplayLLM(code, language="go").response
    assert "```go\npackage main" in response
    assert response.startswith("# Description: RandomSearch,")


def _result(*events, returncode=0, stderr="", timed_out=False):
    return DriverResult(
        returncode=returncode,
        events=list(events),
        stderr=stderr,
        timed_out=timed_out,
        timeout=5,
    )


START = {"event": "start", "fid": 1, "iid": 1, "dim": 2}


def _run(status, **extra):
    return {"event": "run", "fid": 1, "iid": 1, "dim": 2, "status": status, **extra}


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_run_feedback_mapping():
    assert run_feedback("cpp", _result(START, _run("stopped"))) == ""
    assert run_feedback("cpp", _result(START, _run("done"))) == ""
    assert (
        run_feedback("rust", _result(START, _run("failed", message="bad step")))
        == "The algorithm raised an error: bad step"
    )
    assert "kept evaluating" in run_feedback(
        "go", _result(START, _run("ignored_budget"), returncode=3)
    )
    crash = run_feedback(
        "cpp", _result(START, returncode=-11, stderr="\n\nline 1\nline 2\n")
    )
    assert crash.startswith("The algorithm crashed (segmentation fault")
    assert crash.endswith("Error output:\nline 1\nline 2")
    assert "aborted" in run_feedback("go", _result(START, returncode=-6))
    assert "timed out after 5" in run_feedback(
        "cpp", _result(START, returncode=-9, timed_out=True)
    )
    missing = {"event": "load_error", "message": "blade_optimize not found"}
    assert "BLADE_REGISTER(" in run_feedback("cpp", _result(missing, returncode=2))
    assert "blade_register!" in run_feedback("rust", _result(missing, returncode=2))
    # The function is not named (as in the Python evaluation).
    assert "f1" not in crash and "fid" not in crash


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_driver_runs_go_with_one_thread(monkeypatch, tmp_path):
    """GOMAXPROCS=1 reaches the driver, so Go's GC threads do not add to
    the candidate's CPU time."""
    from iohblade.native import run as native_run

    seen = {}

    class FakeProc:
        def __init__(self, cmd, env=None, **kwargs):
            seen["env"] = env

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(native_run.subprocess, "Popen", FakeProc)
    monkeypatch.setenv("GOMAXPROCS", "8")
    native_run.run_bbob(tmp_path / "driver", tmp_path / "lib.so", [(1, 1, 2)])
    assert seen["env"]["GOMAXPROCS"] == "1"
    assert seen["env"]["PATH"] == os.environ["PATH"]


def test_driver_result_helpers():
    r = _result(START, _run("done"), dict(START, fid=2), returncode=-11)
    assert r.signal_name == "SIGSEGV"
    assert r.unfinished == dict(START, fid=2)
    assert [e["fid"] for e in r.runs] == [1]
    assert _result(START, _run("done")).unfinished is None
    assert _result(returncode=0).signal_name == ""


def test_build_feedback_names_the_library_set():
    log = "candidate.go:2:8: cannot find module providing package github.com/x/y"
    text = build_feedback(BuildResult("go", False, None, log, 0, 0))
    assert text.startswith("The Go code did not compile:\ncandidate.go:2:8")
    assert "gonum" in text
    plain = build_feedback(
        BuildResult("cpp", False, None, "candidate.cpp:1: error", 0, 0)
    )
    assert "Only these libraries" not in plain


# --- with compilers ------------------------------------------------------------

LANGUAGES = ["cpp", "rust", "go"]


def _available(language):
    return sys.platform.startswith("linux") and find_toolchain(language).ok


@pytest.fixture(scope="session")
def native_envs():
    """Set up the native cache once per session (see the module docstring)."""
    # The cache lies in the session's temporary IOHBLADE_CACHE_DIR
    # (tests/conftest.py) unless IOHBLADE_NATIVE_CACHE is set.
    envs = {}
    for language in LANGUAGES:
        if not _available(language):
            continue
        try:
            envs[language] = ensure_language(language)
        except NativeSetupError as e:  # e.g. no network access
            if os.environ.get("CI"):
                raise
            pytest.skip(f"native setup failed: {e}")
    return envs


def _env(native_envs, language):
    if language not in native_envs:
        pytest.skip(f"no {language} toolchain")
    return native_envs[language]


@pytest.mark.parametrize("language", LANGUAGES)
def test_parity_with_python_path(native_envs, language):
    """Same points in every language: the AOCC must equal BBOB_SBOX's."""
    _env(native_envs, language)
    budget_factor = 200
    instances = [(1, 1), (5, 2), (15, 1), (24, 3)]
    dims = [2, 5]  # the 5-D runs stop early (correct_aoc)
    for name, cls in (("BBOB", ioh.ProblemClass.BBOB), ("SBOX", ioh.ProblemClass.SBOX)):
        problem = BBOB_SBOX(
            training_instances=instances,
            dims=dims,
            budget_factor=budget_factor,
            problem_type=cls,
            name="parity",
        )
        solution = problem.evaluate(
            Solution(code=(DATA / "parity.py").read_text(), name="ParityES")
        )
        expected = {
            (int(d["fid"]), int(d["iid"]), int(d["dim"])): float(d["auc"])
            for d in solution.get_metadata("performance_data")
        }
        runs = [(f, i, d) for d in dims for f, i in instances]
        result = evaluate_bbob(
            (DATA / SOURCE[language]).read_text(),
            language,
            runs,
            problem_class=name,
            budget_factor=budget_factor,
        )
        assert result.ok, result.feedback
        assert len(result.runs) == len(runs)
        for run in result.runs:
            key = (run["fid"], run["iid"], run["dim"])
            assert run["aocc"] == pytest.approx(expected[key], abs=1e-12)
            assert run["cpu_s"] >= 0 and run["wall_s"] >= 0
            assert run["status"] == ("done" if run["dim"] == 5 else "stopped")
        # The same through BBOB_SBOX(language=...), and timings in both paths.
        native = BBOB_SBOX(
            training_instances=instances,
            dims=dims,
            budget_factor=budget_factor,
            problem_type=cls,
            name="parity",
            language=language,
        ).evaluate(Solution(code=(DATA / SOURCE[language]).read_text(), name="P"))
        assert native.language == language
        assert native.get_metadata("build")["build_ok"]
        data = native.get_metadata("performance_data")
        assert [d["auc"] for d in data] == pytest.approx(
            [d["auc"] for d in solution.get_metadata("performance_data")], abs=1e-12
        )
        assert native.fitness == pytest.approx(solution.fitness, abs=1e-12)
        for d in data + solution.get_metadata("performance_data"):
            assert d["cpu_s"] >= 0 and d["wall_s"] >= 0


@pytest.mark.parametrize("language", LANGUAGES)
def test_build_is_cached(native_envs, language):
    _env(native_envs, language)
    # Unique code, so the first build is not cached from an earlier run.
    code = (DATA / SOURCE[language]).read_text() + f"\n// {uuid.uuid4()}\n"
    first = evaluate_bbob(code, language, [(1, 1, 2)], budget_factor=10)
    second = evaluate_bbob(code, language, [(1, 1, 2)], budget_factor=10)
    assert first.ok and second.ok
    assert not first.build.cached and second.build.cached
    assert second.build.cpu_s == 0
    meta = first.build.to_metadata()
    assert meta["language"] == language and meta["build_wall_s"] > 0


@pytest.mark.parametrize("language", LANGUAGES)
def test_seed_reaches_the_algorithm(native_envs, language):
    """The prompt's example (example_solution) seeds its generator with
    seed(): same seed, same result; each run its own seed."""
    _env(native_envs, language)
    code = example_solution(language)
    runs = [(1, 1, 2), (1, 2, 2), (15, 1, 5)]

    def evaluate(seed):
        result = evaluate_bbob(code, language, runs, budget_factor=50, seed=seed)
        assert result.ok, result.feedback
        return result.runs

    first, again, other = evaluate(7), evaluate(7), evaluate(8)
    assert [r["seed"] for r in first] == [run_seed(7, *run) for run in runs]
    assert [r["best_y"] for r in first] == [r["best_y"] for r in again]
    assert [r["best_y"] for r in first] != [r["best_y"] for r in other]


def test_bbob_sbox_native_in_subprocess(native_envs):
    """The usual isolated evaluation (virtualenv subprocess, minimal
    environment variables) for a native language."""
    language = next(iter(native_envs), None)
    if language is None:
        pytest.skip("no native toolchain")
    problem = BBOB_SBOX(
        name="native",
        dims=[2],
        training_instances=[(1, 1), (8, 1)],
        budget_factor=100,
        language=language,
    )
    good = problem(Solution(code=example_solution(language), name="RandomSearch"))
    assert not good.error and 0 < good.fitness <= 1, good.feedback
    assert good.language == language
    assert [d["seed"] for d in good.get_metadata("performance_data")] == [
        run_seed(0, 1, 1, 2),
        run_seed(0, 8, 1, 2),
    ]
    broken = example_solution(language).replace("RandomSearch", "Missing", 1)
    bad = problem(Solution(code=broken, name="Missing"))
    assert bad.fitness == problem.failure_fitness()
    assert "did not compile" in bad.feedback
    assert "harness" not in bad.feedback.lower()


FAILING = {
    "cpp": {
        "error": '#include "blade.hpp"\n#include <stdexcept>\n'
        "class A { public: A(int, int) {}\n"
        '  void operator()(blade::BlackBox& f) { throw std::runtime_error("sigma < 0"); } };\n'
        "BLADE_REGISTER(A)\n",
        "crash": '#include "blade.hpp"\n'
        "class A { public: A(int, int) {}\n"
        "  void operator()(blade::BlackBox& f) { volatile double* p = nullptr; *p = 1; } };\n"
        "BLADE_REGISTER(A)\n",
        "compile": '#include "blade.hpp"\nclass A { int x = undefined_name; };\n',
        "unregistered": '#include "blade.hpp"\nclass A {};\n',
        "ignores_budget": '#include "blade.hpp"\n#include <vector>\n'
        "class A { public: A(int, int) {}\n"
        "  void operator()(blade::BlackBox& f) {\n"
        "    std::vector<double> x(f.dim(), 0.0);\n"
        "    while (true) { try { f(x); } catch (...) {} } } };\n"
        "BLADE_REGISTER(A)\n",
    },
    "rust": {
        "error": "use crate::blade::{BlackBox, Optimizer};\npub struct A;\n"
        "impl Optimizer for A { fn new(_b: usize, _d: usize) -> Self { A }\n"
        '  fn optimize(&mut self, _f: &mut BlackBox) { panic!("sigma < 0"); } }\n'
        "crate::blade_register!(A);\n",
        "compile": "pub struct A { x: Undefined }\n",
        "unregistered": "use crate::blade::{BlackBox, Optimizer};\npub struct A;\n"
        "impl Optimizer for A { fn new(_b: usize, _d: usize) -> Self { A }\n"
        "  fn optimize(&mut self, _f: &mut BlackBox) {} }\n",
    },
    "go": {
        "error": "package main\ntype A struct{}\n"
        "func NewAlgorithm(b, d int) Optimizer { return &A{} }\n"
        'func (a *A) Optimize(f *BlackBox) { panic("sigma < 0") }\n',
        "crash": "package main\ntype A struct{}\n"
        "func NewAlgorithm(b, d int) Optimizer { return &A{} }\n"
        'func (a *A) Optimize(f *BlackBox) { go func() { panic("worker") }(); select {} }\n',
        "compile": "package main\nfunc NewAlgorithm(b, d int) Optimizer { return nil }\n"
        "var x int = undefinedName\n",
    },
}

EXPECTED = {
    "error": "The algorithm raised an error: sigma < 0",
    "crash": "The algorithm crashed (",
    "compile": "code did not compile:\n",
    "unregistered": "The algorithm was not registered",
    "ignores_budget": "kept evaluating after the budget",
}


@pytest.mark.parametrize(
    "language, case",
    [(lang, case) for lang, cases in FAILING.items() for case in cases],
)
def test_failures_give_feedback(native_envs, language, case):
    _env(native_envs, language)
    result = evaluate_bbob(
        FAILING[language][case], language, [(1, 1, 2)], budget_factor=10, timeout=60
    )
    assert not result.ok
    assert EXPECTED[case] in result.feedback, result.feedback
    if case == "compile":
        # Paths are relative to the build folder, not the cache.
        assert "candidate." in result.feedback
        assert str(native_cache.native_root()) not in result.feedback


def test_cli_native_status_and_setup(native_envs, capsys):
    from iohblade.cli import main

    assert main(["native", "status"]) == 0
    out = capsys.readouterr().out
    assert "Native cache:" in out and "cpp" in out
    languages = ",".join(native_envs) or "cpp"
    if not native_envs:
        pytest.skip("no native toolchain")
    assert main(["native", "setup", "-l", languages]) == 0
    assert "ready (IOH 0.4.2" in capsys.readouterr().out
    assert main(["native", "setup", "-l", "java"]) == 3
