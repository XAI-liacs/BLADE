"""Code statistics of iohblade.misc.ast."""

from iohblade.misc.ast import (
    _process_code_internal,
    analyse_complexity,
    print_results,
    process_code,
    process_file_paths,
)


def test_process_file_paths_prints_stats(tmp_path, capsys):
    path = tmp_path / "algo.py"
    path.write_text(
        "def f(x):\n"
        "    if x > 0:\n"
        "        return x * 2\n"
        "    return -x\n"
        "\n"
        "class A:\n"
        "    def g(self):\n"
        "        return [f(i) for i in range(3)]\n"
    )
    results = process_file_paths([str(path)], visualize=False)
    out = capsys.readouterr().out
    assert len(results) == 1
    assert f"Statistics for file: {path}" in out
    for key in ("Nodes", "Edges", "Max Depth", "Mean Clustering"):
        assert f"{key}:" in out
        assert key in results[0]
    print_results({"Nodes": 3}, "snippet")
    assert "Nodes: 3" in capsys.readouterr().out


def test_process_code_cached_matches_uncached():
    code = "def f(x):\n    return [i * x for i in range(3)]\n"
    # process_code and analyse_complexity cache on disk (across test runs);
    # the uncached paths must agree with them.
    assert process_code(code) == _process_code_internal(code, visualize=False)
    stats = analyse_complexity.func(code)
    assert stats == analyse_complexity(code)
    assert stats["total_complexity"] == 2  # f plus the comprehension's loop


def test_lizard_safe_source_keeps_features_of_valid_code():
    import lizard

    from iohblade.misc.ast import _lizard_safe_source

    code = (
        "import re\n\n"
        "def f(x, y):\n"
        '    r"""Bound: \\int f(\\tau) d\\tau <= \\|f\\|^2."""\n'
        "    pat = re.compile('\\\\d+\\\\.\\\\d*')\n"
        '    s = "a\\"b\\n" + \'\\\'\' + f"{x if x else y}\\t"\n'
        "    total = x + \\\n"
        "        y\n"
        "    if x and y:\n"
        "        return pat, s, total\n"
        "    return None\n"
    )
    compile(code, "<test>", "exec")  # valid Python

    def features(src):
        res = lizard.analyze_file.analyze_source_code("algorithm.py", src)
        return [
            (f.name, f.cyclomatic_complexity, f.token_count, len(f.full_parameters))
            for f in res.function_list
        ]

    safe = _lizard_safe_source(code)
    assert "\\int" not in safe
    assert "\\\n" in safe  # line continuation kept
    assert features(safe) == features(code)


def test_analyse_complexity_unclosed_docstring_with_backslashes_finishes():
    # lizard alone backtracks exponentially on this (minutes at 14 repeats):
    # an unclosed triple-quoted string with many backslashes, as in truncated
    # LLM output with LaTeX in its docstring.
    import subprocess
    import sys

    code = (
        'def f(x):\n    """Bound: '
        + " ".join(["\\int f(\\tau) d\\tau"] * 30)
        + "\n    return x\n"
    )
    script = (
        "import sys\n"
        "from iohblade.misc.ast import analyse_complexity\n"
        "print(analyse_complexity.func(sys.stdin.read())['total_token_count'])\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", script],
        input=code,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out.returncode == 0, out.stderr
