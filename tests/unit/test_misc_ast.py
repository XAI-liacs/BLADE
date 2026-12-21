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
