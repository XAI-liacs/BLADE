import re
import subprocess
import sys


def test_methods_import_without_the_methods_group():
    """MoEH needs codebleu (the optional `methods` group). Without
    them, importing iohblade.methods used to fail, so no method (not even
    LLaMEA) could be used after a plain `pip install iohblade`."""
    code = (
        "import sys\n"
        "for name in ('codebleu', 'eoh', 'reevo'):\n"
        "    sys.modules[name] = None  # make the import fail\n"
        "import iohblade.methods as m\n"
        "assert m.MoEH_Method is None and m.MutationType is None\n"
        "assert m.LLaMEA is not None and m.FunSearch is not None\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


def test_psutil_is_a_declared_dependency():
    """iohblade.llm imports psutil, which other packages may only bring in
    transitively."""
    import tomllib
    from pathlib import Path

    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    deps = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
    names = [re.split(r"[<>=!~\[; ]", d, maxsplit=1)[0] for d in deps["dependencies"]]
    assert "psutil" in names


def test_evaluation_imports_stay_light():
    """Every evaluation starts two processes that import iohblade.problem and
    the problem's module; pandas, scipy.stats or the logging stack there
    cost about a second per evaluation."""
    code = (
        "import sys\n"
        "import iohblade.benchmarks, iohblade.problem\n"
        "heavy = ('pandas', 'scipy.stats', 'sklearn', 'mlflow', 'anthropic')\n"
        "print([m for m in heavy if m in sys.modules])\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"
