"""Code metrics for generated algorithms in Python, C++, Rust and Go.

The metrics come from `lizard <https://github.com/terryyin/lizard>`_, which
parses all four languages the same way, so they can be compared across
languages. For Python code the metrics of :mod:`iohblade.misc.ast` (from the
abstract syntax tree) can be added next to them.
"""

from __future__ import annotations

import lizard

from ..languages import get_language

# lizard picks its parser from the file name.
_FILE_NAMES = {
    "python": "algorithm.py",
    "cpp": "algorithm.cpp",
    "rust": "algorithm.rs",
    "go": "algorithm.go",
}

METRIC_COLUMNS = (
    "loc",
    "nloc",
    "n_functions",
    "ccn_total",
    "ccn_mean",
    "ccn_max",
    "function_nloc_mean",
    "token_count",
)


def _empty() -> dict[str, float]:
    return {name: 0.0 for name in METRIC_COLUMNS}


def code_metrics(code: str, language: str = "python") -> dict[str, float]:
    """Size and complexity of a piece of code, with lizard.

    Args:
        code: The source code.
        language: ``"python"``, ``"cpp"``, ``"rust"`` or ``"go"`` (or an
            alias such as ``"c++"``).

    Returns:
        dict: ``loc`` (non-blank lines), ``nloc`` (lines of code without
        comments), ``n_functions`` (functions and methods), ``ccn_total``,
        ``ccn_mean`` and ``ccn_max`` (cyclomatic complexity of the
        functions), ``function_nloc_mean`` and ``token_count``. Empty code
        gives zeros.

    Raises:
        ValueError: For a language that is not supported.
    """
    name = get_language(language).name
    if name not in _FILE_NAMES:
        raise ValueError(f"No code metrics for language {language!r}.")
    if not code or not code.strip():
        return _empty()
    info = lizard.analyze_file.analyze_source_code(_FILE_NAMES[name], code)
    functions = info.function_list
    ccn = [f.cyclomatic_complexity for f in functions]
    nloc = [f.nloc for f in functions]
    return {
        "loc": float(sum(1 for line in code.splitlines() if line.strip())),
        "nloc": float(info.nloc),
        "n_functions": float(len(functions)),
        "ccn_total": float(sum(ccn)),
        "ccn_mean": float(sum(ccn) / len(ccn)) if ccn else 0.0,
        "ccn_max": float(max(ccn)) if ccn else 0.0,
        "function_nloc_mean": float(sum(nloc) / len(nloc)) if nloc else 0.0,
        "token_count": float(info.token_count),
    }


def python_ast_metrics(code: str) -> dict[str, float]:
    """The abstract-syntax-tree metrics of :func:`iohblade.misc.ast.process_code`
    for Python code, prefixed with ``ast_`` (empty when the code does not
    parse)."""
    from ..misc.ast import process_code

    try:
        stats = process_code(code)
    except Exception:  # code that does not parse has no tree
        return {}
    return {
        f"ast_{key}": float(value)
        for key, value in (stats or {}).items()
        if isinstance(value, (int, float))
    }
