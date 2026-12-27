"""Analysis of experiments across programming languages (issue #279).

* :mod:`.code_metrics`: size and complexity of code in Python, C++, Rust
  and Go (lizard), next to the Python AST metrics.
* :mod:`.failures`: a failure category per candidate and repair success.
* :mod:`.candidates`: one table of all candidates of an experiment, with
  tokens, compile time and CPU / wall-clock time.
* :mod:`.compare`: unpaired comparisons of languages (Mann-Whitney U,
  Cliff's delta, bootstrap confidence intervals) and search curves.
* :mod:`.families`: algorithm-family labels (multi-label) assigned by an
  LLM.
* :mod:`.plots`: figures by language.
"""

from .candidates import load_candidates, run_summary
from .code_metrics import code_metrics, python_ast_metrics
from .compare import compare_groups, search_auc, search_curves
from .failures import (
    CATEGORIES,
    add_failure_categories,
    category_table,
    failure_category,
    repair_table,
)
from .families import (
    FAMILIES,
    LABELS,
    label_agreement,
    label_families,
    label_family,
    label_matrix,
    label_table,
    review_sample,
)

__all__ = [
    "CATEGORIES",
    "FAMILIES",
    "LABELS",
    "add_failure_categories",
    "category_table",
    "code_metrics",
    "compare_groups",
    "failure_category",
    "label_agreement",
    "label_families",
    "label_family",
    "label_matrix",
    "label_table",
    "load_candidates",
    "python_ast_metrics",
    "repair_table",
    "review_sample",
    "run_summary",
    "search_auc",
    "search_curves",
]
