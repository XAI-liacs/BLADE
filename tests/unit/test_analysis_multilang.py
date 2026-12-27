"""Tests for iohblade.analysis (multi-language study tooling, issue #279)."""

import json
import pickle

import numpy as np
import pandas as pd
import pytest

from iohblade.analysis import (
    CATEGORIES,
    category_table,
    code_metrics,
    compare_groups,
    failure_category,
    label_families,
    load_candidates,
    repair_table,
    review_sample,
    run_summary,
    search_auc,
    search_curves,
)
from iohblade.analysis.candidates import llm_replies, match_tokens
from iohblade.analysis.families import (
    LABELS,
    family_prompt,
    label_agreement,
    label_matrix,
    label_table,
    parse_family,
    to_labels,
)
from iohblade.native.evaluate import LIBRARIES
from iohblade.problem import HARNESS_ERROR_PREFIX

CPP = """#include <vector>
class Algo {
 public:
  Algo(int budget, int dim) : budget_(budget), dim_(dim) {}
  void operator()(blade::BlackBox& f) {
    for (int i = 0; i < budget_; ++i) {
      if (i % 2 == 0) { f(std::vector<double>(dim_, 0.0)); }
    }
  }
 private:
  int budget_, dim_;
};
BLADE_REGISTER(Algo)
"""

RUST = """use crate::blade::{BlackBox, Optimizer};
pub struct Algo { budget: usize }
impl Optimizer for Algo {
    fn new(budget: usize, _dim: usize) -> Self { Algo { budget } }
    fn optimize(&mut self, f: &mut BlackBox) {
        for i in 0..self.budget {
            if i % 2 == 0 { f.call(&vec![0.0; f.dim()]); }
        }
    }
}
crate::blade_register!(Algo);
"""

GO = """package main
type Algo struct{ budget int }
func NewAlgorithm(budget, dim int) Optimizer { return &Algo{budget} }
func (a *Algo) Optimize(f *BlackBox) {
    for i := 0; i < a.budget; i++ {
        if i%2 == 0 { f.Call(make([]float64, f.Dim())) }
    }
}
"""

PY = """import numpy as np

class Algo:
    def __init__(self, budget, dim):
        self.budget = budget
        self.dim = dim

    def __call__(self, func):
        for i in range(self.budget):
            if i % 2 == 0:
                func(np.zeros(self.dim))
"""


# --- code metrics -----------------------------------------------------------


@pytest.mark.parametrize(
    "code,language", [(PY, "python"), (CPP, "cpp"), (RUST, "rust"), (GO, "go")]
)
def test_code_metrics_all_languages(code, language):
    m = code_metrics(code, language)
    assert m["n_functions"] == 2  # constructor and the optimisation loop
    assert m["nloc"] > 5
    assert m["loc"] >= m["nloc"] - 1
    assert m["ccn_max"] >= 3  # a loop and an if
    assert m["ccn_mean"] <= m["ccn_max"]
    assert m["token_count"] > 0


def test_code_metrics_empty_and_alias():
    assert code_metrics("", "cpp")["nloc"] == 0
    assert code_metrics(CPP, "c++") == code_metrics(CPP, "cpp")


# --- failure categories -----------------------------------------------------


def test_failure_category_valid_and_no_code():
    assert failure_category("", PY) == ("valid", "")
    assert failure_category("anything", "") == ("no_code", "")
    assert failure_category(None, None, "rust") == ("no_code", "")
    # BLADE's placeholder for a reply without code fails to compile or run
    msg = "Could not extract generated code. The code should be encapsulated"
    rust = f'compile_error!("{msg}");'
    err = f"The Rust code did not compile:\nerror: {msg}"
    assert failure_category(err, rust, "rust") == ("no_code", "")
    py = f'raise Exception("{msg}")'
    assert failure_category("Traceback ...", py) == ("no_code", "")


def test_failure_category_python():
    syntax = "In the code, line 3, in <module>, ...\nSyntaxError: invalid syntax"
    assert failure_category(syntax, PY) == ("compile_error", "SyntaxError")
    err = (
        "In the code, line 7, in __call__, the following error occurred:\nValueError: x"
    )
    assert failure_category(err, PY) == ("runtime_error", "ValueError")
    assert failure_category("numpy.linalg.LinAlgError: Singular", PY) == (
        "runtime_error",
        "LinAlgError",
    )
    timeout = "Evaluation timed out after 1800 seconds."
    assert failure_category(timeout, PY)[0] == "timeout"
    assert failure_category("something odd", PY) == ("other", "")


def test_failure_category_native():
    compile_err = "The Rust code did not compile:\nerror[E0425]: cannot find value"
    assert failure_category(compile_err, RUST, "rust") == ("compile_error", "")
    library = (
        "The Go code did not compile:\nno required module\n"
        f"Only these libraries are available: {LIBRARIES['go']}."
    )
    assert failure_category(library, GO, "go") == ("compile_error", "library")
    unregistered = "The algorithm was not registered, so it could not be run."
    assert failure_category(unregistered, CPP, "cpp") == ("compile_error", "interface")
    panic = "The algorithm raised an error: panicked at 'index out of bounds'"
    assert failure_category(panic, RUST, "rust") == ("runtime_error", "panic")
    exc = "The algorithm raised an error: std::out_of_range"
    assert failure_category(exc, CPP, "cpp") == ("runtime_error", "exception")
    crash = "The algorithm crashed (segmentation fault: invalid memory access)."
    assert failure_category(crash, CPP, "cpp") == ("runtime_error", "crash")
    budget = (
        "The algorithm was stopped: it kept evaluating after the budget was used up."
    )
    assert failure_category(budget, GO, "go") == ("budget_misuse", "")
    assert failure_category("The evaluation timed out after 10 seconds.", GO, "go")[
        0
    ] == ("timeout")


def test_failure_category_harness_and_budget():
    assert failure_category(HARNESS_ERROR_PREFIX + "boom", PY)[0] == "harness_error"
    assert failure_category("Budget is exhausted.", PY)[0] == "not_evaluated"


def _candidates():
    return pd.DataFrame(
        {
            "run": ["r1"] * 4 + ["r2"] * 3,
            "id": ["a", "b", "c", "d", "e", "f", "g"],
            "parent_ids": [[], ["a"], ["b"], ["b"], [], ["e"], "['f']"],
            "language": ["cpp"] * 4 + ["python"] * 3,
            "category": [
                "valid",
                "compile_error",
                "valid",
                "compile_error",
                "runtime_error",
                "runtime_error",
                "valid",
            ],
        }
    )


def test_category_table():
    table = category_table(_candidates())
    assert table.loc["cpp", "valid"] == pytest.approx(0.5)
    assert table.loc["python", "runtime_error"] == pytest.approx(2 / 3)
    assert table.loc["cpp", "n"] == 4
    assert set(table.columns) <= set(CATEGORIES) | {"n"}


def test_repair_table():
    table = repair_table(_candidates()).set_index(["language", "parent_category"])
    # b (compile error) has children c (valid) and d (compile error).
    assert table.loc[("cpp", "compile_error"), "children"] == 2
    assert table.loc[("cpp", "compile_error"), "valid_rate"] == pytest.approx(0.5)
    assert table.loc[("cpp", "valid"), "valid"] == 0
    # e and f (runtime errors) have children f (failed) and g (valid; parent
    # ids as a string, as read from a log).
    assert table.loc[("python", "runtime_error"), "children"] == 2
    assert table.loc[("python", "runtime_error"), "valid_rate"] == pytest.approx(0.5)


def test_repair_table_without_parents():
    data = _candidates().assign(parent_ids=[[]] * 7)
    assert repair_table(data).empty


# --- tokens -----------------------------------------------------------------


def _conversation(path, replies):
    with open(path, "w") as handle:
        for prompt_tokens, content, tokens in replies:
            handle.write(
                json.dumps({"role": "client", "content": "p", "tokens": prompt_tokens})
                + "\n"
            )
            handle.write(
                json.dumps({"role": "qwen", "content": content, "tokens": tokens})
                + "\n"
            )


def test_match_tokens_out_of_order_and_no_code(tmp_path):
    path = tmp_path / "conversationlog.jsonl"
    _conversation(
        path,
        [
            (10, "```cpp\nCODE_A\n```", 100),
            (11, "no code here", 101),
            (12, "```cpp\nCODE_B\n```", 102),
        ],
    )
    replies = llm_replies(str(path))
    assert [r["completion_tokens"] for r in replies] == [100, 101, 102]
    # Logged in another order than the replies, and one without code.
    tokens = match_tokens(["CODE_B", "", "CODE_A", "CODE_C"], replies)
    assert tokens[0] == (12, 102)
    assert tokens[2] == (10, 100)
    assert tokens[1] == (11, 101)
    assert np.isnan(tokens[3][0])


# --- loading an experiment --------------------------------------------------


def _solution(i, code, language, fitness, error="", parents=(), build=None):
    metadata = {
        "performance_data": (
            [
                {
                    "fid": 1,
                    "iid": 1,
                    "dim": 5,
                    "auc": fitness,
                    "cpu_s": 0.5,
                    "wall_s": 0.6,
                },
                {
                    "fid": 2,
                    "iid": 1,
                    "dim": 5,
                    "auc": fitness,
                    "cpu_s": 1.5,
                    "wall_s": 1.6,
                },
            ]
            if not error
            else []
        )
    }
    if build is not None:
        metadata["build"] = build
    return {
        "id": f"id{i}",
        "fitness": fitness if not error else float("-inf"),
        "name": f"A{i}",
        "description": "",
        "code": code,
        "configspace": "",
        "generation": 0,
        "feedback": error,
        "error": error,
        "parent_ids": list(parents),
        "operator": None,
        "metadata": metadata,
        "language": language,
    }


def _experiment(tmp_path):
    exp = tmp_path / "exp"
    runs = [
        ("BBOB-cpp", "cpp", 0, [0.2, 0.3, None]),
        ("BBOB-cpp", "cpp", 1, [0.1, 0.4, 0.35]),
        ("BBOB-python", "python", 0, [0.25, None, 0.2]),
        ("BBOB-python", "python", 1, [0.15, 0.2, 0.22]),
    ]
    lines = []
    for problem, language, seed, fitnesses in runs:
        log_dir = f"run-M-{problem}-{seed}"
        run = exp / log_dir
        run.mkdir(parents=True)
        replies = []
        with open(run / "log.jsonl", "w") as handle:
            for i, fitness in enumerate(fitnesses):
                code = f"// code {problem} {seed} {i}\n" + (
                    CPP if language == "cpp" else PY
                )
                if fitness is None:
                    error = (
                        "The C++ code did not compile:\nerror: x"
                        if language == "cpp"
                        else "In the code, line 2:\nTypeError: bad"
                    )
                    sol = _solution(i, code, language, 0.0, error, parents=[f"id{i-1}"])
                else:
                    build = (
                        {
                            "build_cpu_s": 2.0,
                            "build_wall_s": 2.5,
                            "build_cached": i == 2,
                        }
                        if language == "cpp"
                        else None
                    )
                    parents = [f"id{i-1}"] if i else []
                    sol = _solution(
                        i, code, language, fitness, parents=parents, build=build
                    )
                handle.write(json.dumps(sol) + "\n")
                replies.append((100 + i, f"```\n{code}\n```", 1000 + i))
        _conversation(run / "conversationlog.jsonl", replies)
        lines.append(
            {
                "method_name": "M",
                "llm_name": "llm",
                "problem_name": problem,
                "seed": seed,
                "log_dir": log_dir,
            }
        )
    with open(exp / "experimentlog.jsonl", "w") as handle:
        for line in lines:
            handle.write(json.dumps(line) + "\n")
    return exp


def test_load_candidates_and_run_summary(tmp_path):
    exp = _experiment(tmp_path)
    data = load_candidates(str(exp))
    assert len(data) == 12
    assert set(data["language"]) == {"cpp", "python"}
    failed = data[data["category"] != "valid"]
    assert set(failed["category"]) == {"compile_error", "runtime_error"}
    assert failed["fitness"].isna().all()  # failures have no fitness
    assert data["completion_tokens"].notna().all()
    assert data.loc[data["category"] == "valid", "cpu_s"].eq(2.0).all()
    assert data.loc[data["language"] == "cpp", "nloc"].gt(5).all()
    assert data.loc[data["language"] == "python", "build_wall_s"].isna().all()

    summary = run_summary(data).set_index(["problem_name", "seed"])
    assert summary.loc[("BBOB-cpp", 0), "best_fitness"] == pytest.approx(0.3)
    assert summary.loc[("BBOB-cpp", 0), "valid_rate"] == pytest.approx(2 / 3)
    # Two uncached builds of 2.5 s (the third failed to compile).
    assert summary.loc[("BBOB-cpp", 0), "build_wall_s"] == pytest.approx(5.0)
    assert summary.loc[("BBOB-cpp", 1), "build_wall_s"] == pytest.approx(5.0)
    assert summary.loc[("BBOB-python", 1), "completion_tokens"] == 3003

    rep = repair_table(data).set_index(["language", "parent_category"])
    # Every cpp parent is valid: 2 children per run; only the last child
    # of seed 0 failed.
    assert rep.loc[("cpp", "valid"), "children"] == 4
    assert rep.loc[("cpp", "valid"), "valid"] == 3

    # Data classes of this module are plain DataFrames: pickle roundtrip.
    assert pickle.loads(pickle.dumps(data)).equals(data)


def test_load_candidates_empty(tmp_path):
    (tmp_path / "empty").mkdir()
    assert load_candidates(str(tmp_path / "empty")).empty


# --- comparisons ------------------------------------------------------------


def test_search_curves_and_auc(tmp_path):
    data = load_candidates(str(_experiment(tmp_path)), metrics=False)
    curves = search_curves(data)
    run = curves[(curves["problem_name"] == "BBOB-python") & (curves["seed"] == 0)]
    assert list(run["best_so_far"]) == [0.25, 0.25, 0.25]
    auc = search_auc(curves).set_index(["problem_name", "seed"])
    assert auc.loc[("BBOB-cpp", 1), "search_auc"] == pytest.approx(
        (0.1 + 0.4 + 0.4) / 3
    )
    # A longer budget carries the last value forward.
    longer = search_curves(data, budget=5)
    assert longer.groupby("run").size().eq(5).all()


def test_compare_groups():
    rng = np.random.default_rng(1)
    data = pd.DataFrame(
        {
            "language": ["python"] * 8 + ["cpp"] * 8 + ["go"] * 8,
            "problem_name": "BBOB",
            "value": np.r_[
                rng.normal(0, 0.01, 8), rng.normal(1, 0.01, 8), rng.normal(0, 0.01, 8)
            ],
        }
    )
    table = compare_groups(data, "value", by=["problem_name"], reference="python")
    assert set(table["a"]) == {"cpp", "go"}
    cpp = table[table["a"] == "cpp"].iloc[0]
    assert cpp["cliffs_delta"] == 1.0
    assert cpp["p_value"] < 0.01
    assert cpp["ci_low"] > 0.9 and cpp["ci_high"] < 1.1
    assert cpp["kruskal_p"] < 0.01
    allpairs = compare_groups(data, "value")
    assert len(allpairs) == 3


def test_compare_groups_small_samples():
    data = pd.DataFrame({"language": ["python", "cpp"], "value": [0.1, 0.2]})
    row = compare_groups(data, "value").iloc[0]
    assert np.isnan(row["p_value"])
    assert row["cliffs_delta"] in (-1.0, 1.0)


# --- families ---------------------------------------------------------------


class _MockLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def query(self, messages):
        self.prompts.append(messages[0]["content"])
        return self.replies.pop(0)


def test_parse_family():
    single = parse_family(
        '{"family": "Differential Evolution", "components": '
        '["differential evolution"], "reason": "r"}'
    )
    assert single["family"] == "differential evolution"
    assert single["labels"] == ["differential evolution"]
    hybrid = parse_family(
        'Sure: {"family": "hybrid", "components": ["local search", "CMA-ES-like", '
        '"magic", "hybrid"], "reason": "two phases"}'
    )
    assert hybrid["components"] == ["local search", "CMA-ES-like", "hybrid"]
    # Multi-label: no "hybrid", in the order of LABELS.
    assert hybrid["labels"] == ["CMA-ES-like", "local search"]
    # The main family joins the labels when the LLM left it out.
    assert parse_family('{"family": "local search", "components": ["random search"]}')[
        "labels"
    ] == ["local search", "random search"]
    assert parse_family('{"family": "quantum annealing"}')["family"] == "other"
    nothing = parse_family("no json")
    assert nothing["family"] is None and nothing["labels"] == []
    assert "hybrid" not in LABELS


def test_to_labels():
    assert to_labels("Local search, differential evolution,hybrid") == [
        "differential evolution",
        "local search",
    ]
    assert to_labels(None) == [] and to_labels(float("nan")) == []
    assert to_labels(["particle swarm", "particle swarm"]) == ["particle swarm"]


def test_label_families_and_review():
    llm = _MockLLM(
        [
            '{"family": "particle swarm", "components": ["particle swarm"], "reason": "v"}',
            '{"family": "local search", "components": [], "reason": "hill"}',
            '{"family": "hybrid", "components": ["differential evolution", "local search"]}',
            '{"family": "random search", "components": [], "reason": "rs"}',
        ]
    )
    data = pd.DataFrame(
        {"code": [PY, CPP, RUST, GO], "language": ["python", "cpp", "rust", "go"]}
    )
    labelled = label_families(llm, data)
    assert list(labelled["family"]) == [
        "particle swarm",
        "local search",
        "hybrid",
        "random search",
    ]
    assert labelled["labels"].iloc[2] == ["differential evolution", "local search"]
    assert "```rust" in llm.prompts[2] and "Rust" in llm.prompts[2]
    sample = review_sample(labelled, n=4)
    assert len(sample) == 4
    assert all(labels == [] for labels in sample["human_labels"])
    assert label_agreement(sample)["n"] == 0


def test_label_agreement():
    reviewed = pd.DataFrame(
        {
            "labels": [
                ["differential evolution", "local search"],
                ["particle swarm"],
                ["local search"],
                ["random search"],
            ],
            "human_labels": [
                ["differential evolution", "local search"],
                ["particle swarm", "local search"],
                "differential evolution",  # a comma-separated string works too
                [],  # not reviewed: skipped
            ],
        }
    )
    result = label_agreement(reviewed)
    assert result["n"] == 3
    assert result["exact"] == pytest.approx(1 / 3)
    assert result["jaccard"] == pytest.approx((1 + 0.5 + 0) / 3)
    per = result["per_label"]
    # local search: LLM says yes in rows 1 and 3, the human in rows 1 and 2.
    assert per.loc["local search", ["tp", "fp", "fn", "tn"]].tolist() == [1, 1, 1, 0]
    assert per.loc["local search", "f1"] == pytest.approx(0.5)
    assert per.loc["particle swarm", "kappa"] == pytest.approx(1.0)
    assert "random search" not in per.index


def test_label_matrix_and_table():
    data = pd.DataFrame(
        {
            "language": ["python"] * 4 + ["rust"] * 4,
            "labels": [
                ["CMA-ES-like", "local search"],
                ["CMA-ES-like"],
                ["CMA-ES-like", "differential evolution"],
                ["differential evolution"],
                ["differential evolution"],
                ["differential evolution", "local search"],
                ["differential evolution"],
                ["local search"],
            ],
        }
    )
    matrix = label_matrix(data)
    assert list(matrix.columns) == list(LABELS)
    assert matrix["CMA-ES-like"].tolist() == [1, 1, 1, 0, 0, 0, 0, 0]
    table = label_table(data)
    assert table.loc["CMA-ES-like", "python"] == pytest.approx(0.75)
    assert table.loc["CMA-ES-like", "rust"] == 0
    assert table.loc["differential evolution", "n"] == 5
    assert "particle swarm" not in table.index
    assert (table["p_holm"] >= table["p_value"]).all()
    ref = label_table(data, reference="python")
    assert ref.loc["CMA-ES-like", "odds_rust"] == 0
    assert 0 < ref.loc["CMA-ES-like", "p_rust"] <= ref.loc["CMA-ES-like", "p_holm_rust"]


def test_family_prompt_lists_families():
    prompt = family_prompt(GO, "go")
    assert "```go" in prompt and "CMA-ES-like" in prompt and "JSON" in prompt


# --- plots and Python AST metrics -------------------------------------------


def test_plots_render(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from iohblade.analysis import plots

    data = load_candidates(str(_experiment(tmp_path)), metrics=False)
    summary = run_summary(data)
    fig, axes = plt.subplots(2, 2)
    plots.plot_categories(data, ax=axes[0, 0])
    plots.plot_by_language(summary, "completion_tokens", ax=axes[0, 1], log=True)
    plots.plot_quality_vs_cost(data, ax=axes[1, 0])
    plots.plot_search_curves(search_curves(data), ax=axes[1, 1])
    # Languages keep the fixed order (Python before C++).
    labels = [t.get_text() for t in axes[0, 0].get_xticklabels()]
    assert labels == ["Python", "C++"]
    fig.savefig(tmp_path / "plots.png")
    plt.close(fig)
    assert (tmp_path / "plots.png").stat().st_size > 0


def test_search_curve_plot_counts_runs_without_valid_candidates():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from iohblade.analysis import plots

    # Two Rust runs: one finds 0.6 at once, the other nothing valid yet.
    curves = pd.DataFrame(
        {
            "run": ["a", "a", "b", "b"],
            "eval": [1, 2, 1, 2],
            "best_so_far": [0.6, 0.6, np.nan, 0.2],
            "language": "rust",
        }
    )
    fig, ax = plt.subplots()
    plots.plot_search_curves(curves, ax=ax)
    line = ax.get_lines()[0]
    assert np.allclose(line.get_ydata(), [0.3, 0.4])
    plt.close(fig)
    # No failure category is drawn in a language's colour.
    assert not set(plots.CATEGORY_COLOURS.values()) & set(
        plots.LANGUAGE_COLOURS.values()
    )


def test_python_ast_metrics():
    from iohblade.analysis import python_ast_metrics

    metrics = python_ast_metrics(PY)
    assert metrics and all(k.startswith("ast_") for k in metrics)
    assert python_ast_metrics("def broken(:") == {}
