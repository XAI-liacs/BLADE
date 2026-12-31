import json
import os

# Use a non-interactive backend for CI
import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.graph_objects as go

import iohblade

# Adjust imports to match your actual package structure
from iohblade.plots import (
    _pareto_front_mask,
    plot_boxplot_fitness,
    plot_boxplot_fitness_hue,
    plot_code_evolution_graphs,
    plot_convergence,
    plot_experiment_CEG,
    plot_pareto_front,
    plot_token_usage,
)

# ------------------------------------------------------------------------
# Mock objects and data
# ------------------------------------------------------------------------


class MockExperimentLogger:
    """A minimal mock that simulates the interface needed by your plots."""

    def __init__(self):
        # Some dummy data with the columns your plot functions expect
        self.mock_data = pd.DataFrame(
            {
                "method_name": ["m1", "m1", "m2", "m2"],
                "problem_name": ["p1", "p1", "p1", "p1"],
                "seed": [0, 0, 1, 1],
                "_id": [0, 1, 2, 3],
                "id": ["0", "1", "2", "3"],
                "fitness": [0.0, 1.5, 0.5, 2.0],
                "code": [
                    "print('hello')",
                    "def f(): pass",
                    "def g(): pass",
                    """
def run(budget=100, dim=5):
    for i in range(budget):
        print(i)
    return i+1
""",
                ],
                "parent_ids": ["[]", '["0"]', '["1","0"]', '["2"]'],
                "log_dir": [f"run{i}" for i in range(4)],
            }
        )
        # Additional problems, if you want to test multi-problem plotting
        self.mock_data2 = pd.DataFrame(
            {
                "method_name": ["m1", "m2", "m1", "m2"],
                "problem_name": ["p2", "p2", "p2", "p2"],
                "seed": [0, 0, 1, 1],
                "_id": [0, 1, 2, 3],
                "id": ["0", "1", "2", "3"],
                "fitness": [1.0, 2.0, 3.0, 4.0],
                "code": ["code e", "code f", "code g", "code h"],
                "parent_ids": ["[]", "[]", "[]", "[]"],
                "log_dir": [f"run{i+4}" for i in range(4)],
            }
        )

    @property
    def dirname(self):
        return "mock_dir"

    def get_methods_problems(self):
        """Return the unique methods and problems in the log."""
        methods = self.mock_data["method_name"].unique().tolist()
        problems = list(
            set(self.mock_data["problem_name"].unique())
            | set(self.mock_data2["problem_name"].unique())
        )
        return (methods, sorted(problems))

    def get_problem_data(self, problem_name):
        """Return a dataframe filtered by problem name."""
        # Combine both mock_data sets so that each problem can be tested
        combined = pd.concat([self.mock_data, self.mock_data2], ignore_index=True)
        return combined[combined["problem_name"] == problem_name].copy()

    def get_data(self):
        """Return a combined dataframe to mimic the real logger's get_data()."""
        return pd.concat([self.mock_data, self.mock_data2], ignore_index=True)


@pytest.fixture
def mock_logger(tmp_path, monkeypatch):
    # If the plotting code tries to save a file, it’ll do so in this tmp path
    monkeypatch.chdir(tmp_path)
    logger = MockExperimentLogger()
    os.makedirs(logger.dirname, exist_ok=True)
    df = pd.concat([logger.mock_data, logger.mock_data2], ignore_index=True)
    for ld in df["log_dir"]:
        run_dir = os.path.join(logger.dirname, ld)
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, "conversationlog.jsonl"), "w") as f:
            f.write(json.dumps({"tokens": 5, "content": "x"}) + "\n")
    return logger


# ------------------------------------------------------------------------
# Tests for each plotting function
# ------------------------------------------------------------------------
def test_plot_experiment_CEG(mock_logger):
    # Ensure the function runs. It creates multiple subplots for multiple problems.
    plot_experiment_CEG(
        logger=mock_logger,
        metric="total_token_count",
        budget=3,
        save=False,
        max_seeds=2,
    )
    fig = plt.gcf()
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_plot_boxplot_fitness(mock_logger):
    # The code references the "fitness" column, so we just run it:
    plot_boxplot_fitness(
        logger=mock_logger, y_label="Fitness", x_label="Method", problems=["p1", "p2"]
    )
    assert isinstance(plt.gcf(), plt.Figure)
    plt.close("all")


def test_plot_token_usage(mock_logger):
    plot_token_usage(mock_logger, save=False)
    assert isinstance(plt.gcf(), plt.Figure)
    plt.close("all")


# ---------------------------------------------------------------------------
# Multi-objective helpers and plots
# ---------------------------------------------------------------------------


class MockMOLogger:
    """Mock logger that returns multi-objective fitness dicts."""

    def __init__(self):
        self.mock_data = pd.DataFrame(
            {
                "method_name": ["m1", "m1", "m2", "m2"],
                "problem_name": ["mo1", "mo1", "mo1", "mo1"],
                "seed": [0, 0, 1, 1],
                "_id": [0, 1, 2, 3],
                "id": ["0", "1", "2", "3"],
                # multi-objective fitness stored as dict
                "fitness": [
                    {"f1": -0.5, "f2": -3.0},
                    {"f1": -0.1, "f2": -3.5},
                    {"f1": -1.0, "f2": -2.0},
                    {"f1": -0.3, "f2": -3.2},
                ],
                "fitness_scalar": [-1.75, -1.80, -1.50, -1.75],
                "code": ["code_a", "code_b", "code_c", "code_d"],
                "parent_ids": ["[]", '["0"]', '["1"]', '["2"]'],
                "log_dir": [f"run{i}" for i in range(4)],
            }
        )

    @property
    def dirname(self):
        return "mock_mo_dir"

    def get_methods_problems(self):
        methods = self.mock_data["method_name"].unique().tolist()
        problems = self.mock_data["problem_name"].unique().tolist()
        return methods, problems

    def get_problem_data(self, problem_name):
        return self.mock_data[self.mock_data["problem_name"] == problem_name].copy()

    def get_data(self):
        return self.mock_data.copy()


@pytest.fixture
def mock_mo_logger(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    logger = MockMOLogger()
    os.makedirs(logger.dirname, exist_ok=True)
    return logger


def test_pareto_front_mask():
    """Non-dominated mask uses maximisation (BLADE convention: higher = better)."""
    # Points (xs, ys) where each axis is a negated objective.
    # (3, 0), (2, 1), (0, 3) form the Pareto front; (1, 0.5) is dominated.
    xs = np.array([3.0, 2.0, 0.0, 1.0])
    ys = np.array([0.0, 1.0, 3.0, 0.5])
    mask = _pareto_front_mask(xs, ys)  # maximisation=True by default
    assert mask[0]  # (3.0, 0.0) – non-dominated
    assert mask[1]  # (2.0, 1.0) – non-dominated
    assert mask[2]  # (0.0, 3.0) – non-dominated
    assert not mask[3]  # (1.0, 0.5) – dominated by (2.0, 1.0)

    # With maximisation=False: (0.5, 0.5) is dominated by (0.0, 0.0)
    xs = np.array([0.0, 1.0, 0.5])
    mask = _pareto_front_mask(xs, xs, maximisation=False)
    assert mask[0] and not mask[2]


def test_plot_convergence_multiobjective(mock_mo_logger):
    """plot_convergence should run without error on multi-objective data."""
    plot_convergence(
        logger=mock_mo_logger,
        metric="Fitness (scalar)",
        budget=4,
        save=False,
    )
    fig = plt.gcf()
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_plot_pareto_front(mock_mo_logger):
    """plot_pareto_front should produce a Figure for multi-objective data."""
    fig = plot_pareto_front(
        logger=mock_mo_logger,
        objective_x="f1",
        objective_y="f2",
        save=False,
        return_fig=True,
    )
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_plotly_code_evolution_multiobjective():
    """plotly_code_evolution handles fitness stored as dicts; the x axis is
    the evaluation order."""
    df = pd.DataFrame(
        {
            "id": ["a", "b", "c"],
            "parent_ids": ["[]", '["a"]', '["b"]'],
            "fitness": [
                {"f1": -1.0, "f2": -2.0},
                {"f1": -0.5, "f2": -2.5},
                {"f1": -0.2, "f2": -3.0},
            ],
            "code": ["print('a')", "print('b')", "print('c')"],
        }
    )
    fig = iohblade.plots.plotly_code_evolution(df, feature="total_token_count")
    assert isinstance(fig, go.Figure)
    assert list(fig.data[-1].x) == [1, 2, 3]


@pytest.mark.parametrize("style", ["modern", "classic"])
def test_code_evolution_with_missing_text(style):
    """Text that only some candidates have (an error); pandas 3 refuses to
    fill a gap in a text column with 0."""
    df = pd.DataFrame(
        {
            "id": ["a", "b", "c"],
            "parent_ids": ["[]", '["a"]', '["b"]'],
            "fitness": [1.0, 2.0, 3.0],
            "error": [None, "NameError", None],
            "code": ["print('a')", "print('b')", "print('c')"],
        }
    )
    fig = iohblade.plots.plotly_code_evolution(
        df, feature="total_token_count", style=style
    )
    assert isinstance(fig, go.Figure)
    fig, ax = plt.subplots()
    plot_code_evolution_graphs(
        df, plot_features=["total_token_count"], ax=ax, save=False, style=style
    )
    plt.close("all")


@pytest.mark.parametrize("all_failed", [True, False])
def test_boxplots_skip_failed_runs(mock_logger, all_failed):
    """Failed runs (-inf) used to make seaborn raise when a problem had none
    left; such a problem now gets an empty, labelled axis."""
    mock_logger.mock_data["fitness"] = -np.inf
    if all_failed:
        mock_logger.mock_data2["fitness"] = -np.inf
    plot_boxplot_fitness(logger=mock_logger)
    texts = [t.get_text() for ax in plt.gcf().axes for t in ax.texts]
    assert texts.count("No successful runs") == (2 if all_failed else 1)
    plt.close("all")
    plot_boxplot_fitness_hue(logger=mock_logger)
    texts = [t.get_text() for ax in plt.gcf().axes for t in ax.texts]
    assert texts.count("No successful runs") == (2 if all_failed else 1)
    plt.close("all")
