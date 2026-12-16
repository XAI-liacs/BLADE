"""Prompt text describing the native interface to the LLM.

:func:`api_description` explains, per language, how a native algorithm is
written: the class or type, the black box, how a run ends and the allowed
libraries. The problem prompts for native languages (BBOB / SBOX-COST)
include it.

The black box's ``seed()`` is described on purpose: each run has its own
reproducible seed (:func:`~iohblade.native.run.run_seed`), so an algorithm
that seeds its random number generator with it is reproducible.
"""

from __future__ import annotations

from ..languages import get_language

_CPP = """\
Write the algorithm in C++17 as a class with a constructor
`MyAlgorithm(int budget, int dim)` and a method
`void operator()(blade::BlackBox& f)` that minimises `f`. Start the code with
`#include "blade.hpp"` and end it with `BLADE_REGISTER(MyAlgorithm)` (use your
class name). The black box `f` provides:
- `double f(const std::vector<double>& x)`: evaluates `x` (`dim` values).
- `f.dim()`, `f.budget()`, `f.lower()` and `f.upper()` (bounds per
  dimension, `std::vector<double>`), `f.evaluations()`, `f.best_y()`,
  `f.best_x()`.
- `f.seed()`: the seed of this run (`unsigned long long`). Seed your random
  number generator with it, e.g. `std::mt19937_64 rng(f.seed());`, so runs
  are reproducible.
When the budget is used up, the next evaluation ends the run by throwing
`blade::OverBudget`; do not catch it (`catch (...)`), and do not evaluate more
than `budget` points. Only the C++ standard library and Eigen 3.4
(`#include <Eigen/Dense>`) are available."""

_RUST = """\
Write the algorithm in Rust (edition 2021) as a struct implementing the
`Optimizer` trait: `fn new(budget: usize, dim: usize) -> Self` and
`fn optimize(&mut self, f: &mut BlackBox)`, which minimises `f`. Start the code
with `use crate::blade::{BlackBox, Optimizer};` and end it with
`crate::blade_register!(MyAlgorithm);` (use your struct name). The black box
`f` provides:
- `f.call(&x) -> f64`: evaluates `x: &[f64]` (`dim` values).
- `f.dim()`, `f.budget()`, `f.lower()` and `f.upper()` (bounds per
  dimension, `&[f64]`), `f.evaluations()`, `f.best_y()`, `f.best_x()`.
- `f.seed() -> u64`: the seed of this run. Seed your random number generator
  with it, e.g. `let mut rng = StdRng::seed_from_u64(f.seed());`, so runs
  are reproducible.
When the budget is used up, the next evaluation ends the run by unwinding;
do not catch it (`catch_unwind`), and do not evaluate more than `budget`
points. Only the Rust standard library and the crates `rand` 0.8,
`rand_distr` 0.4 and `nalgebra` 0.33 are available."""

_GO = """\
Write the algorithm in Go in `package main`, as a type with a method
`Optimize(f *BlackBox)` that minimises `f`, and a function
`func NewAlgorithm(budget, dim int) Optimizer` that returns it, e.g.
`return &MyAlgorithm{budget: budget, dim: dim}`. The black box `f` provides:
- `f.Call(x []float64) float64`: evaluates `x` (`Dim()` values).
- `f.Dim()`, `f.Budget()`, `f.Lower()` and `f.Upper()` (bounds per
  dimension, `[]float64`), `f.Evaluations()`, `f.BestY()`, `f.BestX()`.
- `f.Seed() uint64`: the seed of this run. Seed your random number generator
  with it, e.g. `rng := rand.New(rand.NewPCG(f.Seed(), 0))` with
  `math/rand/v2`, so runs are reproducible.
When the budget is used up, the next evaluation ends the run by panicking;
do not recover from it, and do not evaluate more than `Budget()` points.
Only the Go standard library and gonum (`gonum.org/v1/gonum/...`) are
available."""

_API = {"cpp": _CPP, "rust": _RUST, "go": _GO}


def api_description(language: str) -> str:
    """How to write an algorithm in a native ``language`` (prompt text).

    Raises:
        ValueError: For an unknown or non-native language.
    """
    spec = get_language(language)
    if spec.name not in _API:
        raise ValueError(f"{spec.display_name} is not a native language.")
    return _API[spec.name]
