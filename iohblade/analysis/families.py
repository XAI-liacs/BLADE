"""Algorithm-family labels for generated algorithms, assigned by an LLM.

The LLM reads the code (any of the four languages) and picks one family
from :data:`FAMILIES`, with the components it recognises and a short reason.
The labels are meant to be checked by hand on a sample
(:func:`review_sample`).
"""

from __future__ import annotations

import json
import re

import pandas as pd

FAMILIES = (
    "CMA-ES-like",
    "evolution strategy",
    "differential evolution",
    "particle swarm",
    "genetic algorithm",
    "local search",
    "simplex / Nelder-Mead",
    "simulated annealing",
    "surrogate-based",
    "hybrid",
    "random search",
    "other",
)

_PROMPT = """You classify optimisation algorithms by family. Below is an
algorithm for continuous black-box optimisation, written in {language}.

Pick the ONE family that describes its main search mechanism:
{families}

Definitions:
- CMA-ES-like: samples from a multivariate normal whose covariance matrix is
  adapted (CMA-ES and variants, including sep-CMA or restarts).
- evolution strategy: mutation-based ES without full covariance adaptation
  ((1+1)-ES, (mu,lambda)-ES with step-size control).
- differential evolution: mutation by scaled differences of population
  members (DE, SHADE, JADE, ...).
- particle swarm: velocities pulled towards personal and global bests.
- genetic algorithm: crossover and mutation of a population.
- local search: coordinate, pattern or gradient-free hill climbing,
  Powell-like line searches.
- simplex / Nelder-Mead: a simplex with reflection, expansion, contraction.
- simulated annealing: acceptance of worse points with a temperature.
- surrogate-based: a fitted model (GP, RBF, quadratic) chooses the points.
- hybrid: two or more of the above with a substantial share each (e.g. DE
  with a CMA-ES or Nelder-Mead phase).
- random search: independent random sampling, possibly shrinking a region.
- other: none of the above.

Answer with JSON only, in this form:
{{"family": "<one of the families>", "components": ["<family>", ...],
"reason": "<one sentence>"}}
"components" lists every family the algorithm uses (for a hybrid at least
two).

```{fence}
{code}
```
"""

_FENCES = {"python": "python", "cpp": "cpp", "rust": "rust", "go": "go"}
_DISPLAY = {"python": "Python", "cpp": "C++", "rust": "Rust", "go": "Go"}


def family_prompt(code: str, language: str = "python") -> str:
    """The prompt that asks for the family of ``code``."""
    return _PROMPT.format(
        language=_DISPLAY.get(language, language),
        families="\n".join(f"- {f}" for f in FAMILIES),
        fence=_FENCES.get(language, ""),
        code=code,
    )


def parse_family(reply: str) -> dict:
    """Read the LLM's JSON answer.

    Unknown families become ``"other"``; a reply without JSON gives
    ``family: None``.

    Returns:
        dict: ``family``, ``components`` (list) and ``reason``.
    """
    match = re.search(r"\{.*\}", reply or "", re.DOTALL)
    if not match:
        return {"family": None, "components": [], "reason": ""}
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"family": None, "components": [], "reason": ""}
    lookup = {f.lower(): f for f in FAMILIES}
    family = lookup.get(str(data.get("family", "")).strip().lower(), "other")
    components = [
        lookup[c.strip().lower()]
        for c in data.get("components", []) or []
        if isinstance(c, str) and c.strip().lower() in lookup
    ]
    return {
        "family": family,
        "components": components,
        "reason": str(data.get("reason", "")),
    }


def label_family(llm, code: str, language: str = "python") -> dict:
    """Ask ``llm`` (an :class:`iohblade.llm.LLM`) for the family of ``code``.

    Returns:
        dict: :func:`parse_family` of the reply, plus ``reply``.
    """
    reply = llm.query([{"role": "user", "content": family_prompt(code, language)}])
    result = parse_family(reply)
    result["reply"] = reply
    return result


def label_families(llm, data: pd.DataFrame) -> pd.DataFrame:
    """Label every row of ``data`` (columns ``code`` and ``language``).

    Returns:
        pd.DataFrame: ``data`` with ``family``, ``components``,
        ``family_reason`` and ``family_reply``.
    """
    results = [
        label_family(llm, code, language or "python")
        for code, language in zip(data["code"], data["language"])
    ]
    data = data.copy()
    data["family"] = [r["family"] for r in results]
    data["components"] = [r["components"] for r in results]
    data["family_reason"] = [r["reason"] for r in results]
    data["family_reply"] = [r["reply"] for r in results]
    return data


def review_sample(
    labelled: pd.DataFrame, n: int = 20, by: str = "language", seed: int = 0
) -> pd.DataFrame:
    """A sample of labelled algorithms to check by hand: about ``n`` rows,
    spread evenly over the values of ``by``, with an empty ``human_family``
    column to fill in."""
    groups = labelled.groupby(by, sort=True)
    per_group = max(1, n // max(1, groups.ngroups))
    sample = groups.apply(
        lambda g: g.sample(min(len(g), per_group), random_state=seed),
        include_groups=False,
    ).reset_index(level=0)
    sample["human_family"] = ""
    return sample.reset_index(drop=True)


def agreement(reviewed: pd.DataFrame) -> float:
    """Share of reviewed rows (non-empty ``human_family``) where the LLM's
    ``family`` equals the human label."""
    done = reviewed[reviewed["human_family"].fillna("").astype(str).str.strip() != ""]
    if not len(done):
        return float("nan")
    return float((done["family"] == done["human_family"].str.strip()).mean())
