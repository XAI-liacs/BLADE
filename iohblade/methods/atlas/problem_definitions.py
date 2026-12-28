# Replaces ATLAS's framework/problem_definitions.py
"""The parts of a BLADE problem that ATLAS's prompts use."""

from __future__ import annotations

from dataclasses import dataclass

from ...problem import Problem
from ..prompt_utils import example_interface, task_context

# The original's defaults (ProblemConfig in framework/problem_definitions.py).
TASK_DESCRIPTION = "Your task is to design an algorithm to solve the following problem:"
APPROACH_GUIDANCE = (
    "You may use any algorithmic approach you choose: classical algorithms, "
    "heuristics, meta-heuristics, hybrid, or novel methods you devise."
)


@dataclass
class ProblemConfig:
    """Prompt material for one problem.

    ATLAS describes its four problems with separate input, output and
    constraint fields; a BLADE problem states these in its task prompt.
    """

    problem_description: str
    example: str
    interface: str
    interface_requirement: str
    needs_class: bool
    allow_randomness: bool = True
    task_description: str = TASK_DESCRIPTION
    approach_guidance: str = APPROACH_GUIDANCE

    @classmethod
    def from_problem(
        cls, problem: Problem, allow_randomness: bool = True
    ) -> ProblemConfig:
        """Take the description, interface and example from ``problem``.

        The problem's answer format is left out: ATLAS asks for JSON.
        """
        example = (getattr(problem, "example_prompt", "") or "").strip()
        example_class = example_interface(problem)
        if example_class is None:
            interface = "algorithm"
            requirement = (
                "Provide complete Python code with the interface given in the "
                "problem description"
            )
        else:
            interface = "algorithm class"
            signatures = [_signature("__init__", example_class["init_inputs"])]
            if example_class["func_name"]:
                signatures.append(
                    _signature(example_class["func_name"], example_class["func_inputs"])
                )
            requirement = "Provide a Python class with " + " and ".join(signatures)
        return cls(
            problem_description=task_context(problem),
            example=example,
            interface=interface,
            interface_requirement=requirement,
            needs_class=example_class is not None,
            allow_randomness=allow_randomness,
        )


def _signature(name: str, inputs: list[str]) -> str:
    return f"`def {name}({', '.join(['self', *inputs])}):`"
