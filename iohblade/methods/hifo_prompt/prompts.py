"""Prompts of HiFo-Prompt.

The operator prompts are ported verbatim from
``hifo/src/hifo/methods/hifo/hifo_evolution.py``, and the original seed
insights and extraction prompt from ``insight_pool.py`` and
``hifo_interface_EC.py`` of https://github.com/Challenger-XJTU/HiFo-Prompt
(commit e64ce9e, MIT, see ``LICENSE`` in this folder). The problem-neutral
seed insights and extraction prompt are BLADE's.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from ...problem import Problem
from ..eoh import _BladePrompts


class Individual(Protocol):
    """What a prompt shows of a parent."""

    description: str
    code: str


# region Insights.
ORIGINAL_SEED_INSIGHTS = (
    "Design adaptive hybrid meta-heuristics synergistically fusing multiple search paradigms and dynamically tune operator parameters based on search stage or problem features",
    "Employ machine learning or pattern recognition to mine deep problem structures and optimal solution patterns then use learned insights to intelligently bias towards promising search regions or constructive choices",
    "Explore objective function engineering by introducing auxiliary or surrogate objectives or by dynamically adjusting weights to reshape the search landscape aiding escape from local optima or guiding diverse exploration",
    "Construct problem specialized efficient solution representations and co design dedicated core operators to fully leverage representation structure for powerful solution space exploration",
    "Implement intelligent diversification and restart strategies based on solution feature space analysis systematically targeting uncovered feature regions to promote global search coverage and escape deep local optima",
)

NEUTRAL_SEED_INSIGHTS = (
    "Combine complementary strategies and adapt their parameters to the progress made so far",
    "Exploit structure in the problem and in the results gathered so far to decide where to spend further effort",
    "Start with broad exploration and shift gradually towards refining the most promising candidates",
    "Represent candidate solutions so that useful changes are easy to make and invalid ones are rare",
    "Detect stagnation and recover by diversifying or restarting while keeping the best result found",
)

# ``{algorithms}`` is replaced by the numbered descriptions of the elite.
ORIGINAL_EXTRACTION_PROMPT = (
    "The following are core descriptions of high-performance optimization algorithms evolved recently:\n"
    "{algorithms}"
    "\nPlease extract 1-2 concise, generic, and performance-positive [design principles] or [effective patterns] from the above algorithms."
    "\nThese principles should be applicable to various combinatorial optimization problems, not just the specific problem domain."
    "\nWhen formulating these principles, it is essential to draw insights from *both* the conceptual natural language descriptions *and* their corresponding code implementations. Focus on identifying the underlying strategic design choices and algorithmic methodologies rather than superficial characteristics or specific implementation minutiae."
    "\nEach principle/pattern should be expressed as an independent sentence in the following format:"
    "\n- Balance local optimization with global solution structure when making decisions."
    "\n- Prioritize choices that maintain flexibility for future decision-making steps."
    "\n- Implement adaptive mechanisms that respond to problem instance characteristics."
)

NEUTRAL_EXTRACTION_PROMPT = (
    ORIGINAL_EXTRACTION_PROMPT.replace(
        "high-performance optimization algorithms", "high-performance algorithms"
    )
    .replace(
        "various combinatorial optimization problems, not just the specific problem domain",
        "a wide range of problems, not just the specific problem domain",
    )
    .replace(
        "Balance local optimization with global solution structure when making decisions.",
        "Balance the refinement of good candidates with the search for different ones.",
    )
    .replace(
        "Prioritize choices that maintain flexibility for future decision-making steps.",
        "Keep intermediate results that later steps can reuse.",
    )
)


def extraction_prompt(template: str, elite: Sequence[Individual]) -> str:
    """The prompt that asks for insights from the best individuals.

    As in the original, an algorithm is shown by its description, and by its
    (truncated) code only when the description has at most 8 characters.
    """
    lines = ""
    for i, individual in enumerate(elite):
        content = individual.description.strip()
        if len(content) <= 8:
            content = individual.code
            if len(content) > 1000:
                content = content[:800] + "...\n# (truncated for brevity)"
        lines += f"{i + 1}. Algorithm: {content}\n"
    return template.replace("{algorithms}", lines)


def parse_insights(response: str) -> list[str]:
    """The insights in a reply: its lines that start with ``-``."""
    lines = [line.strip() for line in response.split("\n")]
    items = [line[2:].strip() for line in lines if line.startswith("-")]
    return [item for item in items if len(item) > 10]


# endregion


# region Operators.
# Per operator: how its design directive is introduced, and the closing
# sentence for each regime.
_GUIDANCE: dict[str, dict[str, str]] = {
    "i1": {
        "directive": "For this task, please pay special attention to: ",
        "exploration": "Try to explore a significantly different approach compared to conventional solutions.",
        "exploitation": "Focus on refining and optimizing the most effective patterns in optimization algorithms.",
        "balanced": "Strike a balance between novel ideas and proven effective techniques.",
    },
    "e1": {
        "directive": "For this exploration, please pay special attention to: ",
        "exploration": "Try to explore a significantly different approach from both the provided algorithms and conventional solutions.",
        "exploitation": "Focus on combining the strengths from the provided algorithms while addressing their limitations.",
        "balanced": "Create a balanced algorithm that introduces some novel ideas while building on proven patterns from the examples.",
    },
    "e2": {
        "directive": "For this recombination, please pay special attention to: ",
        "exploration": "Extend the backbone idea in a novel direction that differs from the provided algorithms.",
        "exploitation": "Refine and optimize the backbone idea to create a more effective implementation.",
        "balanced": "Balance between preserving the effective aspects of the backbone while introducing some novel improvements.",
    },
    "m1": {
        "directive": "For this mutation, please pay special attention to: ",
        "exploration": "Introduce significant modifications to create a distinctly different variant.",
        "exploitation": "Focus on refining and optimizing the algorithm while preserving its core structure.",
        "balanced": "Modify key components of the algorithm while preserving its effective aspects.",
    },
    "m2": {
        "directive": "When adjusting parameters, please pay special attention to: ",
        "exploration": "Try significantly different parameter values or even a completely different parameterization scheme.",
        "exploitation": "Fine-tune the parameters to optimize performance while keeping the same general structure.",
        "balanced": "Modify some parameters substantially while making minor adjustments to others.",
    },
    "m3": {
        "directive": "When simplifying, please pay special attention to: ",
        "exploration": "Consider more radical simplifications that may lead to novel but robust approaches.",
        "exploitation": "Focus on precise, targeted simplifications of components that are likely overfit.",
        "balanced": "Find a balance between simplification and preserving the algorithm's proven strengths.",
    },
}

#: Operators that create offspring from the population (``i1`` initialises).
OPERATORS = ("e1", "e2", "m1", "m2", "m3")
#: Operators that show several parents; the others show one.
CROSSOVERS = ("e1", "e2")

_DESCRIBE = (
    "First, describe your new algorithm and main steps in one sentence. "
    "The description must be inside a brace. Next, "
)


class OperatorPrompts:
    """Builds the operator prompts for a BLADE problem.

    The interface of the code is stated as in BLADE's EoH adapter
    (:class:`iohblade.methods.eoh._BladePrompts`): in the original's words
    when the interface the problem declares matches its example code, else
    by reference to the example class.
    """

    def __init__(self, problem: Problem):
        prompts = _BladePrompts(problem)
        self.task = prompts.get_task()
        self.other_inf = prompts.get_other_inf()
        if prompts.declared_interface:
            inputs = prompts.get_func_inputs()
            outputs = prompts.get_func_outputs()
            self.inout_inf = prompts.get_inout_inf()
            self.implement = (
                "implement it in Python as a function named "
                f"{prompts.get_func_name()}. This function should accept "
                f"{len(inputs)} input(s): {_quoted(inputs)}. The function "
                f"should return {len(outputs)} output(s): {_quoted(outputs)}. "
                f"{self.inout_inf} "
            )
        else:
            self.implement = prompts.get_example_interface()
            self.inout_inf = self.implement.strip()

    def build(
        self,
        operator: str,
        parents: Sequence[Individual],
        insights: Sequence[str],
        directive: str,
        regime: str,
    ) -> str:
        """The prompt of ``operator`` with the insights and the guidance."""
        guidance = _GUIDANCE[operator]
        prompt = self._instruction(operator, parents)
        if insights:
            prompt += (
                "\nConsider these successful design principles I've observed "
                "recently:\n" + "\n".join(f"- {tip}" for tip in insights)
            )
        prompt += f"\n{guidance['directive']}{directive}"
        prompt += f"\n{guidance[regime]}"
        return prompt + "\nDo not give additional explanations."

    def _instruction(self, operator: str, parents: Sequence[Individual]) -> str:
        if operator == "m3":
            return (
                "First, you need to identify the main components in the function below. "
                "Next, analyze whether any of these components can be overfit to the in-distribution instances. "
                "Then, based on your analysis, simplify the components to enhance the generalization to potential out-of-distribution instances. "
                "Finally, provide the revised code, keeping the function name, inputs, and outputs unchanged. \n"
                f"{parents[0].code}\n{self.inout_inf}\n"
            )
        code_request = f"{self.implement}{self.other_inf}\n"
        if operator == "i1":
            return f"{self.task}\n{_DESCRIBE}{code_request}"
        if operator in CROSSOVERS:
            text = (
                f"{self.task}\nI have {len(parents)} existing algorithms with "
                "their codes as follows: \n"
            )
            for i, parent in enumerate(parents):
                text += (
                    f"No.{i + 1} algorithm and the corresponding code are: \n"
                    f"{parent.description}\n{parent.code}\n"
                )
            if operator == "e1":
                return (
                    f"{text}Please help me create a new algorithm that has a totally different form from the given ones. \n"
                    f"{_DESCRIBE}{code_request}"
                )
            return (
                f"{text}Please help me create a new algorithm that has a totally different form from the given ones but can be motivated from them. \n"
                "Firstly, identify the common backbone idea in the provided algorithms. Secondly, based on the backbone idea describe your new algorithm in one sentence. "
                f"The description must be inside a brace. Thirdly, {code_request}"
            )
        request = {
            "m1": "Please assist me in creating a new algorithm that has a different form but can be a modified version of the algorithm provided. \n",
            "m2": "Please identify the main algorithm parameters and assist me in creating a new algorithm that has a different parameter settings of the score function provided. \n",
        }[operator]
        return (
            f"{self.task}\nI have one algorithm with its code as follows. "
            f"Algorithm description: {parents[0].description}\n"
            f"Code:\n{parents[0].code}\n{request}{_DESCRIBE}{code_request}"
        )


def _quoted(names: Sequence[str]) -> str:
    return ", ".join(f"'{name}'" for name in names)


# endregion
