from abc import ABC, abstractmethod
from typing import Any, Iterable

from .languages import LANGUAGES, get_language
from .llm import LLM
from .problem import Problem
from .solution import Solution


class Method(ABC):
    # Languages the method can ask the LLM for (see iohblade.languages and
    # Problem.language). Methods whose prompts, parsing or analysis assume
    # Python keep the default; check_languages rejects other problems.
    languages: tuple[str, ...] = ("python",)

    def __init__(self, llm: LLM, budget, name="Method"):
        """
        Initializes a method (optimization algorithm) instance.

        Args:
            llm (LLM): LLM instance to be used.
            budget (int): Budget of evaluations.
            name (str): Name of the method (or variation).
        """
        self.llm = llm
        self.budget = budget
        self.name = name

    @property
    def uses_hpo(self) -> bool:
        """Whether the method samples solutions with a configuration space.

        Such solutions are meant to be tuned (HPO) by the problem; an
        :class:`~iohblade.experiment.Experiment` enables HPO on the problems
        that support it (see :func:`iohblade.hpo.configure_hpo`).
        """
        return False

    def supports_language(self, language: str) -> bool:
        """Whether the method can generate code in ``language``."""
        return self.language_error(language) is None

    def language_error(self, language: str) -> str | None:
        """Why the method cannot generate code in ``language`` (None if it
        can). Subclasses can give a reason that depends on their settings."""
        spec = get_language(language)
        if spec.name in self.languages:
            return None
        return (
            f"{self.name} only generates "
            + ", ".join(get_language(name).display_name for name in self.languages)
            + " code"
        )

    @abstractmethod
    def __call__(self, problem: Problem) -> Solution:
        """
        Executes the search algorithm and returns the best found solution.

        Args:
            problem (Problem): Problem instance being optimized.
        """
        pass

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """
        Returns a dictionary representation of the method including all parameters.

        Returns:
            dict: Dictionary representation of the method.
        """
        pass

    @abstractmethod
    def get_config(self) -> dict[str, Any]:
        """The method's configuration, logged with every run.

        Returns:
            dict[str, Any]: A dictionary with the keys

            - ``name`` (str): the name of the method;
            - ``source`` (str): where the implementation comes from, for
              example ``github.com/vendor/repository@<commit_hash>``;
            - ``config`` (dict): the arguments that configure the method.
        """


ALL_LANGUAGES: tuple[str, ...] = tuple(LANGUAGES)


def problem_language(problem) -> str:
    """The language of the code ``problem`` expects (default ``"python"``)."""
    return get_language(getattr(problem, "language", None) or "python").name


def check_languages(methods: Iterable, problems: Iterable) -> None:
    """Check that every method can generate code in every problem's language.

    An :class:`~iohblade.experiment.Experiment` runs each method on each
    problem; a method that only writes Python would otherwise give code the
    problem cannot evaluate.

    Raises:
        ValueError: Naming the method, the problem and its language.
    """
    problems = list(problems)
    errors = []
    for method in methods:
        name = getattr(method, "name", type(method).__name__)
        for problem in problems:
            language = problem_language(problem)
            reason = None
            if hasattr(method, "language_error"):
                reason = method.language_error(language)
            elif language != "python":
                reason = f"{name} only generates Python code"
            if reason:
                errors.append(
                    f"Problem '{getattr(problem, 'name', '?')}' asks for "
                    f"{get_language(language).display_name} code, but {reason}. "
                    "Methods that can generate it: "
                    + ", ".join(_methods_for(language))
                    + "."
                )
    if errors:
        raise ValueError("\n".join(errors))


def _methods_for(language: str) -> list[str]:
    from . import methods as package

    names = []
    for name in getattr(package, "__all__", dir(package)):
        cls = getattr(package, name, None)
        if not (isinstance(cls, type) and issubclass(cls, Method)):
            continue
        languages = getattr(cls, "languages", ())
        if not isinstance(languages, (tuple, list, set, frozenset)):
            languages = ALL_LANGUAGES  # a property: depends on the settings
        if get_language(language).name in languages:
            names.append(cls.__name__)
    return sorted(set(names)) or ["none"]
