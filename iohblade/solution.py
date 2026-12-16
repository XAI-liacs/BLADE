import json
import traceback
import uuid
from typing import Optional

import numpy as np

from .fitness import Fitness


class Solution:
    """
    Represents a candidate solution (an individual) in the evolutionary algorithm.
    Each individual has properties such as code, fitness, feedback, and metadata for additional information.
    """

    def __init__(
        self,
        code="",
        name="",
        description="",
        configspace=None,
        generation=0,
        parent_ids=None,
        operator=None,
        task_prompt="",
        language="python",
    ):
        """
        Initializes an individual with optional attributes.

        Args:
            code (str): The code of the individual.
            name (str): The name of the individual (typically the class name in the code).
            description (str): A short description of the individual (e.g., algorithm's purpose or behavior).
            configspace (Optional[ConfigSpace]): Optional configuration space for HPO.
            generation (int): The generation this individual belongs to.
            parent_ids (list): UUID of the parent individuals in a list.
            operator (str): Optional identifier of the LLM operation that created this individual.
            task_prompt (str): The task prompt used to generate this solution.
            language (str): The programming language of ``code`` (see
                :mod:`iohblade.languages`): ``"python"`` (default),
                ``"cpp"``, ``"rust"`` or ``"go"``.
        """
        self.id = str(uuid.uuid4())  # Unique ID for this individual
        self.code = code
        self.name = name
        self.description = description
        self.configspace = configspace
        self.generation = generation
        self.fitness: float | Fitness = float("nan")
        self.feedback = ""
        self.error = ""
        self.parent_ids = parent_ids if parent_ids is not None else []
        self.metadata = {}  # Dictionary to store additional metadata
        self.operator = operator
        self.operator_id = None  # Operator.id, set by set_operator()
        self.task_prompt = task_prompt
        self.language = language

    def __getstate__(self):
        return self.to_dict()

    def __setstate__(self, state):
        # Reconstruct Fitness from the serialised dict produced by __getstate__
        # (which calls to_dict()). Without this, fitness stays a plain dict after
        # every pickle round-trip, breaking Pareto comparisons in search methods.
        state = dict(state)  # don't mutate the incoming state
        state.setdefault("operator_id", None)  # older pickles lack this field
        state.setdefault("language", "python")  # older pickles are Python
        fitness_data = state.get("fitness")
        if isinstance(fitness_data, dict):
            state["fitness"] = Fitness.from_dict(fitness_data)
        self.__dict__.update(state)
        if self.configspace == "":
            self.configspace = None
        elif isinstance(self.configspace, dict):
            # to_dict() stores the configspace serialised, restore it
            try:
                from ConfigSpace import ConfigurationSpace

                self.configspace = ConfigurationSpace.from_serialized_dict(
                    self.configspace
                )
            except Exception:
                pass  # keep the dict, to_dict() passes it on as is

    def fitness_is_valid(self) -> bool:
        """
        Checks validity of fitness.
        """
        fitness_values = (
            self.fitness.to_vector()
            if isinstance(self.fitness, Fitness)
            else [self.fitness]
        )
        return all(np.isfinite(v) for v in fitness_values)

    def set_operator(self, operator):
        """
        Sets the operator name that generated this individual.

        Args:
            operator (str | tuple): The name of the operator, or, as passed
                by LLaMEA >= 1.4, a tuple ``(Operator, *parent_ids)``. The
                tuple is stored as text plus ``operator_id`` so the solution
                stays picklable without LLaMEA installed (the evaluation
                subprocess does not have it).
        """
        if isinstance(operator, tuple) and operator:
            op, parents = operator[0], operator[1:]
            self.operator = f"Operator: {op}, with parents: {parents}."
            self.operator_id = getattr(op, "id", None)
        else:
            self.operator = operator

    def add_metadata(self, key, value):
        """
        Adds key-value pairs to the metadata dictionary.

        Args:
            key (str): The key for the metadata.
            value: The value associated with the key.
        """
        self.metadata[key] = value

    def get_metadata(self, key):
        """
        Get a metadata item from the dictionary.

        Args:
            key (str): The key for the metadata to obtain.
        """
        return self.metadata[key] if key in self.metadata.keys() else None

    def set_scores(
        self, fitness: float | Fitness, feedback="", error: Optional[Exception] = None
    ):
        """
        Set the score of current instance of individual.

        Args:
            fitness (float | Fitness): Fitness/Score of the individual. It is
                of type `float` when single objective, or `Fitness` when
                multi-objective.
            feedback (str): Feedback for the LLM, suggest improvements or
                target score.
            error (Exception | str | None): Exception encountered while
                evaluating the code, or an error message. Any previous error
                is cleared; ``None`` or ``""`` means no error.

        Returns:
            Solution: ``self``.
        """
        self.fitness = fitness
        self.feedback = feedback
        self.error = ""

        if error is None or (isinstance(error, str) and error == ""):
            return self
        if not isinstance(error, BaseException):
            self.error = str(error)
            return self

        self.error = f"{type(error).__name__}: {error}"
        try:
            frames = traceback.extract_tb(error.__traceback__)
            names = {"<string>"}
            if self.name:
                names.add(self.name)
            frame = next((f for f in reversed(frames) if f.filename in names), None)
            if frame is not None:
                code_lines = (self.code or "").splitlines()
                line_no = frame.lineno
                if line_no is not None and 1 <= line_no <= len(code_lines):
                    self.error = (
                        f"{self.error}.\n"
                        f"\tOn line {line_no}: {code_lines[line_no - 1]}.\n"
                    )
        except Exception:
            pass  # keep the type and message set above

        return self

    def get_summary(self):
        """
        Returns a string summary of this solution's key attributes.

        Returns:
            str: A string representing the solution in a summary format.
        """
        return f"{self.name}: {self.description} (Score: {self.fitness})"

    def copy(self):
        """
        Returns a copy of this solution, with a new unique ID and a reference to the current solution as its parent.

        Returns:
            Individual: A new instance of Individual with the same attributes but a different ID.
        """
        new_solution = Solution(
            code=self.code,
            name=self.name,
            description=self.description,
            configspace=self.configspace,
            generation=self.generation + 1,
            parent_ids=[self.id],  # Link this solution as the parent
            operator=self.operator,
            task_prompt=self.task_prompt,
            language=self.language,
        )
        new_solution.feedback = self.feedback
        new_solution.error = self.error
        new_solution.metadata = self.metadata.copy()  # Copy the metadata as well
        new_solution.operator_id = self.operator_id
        return new_solution

    def empty_copy(self):
        """
        Returns a copy of this solution, with a new unique ID and a reference to the current solution as its parent but without other fields.

        Returns:
            Individual: A new instance of Individual with the same attributes but a different ID.
        """
        new_solution = Solution(
            code="",
            name="",
            description="",
            configspace=None,
            generation=self.generation + 1,
            parent_ids=[self.id],  # Link this solution as the parent
            operator=self.operator,
            language=self.language,
        )
        return new_solution

    def to_dict(self):
        """
        Converts the individual to a dictionary.

        Returns:
            dict: A dictionary representation of the individual.
        """
        try:
            cs = self.configspace
            if not isinstance(cs, dict):
                cs = cs.to_serialized_dict()
        except Exception:
            cs = ""
        fitness_value = (
            self.fitness.to_dict()
            if isinstance(self.fitness, Fitness)
            else self.fitness
        )
        return {
            "id": self.id,
            "fitness": fitness_value,
            "name": self.name,
            "description": self.description,
            "code": self.code,
            "configspace": cs,
            "generation": self.generation,
            "feedback": self.feedback,
            "error": self.error,
            "parent_ids": self.parent_ids,
            "operator": self.operator,
            "operator_id": self.operator_id,
            "metadata": self.metadata,
            "task_prompt": self.task_prompt,
            "language": self.language,
        }

    def from_dict(self, data):
        """
        Updates the Solution instance from a dictionary.
        Args:
            data (dict): A dictionary representation of the individual.
        Returns:
            None
        """
        configspace = data.get("configspace", None)

        if isinstance(configspace, dict):  # Deserialize if necessary
            try:
                from ConfigSpace import ConfigurationSpace

                configspace = ConfigurationSpace.from_serialized_dict(configspace)
            except Exception as e:
                print(f"Warning: Failed to deserialize configspace - {e}")
                configspace = None

        # Update instance attributes
        self.id = data.get("id")
        fitness_data = data.get("fitness")
        if isinstance(fitness_data, dict):
            self.fitness = Fitness.from_dict(fitness_data)
        else:
            self.fitness = fitness_data
        self.name = data.get("name")
        self.description = data.get("description")
        self.code = data.get("code")
        self.configspace = configspace
        self.generation = data.get("generation")
        self.feedback = data.get("feedback")
        self.error = data.get("error")
        self.parent_ids = data.get("parent_ids", [])
        self.operator = data.get("operator")
        self.operator_id = data.get("operator_id")
        self.metadata = data.get("metadata", {})
        self.task_prompt = data.get("task_prompt", "")
        # Logs written before multi-language support hold Python code.
        self.language = data.get("language") or "python"

    def to_json(self):
        """
        Converts the individual to a JSON string.

        Returns:
            str: A JSON string representation of the individual.
        """
        return json.dumps(self.to_dict(), default=str, indent=4)
