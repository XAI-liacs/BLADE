# Ported from ATLAS, framework/prompt_system.py
# Copyright (c) 2026 Danial Yazdani, MIT License (see LICENSE in this folder)
"""ATLAS's operator prompts.

The wording is the original's. Changed for BLADE: the problem description,
interface and example come from the BLADE problem (:class:`ProblemConfig`),
"function" became the problem's interface, the libraries are not pre-imported,
and the prompt for partial failures is gone (BLADE reports one result per
evaluation, not one per instance).
"""

from __future__ import annotations

from .core_models import CandidateAlgorithm
from .problem_definitions import ProblemConfig

# The original's system message.
DEFAULT_PERSONA = (
    "You are an expert computer scientist specializing in algorithm design for "
    "combinatorial optimization problems."
)

CONSTRAINT_KEYWORDS = (
    # Capacity and resource constraints
    "exceeds capacity",
    "capacity constraint",
    "over capacity",
    # Completeness constraints
    "not all customers visited",
    "not all items packed",
    "missing jobs",
    "missing items",
    "missing customers",
    # Uniqueness constraints
    "visited multiple times",
    "appears in multiple bins",
    "duplicate",
    "appears multiple times",
    # Permutation/sequence constraints
    "not a valid permutation",
    "job sequence length",
    "invalid permutation",
    "sequence length",
    # General validity
    "constraint violation",
    "invalid solution",
    "feasibility",
    "infeasible",
    "out of range",
    "invalid index",
    "invalid customer",
    "invalid item",
)

FAILURE_CLASSES = (
    "memory_limit",
    "timeout",
    "constraint_violation",
    "runtime_error",
    "unknown",
)


def classify_failure(candidate: CandidateAlgorithm) -> str:
    """The class of a failed evaluation, which selects the REPAIR guidance.

    Returns:
        str: One of :data:`FAILURE_CLASSES`.
    """
    error = candidate.error_message or ""
    lowered = error.lower()
    if candidate.is_memory_limit:
        return "memory_limit"
    if candidate.is_timeout:
        return "timeout"
    if any(keyword in lowered for keyword in CONSTRAINT_KEYWORDS):
        return "constraint_violation"
    if any(token in error for token in ("Error:", "Exception:", "Traceback")):
        return "runtime_error"
    return "unknown"


class PromptBuilder:
    """Flexible prompt builder for different operators and problems"""

    # ========== SYSTEM MESSAGE COMPONENTS ==========

    # JSON instruction (constant across all operators)
    JSON_INSTRUCTION = "Your response must be a single, valid JSON object that strictly adheres to the requested schema."

    # ========== COMMON PROMPT SECTIONS ==========

    AVAILABLE_LIBRARIES = """
Available Python libraries:
- numpy, the Python standard library and any library named in the problem description
- Import every module you use at the top of the code"""

    RANDOMNESS_NOTE = "- If using randomness, set random seed to 42 inside the code."

    @staticmethod
    def get_json_format_instructions(
        interface: str, operator_type: str = "create"
    ) -> str:
        """Generate operator-specific JSON format instructions

        Args:
            interface: What the code must contain (e.g. 'algorithm class')
            operator_type: One of: 'create', 'combine', 'diverge',
                          'improve', 'tune', 'simplify', 'repair'

        Returns:
            JSON format instructions with operator-specific description guidance
        """
        # Base JSON format (common to all operators)
        base_format = f"""Return exactly one valid JSON object, with no text before or after it. The object must contain exactly these three required string fields:
- "python_code": Complete Python source code containing the {interface}. Encode it as one JSON string using standard JSON escaping. After JSON parsing, the value must be normal multi-line Python source code with correct indentation. Do not use Markdown code fences or return the code as a list of lines.
- "algorithm_name": A descriptive name for the algorithm, written as a natural phrase with spaces rather than underscore-concatenated terms.
- "description": A self-contained explanation of what the algorithm does and how it works, including its approach, mechanisms, logic, and key characteristics.

Use only ASCII characters in the decoded values of all three fields."""

        # Operator-specific additional instructions
        if operator_type == "create":
            # No additional instructions for create
            return base_format

        elif operator_type == "combine":
            return (
                base_format
                + """

NOTES ON ALGORITHM DESCRIPTION (in JSON response):
When writing the 'description' field in your JSON response:
- Write as if explaining to someone who does NOT have access to the reference algorithms
- Describe what the algorithm does and how it works in a self-contained way
- If someone reads only the description (without seeing the reference algorithms), it should make complete sense"""
            )

        elif operator_type == "diverge":
            return base_format + """

NOTES ON ALGORITHM DESCRIPTION (in JSON response):
When writing the 'description' field in your JSON response:
- Do not mention the reference algorithms or make any comparisons to them"""

        elif operator_type == "improve":
            return base_format + """

NOTES ON ALGORITHM NAME AND DESCRIPTION (in JSON response):
When writing the 'algorithm_name' and 'description' fields in your JSON response:
- Write as if describing the algorithm to someone who does NOT have access to the original algorithm
- DO NOT mention: improved, enhanced, optimized, better, or upgraded in the name or description
- The algorithm name should describe WHAT it does, not that it is an improvement"""

        elif operator_type == "tune":
            return (
                base_format
                + """

NOTES ON ALGORITHM NAME AND DESCRIPTION (in JSON response):
When writing the 'algorithm_name' and 'description' fields in your JSON response:
- Keep the original algorithm name and description unchanged, UNLESS they explicitly mention specific parameter values
- If parameter values appear in the original name or description, update ONLY those values to reflect the new configuration
- Do not add terms like: tuned, adjusted, calibrated, refined, or optimized in the name or description"""
            )

        elif operator_type == "simplify":
            return (
                base_format
                + """

NOTES ON ALGORITHM NAME AND DESCRIPTION (in JSON response):
When writing the 'algorithm_name' and 'description' fields in your JSON response:
- Write as if describing the algorithm to someone who does NOT have access to the original algorithm
- DO NOT mention: simplified, streamlined, reduced, lighter, lightweight, removed complexity, pruned, or trimmed in the name or description"""
            )

        elif operator_type == "repair":
            return (
                base_format
                + """

NOTES ON ALGORITHM NAME AND DESCRIPTION (in JSON response):
When writing the 'algorithm_name' and 'description' fields in your JSON response:
- Write it as a standalone algorithm and as if describing it to someone who does NOT have access to the failed version
- DO NOT mention: repaired, fixed, debugged, corrected, or patched in the name or description"""
            )

        else:
            # Default to base format for unknown operator types
            return base_format

    # ========== SYSTEM MESSAGE BUILDER ==========

    @classmethod
    def build_system_message(cls, persona: str | None = None) -> str:
        """Build the LLM system message: persona text + JSON instruction.

        Args:
            persona: Optional system-message text. When None or empty, falls
                back to DEFAULT_PERSONA from `framework.constants`.
        """
        prefix = persona if persona else DEFAULT_PERSONA
        return f"{prefix} {cls.JSON_INSTRUCTION}"

    # ========== USER MESSAGE BUILDERS ==========

    @classmethod
    def build_problem_description_section(
        cls, problem_config: ProblemConfig, include_example: bool = True
    ) -> str:
        """Build the problem description section

        Args:
            problem_config: Problem configuration
            include_example: If False, skip example even if provided (useful when reference/current code serves as example)
        """
        sections = [problem_config.problem_description]
        if include_example and problem_config.example:
            sections.extend(["", problem_config.example])
        return "\n".join(sections)

    @classmethod
    def build_technical_requirements_section(cls, problem_config: ProblemConfig) -> str:
        """Build requirements and additional information section"""
        requirements = [
            "Requirements and Additional Information:",
            f"- {problem_config.interface_requirement}",
        ]
        # Only add randomness note for problems where randomness is appropriate
        if problem_config.allow_randomness:
            requirements.append(cls.RANDOMNESS_NOTE)
        return "\n".join(requirements)

    @classmethod
    def build_create_prompt(cls, problem_config: ProblemConfig) -> str:
        """Build complete user prompt for create operator

        Note: Create INCLUDES example because there's no reference code to learn from.
        """
        sections = [
            "",
            problem_config.task_description,
            "",
            cls.build_problem_description_section(problem_config, include_example=True),
            "",
            cls.build_technical_requirements_section(problem_config),
            "",
            cls.AVAILABLE_LIBRARIES,
            "",
            cls.get_json_format_instructions(
                problem_config.interface, operator_type="create"
            ),
            "",
            problem_config.approach_guidance,
        ]
        return "\n".join(sections)

    @classmethod
    def format_reference_info(
        cls, reference: CandidateAlgorithm, reference_num: int
    ) -> str:
        """Format information about a single reference.

        The archive only ever stores working algorithms (failed evaluations are
        discarded after one repair attempt), so no status field is rendered.

        Args:
            reference: The reference algorithm to format
            reference_num: Reference number (1, 2, 3, ...)
        """
        info_lines = [
            f"REFERENCE ALGORITHM {reference_num}:",
            f"Name: {reference.algorithm_name}",
            f"Description: {reference.description}",
        ]

        info_lines.append(f"Code:\n{reference.python_code}\n")

        return "\n".join(info_lines)

    @classmethod
    def build_combine_context(cls, references: list[CandidateAlgorithm]) -> dict:
        """Analyze references and build context for combine/diverge prompts

        Args:
            references: List of reference algorithms
        """
        # Format all reference information
        reference_descriptions = [
            cls.format_reference_info(p, i + 1) for i, p in enumerate(references)
        ]
        references_info = "\n\n".join(reference_descriptions)

        return {"references_info": references_info, "num_references": len(references)}

    @classmethod
    def build_combine_prompt(
        cls, problem_config: ProblemConfig, references: list[CandidateAlgorithm]
    ) -> str:
        """Build complete user prompt for combine operator

        This operator combines strengths from multiple reference algorithms.

        Note: Combine EXCLUDES example because reference codes serve as concrete examples.

        Args:
            problem_config: Problem configuration
            references: List of reference algorithms
        """
        context = cls.build_combine_context(references)

        sections = [
            f"We have {context['num_references']} different algorithms for the following problem.",
            "",
            cls.build_problem_description_section(
                problem_config, include_example=False
            ),
            "",
            f"Your task is to design a new algorithm by combining insights from these algorithms, which are listed below.",
            "",
            context["references_info"],
            "",
            "Your goals in designing a NEW algorithm are:",
            "1. Designing a new algorithm that is different from the given ones but motivated by them",
            "2. Combining strengths of the given algorithms",
            "3. Introducing improvements that enhance performance",
            "4. Maintaining robustness while improving efficiency",
            "",
            cls.build_technical_requirements_section(problem_config),
            "",
            cls.AVAILABLE_LIBRARIES,
            "",
            cls.get_json_format_instructions(
                problem_config.interface, operator_type="combine"
            ),
        ]
        return "\n".join(sections)

    @classmethod
    def build_diverge_prompt(
        cls, problem_config: ProblemConfig, references: list[CandidateAlgorithm]
    ) -> str:
        """Build complete user prompt for diverge operator

        This operator encourages exploration by asking the LLM to create algorithms
        that are fundamentally different from the provided references.

        Note: Diverge EXCLUDES example because reference codes serve as reference.

        Args:
            problem_config: Problem configuration
            references: List of reference algorithms (used as reference for what NOT to do)
        """
        context = cls.build_combine_context(references)

        sections = [
            f"We have {context['num_references']} different algorithms for the following problem.",
            "",
            cls.build_problem_description_section(
                problem_config, include_example=False
            ),
            "",
            f"Your task is to design a NEW algorithm that takes a COMPLETELY DIFFERENT approach from these algorithms, which are listed below.",
            "",
            context["references_info"],
            "",
            "Your goals in designing a NEW algorithm are:",
            "1. Use fundamentally different algorithmic paradigms and techniques",
            "2. Avoid replicating the strategies, patterns, and methods used in the reference algorithms",
            "3. Introduce novel heuristics, search strategies, or problem-solving approaches",
            "4. Think creatively about alternative algorithmic approaches and methodologies",
            "",
            "IMPORTANT:",
            "- The reference algorithms above show what has already been explored",
            "- Your goal is to explore NEW directions, not to combine or refine these approaches",
            "- Be creative and consider unconventional methods that have not been tried",
            "- Still ensure your algorithm is correct, efficient, and follows all technical requirements",
            "",
            cls.build_technical_requirements_section(problem_config),
            "",
            cls.AVAILABLE_LIBRARIES,
            "",
            cls.get_json_format_instructions(
                problem_config.interface, operator_type="diverge"
            ),
            "",
            problem_config.approach_guidance,
        ]

        return "\n".join(sections)

    @classmethod
    def format_candidate_info(
        cls,
        candidate: CandidateAlgorithm,
        heading: str = "REFERENCE ALGORITHM",
    ) -> str:
        """Format information about a single candidate for single-reference operator prompts.

        Refinement operators (improve/tune/simplify) only run on working
        algorithms drawn from the archive. Repair runs on the just-failed
        candidate, but the repair prompt provides explicit error context; no
        status field is needed in either case.

        Args:
            candidate: The candidate to format
            heading: Heading used to identify the candidate in the prompt
        """
        info_lines = [
            f"{heading}:",
            f"Name: {candidate.algorithm_name}",
            f"Description: {candidate.description}",
        ]

        info_lines.append(f"Code:\n{candidate.python_code}\n")

        return "\n".join(info_lines)

    @classmethod
    def build_improve_prompt(
        cls, problem_config: ProblemConfig, candidate: CandidateAlgorithm
    ) -> str:
        """Build complete user prompt for improve operator

        This operator aims to enhance the algorithm's performance while keeping its core approach.

        Note: Improve EXCLUDES example because current code is the example to improve.

        Args:
            problem_config: Problem configuration
            candidate: The candidate to improve
        """
        candidate_info = cls.format_candidate_info(candidate)

        sections = [
            "We have an algorithm for the following problem.",
            "",
            cls.build_problem_description_section(
                problem_config, include_example=False
            ),
            "",
            "Your task is to IMPROVE the algorithm shown below while maintaining its core approach and strategy.",
            "",
            candidate_info,
            "",
            "Your goals in creating an IMPROVED version are:",
            "1. Keep the fundamental approach and strategy intact",
            "2. Enhance the algorithm's performance and solution quality",
            "3. Improve efficiency, convergence speed, or solution refinement",
            "4. Fix any potential issues or weaknesses in the current implementation",
            "",
            "IMPORTANT:",
            "- Focus on making it BETTER, not fundamentally different",
            "- Improvements can include: better data structures, smarter heuristics, more efficient operations, refined algorithmic components",
            "- Ensure the improved version is still correct and follows all technical requirements",
            "",
            cls.build_technical_requirements_section(problem_config),
            "",
            cls.AVAILABLE_LIBRARIES,
            "",
            cls.get_json_format_instructions(
                problem_config.interface, operator_type="improve"
            ),
        ]
        return "\n".join(sections)

    @classmethod
    def build_tune_prompt(
        cls, problem_config: ProblemConfig, candidate: CandidateAlgorithm
    ) -> str:
        """Build complete user prompt for tune operator

        This operator optimizes parameter settings without changing the algorithm structure.

        Note: Tune EXCLUDES example because current code is the example to tune.

        Args:
            problem_config: Problem configuration
            candidate: The candidate to tune
        """
        candidate_info = cls.format_candidate_info(candidate)

        sections = [
            "We have an algorithm for the following problem.",
            "",
            cls.build_problem_description_section(
                problem_config, include_example=False
            ),
            "",
            "Your task is to OPTIMIZE THE PARAMETERS of the algorithm shown below WITHOUT changing its logic or structure.",
            "",
            candidate_info,
            "",
            "Your goals in creating a PARAMETER-TUNED version are:",
            "1. Keep the algorithm's logic, structure, and flow EXACTLY the same",
            "2. ONLY adjust numerical parameter values (e.g., iteration counts, thresholds, probabilities, weights, temperature values, set sizes)",
            "3. Optimize parameter settings for better performance",
            "",
            cls.build_technical_requirements_section(problem_config),
            "",
            cls.AVAILABLE_LIBRARIES,
            "",
            cls.get_json_format_instructions(
                problem_config.interface, operator_type="tune"
            ),
        ]
        return "\n".join(sections)

    @classmethod
    def build_simplify_prompt(
        cls, problem_config: ProblemConfig, candidate: CandidateAlgorithm
    ) -> str:
        """Build complete user prompt for simplify operator

        This operator removes redundancies without sacrificing performance.

        Note: Simplify EXCLUDES example because current code is the example to simplify.

        Args:
            problem_config: Problem configuration
            candidate: The candidate to simplify
        """
        candidate_info = cls.format_candidate_info(candidate)

        sections = [
            "We have an algorithm for the following problem.",
            "",
            cls.build_problem_description_section(
                problem_config, include_example=False
            ),
            "",
            "Your task is to SIMPLIFY the algorithm shown below by removing redundancies WITHOUT sacrificing performance.",
            "",
            candidate_info,
            "",
            "Your goals in creating a SIMPLIFIED version are:",
            "1. Remove redundant code, unnecessary computations, or duplicate operations",
            "2. Simplify overly complex logic that does not contribute to solution quality or performance",
            "3. Make the code cleaner and more elegant",
            "",
            "IMPORTANT:",
            "- Safe to remove: unused variables, duplicate calculations, unnecessary intermediate steps, overly verbose code",
            "- Unsafe to remove: core algorithmic components, important heuristics, performance-critical operations",
            "",
            cls.build_technical_requirements_section(problem_config),
            "",
            cls.AVAILABLE_LIBRARIES,
            "",
            cls.get_json_format_instructions(
                problem_config.interface, operator_type="simplify"
            ),
        ]
        return "\n".join(sections)

    @classmethod
    def build_repair_prompt(
        cls, problem_config: ProblemConfig, candidate: CandidateAlgorithm
    ) -> str:
        """Build complete user prompt for repair operator

        This operator is specifically designed to fix failed algorithms by addressing
        the specific failure reason (timeout, runtime error, or template violation).

        Note: Repair EXCLUDES example because current failed code is what needs fixing.

        Args:
            problem_config: Problem configuration
            candidate: The failed candidate to repair
        """
        candidate_info = cls.format_candidate_info(
            candidate, heading="FAILED ALGORITHM"
        )

        error_msg = candidate.error_message or "Unknown error"
        traceback_msg = candidate.error_traceback
        failure = classify_failure(candidate)

        if failure == "memory_limit":
            # MEMORY LIMIT EXCEEDED
            failure_guidance = """FAILURE REASON: MEMORY LIMIT EXCEEDED

The algorithm was terminated because it exceeded the per-process memory limit.
This means the algorithm allocates too much memory; likely creating very large data structures, 
matrices, or keeping unnecessary data in memory.

Your task: DRASTICALLY REDUCE MEMORY USAGE

Common causes of excessive memory:

1. Large matrices/arrays: Creating NxN distance matrices, adjacency matrices, or 3D+ arrays
   - Fix: Compute distances on-the-fly instead of pre-computing full matrices
   - Fix: Use sparse representations if most values are zero

2. Exponential data structures: Storing all permutations, subsets, or combinations
   - Fix: Use iterative/streaming approaches instead of generating all at once
   - Fix: Use generators instead of lists for large sequences

3. Unbounded growth: Lists, dicts, or sets that grow without limit during iteration
   - Fix: Add size caps, prune periodically, or use fixed-size buffers
   - Fix: Use deque(maxlen=N) instead of unbounded lists

4. Redundant copies: Deep copying large structures unnecessarily
   - Fix: Use in-place operations or shallow copies where safe

5. Recursive algorithms: Deep recursion with large stack frames
   - Fix: Convert to iterative approach with explicit stack

IMPORTANT: Optimize the EXISTING algorithm to use memory efficiently. Avoid pre-computing or materializing large data structures when values can be computed on-the-fly. Release references to large objects as soon as they are no longer needed."""

        elif failure == "timeout":
            # Timeout/Complexity issue
            failure_guidance = """FAILURE REASON: TIMEOUT / EXCESSIVE COMPLEXITY

The algorithm exceeded the time limit during execution. This indicates the algorithm is too slow or complex.

Your task: REDUCE COMPLEXITY

Aggressively optimize to reduce execution time:
- Remove nested loops or reduce iteration counts
- Use more efficient data structures
- Eliminate redundant computations or expensive operations
- Reduce search space or add early termination conditions
- Cache frequently computed values to avoid re-computation

IMPORTANT: Optimize the EXISTING approach - do not fundamentally change the algorithmic paradigm."""

        elif failure == "constraint_violation":
            # Constraint violation - algorithm runs but produces invalid solutions
            failure_guidance = f"""FAILURE REASON: CONSTRAINT VIOLATION

The algorithm executed successfully but produced an INVALID SOLUTION that violates problem constraints:
{error_msg}

IMPORTANT: This is NOT a coding bug - the code runs without crashing. The problem is that the algorithm's 
logic produces solutions that do not satisfy the problem's requirements.

Your task: FIX THE ALGORITHM LOGIC
- The code executes correctly, but the algorithm strategy produces invalid solutions
- Review the problem constraints section carefully - the solution violates at least one constraint
- Common types of constraint violations:
  * Capacity/Resource constraints: Solutions exceed available capacity or resources
  * Completeness constraints: Not all required elements are included in the solution
  * Uniqueness constraints: Elements appear multiple times or are duplicated
  * Permutation constraints: Solution is not a valid permutation when required
  * Range/Validity constraints: Indices or values are out of valid range
  * Structural constraints: Solution format or structure doesn't match requirements

Debugging approach:
1. Identify which constraint is violated from the error message
2. Review the algorithm's logic for building/modifying the solution
3. Add validation WITHIN the algorithm to verify constraints during construction"""

        elif failure == "runtime_error":
            # Runtime error (IndexError, ValueError, etc.)
            # Include traceback if available for better debugging context
            traceback_section = ""
            if traceback_msg:
                traceback_section = f"""

Full traceback (with line numbers):
```
{traceback_msg}
```
"""
            failure_guidance = f"""FAILURE REASON: RUNTIME ERROR

The algorithm crashed during execution with the following error:
{error_msg}
{traceback_section}
Your task: FIX THE BUG
- Carefully analyze the error message and traceback to identify the EXACT line causing the error
- Common issues to check:
  * Index out of bounds (accessing invalid array indices - e.g., accessing list[i] when i >= len(list))
  * Empty list access (e.g., list[0] when list is empty, or list.pop() on empty list)
  * Type errors (wrong data types in operations)
  * Division by zero or invalid mathematical operations
  * Incorrect variable initialization or None values
  * Logic errors in conditionals or loops

- Fix the specific bug causing the failure
- Add proper bounds checking and input validation (check list length before accessing)
- Handle edge cases (empty inputs, single elements, etc.)
- Ensure all variables are properly initialized before use
- Add defensive checks: `if len(list) > 0` before accessing, `if i < len(list)` before indexing"""

        else:
            # Template/signature violation or other framework error
            failure_guidance = f"""FAILURE REASON: FRAMEWORK VIOLATION OR TEMPLATE ERROR

The algorithm failed validation with the following issue:
{error_msg}

Your task: FIX STRUCTURE AND REQUIREMENTS
- Ensure the interface EXACTLY matches requirements
- Return the correct data type as specified
- Follow all technical constraints and requirements
- Check that all framework requirements are met

Common issues:
- Wrong class or function name or parameters
- Incorrect return type (see the problem description)
- Missing required class or function
- Violating problem constraints

IMPORTANT: The algorithm must strictly follow the technical requirements."""

        sections = [
            "We have a FAILED algorithm for the following problem.",
            "",
            cls.build_problem_description_section(
                problem_config, include_example=False
            ),
            "",
            "Your task is to REPAIR this failed algorithm by addressing the specific failure.",
            "",
            candidate_info,
            "",
            failure_guidance,
            "",
            cls.build_technical_requirements_section(problem_config),
            "",
            cls.AVAILABLE_LIBRARIES,
            "",
            cls.get_json_format_instructions(
                problem_config.interface, operator_type="repair"
            ),
        ]
        return "\n".join(sections)
