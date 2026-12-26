# Replaces the structured output of ATLAS's framework/llm_operators.py
"""Read the algorithm in an LLM reply."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from ...llm import LLM, _extract_python_block


class InvalidResponse(ValueError):
    """A reply without a usable algorithm; it is not evaluated."""


@dataclass
class AlgorithmResponse:
    python_code: str
    algorithm_name: str
    description: str


def parse_response(reply: str, llm: LLM, needs_class: bool) -> AlgorithmResponse:
    """The algorithm in ``reply``.

    ATLAS uses the provider's structured output. BLADE's LLMs return text, so
    the JSON object is looked for in the text, and a reply in BLADE's usual
    format (a description and a Python block) is accepted too.

    Raises:
        InvalidResponse: No code, or no class where the problem needs one.
    """
    text = re.sub(r"<think>.*?</think>", "", reply or "", flags=re.DOTALL)
    data = _json_object(text)
    if data is not None:
        code = data["python_code"]
        code = _extract_python_block(code) or code
        name = data.get("algorithm_name")
        description = data.get("description")
    else:
        code = _extract_python_block(text) or ""
        name = None
        description = llm.extract_algorithm_description(text) if code else ""
    code = code.strip()
    if not code:
        raise InvalidResponse("the reply has no Python code")
    if needs_class and not re.search(r"^\s*class\s+\w+", code, re.MULTILINE):
        raise InvalidResponse("the code has no class")
    name = name if isinstance(name, str) else ""
    return AlgorithmResponse(
        python_code=code,
        algorithm_name=name.strip() or llm.extract_classname(code) or "Algorithm",
        description=description.strip() if isinstance(description, str) else "",
    )


def _json_object(text: str) -> dict | None:
    """The first JSON object in ``text`` with a ``python_code`` string."""
    decoder = json.JSONDecoder(strict=False)  # allow raw newlines in strings
    for match in re.finditer(r"\{\s*\"", text):
        try:
            data, _ = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and isinstance(data.get("python_code"), str):
            return data
    return None
