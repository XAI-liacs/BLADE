"""Programming languages a generated algorithm can be written in.

Python is the default and keeps its existing handling (see
:mod:`iohblade.llm`). C++, Rust and Go are compiled and evaluated natively
(see :mod:`iohblade.native`); this module only describes them: how the
LLM's answer is recognised, how the algorithm's name is found and what
placeholder is used when the answer holds no code.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# A fenced block: an opening fence at the start of a line with an optional
# language tag, the body, and a closing fence on its own line (the same
# pattern as iohblade.llm uses for Python).
_FENCED_BLOCK = re.compile(
    r"^[ \t]*```[ \t]*([\w+#.-]*)[^\n]*\n(.*?)\n[ \t]*```",
    re.MULTILINE | re.DOTALL,
)
# Fences that do not start a line (e.g. "Code: ```cpp ...").
_INLINE_BLOCK = r"```[ \t]*{tags}?[ \t]*\n(.*?)\n[ \t]*```"


@dataclass(frozen=True)
class LanguageSpec:
    """Description of a language that algorithms can be generated in.

    Attributes:
        name: Canonical name (registry key), e.g. ``"cpp"``.
        display_name: Name shown in prompts and reports, e.g. ``"C++"``.
        fence_tags: Tags of a fenced code block in this language; the first
            one is used when BLADE writes a block itself.
        aliases: Other names accepted by :func:`get_language`.
        extension: File extension of a source file, without the dot.
        comment: Start of a line comment.
        native: Whether the code is compiled and evaluated natively.
        name_patterns: Regular expressions whose first group is the
            algorithm's name (tried in order; native languages only).
        no_code: Source used when an answer contains no code: it fails
            (to compile, or to run) with a message the LLM can act on.
    """

    name: str
    display_name: str
    fence_tags: tuple[str, ...]
    aliases: tuple[str, ...]
    extension: str
    comment: str
    native: bool
    name_patterns: tuple[str, ...] = field(default=())
    no_code: str = ""

    @property
    def fence_tag(self) -> str:
        """Tag BLADE uses for a fenced block in this language."""
        return self.fence_tags[0]


_NO_CODE = (
    "Could not extract generated code. The code should be encapsulated "
    "with ``` in your response."
)

PYTHON = LanguageSpec(
    name="python",
    display_name="Python",
    fence_tags=("python", "python3", "py"),
    aliases=("py", "python3"),
    extension="py",
    comment="#",
    native=False,
    no_code=f'raise Exception("{_NO_CODE}")',
)

CPP = LanguageSpec(
    name="cpp",
    display_name="C++",
    fence_tags=("cpp", "c++", "cxx", "cc", "hpp", "h++"),
    aliases=("c++", "cxx"),
    extension="cpp",
    comment="//",
    native=True,
    name_patterns=(r"\bBLADE_REGISTER\s*\(\s*(\w+)\s*\)",),
    no_code=f'#error "{_NO_CODE}"\n',
)

RUST = LanguageSpec(
    name="rust",
    display_name="Rust",
    fence_tags=("rust", "rs"),
    aliases=("rs",),
    extension="rs",
    comment="//",
    native=True,
    name_patterns=(r"\bblade_register!\s*[(\[{]\s*(\w+)\s*[)\]}]",),
    no_code=f'compile_error!("{_NO_CODE}");\n',
)

GO = LanguageSpec(
    name="go",
    display_name="Go",
    fence_tags=("go", "golang"),
    aliases=("golang",),
    extension="go",
    comment="//",
    native=True,
    # The type that NewAlgorithm returns: `return &Name{...}`, `return
    # Name{...}`, or a constructor call `return NewName(...)`.
    name_patterns=(
        r"func\s+NewAlgorithm\s*\([^)]*\)[^{]*\{(?:[^{}]|\{[^{}]*\})*?"
        r"return\s+&?(\w+)\s*\{",
        r"func\s+NewAlgorithm\s*\([^)]*\)[^{]*\{(?:[^{}]|\{[^{}]*\})*?"
        r"return\s+&?New(\w+)\s*\(",
    ),
    # A plain sentence is a Go syntax error that shows the message.
    no_code=f"package main\n\n{_NO_CODE}\n",
)

LANGUAGES: dict[str, LanguageSpec] = {
    spec.name: spec for spec in (PYTHON, CPP, RUST, GO)
}


def get_language(language: str | LanguageSpec | None) -> LanguageSpec:
    """The :class:`LanguageSpec` for a name or alias (case-insensitive).

    Args:
        language: A name such as ``"cpp"``, an alias such as ``"C++"`` or
            ``"golang"``, a spec (returned as is), or None (Python).

    Raises:
        ValueError: If the language is not known.
    """
    if language is None:
        return PYTHON
    if isinstance(language, LanguageSpec):
        return language
    key = str(language).strip().lower()
    for spec in LANGUAGES.values():
        if key == spec.name or key in spec.aliases:
            return spec
    known = ", ".join(LANGUAGES)
    raise ValueError(f"Unknown language {language!r}; known languages: {known}.")


def language_names() -> list[str]:
    """Canonical names of the known languages."""
    return list(LANGUAGES)


def extract_code(message: str, language: str | LanguageSpec) -> str | None:
    """The code of the first fenced block in ``language``, else of the
    first untagged block, else None.

    Blocks tagged with another language are skipped, so an answer with a
    Python sketch followed by the Rust solution yields the Rust code.
    Handles CRLF line endings, trailing text after the tag and fences that
    do not start a line.
    """
    spec = get_language(language)
    text = message.replace("\r\n", "\n")
    untagged = None
    for match in _FENCED_BLOCK.finditer(text):
        tag = match.group(1).lower()
        if tag in spec.fence_tags:
            return match.group(2)
        if not tag and untagged is None:
            untagged = match.group(2)
    if untagged is not None:
        return untagged
    tags = "(?:" + "|".join(re.escape(t) for t in spec.fence_tags) + ")"
    match = re.search(_INLINE_BLOCK.format(tags=tags), text, re.DOTALL | re.IGNORECASE)
    return match.group(1) if match else None


def algorithm_name(code: str, language: str | LanguageSpec) -> str:
    """Name of the algorithm in native ``code`` ("" if not found).

    C++: the class in ``BLADE_REGISTER(Name)``; Rust: the type in
    ``blade_register!(Name)``; Go: the type ``NewAlgorithm`` returns.
    Python names are found by :mod:`iohblade.llm` (the main class).
    """
    spec = get_language(language)
    for pattern in spec.name_patterns:
        match = re.search(pattern, code or "", re.DOTALL)
        if match:
            return match.group(1)
    return ""
