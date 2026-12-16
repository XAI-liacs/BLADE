"""Compilers needed for native candidates, and their versions."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field

from ..languages import get_language


class NativeSetupError(RuntimeError):
    """A native toolchain, IOH or a library set is missing or cannot be built.

    This is a problem of the machine, not of a generated algorithm: an
    evaluation that raises it is a harness error.
    """


# Executables per language. The C++ compiler is needed for every native
# language: it builds the evaluation driver.
_TOOLS: dict[str, tuple[str, ...]] = {
    "cpp": ("g++",),
    "rust": ("g++", "rustc", "cargo"),
    "go": ("g++", "go"),
}
# Needed once, to fetch IOH and the libraries.
SETUP_TOOLS = ("git",)

_HINTS = {
    "g++": "install a C++17 compiler (e.g. `apt install g++`)",
    "rustc": "install Rust (https://rustup.rs)",
    "cargo": "install Rust (https://rustup.rs)",
    "go": "install Go 1.24 or newer (https://go.dev/dl)",
    "git": "install git",
}

_VERSION_ARGS = {
    "g++": ["--version"],
    "rustc": ["--version"],
    "cargo": ["--version"],
    "go": ["version"],
    "git": ["--version"],
}


# Environment variables the evaluation subprocess needs for native builds
# (it otherwise gets a minimal environment, see iohblade.problem).
ENV_PASSTHROUGH = (
    "IOHBLADE_NATIVE_CACHE",
    "IOHBLADE_CACHE_DIR",
    "XDG_CACHE_HOME",
    "IOHBLADE_CXX",
    "RUSTUP_HOME",
    "RUSTUP_TOOLCHAIN",
    "CARGO_HOME",
    "GOROOT",
    "GOPATH",
)


@dataclass
class Toolchain:
    """The tools of one native language.

    Attributes:
        language: Canonical language name.
        paths: Executable per tool (None when not found).
        versions: First line of each tool's version output.
    """

    language: str
    paths: dict[str, str | None] = field(default_factory=dict)
    versions: dict[str, str] = field(default_factory=dict)

    @property
    def missing(self) -> list[str]:
        return [tool for tool, path in self.paths.items() if path is None]

    @property
    def ok(self) -> bool:
        return sys.platform.startswith("linux") and not self.missing

    def problem(self) -> str:
        """Why the toolchain cannot be used ("" if it can)."""
        if not sys.platform.startswith("linux"):
            return "native candidates are only supported on Linux"
        if self.missing:
            hints = "; ".join(
                f"{t}: {_HINTS.get(t, 'install it')}" for t in self.missing
            )
            return f"missing {', '.join(self.missing)} ({hints})"
        return ""

    def require(self) -> "Toolchain":
        """Raise :class:`NativeSetupError` if the toolchain cannot be used."""
        problem = self.problem()
        if problem:
            name = get_language(self.language).display_name
            raise NativeSetupError(f"Cannot evaluate {name} code: {problem}.")
        return self


def tool_path(tool: str) -> str | None:
    """Path of ``tool``; ``IOHBLADE_CXX`` overrides the C++ compiler."""
    if tool == "g++" and os.environ.get("IOHBLADE_CXX"):
        return shutil.which(os.environ["IOHBLADE_CXX"])
    return shutil.which(tool)


def tool_version(tool: str, path: str | None = None) -> str:
    """First line of the version output of ``tool`` ("" if unavailable)."""
    path = path or tool_path(tool)
    if path is None:
        return ""
    try:
        proc = subprocess.run(
            [path, *_VERSION_ARGS.get(tool, ["--version"])],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    lines = (proc.stdout or proc.stderr).strip().splitlines()
    return lines[0] if lines else ""


def find_toolchain(language: str) -> Toolchain:
    """The tools of a native ``language`` ("cpp", "rust", "go" or an alias)."""
    spec = get_language(language)
    if not spec.native:
        raise ValueError(f"{spec.display_name} is not a native language.")
    chain = Toolchain(spec.name)
    for tool in _TOOLS[spec.name]:
        path = tool_path(tool)
        chain.paths[tool] = path
        if path:
            chain.versions[tool] = tool_version(tool, path)
    return chain
