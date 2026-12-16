"""Compile a generated algorithm into a shared library for the driver."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from ..languages import get_language
from .cache import SOURCES, NativeEnv, _digest, _locked, native_root

CXX_FLAGS = ("-std=c++17", "-O2", "-shared", "-fPIC")
RUST_FLAGS = (
    "--edition",
    "2021",
    "--crate-type",
    "cdylib",
    "--crate-name",
    "blade_candidate",
    "-C",
    "opt-level=3",
    "-C",
    "panic=unwind",
    # Only errors go back to the LLM; warnings would be noise.
    "-A",
    "warnings",
)
GO_FLAGS = ("-trimpath", "-buildmode=c-shared")
# Compiler output kept for the feedback.
MAX_LOG_LINES = 60
MAX_LOG_CHARS = 6000
BUILD_TIMEOUT = 600

_SOURCE_NAME = {
    "cpp": "candidate.cpp",
    "rust": "src/candidate.rs",
    "go": "candidate.go",
}


@dataclass
class BuildResult:
    """Result of compiling a candidate.

    Attributes:
        language: Canonical language name.
        ok: Whether a library was built.
        library: The shared library (None when the build failed).
        log: Compiler output (errors), shortened; paths relative to the
            build folder, e.g. ``candidate.cpp:9:27``.
        cpu_s: CPU time of the compiler (0 for a cached build).
        wall_s: Wall-clock time of the build (0 for a cached build).
        cached: Whether the result came from the cache.
    """

    language: str
    ok: bool
    library: Path | None
    log: str
    cpu_s: float
    wall_s: float
    cached: bool = False

    def to_metadata(self) -> dict:
        """The fields worth logging with a solution."""
        return {
            "language": self.language,
            "build_ok": self.ok,
            "build_cpu_s": self.cpu_s,
            "build_wall_s": self.wall_s,
            "build_cached": self.cached,
        }


def _shorten(log: str) -> str:
    lines = log.strip().splitlines()
    text = "\n".join(lines[:MAX_LOG_LINES])
    if len(lines) > MAX_LOG_LINES:
        text += f"\n... ({len(lines) - MAX_LOG_LINES} more lines)"
    if len(text) > MAX_LOG_CHARS:
        text = text[:MAX_LOG_CHARS] + "\n... (output shortened)"
    return text


def _children_cpu() -> float:
    import resource  # Unix only; imported here so the module imports anywhere

    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


def _command(env: NativeEnv, work: Path) -> tuple[list[str], dict | None]:
    if env.language == "cpp":
        return [
            env.compiler,
            *CXX_FLAGS,
            "-I.",
            "-isystem",
            str(env.eigen),
            "candidate.cpp",
            "-o",
            "libcandidate.so",
        ], None
    if env.language == "rust":
        externs = []
        for name, rlib in sorted(env.rust.rlibs.items()):
            externs += ["--extern", f"{name}={rlib}"]
        return [
            env.compiler,
            *RUST_FLAGS,
            "src/lib.rs",
            "-L",
            f"dependency={env.rust.deps}",
            *externs,
            "-o",
            "libcandidate.so",
        ], None
    return [env.compiler, "build", *GO_FLAGS, "-o", "libcandidate.so", "."], env.go.env


def _write_sources(env: NativeEnv, code: str, work: Path) -> None:
    shutil.copy(SOURCES / "blade_native.h", work / "blade_native.h")
    if env.language == "cpp":
        shutil.copy(SOURCES / "cpp" / "blade.hpp", work / "blade.hpp")
    elif env.language == "rust":
        (work / "src").mkdir()
        for name in ("blade.rs", "lib.rs"):
            shutil.copy(SOURCES / "rust" / "src" / name, work / "src" / name)
    else:
        for name in ("blade.go", "go.mod", "go.sum"):
            shutil.copy(SOURCES / "go" / name, work / name)
    (work / _SOURCE_NAME[env.language]).write_text(code)


def build_candidate(code: str, env: NativeEnv, use_cache: bool = True) -> BuildResult:
    """Compile ``code`` for ``env.language`` (see :func:`.cache.ensure_language`).

    Results, failed builds included, are cached by code, toolchain, library
    set and prelude.
    """
    language = get_language(env.language).name
    key = _digest(language, env.key, code)
    final = native_root() / "builds" / language / key
    record = final / "build.json"
    if use_cache and record.exists():
        data = json.loads(record.read_text())
        library = final / "libcandidate.so" if data["ok"] else None
        return BuildResult(language, data["ok"], library, data["log"], 0.0, 0.0, True)

    work = final.parent / f".tmp-{key}-{uuid.uuid4().hex[:8]}"
    work.mkdir(parents=True)
    try:
        _write_sources(env, code, work)
        cmd, cmd_env = _command(env, work)
        c0, w0 = _children_cpu(), time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                cwd=work,
                env=cmd_env,
                capture_output=True,
                text=True,
                timeout=BUILD_TIMEOUT,
                check=False,
            )
            ok = proc.returncode == 0 and (work / "libcandidate.so").exists()
            log = _shorten(proc.stdout + proc.stderr)
        except subprocess.TimeoutExpired:
            ok, log = False, f"Compilation timed out after {BUILD_TIMEOUT} s."
        cpu, wall = _children_cpu() - c0, time.perf_counter() - w0
        if not ok and not log:
            log = "The compiler failed without output."
        result = BuildResult(language, ok, None, log, cpu, wall)
        data = asdict(result)
        data["library"] = None
        (work / "build.json").write_text(json.dumps(data, indent=2))
        # The folder (sources, library, build.json) appears in one step, so
        # a parallel evaluation never sees half of it.
        with _locked(key):
            if final.exists():
                shutil.rmtree(final)
            os.replace(work, final)
        if ok:
            result.library = final / "libcandidate.so"
        return result
    finally:
        shutil.rmtree(work, ignore_errors=True)
