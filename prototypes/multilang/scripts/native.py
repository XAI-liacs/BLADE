"""Build native candidates and run them with the BBOB driver (prototype).

Used by the Phase 0 scripts (parity.py, bench.py). Phase 1 turns this into
iohblade code; here it is kept small and explicit.
"""

from __future__ import annotations

import hashlib
import json
import os
import resource
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
CACHE = Path(
    os.environ.get("BLADE_NATIVE_CACHE", Path.home() / ".cache/iohblade/native")
)
DRIVER = CACHE / "bin" / "blade_bbob_driver"
EIGEN = CACHE / "eigen-3.4.0"
RUST_WS = CACHE / "rust-workspace"
GO_WS = CACHE / "go-workspace"
INCLUDE = HERE / "include"

CXX_FLAGS = ["-std=c++17", "-O2", "-shared", "-fPIC"]
RUST_FLAGS = ["--edition", "2021", "-C", "opt-level=3", "-C", "panic=unwind"]


@dataclass
class Build:
    language: str
    library: Path | None
    ok: bool
    cpu_s: float
    wall_s: float
    log: str = ""
    cached: bool = False


@dataclass
class Timer:
    """CPU (of child processes) and wall-clock time of a block."""

    cpu_s: float = 0.0
    wall_s: float = 0.0
    _c0: float = field(default=0.0, repr=False)
    _w0: float = field(default=0.0, repr=False)

    def __enter__(self):
        r = resource.getrusage(resource.RUSAGE_CHILDREN)
        self._c0 = r.ru_utime + r.ru_stime
        self._w0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        r = resource.getrusage(resource.RUSAGE_CHILDREN)
        self.cpu_s = r.ru_utime + r.ru_stime - self._c0
        self.wall_s = time.perf_counter() - self._w0
        return False


def _run(cmd, cwd=None, env=None) -> tuple[bool, str]:
    proc = subprocess.run(
        cmd, cwd=cwd, env=env, capture_output=True, text=True, check=False
    )
    return proc.returncode == 0, (proc.stdout + proc.stderr).strip()


def _out_dir(language: str, code: str, flavour: str = "") -> Path:
    digest = hashlib.sha256((language + flavour + "\0" + code).encode()).hexdigest()
    return CACHE / "builds" / f"{language}-{digest[:16]}"


def build_cpp(code: str, use_cache: bool = True) -> Build:
    out = _out_dir("cpp", code)
    lib = out / "libcandidate.so"
    if use_cache and lib.exists():
        return Build("cpp", lib, True, 0.0, 0.0, cached=True)
    out.mkdir(parents=True, exist_ok=True)
    src = out / "candidate.cpp"
    src.write_text(code)
    cmd = [
        "g++",
        *CXX_FLAGS,
        f"-I{HERE / 'preludes/cpp'}",
        f"-I{INCLUDE}",
        "-isystem",
        str(EIGEN),
        str(src),
        "-o",
        str(lib),
    ]
    with Timer() as t:
        ok, log = _run(cmd)
    return Build("cpp", lib if ok else None, ok, t.cpu_s, t.wall_s, log)


def _rust_dep_rlibs() -> dict[str, Path]:
    deps = RUST_WS / "target" / "release" / "deps"
    found = {}
    for name in ("rand", "rand_distr", "nalgebra"):
        rlibs = sorted(deps.glob(f"lib{name}-*.rlib"), key=lambda p: p.stat().st_mtime)
        if not rlibs:
            raise FileNotFoundError(f"{name} not pre-built in {deps}")
        found[name] = rlibs[-1]
    return found


def build_rust(code: str, mode: str = "rustc", use_cache: bool = True) -> Build:
    """mode "rustc": rustc against the pre-built crates (no Cargo, no lock);
    mode "cargo": cargo build in a copy of the workspace sharing its target
    directory."""
    out = _out_dir("rust", code, mode)
    lib = out / "libcandidate.so"
    if use_cache and lib.exists():
        return Build("rust", lib, True, 0.0, 0.0, cached=True)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    src = out / "src"
    shutil.copytree(HERE / "preludes/rust/src", src)
    (src / "candidate.rs").write_text(code)
    if mode == "rustc":
        externs = []
        for name, path in _rust_dep_rlibs().items():
            externs += ["--extern", f"{name}={path}"]
        cmd = [
            "rustc",
            *RUST_FLAGS,
            "--crate-type",
            "cdylib",
            "--crate-name",
            "blade_candidate",
            str(src / "lib.rs"),
            "-L",
            f"dependency={RUST_WS / 'target/release/deps'}",
            *externs,
            "-o",
            str(lib),
        ]
        with Timer() as t:
            ok, log = _run(cmd)
    else:
        shutil.copy(HERE / "preludes/rust/Cargo.toml", out / "Cargo.toml")
        shutil.copy(HERE / "preludes/rust/Cargo.lock", out / "Cargo.lock")
        env = dict(
            os.environ,
            CARGO_TARGET_DIR=str(RUST_WS / "target"),
            CARGO_NET_OFFLINE="true",
        )
        with Timer() as t:
            ok, log = _run(
                ["cargo", "build", "-q", "--release", "--offline"], cwd=out, env=env
            )
        built = RUST_WS / "target/release/libblade_candidate.so"
        if ok:
            shutil.copy(built, lib)
    return Build("rust", lib if ok else None, ok, t.cpu_s, t.wall_s, log)


def build_go(code: str, use_cache: bool = True) -> Build:
    out = _out_dir("go", code)
    lib = out / "libcandidate.so"
    if use_cache and lib.exists():
        return Build("go", lib, True, 0.0, 0.0, cached=True)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name in ("blade.go", "go.mod"):
        shutil.copy(HERE / "preludes/go" / name, out / name)
    shutil.copy(HERE / "preludes/go/go.sum", out / "go.sum")
    shutil.copy(INCLUDE / "blade_native.h", out / "blade_native.h")
    (out / "candidate.go").write_text(code)
    env = dict(os.environ, GOFLAGS="-mod=mod", GOPROXY="off", CGO_ENABLED="1")
    with Timer() as t:
        ok, log = _run(
            ["go", "build", "-buildmode=c-shared", "-o", str(lib), "."],
            cwd=out,
            env=env,
        )
    return Build("go", lib if ok else None, ok, t.cpu_s, t.wall_s, log)


def build(language: str, code: str, **kwargs) -> Build:
    return {"cpp": build_cpp, "rust": build_rust, "go": build_go}[language](
        code, **kwargs
    )


def run_driver(
    library: Path,
    runs: list[tuple[int, int, int]],
    problem_class: str = "BBOB",
    budget_factor: int = 2000,
    seed: int = 0,
    profile: bool = False,
    timeout: float = 600,
) -> dict:
    """Runs the driver; returns {"returncode", "events", "stdout", "stderr"}."""
    with tempfile.TemporaryDirectory(prefix="blade_native_") as tmp:
        out = Path(tmp) / "result.jsonl"
        cmd = [
            str(DRIVER),
            str(library),
            "--out",
            str(out),
            "--class",
            problem_class,
            "--budget-factor",
            str(budget_factor),
            "--runs",
            ",".join(f"{f}:{i}:{d}" for f, i, d in runs),
            "--seed",
            str(seed),
        ]
        if profile:
            cmd.append("--profile-evals")
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, cwd=tmp, check=False
        )
        events = []
        if out.exists():
            events = [json.loads(line) for line in out.read_text().splitlines() if line]
    return {
        "returncode": proc.returncode,
        "events": events,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }
