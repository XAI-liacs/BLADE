"""One-off setup of the native evaluation path, cached on disk.

Everything lives in ``<cache>/native`` next to the evaluation environments
(``~/.cache/iohblade/native``, or ``$IOHBLADE_CACHE_DIR/native``;
``$IOHBLADE_NATIVE_CACHE`` overrides the location):

* ``ioh-v<version>/``: IOHexperimenter sources (git tag, with fmt), the
  same version as the ``ioh`` package of the Python evaluation;
* ``driver/<key>/blade_bbob_driver``: the BBOB driver, per IOH version,
  C++ compiler and driver source;
* ``eigen-<version>/``: Eigen (C++ library set);
* ``rust/<key>/``: a Cargo workspace with the Rust library set built once
  (candidates are compiled with rustc against it);
* ``go/<key>/`` and ``go/modcache``, ``go/buildcache``: the Go library set;
* ``builds/<language>/<key>/``: compiled candidates (see :mod:`.build`).

Fetching needs network access once (``iohblade native setup``); building
candidates afterwards works offline. Each part is built in a temporary
folder and moved into place when complete, under a file lock, so parallel
evaluations neither build it twice nor see half of it.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

from ..envs import cache_root
from ..languages import get_language
from .toolchains import NativeSetupError, find_toolchain, tool_path, tool_version

DEFAULT_IOH_VERSION = "0.4.2"
EIGEN_VERSION = "3.4.0"
IOH_REPOSITORY = "https://github.com/IOHprofiler/IOHexperimenter.git"
EIGEN_REPOSITORY = "https://gitlab.com/libeigen/eigen.git"
RUST_LIBRARIES = ("rand", "rand_distr", "nalgebra")
GO_PACKAGES = (
    "gonum.org/v1/gonum/floats",
    "gonum.org/v1/gonum/mat",
    "gonum.org/v1/gonum/stat",
    "gonum.org/v1/gonum/stat/distuv",
)

SOURCES = Path(__file__).resolve().parent / "sources"
DRIVER_FLAGS = ("-std=c++17", "-O2", "-DFMT_HEADER_ONLY")
COMPLETE = ".complete"

_RUST_SETUP_CANDIDATE = """use crate::blade::{BlackBox, Optimizer};
pub struct SetupAlgorithm;
impl Optimizer for SetupAlgorithm {
    fn new(_budget: usize, _dim: usize) -> Self { SetupAlgorithm }
    fn optimize(&mut self, _f: &mut BlackBox) {}
}
crate::blade_register!(SetupAlgorithm);
"""

_GO_SETUP_CANDIDATE = """package main

type setupAlgorithm struct{}

func NewAlgorithm(budget, dim int) Optimizer { return &setupAlgorithm{} }

func (a *setupAlgorithm) Optimize(f *BlackBox) {}
"""


def native_root() -> Path:
    """Root of the native cache: ``$IOHBLADE_NATIVE_CACHE`` if set, else
    ``native`` next to the evaluation environments."""
    override = os.environ.get("IOHBLADE_NATIVE_CACHE")
    if override:
        return Path(override).expanduser()
    return cache_root().parent / "native"


def _digest(*parts: str | bytes) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(part if isinstance(part, bytes) else part.encode())
        h.update(b"\0")
    return h.hexdigest()[:16]


def _file_digest(*paths: Path) -> str:
    return _digest(*(p.read_bytes() for p in paths))


@contextlib.contextmanager
def _locked(name: str) -> Iterator[None]:
    try:
        import fcntl  # Unix only; native evaluation is Linux only
    except ImportError:  # pragma: no cover - e.g. Windows
        yield
        return

    locks = native_root() / "locks"
    locks.mkdir(parents=True, exist_ok=True)
    with open(locks / f"{name}.lock", "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _materialise(final: Path, build: Callable[[Path], None], info: dict) -> Path:
    """Create ``final`` with ``build(tmp)`` unless it is already complete."""
    if (final / COMPLETE).exists():
        return final
    with _locked(_digest(str(final))):
        if (final / COMPLETE).exists():
            return final
        final.parent.mkdir(parents=True, exist_ok=True)
        tmp = final.parent / f".tmp-{final.name}-{uuid.uuid4().hex[:8]}"
        try:
            tmp.mkdir()
            build(tmp)
            (tmp / COMPLETE).write_text(json.dumps(info, indent=2))
            if final.exists():
                shutil.rmtree(final)
            os.replace(tmp, final)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return final


def _run(cmd: list[str], what: str, cwd: Path | None = None, env=None) -> str:
    try:
        proc = subprocess.run(
            cmd, cwd=cwd, env=env, capture_output=True, text=True, check=False
        )
    except OSError as e:
        raise NativeSetupError(f"{what} failed: {e}") from e
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-25:])
        raise NativeSetupError(f"{what} failed:\n{tail}")
    return proc.stdout


# Newer git versions start auto-maintenance in the background after a fetch,
# which can still be writing to .git while we delete it.
GIT_CONFIG = ["-c", "maintenance.auto=false", "-c", "gc.auto=0"]


def _rmtree(path: Path, attempts: int = 5) -> None:
    """Remove ``path``, retrying briefly if something still writes into it."""
    for attempt in range(attempts):
        try:
            shutil.rmtree(path)
            return
        except FileNotFoundError:
            return
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.2 * (attempt + 1))


def _git_clone(url: str, tag: str, dest: Path, what: str) -> None:
    git = tool_path("git")
    if git is None:
        raise NativeSetupError(f"{what}: git is needed to fetch it (install git).")
    try:
        _run(
            [
                git,
                *GIT_CONFIG,
                "-c",
                "advice.detachedHead=false",
                "clone",
                "-q",
                "--depth",
                "1",
                "--branch",
                tag,
                url,
                str(dest),
            ],
            f"{what} (git clone {url} {tag}; needs network access once, "
            "e.g. run `iohblade native setup`)",
        )
    except NativeSetupError:
        shutil.rmtree(dest, ignore_errors=True)
        raise


# --- IOH and the driver ------------------------------------------------------


def ioh_version_from(dependencies: list[str] | None) -> str:
    """The ioh version pinned in a problem's dependencies (``ioh==X``), or
    :data:`DEFAULT_IOH_VERSION`."""
    for dep in dependencies or []:
        match = re.fullmatch(r"\s*ioh\s*==\s*([\w.]+)\s*", dep)
        if match:
            return match.group(1)
    return DEFAULT_IOH_VERSION


def ensure_ioh(version: str = DEFAULT_IOH_VERSION) -> Path:
    """IOHexperimenter sources of ``version`` (with fmt)."""

    def build(tmp: Path) -> None:
        src = tmp / "src"
        _git_clone(IOH_REPOSITORY, f"v{version}", src, f"Fetching IOH {version}")
        _run(
            [
                tool_path("git") or "git",
                *GIT_CONFIG,
                "-C",
                str(src),
                "submodule",
                "update",
                "-q",
                "--init",
                "--depth",
                "1",
                "external/fmt",
            ],
            f"Fetching fmt for IOH {version}",
        )
        # Keep the parts the driver needs (the repository is ~100 MB).
        for name in os.listdir(src):
            if name not in ("include", "src", "external", "LICENSE.md", "VERSION"):
                path = src / name
                _rmtree(path) if path.is_dir() else path.unlink()
        for name in os.listdir(src / "external"):
            if name != "fmt":
                shutil.rmtree(src / "external" / name, ignore_errors=True)

    path = _materialise(native_root() / f"ioh-v{version}", build, {"ioh": version})
    return path / "src"


def ensure_driver(ioh_version: str = DEFAULT_IOH_VERSION) -> Path:
    """The BBOB driver built against IOH ``ioh_version``."""
    chain = find_toolchain("cpp").require()
    cxx = chain.paths["g++"]
    sources = (SOURCES / "driver.cpp", SOURCES / "blade_native.h")
    key = _digest(
        ioh_version,
        chain.versions.get("g++", ""),
        *DRIVER_FLAGS,
        _file_digest(*sources),
    )
    final = native_root() / "driver" / key
    if (final / COMPLETE).exists():
        return final / "blade_bbob_driver"
    ioh = ensure_ioh(ioh_version)

    def build(tmp: Path) -> None:
        flags = [
            *DRIVER_FLAGS,
            f"-I{ioh / 'include'}",
            f"-I{ioh / 'external/fmt/include'}",
            f"-I{SOURCES}",
        ]
        objects = []
        registry = ioh / "src" / "registry" / "bbob.cpp"
        if registry.exists():  # IOH >= 0.4 (0.3.x is header-only)
            obj = tmp / "ioh_bbob.o"
            _run(
                [
                    cxx,
                    *flags,
                    f"-I{registry.parent}",
                    "-c",
                    str(registry),
                    "-o",
                    str(obj),
                ],
                f"Building IOH {ioh_version} (BBOB/SBOX)",
            )
            objects.append(str(obj))
        _run(
            [
                cxx,
                *flags,
                str(SOURCES / "driver.cpp"),
                *objects,
                "-ldl",
                "-o",
                str(tmp / "blade_bbob_driver"),
            ],
            "Building the BBOB driver",
        )
        for obj in objects:
            os.unlink(obj)

    _materialise(final, build, {"ioh": ioh_version, "compiler": chain.versions})
    return final / "blade_bbob_driver"


# --- library sets ------------------------------------------------------------


def ensure_eigen() -> Path:
    """Eigen headers (C++ library set)."""

    def build(tmp: Path) -> None:
        _git_clone(
            EIGEN_REPOSITORY,
            EIGEN_VERSION,
            tmp / "eigen",
            f"Fetching Eigen {EIGEN_VERSION}",
        )
        os.replace(tmp / "eigen" / "Eigen", tmp / "Eigen")
        os.replace(tmp / "eigen" / "COPYING.MPL2", tmp / "COPYING.MPL2")
        _rmtree(tmp / "eigen")

    return _materialise(
        native_root() / f"eigen-{EIGEN_VERSION}", build, {"eigen": EIGEN_VERSION}
    )


@dataclass
class RustLibraries:
    """The Rust library set, built once.

    Attributes:
        deps: ``target/release/deps`` (passed to rustc with ``-L``).
        rlibs: Compiled crate per library name (``--extern``).
        key: Identifies the toolchain and the locked crate versions.
    """

    deps: Path
    rlibs: dict[str, Path]
    key: str


def ensure_rust() -> RustLibraries:
    """The Rust library set (rand, rand_distr, nalgebra), pinned by
    ``sources/rust/Cargo.lock`` and built once."""
    chain = find_toolchain("rust").require()
    rust = SOURCES / "rust"
    key = _digest(
        chain.versions.get("rustc", ""),
        chain.versions.get("cargo", ""),
        _file_digest(
            rust / "Cargo.toml", rust / "Cargo.lock", rust / "src" / "blade.rs"
        ),
        "lib-layout-2",
    )

    def build(tmp: Path) -> None:
        shutil.copytree(rust, tmp, dirs_exist_ok=True)
        (tmp / "src" / "candidate.rs").write_text(_RUST_SETUP_CANDIDATE)
        env = dict(os.environ, CARGO_TARGET_DIR=str(tmp / "target"))
        out = _run(
            [
                chain.paths["cargo"],
                "build",
                "--release",
                "--locked",
                "--message-format=json",
            ],
            "Building the Rust library set (needs network access once, "
            "e.g. run `iohblade native setup`)",
            cwd=tmp,
            env=env,
        )
        # Copy every compiled dependency into lib/: where cargo puts them
        # differs between versions (target/release/deps, or the newer
        # build-dir layout under target/release/build).
        lib = tmp / "lib"
        lib.mkdir()
        rlibs = {}
        for line in out.splitlines():
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            target = msg.get("target", {})
            if msg.get("reason") != "compiler-artifact" or "cdylib" in target.get(
                "kind", []
            ):
                continue  # the dummy candidate itself
            for filename in msg.get("filenames", []):
                if not filename.endswith((".rlib", ".rmeta", ".so")):
                    continue
                shutil.copy2(filename, lib / Path(filename).name)
                if filename.endswith(".rlib") and target.get("name") in RUST_LIBRARIES:
                    rlibs[target["name"]] = f"lib/{Path(filename).name}"
        missing = set(RUST_LIBRARIES) - set(rlibs)
        if missing:
            raise NativeSetupError(f"Rust library set: no rlib for {sorted(missing)}.")
        (tmp / "libraries.json").write_text(json.dumps(rlibs, indent=2))
        _rmtree(tmp / "target")  # only lib/ is needed later

    final = _materialise(native_root() / "rust" / key, build, {"rustc": chain.versions})
    rlibs = json.loads((final / "libraries.json").read_text())
    return RustLibraries(
        deps=final / "lib",
        rlibs={name: final / rel for name, rel in rlibs.items()},
        key=key,
    )


@dataclass
class GoLibraries:
    """The Go library set: module and build caches, and the environment
    variables that make ``go build`` use them offline.

    Attributes:
        env: Environment for ``go build`` of a candidate.
        key: Identifies the toolchain and the locked module versions.
    """

    env: dict[str, str]
    key: str


def go_env(offline: bool = True) -> dict[str, str]:
    """Environment for the go command with BLADE's module and build caches."""
    root = native_root() / "go"
    env = dict(
        os.environ,
        GOMODCACHE=str(root / "modcache"),
        GOCACHE=str(root / "buildcache"),
        GOPATH=str(root / "gopath"),
        GOFLAGS="-mod=mod",
        GOTOOLCHAIN="local",
        CGO_ENABLED="1",
    )
    if offline:
        env["GOPROXY"] = "off"
    return env


def ensure_go() -> GoLibraries:
    """The Go library set (gonum), pinned by ``sources/go/go.sum``,
    downloaded and compiled once."""
    chain = find_toolchain("go").require()
    go = SOURCES / "go"
    key = _digest(
        chain.versions.get("go", ""),
        _file_digest(go / "go.mod", go / "go.sum", go / "blade.go"),
    )

    def build(tmp: Path) -> None:
        for name in ("blade.go", "go.mod", "go.sum"):
            shutil.copy(go / name, tmp / name)
        shutil.copy(SOURCES / "blade_native.h", tmp / "blade_native.h")
        imports = "\n".join(f'\t_ "{p}"' for p in GO_PACKAGES)
        (tmp / "deps.go").write_text(f"package main\n\nimport (\n{imports}\n)\n")
        (tmp / "candidate.go").write_text(_GO_SETUP_CANDIDATE)
        env = go_env(offline=False)
        what = "Fetching the Go library set (needs network access once, e.g. run `iohblade native setup`)"
        _run([chain.paths["go"], "mod", "download"], what, cwd=tmp, env=env)
        # Compiles gonum into the build cache.
        _run(
            [
                chain.paths["go"],
                "build",
                "-trimpath",
                "-buildmode=c-shared",
                "-o",
                "setup.so",
                ".",
            ],
            "Building the Go library set",
            cwd=tmp,
            env=env,
        )

    _materialise(native_root() / "go" / key, build, {"go": chain.versions})
    return GoLibraries(env=go_env(offline=True), key=key)


# --- everything for one language ---------------------------------------------


@dataclass
class NativeEnv:
    """What is needed to build and evaluate candidates in one language.

    Attributes:
        language: Canonical language name.
        driver: The BBOB driver executable.
        compiler: Compiler executable (g++, rustc or go).
        key: Identifies toolchain, library set and prelude: part of the key
            of a cached candidate build.
        eigen: Eigen headers (C++).
        rust: Rust library set.
        go: Go library set.
        versions: Tool versions, for the logs.
    """

    language: str
    driver: Path
    compiler: str
    key: str
    eigen: Path | None = None
    rust: RustLibraries | None = None
    go: GoLibraries | None = None
    versions: dict[str, str] = field(default_factory=dict)


def _prelude_files(language: str) -> list[Path]:
    files = {
        "cpp": [SOURCES / "cpp" / "blade.hpp"],
        "rust": [
            SOURCES / "rust" / "src" / "blade.rs",
            SOURCES / "rust" / "src" / "lib.rs",
        ],
        "go": [
            SOURCES / "go" / "blade.go",
            SOURCES / "go" / "go.mod",
            SOURCES / "go" / "go.sum",
        ],
    }[language]
    return [SOURCES / "blade_native.h", *files]


def ensure_language(language: str, ioh_version: str = DEFAULT_IOH_VERSION) -> NativeEnv:
    """Set up (once) and return everything needed for ``language``.

    Raises:
        NativeSetupError: When a tool is missing or a part cannot be fetched
            or built (a harness error, not a problem of the candidate).
    """
    spec = get_language(language)
    if not spec.native:
        raise ValueError(f"{spec.display_name} is not a native language.")
    chain = find_toolchain(spec.name).require()
    driver = ensure_driver(ioh_version)
    prelude = _file_digest(*_prelude_files(spec.name))
    if spec.name == "cpp":
        eigen = ensure_eigen()
        key = _digest(chain.versions.get("g++", ""), EIGEN_VERSION, prelude)
        return NativeEnv(
            spec.name,
            driver,
            chain.paths["g++"],
            key,
            eigen=eigen,
            versions=chain.versions,
        )
    if spec.name == "rust":
        rust = ensure_rust()
        return NativeEnv(
            spec.name,
            driver,
            chain.paths["rustc"],
            _digest(rust.key, prelude),
            rust=rust,
            versions=chain.versions,
        )
    go = ensure_go()
    return NativeEnv(
        spec.name,
        driver,
        chain.paths["go"],
        _digest(go.key, prelude),
        go=go,
        versions=chain.versions,
    )


def status() -> dict:
    """What is installed: toolchains and cached parts (for ``iohblade native``)."""
    root = native_root()
    languages = {}
    for name in ("cpp", "rust", "go"):
        chain = find_toolchain(name)
        languages[name] = {
            "ok": chain.ok,
            "problem": chain.problem(),
            "versions": chain.versions,
        }

    def complete(pattern: str) -> list[str]:
        return sorted(p.parent.name for p in root.glob(f"{pattern}/{COMPLETE}"))

    builds = root / "builds"
    return {
        "root": str(root),
        "git": tool_version("git"),
        "languages": languages,
        "ioh": [n.removeprefix("ioh-v") for n in complete("ioh-v*")],
        "drivers": complete("driver/*"),
        "eigen": [n.removeprefix("eigen-") for n in complete("eigen-*")],
        "rust": complete("rust/*"),
        "go": complete("go/*"),
        "candidate_builds": (
            sum(1 for _ in builds.glob("*/*")) if builds.exists() else 0
        ),
    }


def clear() -> Path:
    """Delete the native cache; returns its path."""
    root = native_root()
    shutil.rmtree(root, ignore_errors=True)
    return root
