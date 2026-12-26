"""Run a compiled candidate with the BBOB driver."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

# Candidate output kept (it can be very long).
OUTPUT_TAIL_CHARS = 4000

_MASK = (1 << 64) - 1


def _splitmix64(z: int) -> int:
    z = (z + 0x9E3779B97F4A7C15) & _MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK
    return z ^ (z >> 31)


def run_seed(seed: int, fid: int, iid: int, dim: int) -> int:
    """The seed the driver gives the candidate (``BlackBox`` ``seed()``) in
    the run (fid, iid, dim) of an evaluation with ``seed``.

    Every run has its own seed, and the same evaluation seed gives the
    same seeds again (as ``run_seed`` in ``sources/driver.cpp``).
    """
    z = _splitmix64(seed & _MASK)
    for part in (fid, iid, dim):
        z = _splitmix64(z ^ part)
    return z


@dataclass
class DriverResult:
    """Outcome of one driver process (one candidate, several runs).

    Attributes:
        returncode: Exit status (negative: killed by that signal).
        events: The JSON lines of the driver (``loaded``, ``start``,
            ``run``, ``load_error``, ``setup_error``).
        stdout: Tail of the candidate's standard output.
        stderr: Tail of the standard error (crash traces).
        timed_out: Whether the process was stopped by the timeout.
        timeout: The timeout in seconds (None: no timeout).
    """

    returncode: int | None
    events: list[dict] = field(default_factory=list)
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    timeout: float | None = None

    @property
    def runs(self) -> list[dict]:
        """The ``run`` events (one per finished or failed run)."""
        return [e for e in self.events if e.get("event") == "run"]

    @property
    def unfinished(self) -> dict | None:
        """The run the process died in: a ``start`` without its ``run``."""
        started = [e for e in self.events if e.get("event") in ("start", "run")]
        if started and started[-1]["event"] == "start":
            return started[-1]
        return None

    @property
    def signal_name(self) -> str:
        """Name of the signal that killed the process ("" if none)."""
        if self.returncode is None or self.returncode >= 0:
            return ""
        try:
            return signal.Signals(-self.returncode).name
        except ValueError:
            return f"signal {-self.returncode}"


# Environment of the driver. Go's runtime would otherwise run its garbage
# collector on extra threads, which counts towards the candidate's CPU time
# (about 1.85x its wall-clock time); with one thread Go's CPU time is
# comparable with that of the other languages.
DRIVER_ENV = {"GOMAXPROCS": "1"}


def _no_core_dumps() -> None:  # pragma: no cover - runs in the child
    import resource  # Unix only

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _tail(path: Path) -> str:
    with open(path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - OUTPUT_TAIL_CHARS))
        data = f.read().decode(errors="replace")
    return ("..." if size > OUTPUT_TAIL_CHARS else "") + data


def run_bbob(
    driver: Path,
    library: Path,
    runs: list[tuple[int, int, int]],
    problem_class: str = "BBOB",
    budget_factor: int = 2000,
    seed: int = 0,
    timeout: float | None = None,
    profile: bool = False,
) -> DriverResult:
    """Run ``library`` on each (fid, iid, dim) of ``runs``.

    Args:
        driver: The driver executable (:func:`.cache.ensure_driver`).
        library: The compiled candidate (:func:`.build.build_candidate`).
        runs: (function id, instance id, dimension) per run, in order.
        problem_class: ``"BBOB"`` or ``"SBOX"`` (SBOX-COST).
        budget_factor: Budget per run is ``budget_factor * dim``.
        seed: Evaluation seed; run (fid, iid, dim) gets
            :func:`run_seed` as its ``BlackBox`` seed.
        timeout: Seconds before the process is stopped (None: no limit).
        profile: Also measure the CPU time spent in the BBOB function.
    """
    with tempfile.TemporaryDirectory(prefix="blade_native_") as tmp:
        work = Path(tmp)
        out = work / "result.jsonl"
        cmd = [
            str(driver),
            str(library),
            "--out",
            str(out),
            "--class",
            problem_class,
            "--budget-factor",
            str(int(budget_factor)),
            "--runs",
            ",".join(f"{f}:{i}:{d}" for f, i, d in runs),
            "--seed",
            str(int(seed)),
        ]
        if profile:
            cmd.append("--profile-evals")
        stdout_path, stderr_path = work / "stdout.txt", work / "stderr.txt"
        result = DriverResult(returncode=None, timeout=timeout)
        with open(stdout_path, "wb") as so, open(stderr_path, "wb") as se:
            proc = subprocess.Popen(
                cmd,
                cwd=work,
                stdout=so,
                stderr=se,
                stdin=subprocess.DEVNULL,
                env={**os.environ, **DRIVER_ENV},
                preexec_fn=_no_core_dumps,
            )
            try:
                result.returncode = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                result.returncode = proc.wait()
                result.timed_out = True
        if out.exists():
            for line in out.read_text().splitlines():
                try:
                    result.events.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # a line cut off by a crash
        result.stdout = _tail(stdout_path)
        result.stderr = _tail(stderr_path)
    return result
