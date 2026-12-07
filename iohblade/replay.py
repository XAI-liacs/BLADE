"""Continue a run from its logs by replaying them.

An extended run (``iohblade run --extend``, ``Experiment(extend=True)``)
starts the method again from scratch, with the same seed, in the run's own
folder. While the method repeats what it did in the logged run, its LLM
calls and evaluations are answered from the logs instead of the LLM and the
evaluator:

* an LLM call gets the next logged response (in order);
* an evaluation of code that the log holds gets the logged fitness,
  feedback, error and metadata, and the logged id, so ``parent_ids`` of
  later solutions keep pointing to the logged solutions.

The replayed calls and evaluations are written to the run's logs again (with
their original time, tokens and cost), so the logs stay one consistent
history. Once the logs are used up, the run continues with live LLM calls
and evaluations until the (larger) budget is reached.

This works for every method, without method-specific resume code. The
method rebuilds its own state (population, archive, best so far, operator
statistics, adaptive parameters) by going through the same steps. That state
is the same as in the logged run only if the method behaves the same given
the same responses: random choices that depend on anything other than the
seed, wall-clock time or the number of evaluations left (for example a
schedule over the budget, which is now larger) can make it differ. Prompts
that differ from the logged ones are counted; replay stops at the first
evaluation of code that is not the next logged one, and the run continues
live from there.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import asdict, dataclass

from .runlog import log
from .solution import Solution

# How far ahead in the log an evaluation may be matched. Methods evaluate
# sequentially in BLADE, but a method may evaluate a batch in another order.
MATCH_WINDOW = 8

REPLAY_WARNING = (
    "Extending runs replays their logged LLM calls and evaluations through "
    "the method. Methods with adaptive parameters or schedules over the "
    "budget can behave slightly differently than in the logged run, so an "
    "extended run is not exactly a run started with the larger budget."
)


class ReplayedLLMError(RuntimeError):
    """A replayed LLM call that failed in the logged run."""


@dataclass
class ReplaySummary:
    """What a replay did, recorded with the run in ``progress.json``."""

    logged_llm_calls: int = 0
    logged_evaluations: int = 0
    replayed_llm_calls: int = 0
    replayed_evaluations: int = 0
    changed_prompts: int = 0
    diverged: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    def describe(self) -> str:
        text = (
            f"replayed {self.replayed_evaluations} of {self.logged_evaluations} "
            f"logged evaluations and {self.replayed_llm_calls} of "
            f"{self.logged_llm_calls} LLM calls"
        )
        if self.changed_prompts:
            text += f"; {self.changed_prompts} prompts differed from the logged ones"
        if self.diverged:
            text += f"; replay stopped early: {self.diverged}"
        return text


def _read_jsonl(path: str) -> list[dict]:
    rows = []
    if not os.path.isfile(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                break  # a line cut off when the run was interrupted
    return rows


def _logged_calls(conversation: list[dict]) -> list[tuple[dict, dict | None]]:
    """Pairs of (prompt entry, response entry or None for a failed call)."""
    calls = []
    i = 0
    while i < len(conversation):
        entry = conversation[i]
        if entry.get("role") != "client":
            i += 1  # a response without its prompt: skip it
            continue
        nxt = conversation[i + 1] if i + 1 < len(conversation) else None
        if nxt is not None and nxt.get("role") != "client":
            calls.append((entry, nxt))
            i += 2
        else:
            calls.append((entry, None))
            i += 1
    return calls


def _prompt_text(session: list) -> str:
    """The prompt as :meth:`iohblade.llm.LLM._log_call` logs it."""
    return "\n".join(str(d["content"]) for d in session)


class RunReplay:
    """Answers LLM calls and evaluations of a run from its logs.

    Attach it with :meth:`attach`; :meth:`iohblade.llm.LLM.query` and
    :meth:`iohblade.problem.Problem.__call__` ask it first. Thread safe.

    Args:
        source_dir: Folder with the logged ``log.jsonl`` and
            ``conversationlog.jsonl``.
        run_logger: The run logger the replayed entries are written to.
    """

    def __init__(self, source_dir: str, run_logger):
        self.source_dir = source_dir
        self.run_logger = run_logger
        self._calls = _logged_calls(
            _read_jsonl(os.path.join(source_dir, "conversationlog.jsonl"))
        )
        self._evaluations = _read_jsonl(os.path.join(source_dir, "log.jsonl"))
        self._next_call = 0
        self._pending = list(range(len(self._evaluations)))  # not yet replayed
        self._active = True
        self._lock = threading.Lock()
        self.summary = ReplaySummary(
            logged_llm_calls=len(self._calls),
            logged_evaluations=len(self._evaluations),
        )
        self._targets: list = []

    # Methods may deep-copy their LLM or problem; the copies share the replay.
    def __deepcopy__(self, memo):
        return self

    # Pickled copies (the problem sent to the evaluation subprocess) get none.
    def __reduce__(self):
        return (_no_replay, ())

    def attach(self, llm, problem) -> None:
        """Answer ``llm``'s calls and ``problem``'s evaluations from the logs.

        The LLMs of a ``Multi_LLM`` get the replay too: some methods query
        them directly (ShinkaEvolve's bandit over the LLMs).
        """
        targets, stack = [problem], [llm]
        while stack:
            current = stack.pop()
            targets.append(current)
            stack.extend(getattr(current, "llms", None) or [])
        for target in targets:
            target._replay = self
            self._targets.append(target)

    def detach(self) -> None:
        for target in self._targets:
            if getattr(target, "_replay", None) is self:
                try:
                    del target._replay
                except AttributeError:
                    target._replay = None
        self._targets = []

    @property
    def active(self) -> bool:
        return self._active

    def llm_response(self, session: list) -> tuple[bool, str | None]:
        """The logged response to the next LLM call, if there is one.

        Returns:
            tuple: ``(True, response)`` while logged calls remain, else
            ``(False, None)``: the caller then queries the LLM.

        Raises:
            ReplayedLLMError: The logged call failed (the method saw an
                exception there too).
        """
        with self._lock:
            if not self._active or self._next_call >= len(self._calls):
                return False, None
            prompt, response = self._calls[self._next_call]
            self._next_call += 1
            self.summary.replayed_llm_calls += 1
            if _prompt_text(session) != prompt.get("content"):
                self.summary.changed_prompts += 1
            self._write_conversation(prompt)
            if response is not None:
                self._write_conversation(response)
            self._check_done()
        if response is None:
            raise ReplayedLLMError("The LLM call failed in the logged run.")
        return True, response.get("content", "")

    def evaluation(self, solution: Solution) -> Solution | None:
        """The logged evaluation of ``solution``, if replay is still on.

        Returns:
            Solution: ``solution`` with the logged scores, id and metadata,
            or None: the caller evaluates it.
        """
        with self._lock:
            if not self._active or not self._pending:
                return None
            k = self._match(solution.code)
            if k is None:
                self._diverge(
                    f"evaluation {self.summary.replayed_evaluations + 1} is of "
                    "code that is not the next logged one"
                )
                return None
            index = self._pending[k]
            # Logged rows without code before the match are failed LLM calls
            # that the method logged itself (MCTS-AHD, LHNS); it logs them
            # again when the replayed call fails.
            self._pending = [
                i
                for j, i in enumerate(self._pending)
                if j > k or (j < k and self._evaluations[i].get("code"))
            ]
            logged = self._evaluations[index]
            self.summary.replayed_evaluations += 1
            self._check_done()
        return _apply_logged(solution, logged)

    def _match(self, code: str) -> int | None:
        """Position in ``_pending`` of the logged evaluation of ``code``.

        Looks at the next :data:`MATCH_WINDOW` logged evaluations; rows
        without code (failed LLM calls) do not count towards the window.
        """
        seen = 0
        for k, index in enumerate(self._pending):
            logged_code = self._evaluations[index].get("code")
            if logged_code == code:
                return k
            if logged_code:
                seen += 1
                if seen >= MATCH_WINDOW:
                    return None
        return None

    def _write_conversation(self, entry: dict) -> None:
        path = os.path.join(self.run_logger.dirname, "conversationlog.jsonl")
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def _diverge(self, reason: str) -> None:
        self.summary.diverged = reason
        self._active = False
        log.warning(
            "Replay of %s stopped: %s. The run continues with live LLM calls "
            "and evaluations; %s.",
            self.run_logger.dirname,
            reason,
            self.summary.describe(),
        )

    def _check_done(self) -> None:
        if self._next_call >= len(self._calls) and not any(
            self._evaluations[i].get("code") for i in self._pending
        ):
            self._active = False
            log.info(
                "Replay of %s finished: %s. The run continues live.",
                self.run_logger.dirname,
                self.summary.describe(),
            )


def _no_replay():
    return None


def _apply_logged(solution: Solution, logged: dict) -> Solution:
    """Give ``solution`` the logged outcome of its evaluation."""
    restored = Solution()
    restored.from_dict(logged)
    solution.id = restored.id or solution.id
    solution.fitness = restored.fitness
    solution.feedback = restored.feedback or ""
    solution.error = restored.error or ""
    solution.metadata = {**(solution.metadata or {}), **(restored.metadata or {})}
    return solution
