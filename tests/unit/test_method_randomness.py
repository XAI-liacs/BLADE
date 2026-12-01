"""Per-run randomness and per-call temperatures of the wrapped methods.

* EoH reseeded Python's global ``random`` with 2024 when it started, so its
  parent choices were the same for every run seed (and reset the random
  state of other runs in the same process).
* ReEvo asks for a higher temperature for its initial population; BLADE's
  adapter dropped it.

The tests use fake LLMs and problems (no API calls).
"""

import random
import types
import warnings

import pytest

from iohblade.llm import LLM, Multi_LLM
from iohblade.solution import Solution

try:
    import eoh.methods.eoh.eoh_interface_EC as eoh_interface_ec
except Exception:  # pragma: no cover - optional dependency
    eoh_interface_ec = None


# region Fakes.
class PlainLLM(LLM):
    """A provider whose ``_query`` takes no keyword arguments."""

    def __init__(self):
        super().__init__("", "plain", None)
        self.calls = []

    def _query(self, session_messages):
        self.calls.append(None)
        return "ok"

    def get_config(self):
        return {}


class TemperatureLLM(LLM):
    """A provider that takes a per-call ``temperature``."""

    def __init__(self, temperature=1.0):
        super().__init__("", "temp", None)
        self.temperature = temperature
        self.calls = []

    def _query(self, session_messages, temperature=None):
        self.calls.append(temperature)
        return "ok"

    def get_config(self):
        return {}


class KwargsLLM(PlainLLM):
    """A provider that passes any keyword arguments on (Gemini, Ollama)."""

    def _query(self, session_messages, **kwargs):
        self.calls.append(kwargs.get("temperature"))
        return "ok"


# endregion


# region LLM.query_at_temperature.
def test_accepts_temperature():
    assert not PlainLLM().accepts_temperature()
    assert TemperatureLLM().accepts_temperature()
    assert KwargsLLM().accepts_temperature()
    assert Multi_LLM([TemperatureLLM(), KwargsLLM()]).accepts_temperature()
    assert not Multi_LLM([TemperatureLLM(), PlainLLM()]).accepts_temperature()


def test_query_at_temperature_passes_it_on():
    llm = TemperatureLLM(temperature=1.0)
    llm.query_at_temperature([{"role": "user", "content": "x"}], 1.3)
    llm.query_at_temperature([{"role": "user", "content": "x"}], None)
    llm.query_at_temperature([{"role": "user", "content": "x"}], 1.0)
    assert llm.calls == [1.3, None, None]
    kw = KwargsLLM()
    kw.query_at_temperature([{"role": "user", "content": "x"}], 0.5)
    assert kw.calls == [0.5]


def test_query_at_temperature_warns_once_when_unsupported():
    llm = PlainLLM()
    with pytest.warns(UserWarning, match="per-call temperature"):
        llm.query_at_temperature([{"role": "user", "content": "x"}], 1.3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        llm.query_at_temperature([{"role": "user", "content": "x"}], 1.3)
    assert llm.calls == [None, None]


# endregion


# region ReEvo.
def test_reevo_client_uses_the_llm_temperature_and_extra_heat():
    pytest.importorskip("reevo")
    from iohblade.methods.reevo import _BladeReEvoClient

    llm = TemperatureLLM(temperature=0.7)
    client = _BladeReEvoClient(llm)
    assert client.temperature == 0.7
    messages = [{"role": "user", "content": "x"}]
    # ReEvo's initial population: temperature + 0.3.
    client.multi_chat_completion([messages], 2, temperature=client.temperature + 0.3)
    # Other calls: the LLM's own temperature, no per-call override.
    client.multi_chat_completion([messages], 1)
    assert llm.calls == [pytest.approx(1.0), pytest.approx(1.0), None]


def test_reevo_client_without_llm_temperature_defaults_to_one():
    pytest.importorskip("reevo")
    from iohblade.methods.reevo import _BladeReEvoClient

    assert _BladeReEvoClient(PlainLLM()).temperature == 1.0


# endregion


# region EoH.
def _run_eoh(monkeypatch, tmp_path, run_seed, **kwargs):
    from iohblade.methods.eoh import EoH

    if eoh_interface_ec is None:  # pragma: no cover - optional dependency
        pytest.skip("eoh is not installed")
    monkeypatch.setattr(
        eoh_interface_ec,
        "time",
        types.SimpleNamespace(sleep=lambda s: None, time=lambda: 0.0),
    )
    monkeypatch.chdir(tmp_path)
    from .test_method_budgets import RecordingProblem, TourLLM

    random.seed(run_seed)  # what BLADE does before every run
    llm = TourLLM()
    out = tmp_path / f"run-{run_seed}-{len(list(tmp_path.iterdir()))}"
    # RecordingProblem scores with the global ``random`` (seeded above).
    EoH(llm, 24, pop_size=3, output_path=str(out), **kwargs)(RecordingProblem())
    return llm.prompts


def test_eoh_follows_the_run_seed(monkeypatch, tmp_path):
    a = _run_eoh(monkeypatch, tmp_path, 1)
    b = _run_eoh(monkeypatch, tmp_path, 1)
    c = _run_eoh(monkeypatch, tmp_path, 2)
    assert a == b  # same run seed: same choices
    assert a != c  # EoH's fixed random.seed(2024) made these equal


def test_eoh_does_not_reseed_the_global_random(monkeypatch, tmp_path):
    from iohblade.methods import eoh as eoh_wrapper

    _run_eoh(monkeypatch, tmp_path, 3)
    random.seed(5)
    expected = random.Random(5).random()
    eoh_wrapper._RUN_RANDOM.seed(2024)  # what EoH calls; must not reseed
    assert random.random() == expected


def test_eoh_seed_option_fixes_the_choices(monkeypatch, tmp_path):
    a = _run_eoh(monkeypatch, tmp_path, 1, seed=2024)
    b = _run_eoh(monkeypatch, tmp_path, 1, seed=2024)
    assert a == b and len(a) == 18  # 2*3 initial + one generation of 4*3


# endregion
