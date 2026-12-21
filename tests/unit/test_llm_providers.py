"""The LLM providers: clients, retries, request parameters, pickling and the
logged configuration. No real API calls: the clients are replaced."""

import copy
import datetime as _dt
import pickle
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import httpx2
import openai
import pytest

import iohblade.llm as llm_mod
from iohblade.llm import (
    MLX_LM_LLM,
    Claude_LLM,
    DeepSeek_LLM,
    Gemini_LLM,
    LMStudio_LLM,
    Ollama_LLM,
    OpenAI_LLM,
)

HI = [{"role": "user", "content": "hi"}]


@pytest.fixture
def slept(monkeypatch):
    """Records the retry sleeps instead of sleeping."""
    sleeps = MagicMock()
    monkeypatch.setattr(llm_mod.time, "sleep", sleeps)
    return sleeps


# --- clients, pickling and configuration -------------------------------------


class _DummyClient:
    """Stand-in for openai.OpenAI / anthropic.Anthropic that records its kwargs."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.messages = MagicMock()


@pytest.mark.parametrize(
    "cls, sdk, client_class",
    [(OpenAI_LLM, "openai", "OpenAI"), (Claude_LLM, "anthropic", "Anthropic")],
)
def test_client_is_rebuilt_after_copy_and_pickle(monkeypatch, cls, sdk, client_class):
    monkeypatch.setattr(getattr(llm_mod, sdk), client_class, _DummyClient)
    original = cls(api_key="sk-test", model="model-x")
    original.temperature = 0.3

    state = original.__getstate__()
    assert "client" not in state and state["model"] == "model-x"

    clone = copy.deepcopy(original)
    assert clone.model == "model-x" and clone.temperature == 0.3
    assert isinstance(clone.client, _DummyClient)
    assert clone.client is not original.client
    assert clone.client.kwargs["api_key"] == "sk-test"
    clone.temperature = 0.99
    assert original.temperature == 0.3

    revived = pickle.loads(pickle.dumps(original))
    assert revived.model == "model-x"
    assert isinstance(revived.client, _DummyClient)
    assert revived.client.kwargs["api_key"] == "sk-test"


@pytest.mark.parametrize(
    "cls, kwargs",
    [
        (Ollama_LLM, {"model": "project:eve"}),
        (Gemini_LLM, {"api_key": "sk-secret", "model": "gemini-4.0-flash"}),
        (OpenAI_LLM, {"api_key": "sk-secret", "model": "gpt-4-turbo"}),
        (Claude_LLM, {"api_key": "sk-secret", "model": "claude-opus-5-5"}),
    ],
    ids=["ollama", "gemini", "openai", "claude"],
)
def test_logged_config_has_no_api_key(cls, kwargs):
    (config,) = cls(**kwargs).get_config()
    assert set(config) == {"model", "config", "hardware"}
    assert config["model"] == kwargs["model"]
    assert "api_key" not in config["config"]
    assert "sk-secret" not in repr(config)


# --- OpenAI and OpenAI-compatible servers ------------------------------------


def _openai_error(cls, status, headers=None):
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    response = httpx.Response(status, request=request, headers=headers or {})
    return cls("error", response=response, body=None)


class _FakeCompletions:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=outcome))]
        )


def _openai_with(outcomes, monkeypatch):
    sleeps = []
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: sleeps.append(s))
    llm = OpenAI_LLM("key", model="gpt-4o", temperature=0.8)
    completions = _FakeCompletions(outcomes)
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return llm, completions, sleeps


@pytest.mark.parametrize(
    "cls, status",
    [(openai.BadRequestError, 400), (openai.AuthenticationError, 401)],
)
def test_openai_does_not_retry_client_errors(cls, status, monkeypatch):
    llm, completions, sleeps = _openai_with([_openai_error(cls, status)], monkeypatch)
    with pytest.raises(cls):
        llm._query([{"role": "user", "content": "x"}])
    assert len(completions.calls) == 1 and sleeps == []


def test_openai_retries_forward_kwargs_and_parse_retry_after(monkeypatch):
    outcomes = [
        _openai_error(openai.RateLimitError, 429, {"Retry-After": "1.5"}),
        _openai_error(openai.InternalServerError, 500),
        "done",
    ]
    llm, completions, sleeps = _openai_with(outcomes, monkeypatch)
    reply = llm._query([{"role": "user", "content": "x"}], temperature=0.1, top_p=0.9)
    assert reply == "done"
    assert [c["temperature"] for c in completions.calls] == [0.1, 0.1, 0.1]
    assert all(c["top_p"] == 0.9 and c["model"] == "gpt-4o" for c in completions.calls)
    assert llm.temperature == 0.8  # a per-call temperature is not kept
    assert sleeps[0] == 1.5


def test_openai_llm_gives_up(slept):
    llm = OpenAI_LLM(api_key="fake", model="gpt-test")
    response = httpx.Response(
        status_code=429,
        headers={"Retry-After": "1"},
        request=httpx.Request("POST", "http://test"),
    )
    error = openai.RateLimitError("quota", response=response, body=None)
    llm.client.chat.completions.create = MagicMock(side_effect=[error, error])
    with pytest.raises(openai.RateLimitError):
        llm._query(HI, max_retries=1)
    slept.assert_called_once_with(1)


def test_openai_reply_without_text_is_empty(monkeypatch):
    # A reasoning model that used all its output tokens on reasoning returns
    # content None; it must reach the methods as "", never as None, so the
    # candidate fails like any reply without code instead of ending the run.
    llm, _, _ = _openai_with([None], monkeypatch)
    reply = llm._query([{"role": "user", "content": "x"}])
    assert reply == ""
    assert "Could not extract generated code" in llm.extract_algorithm_code(reply)


def test_openai_base_url_for_local_servers():
    llm = OpenAI_LLM(model="Qwen/Qwen3-27B", base_url="http://localhost:8000/v1")
    assert str(llm.client.base_url).rstrip("/") == "http://localhost:8000/v1"
    assert llm.client.api_key == "EMPTY"  # local servers accept any key
    config = llm.get_config()[0]["config"]
    assert config["base_url"] == "http://localhost:8000/v1"
    assert "api_key" not in config
    # The client is rebuilt with the same server after pickling.
    clone = pickle.loads(pickle.dumps(llm))
    assert str(clone.client.base_url).rstrip("/") == "http://localhost:8000/v1"


def test_openai_extra_body_and_timeout(monkeypatch):
    llm, completions, _ = _openai_with(["a", "b"], monkeypatch)
    llm.extra_body = {"chat_template_kwargs": {"enable_thinking": False}}
    assert llm._query([{"role": "user", "content": "x"}]) == "a"
    assert completions.calls[0]["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False}
    }
    llm._query([{"role": "user", "content": "x"}], extra_body={"top_k": 20})
    assert completions.calls[1]["extra_body"] == {"top_k": 20}  # per call wins
    timed = OpenAI_LLM(
        "key", base_url="http://h:1/v1", timeout=30, extra_body={"max_tokens": 9}
    )
    assert timed.client.timeout == 30
    assert timed.get_config()[0]["config"]["extra_body"] == {"max_tokens": 9}


def test_openai_compatible_server_from_yaml(tmp_path):
    from iohblade.config import load_plan

    config = tmp_path / "experiment.yml"
    config.write_text("""
version: 1
experiment: {output_dir: out, runs: 1, budget: 2}
llms:
  qwen:
    provider: openai
    model: Qwen/Qwen3-27B
    params:
      base_url: http://localhost:8000/v1
      extra_body: {chat_template_kwargs: {enable_thinking: false}}
methods: [{type: random_search, llm: qwen}]
problems: [{type: circle_packing}]
""")
    llm = load_plan(str(config)).llms["qwen"]
    assert str(llm.client.base_url).rstrip("/") == "http://localhost:8000/v1"
    assert llm.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}


def test_deepseek_keeps_its_base_url():
    llm = DeepSeek_LLM("key")
    assert llm.model == "deepseek-chat"
    assert str(llm.client.base_url).rstrip("/") == "https://api.deepseek.com"
    assert llm.get_config()[0]["config"]["base_url"] == "https://api.deepseek.com"
    with_body = DeepSeek_LLM("key", extra_body={"max_tokens": 9})
    config = with_body.get_config()[0]["config"]
    assert config["extra_body"] == {"max_tokens": 9} and "api_key" not in config


# --- Claude -------------------------------------------------------------------


def _claude_response(blocks, stop_reason="end_turn"):
    resp = MagicMock()
    resp.content = blocks
    resp.stop_reason = stop_reason
    return resp


def _block(kind, **fields):
    return SimpleNamespace(type=kind, **fields)


def _anthropic_rate_limit(retry_after: int = 2) -> Exception:
    # anthropic >= 1 is built on httpx2, not httpx.
    response = httpx2.Response(
        status_code=429,
        headers={"Retry-After": str(retry_after)},
        request=httpx2.Request("POST", "http://test"),
    )
    return llm_mod.anthropic.RateLimitError("quota", response=response, body=None)


def test_claude_llm_retries_rate_limits_then_gives_up(slept):
    llm = Claude_LLM(api_key="fake", model="claude-test")
    ok = MagicMock()
    ok.content = [{"text": "DONE"}]
    llm.client.messages.create = MagicMock(side_effect=[_anthropic_rate_limit(2), ok])
    assert llm._query(HI, max_retries=2) == "DONE"
    assert llm.client.messages.create.call_count == 2
    slept.assert_called_once_with(2)

    slept.reset_mock()
    llm.client.messages.create = MagicMock(
        side_effect=[_anthropic_rate_limit(1), _anthropic_rate_limit(1)]
    )
    with pytest.raises(llm_mod.anthropic.RateLimitError):
        llm._query(HI, max_retries=1)
    slept.assert_called_once_with(1)


def test_claude_llm_bad_request_is_not_retried(slept):
    llm = Claude_LLM(api_key="fake", model="claude-opus-5-5")
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx2.Response(400, request=request)
    error = llm_mod.anthropic.BadRequestError("bad", response=response, body=None)
    llm.client.messages.create = MagicMock(side_effect=error)

    with pytest.raises(llm_mod.anthropic.BadRequestError):
        llm._query(HI)
    assert llm.client.messages.create.call_count == 1
    slept.assert_not_called()


def test_claude_llm_request_parameters_and_text_blocks():
    # API version 2026-10-21 rejects sampling parameters on every model.
    with pytest.warns(DeprecationWarning):
        llm = Claude_LLM(api_key="fake", model="claude-opus-5-5", temperature=0.3)
    llm.client.messages.create = MagicMock(
        return_value=_claude_response([_block("text", text="X")])
    )
    llm._query(HI)
    kwargs = llm.client.messages.create.call_args.kwargs
    assert "temperature" not in kwargs
    assert kwargs["max_tokens"] == 16000
    assert "output_config" not in kwargs

    llm = Claude_LLM(api_key="fake", model="claude-opus-5-5", effort="high")
    llm.client.messages.create = MagicMock(
        return_value=_claude_response(
            [_block("thinking", thinking=""), _block("text", text="CODE")]
        )
    )
    assert llm._query(HI) == "CODE"  # only the text blocks
    kwargs = llm.client.messages.create.call_args.kwargs
    assert kwargs["output_config"] == {"effort": "high"}
    assert llm.get_config()[0]["config"]["effort"] == "high"


def test_claude_llm_fallbacks_use_beta_endpoint():
    llm = Claude_LLM(api_key="fake", model="claude-opus-5-5", fallbacks="default")
    llm.client.beta.messages.create = MagicMock(
        return_value=_claude_response([_block("text", text="OK")])
    )
    llm.client.messages.create = MagicMock()

    assert llm._query(HI) == "OK"
    kwargs = llm.client.beta.messages.create.call_args.kwargs
    assert kwargs["fallbacks"] == "default"
    assert kwargs["betas"] == ["server-side-fallback-2026-07-01"]
    llm.client.messages.create.assert_not_called()


# --- Gemini -------------------------------------------------------------------


class _FakeChats:
    def __init__(self, error=None):
        self.error = error
        self.history = None

    def create(self, model, history, config):
        self.history = history
        if self.error is not None:
            raise self.error
        return SimpleNamespace(send_message=lambda m: SimpleNamespace(text="ok"))


def _gemini_with(chats, monkeypatch):
    sleeps = []
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: sleeps.append(s))
    llm = Gemini_LLM("key", model="gemini-2.0-flash")
    llm.client = SimpleNamespace(chats=chats)
    return llm, sleeps


def test_gemini_history_uses_the_sdk_format(monkeypatch):
    from google.genai import types

    chats = _FakeChats()
    llm, _ = _gemini_with(chats, monkeypatch)
    session = [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
    ]
    assert llm._query(session) == "ok"
    assert [h["role"] for h in chats.history] == ["user", "user", "model"]
    for item in chats.history:  # validates against the SDK's own model
        types.Content.model_validate(item)


def test_gemini_does_not_retry_invalid_requests(monkeypatch):
    from google.genai import errors

    chats = _FakeChats(error=errors.ClientError(400, {"error": {"message": "bad"}}))
    llm, sleeps = _gemini_with(chats, monkeypatch)
    with pytest.raises(errors.ClientError):
        llm._query([{"role": "user", "content": "x"}])
    assert sleeps == []


def test_gemini_retries_rate_limits_until_max_retries(monkeypatch):
    from google.genai import errors

    chats = _FakeChats(error=errors.ClientError(429, {"error": {"message": "slow"}}))
    llm, sleeps = _gemini_with(chats, monkeypatch)
    with pytest.raises(errors.ClientError):
        llm._query([{"role": "user", "content": "x"}], max_retries=2)
    assert len(sleeps) == 2


def test_gemini_retry_uses_the_reported_delay(slept):
    llm = Gemini_LLM(api_key="fake", model="gemini-test")
    error = Exception("429 ResourceExhausted")
    error.retry_delay = _dt.timedelta(seconds=2)
    chat_fail = MagicMock()
    chat_fail.send_message.side_effect = error
    chat_ok = MagicMock()
    chat_ok.send_message.return_value = SimpleNamespace(text="OK-DONE")
    llm.client = MagicMock()
    llm.client.chats.create.side_effect = [chat_fail, chat_ok]

    assert (
        llm._query([{"role": "user", "content": "hello"}], max_retries=3) == "OK-DONE"
    )
    assert llm.client.chats.create.call_count == 2
    slept.assert_called_once_with(3)  # 2 s + 1 s safety buffer


def test_gemini_query_forwards_kwargs(monkeypatch):
    llm = Gemini_LLM(api_key="none", model="llamea-test")
    expected_config = copy.deepcopy(llm.generation_config)
    extra_kwargs = {"temperature": 0.7, "top_p": 0.9, "top_k": 12}
    expected_config.update(extra_kwargs)
    mocked_chat = MagicMock()
    mocked_chat.send_message.return_value.text = "OK"
    monkeypatch.setattr(
        llm_mod.genai.client.Chats, "create", MagicMock(return_value=mocked_chat)
    )

    assert llm._query([{"role": "user", "content": "Hello"}], **extra_kwargs) == "OK"
    llm.client.chats.create.assert_called_once_with(
        model="llamea-test", history=[], config=expected_config
    )
    mocked_chat.send_message.assert_called_once_with("Hello")


@pytest.mark.parametrize(
    "err, retry",
    [
        # google-genai >= 3 raises httpx2 errors, older versions httpx ones.
        (httpx2.ConnectError("connection reset"), True),
        (httpx.ConnectError("connection reset"), True),
        (SimpleNamespace(code=429), True),
        (SimpleNamespace(code=400), False),
        (ValueError("invalid model"), False),
        (RuntimeError("429 RESOURCE_EXHAUSTED"), True),
    ],
)
def test_gemini_retryable(err, retry):
    assert llm_mod._gemini_retryable(err) is retry


# --- Ollama -------------------------------------------------------------------


def test_ollama_llm_retries_then_gives_up(monkeypatch, slept):
    def error():
        return llm_mod.ollama.ResponseError("quota", status_code=429)

    llm = Ollama_LLM(model="llama-test")
    chat = MagicMock(side_effect=[error(), {"message": {"content": "OK"}}])
    monkeypatch.setattr(llm_mod.ollama.Client, "chat", chat)
    assert llm._query([{"role": "u", "content": "hi"}], max_retries=2) == "OK"
    chat.assert_called_with(
        model=llm.model, messages=[{"role": "user", "content": "hi\n"}], options={}
    )
    slept.assert_called_once_with(10)

    slept.reset_mock()
    chat.side_effect = [error(), error()]
    with pytest.raises(llm_mod.ollama.ResponseError):
        llm._query([{"role": "u", "content": "boom"}], max_retries=1)
    slept.assert_called_once_with(10)


def test_ollama_copy_has_its_own_client_and_forwards_options(monkeypatch):
    llm1 = Ollama_LLM(model="llama-test")
    llm2 = copy.deepcopy(llm1)
    assert llm1.__getstate__() == llm2.__getstate__()
    chat1 = MagicMock(return_value={"message": {"content": "OK"}})
    chat2 = MagicMock(return_value={"message": {"content": "OK"}})
    monkeypatch.setattr(llm1.client, "chat", chat1)
    monkeypatch.setattr(llm2.client, "chat", chat2)

    options = {"temperature": 0.7, "top_p": 0.9, "num_ctx": 512}
    assert llm1._query([{"role": "user", "content": "Hello"}], **options) == "OK"
    chat1.assert_called_once_with(
        model=llm1.model,
        messages=[{"role": "user", "content": "Hello\n"}],
        options=options,
    )
    chat2.assert_not_called()


# --- local models: MLX and LM Studio ------------------------------------------


@pytest.fixture
def fake_mlx_load(monkeypatch):
    loaded = {"llm": object(), "tokenizer": object(), "calls": []}

    def fake_load(model, model_config=None):
        loaded["calls"].append((model, model_config))
        return loaded["llm"], loaded["tokenizer"]

    monkeypatch.setattr("iohblade.llm.load", fake_load)
    return loaded


def test_mlx_query_fails_only_after_max_tries(fake_mlx_load, monkeypatch):
    calls = []

    def generate(*args, **kwargs):
        calls.append(1)
        raise RuntimeError("LLM failure")

    llm = MLX_LM_LLM(model="dummy-model", max_tokens=10)
    monkeypatch.setattr("iohblade.llm.generate", generate)
    llm.tokenizer = SimpleNamespace(
        apply_chat_template=lambda session, add_generation_prompt: session
    )
    result = llm._query([{"client": "hello"}], max_tries=3, add_generation_prompt=True)
    assert result == ""
    assert len(calls) == 3


def test_mlx_copy_shares_the_model_and_pickle_reloads_it(fake_mlx_load):
    llm = MLX_LM_LLM(model="dummy-model", config={"alpha": 0.5}, max_tokens=42)

    llm_copy = copy.deepcopy(llm)
    assert llm_copy is not llm
    assert llm_copy.llm is llm.llm and llm_copy.tokenizer is llm.tokenizer
    assert (llm_copy.config, llm_copy.max_tokens) == ({"alpha": 0.5}, 42)

    state = llm.__getstate__()
    assert "llm" not in state and "tokenizer" not in state
    assert llm.llm is fake_mlx_load["llm"]  # the live model is not stripped

    restored = pickle.loads(pickle.dumps(llm))
    assert len(fake_mlx_load["calls"]) == 2  # loaded again
    assert (restored.model, restored.config) == ("dummy-model", {"alpha": 0.5})
    assert restored.max_tokens == 42
    assert restored.llm is fake_mlx_load["llm"]
    assert restored.tokenizer is fake_mlx_load["tokenizer"]

    (config,) = llm.get_config()
    assert config["model"] == "dummy-model" and "hardware" in config


class _FakeLMStudio:
    def __init__(self, response=None):
        self.calls = 0
        self.response = response

    def respond(self, *args, **kwargs):
        self.calls += 1
        if self.response is None:
            raise RuntimeError("LMStudio failure")
        return self.response


@pytest.fixture
def fake_lms(monkeypatch):
    calls = []
    lms = types.ModuleType("llamea.llm.lms")

    def factory(model):
        client = _FakeLMStudio()
        calls.append((model, client))
        return client

    lms.llm = factory
    monkeypatch.setitem(sys.modules, "llamea.llm.lms", lms)
    monkeypatch.setattr(llm_mod, "lms", lms, raising=False)
    return calls


def test_lms_query_strips_thinking_and_fails_after_max_tries(fake_lms):
    llm = LMStudio_LLM(model="dummy", config=None)
    llm.llm = _FakeLMStudio("<think>Only a greeting? Fine.</think>Hello!")
    assert llm._query([{"role": "user", "content": "hi"}], max_tries=2) == "Hello!"

    llm.llm = failing = _FakeLMStudio()
    assert llm._query([{"role": "user", "content": "hi"}], max_tries=3) == ""
    assert failing.calls == 3


def test_lms_copy_shares_the_model_and_pickle_reloads_it(fake_lms, monkeypatch):
    llm = LMStudio_LLM(model="dummy-model", config={"top_p": 0.9})
    assert len(fake_lms) == 1

    llm_copy = copy.deepcopy(llm)
    assert llm_copy is not llm and llm_copy.llm is llm.llm
    assert llm_copy.config == {"top_p": 0.9}

    restored = pickle.loads(pickle.dumps(llm))
    assert len(fake_lms) == 2  # loaded again
    assert (restored.model, restored.config) == ("dummy-model", {"top_p": 0.9})

    # Without LM Studio installed, unpickling still works.
    monkeypatch.setattr(llm_mod, "lms", object)
    obj = LMStudio_LLM.__new__(LMStudio_LLM)
    obj.__setstate__({"model": "m", "config": None})
    assert obj.llm is None
