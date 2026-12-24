import inspect

import pytest

from iohblade.method import Method
from iohblade.problem import Problem
from iohblade.registry import (
    BuiltinMethod,
    BuiltinProblem,
    BuiltinSuite,
    ComponentKind,
    LLMProvider,
    LoggerType,
    Registry,
    register_problem,
    registry,
)
from iohblade.utils import ComponentNotFoundError, ComponentUnavailableError

ENUMS = {
    ComponentKind.PROBLEM: BuiltinProblem,
    ComponentKind.SUITE: BuiltinSuite,
    ComponentKind.METHOD: BuiltinMethod,
    ComponentKind.LLM: LLMProvider,
    ComponentKind.LOGGER: LoggerType,
}


def test_enum_and_registry_agree():
    for kind, enum in ENUMS.items():
        assert {m.value for m in enum} <= set(registry.keys(kind))
        entries = registry.entries(kind)
        assert [e.key for e in entries] == sorted(e.key for e in entries)
        assert all(e.description for e in entries), kind


def test_builtin_resolves_or_reports_missing_dependency():
    for kind, enum in ENUMS.items():
        for key in enum:
            info = registry.get(kind, key)
            try:
                target = info.load()
            except ComponentUnavailableError as e:
                # Only components behind an optional dependency group may be
                # missing, and the error must say how to install them.
                assert info.install_hint(), f"{key} has no install hint: {e}"
                assert info.install_hint() in str(e)
                continue
            assert target is not None, key
            if kind == ComponentKind.PROBLEM:
                assert inspect.isclass(target) and issubclass(target, Problem), key
            elif kind == ComponentKind.METHOD and inspect.isclass(target):
                assert issubclass(target, Method), key
            elif kind == ComponentKind.SUITE:
                assert callable(target), key


def test_resolve_matches_existing_import_paths():
    from iohblade.benchmarks import BBOB_SBOX
    from iohblade.llm import Ollama_LLM
    from iohblade.loggers import ExperimentLogger
    from iohblade.methods import LLaMEA

    assert registry.resolve("problem", "bbob_sbox") is BBOB_SBOX
    assert registry.resolve(ComponentKind.METHOD, BuiltinMethod.LLAMEA) is LLaMEA
    assert registry.resolve("llm", LLMProvider.OLLAMA) is Ollama_LLM
    assert registry.resolve("logger", "file") is ExperimentLogger
    # Hyphens are accepted for underscores.
    assert registry.get("problem", "bbob-sbox") is registry.get("problem", "bbob_sbox")
    assert ("suite", "continuous-bbo") in registry


def test_unknown_key_suggests_close_match():
    with pytest.raises(ComponentNotFoundError) as exc:
        registry.get("problem", "bbob_sbx")
    assert "bbob_sbox" in exc.value.suggestions
    assert "Did you mean 'bbob_sbox'" in str(exc.value)
    assert isinstance(exc.value, KeyError)  # dict-like lookups keep working
    reg = Registry()
    reg.register("method", "alpha", "math:sqrt")
    with pytest.raises(ComponentNotFoundError, match="Known: alpha"):
        reg.get("method", "zzzzzz")
    with pytest.raises(ValueError):
        registry.get("benchmark", "bbob_sbox")


def test_unavailable_components_say_why_and_how_to_install():
    reg = Registry()
    reg.register("method", "ghost", "not_a_real_module_xyz:Thing", extra="methods")
    assert not reg.get("method", "ghost").is_available()
    with pytest.raises(ComponentUnavailableError) as exc:
        reg.resolve("method", "ghost")
    assert "uv sync --group methods" in str(exc.value)
    assert isinstance(exc.value, ImportError)

    reg.register("problem", "ghost", "not_a_real_module_xyz:P", requires=["a", "b"])
    with pytest.raises(ComponentUnavailableError, match="uv pip install a b"):
        reg.resolve("problem", "ghost")

    reg.register(
        "logger", "ghost", "math:sqrt", modules=["not_a_module_xyz"], extra="g"
    )
    with pytest.raises(ComponentUnavailableError, match="not_a_module_xyz"):
        reg.resolve("logger", "ghost")
    # A submodule of a missing package makes find_spec raise.
    reg.register("logger", "deep", "math:sqrt", modules=["not_a_module_xyz.sub"])
    assert not reg.get("logger", "deep").is_available()
    reg.register("logger", "fine", "math:sqrt", modules=["json"])
    assert reg.resolve("logger", "fine").__name__ == "sqrt"

    reg.register("llm", "ghost", "math:not_there")
    with pytest.raises(ComponentUnavailableError, match="not_there"):
        reg.resolve("llm", "ghost")


def test_register_validation_and_overwrite():
    reg = Registry()
    with pytest.raises(ValueError, match="module:attribute"):
        reg.register("problem", "x", "no_colon_here")
    reg.register("problem", "x", "math:sqrt")
    reg.register("problem", "x", "math:sqrt")  # same target: no error
    with pytest.raises(ValueError, match="already registered"):
        reg.register("problem", "x", "math:floor")
    reg.register("problem", "x", "math:floor", overwrite=True)
    assert reg.resolve("problem", "x").__name__ == "floor"
    assert ("problem", "x") in reg
    reg.unregister("problem", "x")
    assert ("problem", "x") not in reg


def test_decorator_registers_object():
    @register_problem("test_decorated_problem")
    class Decorated:
        """A decorated test problem."""

    try:
        info = registry.get("problem", "test_decorated_problem")
        assert info.load() is Decorated
        assert info.description == "A decorated test problem."
        assert info.target_path.endswith(
            ":test_decorator_registers_object.<locals>.Decorated"
        )
    finally:
        registry.unregister("problem", "test_decorated_problem")
