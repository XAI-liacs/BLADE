import pickle

import pytest

from iohblade.languages import (
    CPP,
    GO,
    PYTHON,
    RUST,
    algorithm_name,
    extract_code,
    get_language,
    language_names,
)
from iohblade.llm import Dummy_LLM
from iohblade.solution import Solution


@pytest.mark.parametrize(
    "name, expected",
    [
        (None, PYTHON),
        ("python", PYTHON),
        ("py", PYTHON),
        ("C++", CPP),
        ("cpp", CPP),
        (" cxx ", CPP),
        ("Rust", RUST),
        ("rs", RUST),
        ("golang", GO),
        ("GO", GO),
        (RUST, RUST),
    ],
)
def test_get_language_names_and_aliases(name, expected):
    assert get_language(name) is expected


def test_get_language_unknown_lists_known():
    with pytest.raises(ValueError, match="python, cpp, rust, go"):
        get_language("java")


def test_language_names_and_flags():
    assert language_names() == ["python", "cpp", "rust", "go"]
    assert not PYTHON.native
    assert all(spec.native for spec in (CPP, RUST, GO))
    assert CPP.fence_tag == "cpp" and RUST.extension == "rs" and GO.comment == "//"


MIXED = (
    "A sketch first:\n```python\nclass Sketch: pass\n```\n"
    "The solution:\n```rust\nuse crate::blade::BlackBox;\n```\n"
    "And in C++:\r\n```c++ \r\nint x;\r\n```\r\n"
)


def test_extract_code_picks_the_language_block():
    assert extract_code(MIXED, "rust") == "use crate::blade::BlackBox;"
    assert extract_code(MIXED, "cpp") == "int x;"
    assert extract_code(MIXED, "python") == "class Sketch: pass"


def test_extract_code_untagged_and_inline_and_none():
    assert extract_code("```\nfunc f() {}\n```", "go") == "func f() {}"
    assert extract_code("Code: ```golang\nfunc f() {}\n```", "go") == "func f() {}"
    # A block in another language is not taken.
    assert extract_code("```python\nx = 1\n```", "go") is None
    assert extract_code("no code at all", "cpp") is None


def test_algorithm_name_per_language():
    assert algorithm_name("class A {};\nBLADE_REGISTER( MyEs )\n", "cpp") == "MyEs"
    assert algorithm_name("crate::blade_register!(Cma);", "rust") == "Cma"
    go = (
        "func NewAlgorithm(budget, dim int) Optimizer {\n"
        "\tcfg := Config{Sigma: 0.3}\n\treturn &Searcher{cfg: cfg}\n}\n"
    )
    assert algorithm_name(go, "go") == "Searcher"
    go_ctor = "func NewAlgorithm(b, d int) Optimizer {\n\treturn NewDE(b, d)\n}\n"
    assert algorithm_name(go_ctor, "go") == "DE"
    assert algorithm_name("int main() {}", "cpp") == ""
    assert algorithm_name("class A: pass", "python") == ""


def test_llm_extraction_with_language():
    llm = Dummy_LLM()
    message = (
        "# Description: adaptive ES\n```python\nclass Wrong:\n    pass\n```\n"
        "```cpp\n// Description: ignored, the first one counts\n"
        "class Es {};\nBLADE_REGISTER(Es)\n```"
    )
    # Python is unchanged.
    assert llm.extract_algorithm_code(message).startswith("class Wrong")
    code = llm.extract_algorithm_code(message, language="c++")
    assert code.endswith("BLADE_REGISTER(Es)")
    assert llm.extract_classname(code, language="cpp") == "Es"
    assert llm.extract_algorithm_description(message, language="cpp") == "adaptive ES"
    assert (
        llm.extract_algorithm_description("// Description: native\n```cpp\n```", "cpp")
        == "native"
    )
    assert llm.extract_algorithm_description("// Description: native") == ""


@pytest.mark.parametrize("language", ["cpp", "rust", "go"])
def test_llm_no_code_placeholder_is_native(language):
    code = Dummy_LLM().extract_algorithm_code("no code", language=language)
    assert code == get_language(language).no_code
    assert "Could not extract generated code" in code


def test_sample_solution_sets_language(mocker):
    llm = Dummy_LLM()
    reply = "# Description: d\n```rust\ncrate::blade_register!(Walker);\n```"
    mocker.patch.object(llm, "query", return_value=reply)
    solution = llm.sample_solution([{"role": "user", "content": "x"}], language="rs")
    assert solution.language == "rust"
    assert solution.name == "Walker"
    assert solution.code == "crate::blade_register!(Walker);"
    assert solution.description == "d"
    python = llm.sample_solution([{"role": "user", "content": "x"}])
    assert python.language == "python"


def test_solution_language_roundtrip():
    s = Solution(code="int x;", name="A", language="cpp")
    assert s.to_dict()["language"] == "cpp"
    restored = Solution()
    restored.from_dict(s.to_dict())
    assert restored.language == "cpp"
    assert pickle.loads(pickle.dumps(s)).language == "cpp"
    assert s.copy().language == "cpp"
    assert s.empty_copy().language == "cpp"


def test_solution_language_defaults_for_old_logs():
    assert Solution().language == "python"
    data = Solution(code="x = 1").to_dict()
    del data["language"]
    old = Solution()
    old.from_dict(data)
    assert old.language == "python"
    # A pickle written before the field existed.
    s = Solution()
    state = s.__getstate__()
    del state["language"]
    fresh = Solution.__new__(Solution)
    fresh.__setstate__(state)
    assert fresh.language == "python"
