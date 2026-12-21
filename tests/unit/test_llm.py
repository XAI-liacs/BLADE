"""The provider-independent LLM layer: extracting code, class names and
descriptions from replies, sample_solution and query."""

import pytest

from iohblade.llm import LLM, Dummy_LLM

NO_CODE = "Could not extract generated code"


class _Recording(LLM):
    """An LLM whose replies are scripted and whose calls are recorded."""

    def __init__(self, replies=("",), **kwargs):
        super().__init__("", "recording", **kwargs)
        self.replies = list(replies)
        self.calls = []

    def _query(self, session, **kwargs):
        self.calls.append((session, kwargs))
        return self.replies.pop(0) if self.replies else ""

    def get_config(self):
        return [{"model": self.model, "config": {}}]


@pytest.mark.parametrize(
    "message",
    [
        "Run:\n```bash\npip install x\n```\nHere is the algorithm:\n```python\nclass A:\n    pass\n```",
        "```\nsome output\n```\n```python\nclass A:\n    pass\n```",
        "```py\nclass A:\n    pass\n```",
        "```python\r\nclass A:\r\n    pass\r\n```\r\n",
        "Some text\n```\nclass A:\n    pass\n```",
        "Code: ```python\nclass A:\n    pass\n```",
    ],
)
def test_code_extraction_handles_common_formats(message):
    code = _Recording().extract_algorithm_code(message)
    assert code == "class A:\n    pass"


def test_code_extraction_without_code_block():
    assert NO_CODE in _Recording().extract_algorithm_code("I cannot do that.")


@pytest.mark.parametrize(
    "code, expected",
    [
        (
            "class Particle:\n    pass\n\nclass PSO:\n"
            "    def __call__(self, f):\n        p = Particle()\n",
            "PSO",
        ),
        (
            "# helper subclass: see below\nclass Optimizer(object):\n    pass\n",
            "Optimizer",
        ),
        ("def f():\n    return 1\n", ""),
        ("class Broken(:\n  pass", "Broken"),
    ],
)
def test_class_name_extraction(code, expected):
    assert _Recording().extract_classname(code) == expected


def test_custom_patterns_are_used():
    llm = _Recording(
        code_pattern=r"<code>(.*?)</code>",
        name_pattern=r"name=(\w+)",
        desc_pattern=r"DESC: (.*)",
    )
    assert llm.extract_algorithm_code("<code>x = 1</code>") == "x = 1"
    assert llm.extract_classname("name=Foo") == "Foo"
    assert llm.extract_algorithm_description("DESC: fast") == "fast"
    assert llm.to_dict()["code_pattern"] == r"<code>(.*?)</code>"


def test_sample_solution_names_the_main_class_and_passes_kwargs():
    reply = (
        "# Description: PSO\n```python\nclass Particle:\n    pass\n\n"
        "class PSO:\n    def __call__(self, f):\n        return Particle()\n```"
    )
    llm = _Recording([reply])
    solution = llm.sample_solution([{"role": "user", "content": "x"}], temperature=0.2)
    assert solution.name == "PSO"
    assert solution.description == "PSO"
    assert "class PSO" in solution.code
    assert llm.calls[0][1] == {"temperature": 0.2}


def test_query_without_kwargs_supports_old_style_providers():
    # Dummy_LLM._query takes no keyword arguments.
    assert "dummy" in Dummy_LLM().query([{"role": "user", "content": "x"}]).lower()


def test_diff_mode_warns(monkeypatch):
    monkeypatch.setattr(LLM, "_warned_diff_mode", False, raising=False)
    with pytest.warns(UserWarning, match="diff_mode"):
        _Recording(["```python\nclass A: pass\n```"]).sample_solution(
            [{"role": "user", "content": "x"}], diff_mode=True
        )
