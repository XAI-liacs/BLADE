import textwrap

import pytest
import yaml

from iohblade import cli
from iohblade.config import load_plan
from iohblade.config.errors import ConfigError
from iohblade.config.yaml_loader import (
    apply_overrides,
    load_yaml,
    parse_yaml,
    read_dotenv,
)


def _write(tmp_path, text, name="exp.yml"):
    path = tmp_path / name
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


def test_marks_point_at_keys_and_items():
    cfg = parse_yaml("a:\n  b: 1\n  c:\n    - x\n    - y\n", "f.yml")
    assert cfg.data == {"a": {"b": 1, "c": ["x", "y"]}}
    assert cfg.marks[("a", "b")] == (2, 3)
    assert cfg.marks[("a", "c", 1)] == (5, 7)
    issue = cfg.issue(("a", "c", 1, "deeper"), "bad")
    assert (issue.file, issue.line, issue.column) == ("f.yml", 5, 7)
    assert str(issue) == "f.yml:5:7: a.c[1].deeper: bad"


def test_parse_errors_have_locations():
    with pytest.raises(ConfigError) as exc:
        parse_yaml("a: 1\nb: 2\na: 3\n", "f.yml")
    (issue,) = exc.value.issues
    assert issue.line == 3 and "Duplicate key" in issue.message
    with pytest.raises(ConfigError) as exc:
        parse_yaml("a: [1, 2\nb: 3\n", "f.yml")
    (issue,) = exc.value.issues
    assert issue.file == "f.yml" and issue.line is not None
    assert "YAML syntax error" in issue.message


def test_merged_keys_can_be_overridden():
    cfg = parse_yaml(
        "defaults: &d {runs: 5, budget: 10}\n"
        "exp:\n  <<: *d\n  runs: 2\n"
        "two:\n  <<: [*d, {runs: 7}]\n"
    )
    assert cfg.data["exp"] == {"runs": 2, "budget": 10}
    assert cfg.data["two"]["runs"] == 5  # first merged mapping wins
    with pytest.raises(ConfigError, match="Duplicate key"):
        parse_yaml("exp:\n  <<: {runs: 5}\n  runs: 2\n  runs: 3\n")
    assert parse_yaml("").data is None


def test_merge_precedence_is_independent_of_pyyaml_version():
    # PyYAML 6.0.4 changed which merged mapping wins; BLADE resolves '<<'
    # itself with YAML 1.1 semantics.
    cfg = parse_yaml(
        "a: &a {x: 1, y: 1}\n"
        "b: &b {x: 2, y: 2, z: 2}\n"
        "c: &c {<<: *b, z: 3}\n"
        "one: {<<: [*a, *b]}\n"
        "two: {<<: [*b, *a]}\n"
        "nested: {<<: [*c, *a], y: 9}\n"
    )
    assert cfg.data["one"] == {"x": 1, "y": 1, "z": 2}
    assert cfg.data["two"] == {"x": 2, "y": 2, "z": 2}
    assert cfg.data["nested"] == {"x": 2, "y": 9, "z": 3}
    assert cfg.data["c"] == {"x": 2, "y": 2, "z": 3}
    with pytest.raises(yaml.YAMLError, match="expected a mapping"):
        parse_yaml("a: {<<: [1, 2]}\n")


def test_repeated_merges_do_not_grow():
    lines = ["l0: &l0 {k: 0}"]
    for i in range(1, 30):
        lines.append(f"l{i}: &l{i} {{<<: [*l{i - 1}, *l{i - 1}], k: {i}}}")
    cfg = parse_yaml("\n".join(lines) + "\n")
    assert cfg.data["l29"] == {"k": 29}


def test_unquoted_placeholder_in_flow_sequence_gets_a_hint():
    with pytest.raises(ConfigError, match="in quotes"):
        parse_yaml("b: [${env:X}]\n")


def test_env_placeholder_gets_a_type_unless_quoted(tmp_path):
    path = _write(
        tmp_path,
        """
        n: ${env:NP:-1}
        quoted: "${env:NP:-1}"
        single: '${env:NP:-1}'
        url: http://${env:HOST:-localhost}:1
        flag: ${env:FLAG}
        items: ${env:ITEMS}
        ratio: ${env:RATIO}
        text: ${env:TEXT}
        empty: ${env:EMPTY:-}
        list: ["${env:NP:-1}", 2]
        plain: no placeholders
        """,
    )
    env = {"FLAG": "false", "ITEMS": "[1, 2]", "RATIO": "0.5", "TEXT": "a b"}
    cfg = load_yaml(path, env=env)
    data = cfg.data
    assert data["n"] == 1
    assert data["quoted"] == "1" and data["single"] == "1"
    assert data["url"] == "http://localhost:1"
    assert data["flag"] is False
    assert data["items"] == [1, 2]
    assert data["ratio"] == 0.5
    assert data["text"] == "a b"
    assert data["empty"] == ""
    assert data["list"] == ["1", 2]
    assert ("plain",) not in cfg.secrets and ("url",) in cfg.secrets


def test_missing_env_variables_are_all_reported(tmp_path):
    path = _write(tmp_path, "a: ${env:NOPE_1}\nb:\n  - ${env:NOPE_2}\n")
    with pytest.raises(ConfigError) as exc:
        load_yaml(path, env={})
    lines = sorted(i.line for i in exc.value.issues)
    assert lines == [1, 3]
    assert "NOPE_1" in str(exc.value) and "NOPE_2" in str(exc.value)


def test_dotenv_next_to_config(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(
        "# comment\nexport FROM_FILE='file value'\nBOTH=file\n\nnot a line\n"
    )
    monkeypatch.setenv("BOTH", "environment")
    path = _write(tmp_path, "a: ${env:FROM_FILE}\nb: ${env:BOTH}\n")
    cfg = load_yaml(path)
    assert cfg.data == {"a": "file value", "b": "environment"}


def test_dotenv_follows_python_dotenv_rules(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        textwrap.dedent(r"""
            # a comment line

            A=abc # my key
            B="xyz" # c
            C='single # kept'  # comment
            D="two\nlines \"quoted\""
            E='raw\n'
            export F=exported
            G =  spaced value
            H=no#comment
            I=
            J="has # hash"
            """),
        encoding="utf-8",
    )
    values = read_dotenv(env)
    assert values["A"] == "abc"
    assert values["B"] == "xyz"
    assert values["C"] == "single # kept"
    assert values["D"] == 'two\nlines "quoted"'
    assert values["E"] == "raw\\n"
    assert values["F"] == "exported"
    assert values["G"] == "spaced value"
    assert values["H"] == "no#comment"
    assert values["I"] == ""
    assert values["J"] == "has # hash"
    assert len(values) == 10
    assert read_dotenv(tmp_path / "nope") == {}


def test_overrides_from_strings(tmp_path):
    path = _write(
        tmp_path,
        """
        experiment: {runs: 5}
        methods:
          - {type: a}
          - {type: b}
        """,
    )
    cfg = load_yaml(
        path,
        overrides=[
            "experiment.runs=2",
            "methods.1.type=c",
            "experiment.new.nested=[1, 2]",
            "experiment.name=",
        ],
        env={},
    )
    assert cfg.data["experiment"]["runs"] == 2
    assert cfg.data["methods"][1]["type"] == "c"
    assert cfg.data["experiment"]["new"] == {"nested": [1, 2]}
    assert cfg.data["experiment"]["name"] == ""
    issue = cfg.issue(("experiment", "runs"), "x")
    assert issue.file == "<--set>"


def test_overrides_are_interpolated(tmp_path):
    path = _write(tmp_path, "experiment: {runs: 1, output_dir: out}\n")
    env = {"R": "3", "OUT": "elsewhere"}
    cfg = load_yaml(
        path,
        env=env,
        overrides=[
            "experiment.runs=${env:R}",
            "experiment.output_dir=results/${env:OUT}",
            'experiment.name="${env:R}"',
        ],
    )
    assert cfg.data["experiment"]["runs"] == 3
    assert cfg.data["experiment"]["output_dir"] == "results/elsewhere"
    assert cfg.data["experiment"]["name"] == "3"
    assert ("experiment", "runs") in cfg.secrets

    with pytest.raises(ConfigError) as exc:
        load_yaml(path, env={}, overrides=["experiment.runs=${env:MISSING_R}"])
    assert "MISSING_R" in str(exc.value) and "<--set>" in str(exc.value)


def test_dict_source():
    data = {"a": {"b": 1}, "n": "${env:NP}"}
    cfg = load_yaml(data, overrides={"a.b": 3}, env={"NP": "3"})
    assert cfg.data == {"a": {"b": 3}, "n": "3"}  # placeholders are not typed
    assert data["a"]["b"] == 1  # the input is not changed


@pytest.mark.parametrize(
    "override",
    ["no_equals_sign", "a..b=1", "methods.5.type=x", "a.b.c=1"],
)
def test_bad_overrides(override):
    cfg = load_yaml({"a": {"b": 1}, "methods": [{"type": "x"}]}, env={})
    with pytest.raises(ConfigError):
        apply_overrides(cfg, [override])


def test_unreadable_file(tmp_path):
    with pytest.raises(ConfigError, match="Cannot read configuration"):
        load_yaml(tmp_path / "missing.yml")


def test_non_ascii_configuration_is_read_as_utf8(tmp_path):
    path = _write(
        tmp_path,
        """
        experiment: {output_dir: out, runs: 1, budget: 1, name: Größe – δοκιμή}
        llms: {d: {provider: dummy}}
        methods: [{type: random_search, llm: d}]
        problems: [{type: circle_packing}]
        """,
    )
    # Also when Python's own default would be another encoding.
    plan = load_plan(path, env={})
    assert plan.config.experiment.name == "Größe – δοκιμή"
    plan.make_experiment()
    resolved = tmp_path / "out" / "blade_config" / "resolved.yml"
    assert "Größe – δοκιμή" in resolved.read_text(encoding="utf-8")


def test_non_utf8_files_are_config_errors(tmp_path, capsys):
    path = tmp_path / "exp.yml"
    path.write_bytes("experiment:\n  name: Gr\xf6\xdfe\n".encode("latin-1"))
    with pytest.raises(ConfigError, match="not valid UTF-8"):
        load_yaml(path, env={})
    assert cli.main(["validate", str(path)]) == cli.EXIT_CONFIG
    assert "not valid UTF-8" in capsys.readouterr().err

    path.write_text("experiment: {name: x}\n", encoding="utf-8")
    (tmp_path / ".env").write_bytes("KEY=Gr\xf6\xdfe\n".encode("latin-1"))
    with pytest.raises(ConfigError) as exc:
        load_yaml(path)
    assert ".env file" in str(exc.value) and "UTF-8" in str(exc.value)
