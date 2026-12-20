import copy
import json
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from iohblade import cli
from iohblade.config import (
    ConfigError,
    json_schema,
    load_experiment,
    load_plan,
)
from iohblade.config.record import is_secret_key, redact, resume_status
from iohblade.experiment import Experiment
from iohblade.loggers.base import ExperimentLogger

BASE = {
    "experiment": {"output_dir": "results/x", "runs": 2, "budget": 7},
    "llms": {"a": {"provider": "dummy", "model": "m-a"}, "b": {"provider": "dummy"}},
    "methods": [{"type": "random_search", "llm": "a"}],
    "problems": [{"type": "circle_packing", "name": "circles"}],
}


def config(**changes):
    data = copy.deepcopy(BASE)
    for key, value in changes.items():
        data[key] = value
    return data


def issues_of(data, **kwargs):
    with pytest.raises(ConfigError) as exc:
        load_plan(data, env=kwargs.pop("env", {}), **kwargs)
    return [str(i) for i in exc.value.issues]


def test_minimal_config_builds():
    plan = load_plan(config(), env={})
    assert len(plan.methods) == 1 and plan.methods[0].budget == 7
    assert plan.methods[0].llm.model == "m-a"
    assert [p.name for p in plan.problems] == ["circles"]
    assert plan.seeds == [0, 1] and plan.n_runs == 2
    assert plan.output_dir == (Path.cwd() / "results/x").resolve()
    assert "Runs: 1 methods x 1 problems x 2 seeds = 2" in plan.summary()
    data = config()
    data["experiment"]["seeds"] = [4, 2]
    assert load_plan(data, env={}).seeds == [4, 2]  # seeds override runs


def test_method_is_expanded_per_llm_with_name_template():
    methods = [
        {
            "type": "llamea",
            "name": "L-{llm}",
            "llm": ["a", "b"],
            "budget": 3,
            "params": {"n_parents": 1},
        },
        # The name is also set on methods without a name parameter.
        {"type": "mcts_ahd", "name": "MCTS", "llm": "a"},
    ]
    plan = load_plan(config(methods=methods), env={})
    assert [m.name for m in plan.methods] == ["L-a", "L-b", "MCTS"]
    assert plan.method_llm_names == ["a", "b", "a"]
    assert all(m.budget == 3 for m in plan.methods[:2])
    # static_check: the default of BLADE's LLaMEA method (llamea>=1.7.1)
    assert plan.methods[0].kwargs == {"n_parents": 1, "static_check": "ruff"}


def test_kwargs_of_methods_are_checked():
    eoh = {"pop_size": 4, "timeout": 30, "output_path": "x"}
    reevo = {"pop_size": 4, "init_pop_size": 6, "mutation_rate": 0.3}
    methods = [
        {"type": "eoh", "llm": "a", "params": eoh},
        {"type": "reevo", "llm": "a", "params": reevo},
    ]
    plan = load_plan(config(methods=methods), env={})
    assert plan.methods[0].kwargs == eoh and plan.methods[1].kwargs == reevo

    methods = [
        {"type": "random_search", "llm": "a", "params": {"pop_size": 3}},
        {"type": "eoh", "llm": "a", "params": {"pop_sise": 4}},
        {"type": "reevo", "llm": "a", "params": {"init_popsize": 3}},
    ]
    issues = "\n".join(issues_of(config(methods=methods)))
    assert "Unknown parameter 'pop_size'" in issues
    assert "Did you mean 'pop_size'?" in issues
    assert "Did you mean 'init_pop_size'" in issues


def test_output_dir_is_relative_to_the_yaml_file(tmp_path):
    path = tmp_path / "sub" / "exp.yml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(config()))
    plan = load_plan(path, env={})
    assert plan.output_dir == (tmp_path / "sub" / "results" / "x").resolve()
    assert not plan.output_dir.exists()  # building has no side effects


def test_suites_and_enum_parameters():
    from ioh import ProblemClass

    problems = [
        {"type": "bbob_sbox", "params": {"problem_type": "BBOB", "dims": [2]}},
        {"suite": "hexagon_packing", "params": {"get_best": False}},
    ]
    plan = load_plan(config(problems=problems), env={})
    assert plan.problems[0].problem_type == ProblemClass.BBOB
    assert len(plan.problems) == 3 and len({p.name for p in plan.problems}) == 3


def test_multi_llm_and_api_key_from_environment():
    llms = copy.deepcopy(BASE["llms"])
    llms["both"] = {"provider": "multi", "llms": ["a", "b"]}
    llms["g"] = {"provider": "openai", "model": "gpt", "api_key": "${env:KEY}"}
    methods = [{"type": "random_search", "llm": ["both", "g"], "name": "rs-{llm}"}]
    plan = load_plan(config(llms=llms, methods=methods), env={"KEY": "sk-1"})
    assert len(plan.llms["both"].llms) == 2
    assert plan.llms["g"].api_key == "sk-1"


def test_make_experiment(tmp_path):
    data = config()
    data["experiment"].update(
        output_dir=str(tmp_path / "out"), n_jobs=3, show_stdout=True
    )
    plan = load_plan(data, env={})
    exp = plan.make_experiment()
    assert isinstance(exp, Experiment)
    assert exp.methods is plan.methods and exp.problems is plan.problems
    assert list(exp.seeds) == [0, 1] and exp.budget == 7 and exp.n_jobs == 3
    assert exp.show_stdout is True
    assert Path(exp.exp_logger.dirname) == tmp_path / "out"


def test_experiment_from_yaml(tmp_path):
    data = config()
    data["experiment"]["output_dir"] = "out"
    path = tmp_path / "exp.yml"
    path.write_text(yaml.safe_dump(data))
    exp = Experiment.from_yaml(path, overrides=["experiment.runs=1"], env={})
    assert len(exp.seeds) == 1
    exp2 = load_experiment(path, env={})
    assert len(exp2.seeds) == 2


# ---------------------------------------------------------------- errors ---


def test_schema_errors_have_locations_and_suggestions(tmp_path):
    path = tmp_path / "exp.yml"
    path.write_text(textwrap.dedent("""
            experiment:
              output_dir: x
              runz: 3
            llms:
              a: {provider: dummy, modle: x}
            methods: []
            problems:
              - {type: circle_packing, suite: hexagon_packing}
            """))
    with pytest.raises(ConfigError) as exc:
        load_plan(path, env={})
    text = str(exc.value)
    assert (
        f"{path}:4:3: experiment.runz: Unknown field 'runz'. Did you mean 'runs'?"
        in text
    )
    assert "llms.a.modle: Unknown field 'modle'. Did you mean 'model'?" in text
    assert "methods" in text  # min_length=1
    assert "Give exactly one of 'type' or 'suite'" in text


def test_missing_sections_and_not_a_mapping():
    issues = issues_of({"experiment": {"output_dir": "x"}})
    joined = "\n".join(issues)
    for section in ("llms", "methods", "problems"):
        assert f"Missing required field '{section}'" in joined
    assert "must be a mapping" in issues_of(["a"])[0]


def test_component_errors_are_collected():
    data = config(
        llms={
            "a": {"provider": "dummy"},
            "g": {"provider": "gemini"},
            "x": {"provider": "olama"},
        },
        methods=[
            {
                "type": "llamea",
                "llm": ["a", "nope"],
                "params": {"n_parent": 1, "budget": 3, "minimization": True},
            },
            {"type": "llamae", "llm": "a"},
        ],
        problems=[
            {"type": "circle_packing", "params": {"tolerence": 1}},
            {"type": "tsp"},
            {"type": "bbob_sbox", "params": {"problem_type": "NOPE"}},
            {"suite": "hexagon_packing", "params": {"use_bets": True}},
        ],
    )
    issues = "\n".join(issues_of(data))
    expected = [
        "llms.g: Missing required parameter 'api_key'",
        "llms.x.provider: Unknown llm 'olama'. Did you mean 'ollama'?",
        "methods[0].llm: Unknown LLM 'nope'. Defined in 'llms': a, g, x.",
        "methods[0].params.n_parent: Unknown parameter 'n_parent' for method "
        "'llamea'. Did you mean 'n_parents'?",
        "methods[0].params.budget: 'budget' is set by BLADE",
        "methods[0].params.minimization: 'minimization' is set by BLADE",
        "methods[1].type: Unknown method 'llamae'. Did you mean 'llamea'?",
        "problems[0].params.tolerence: Unknown parameter 'tolerence' for problem "
        "'circle_packing'. Did you mean 'tolerance'?",
        "problems[1]: Missing required parameter 'benchmark' for problem 'tsp'.",
        "problems[2].params.problem_type: 'NOPE' is not a valid ProblemClass",
        "problems[3].params.use_bets: Unknown parameter 'use_bets' for suite "
        "'hexagon_packing'. Did you mean 'use_best'",
    ]
    for line in expected:
        assert line in issues, f"{line!r} not in:\n{issues}"


def test_duplicate_names():
    data = config(
        methods=[
            {"type": "random_search", "name": "same", "llm": "a"},
            {"type": "llamea", "name": "same", "llm": "a"},
        ],
        problems=[
            {"type": "circle_packing", "name": "p"},
            {"type": "circle_packing", "name": "p"},
        ],
    )
    issues = "\n".join(issues_of(data))
    assert "Two methods are named 'same' with LLM 'a'" in issues
    assert "2 problems are named 'p'" in issues


def test_same_method_name_with_llm_aliases_of_one_model():
    llms = {
        "a": {"provider": "dummy", "model": "m"},
        "b": {"provider": "dummy", "model": "m"},
    }
    data = config(
        llms=llms, methods=[{"type": "random_search", "name": "rs", "llm": ["a", "b"]}]
    )
    issues = "\n".join(issues_of(data))
    assert "LLMs 'a' and 'b' (both model 'm')" in issues
    # One name with two different models is fine.
    data = config(methods=[{"type": "random_search", "name": "rs", "llm": ["a", "b"]}])
    assert len(load_plan(data, env={}).methods) == 2


def test_repeated_seeds_are_rejected():
    data = config()
    data["experiment"]["seeds"] = [1, 2, 1]
    assert "Seeds must be unique; repeated: [1]" in "\n".join(issues_of(data))
    data["experiment"]["seeds"] = []
    assert "'seeds' must not be empty" in "\n".join(issues_of(data))


def test_unavailable_logger_is_reported(monkeypatch):
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: None if name == "trackio" else real(name, *a),
    )
    data = config()
    data["experiment"]["logger"] = {"type": "trackio"}
    issues = "\n".join(issues_of(data))
    assert "experiment.logger.type: The logger 'trackio'" in issues
    assert "uv sync --group trackio" in issues


def test_multi_llm_errors():
    llms = {
        "a": {"provider": "dummy"},
        "m": {"provider": "multi", "llms": ["a", "zzz"]},
        "m2": {"provider": "multi", "llms": ["m"]},
        "m3": {"provider": "multi"},
        "d": {"provider": "dummy", "llms": ["a"]},
        "m4": {"provider": "multi", "llms": ["a"], "model": "x"},
    }
    # A method using an LLM with errors gets no extra error of its own.
    methods = [{"type": "random_search", "llm": "m4"}]
    issues = "\n".join(issues_of(config(llms=llms, methods=methods)))
    assert "llms.m.llms[1]: Unknown LLM 'zzz'" in issues
    assert "llms.m2.llms[0]: A 'multi' LLM cannot contain another one" in issues
    assert "llms.m3: Provider 'multi' needs 'llms'" in issues
    assert "llms.d.llms: 'llms' is only used with provider 'multi'" in issues
    assert "llms.m4.model: LLM provider 'multi' does not take 'model'" in issues


def test_constructor_failure_is_reported(monkeypatch):
    from iohblade.benchmarks.packing import circles

    def boom(self, *args, **kwargs):
        raise RuntimeError("cannot build")

    monkeypatch.setattr(circles.CirclePacking, "__init__", boom)
    issues = "\n".join(issues_of(config()))
    assert (
        "problems[0]: Creating problem 'circle_packing' failed: RuntimeError: cannot build"
        in issues
    )


def test_unknown_logger_and_logger_params():
    data = config()
    data["experiment"]["logger"] = {"type": "mlflow", "params": {"uri": "x"}}
    issues = "\n".join(issues_of(data))
    assert "Unknown parameter 'uri' for logger 'mlflow'" in issues
    data["experiment"]["logger"] = {"type": "wandb"}
    assert "Unknown logger 'wandb'" in "\n".join(issues_of(data))


def test_override_errors_point_at_set():
    issues = issues_of(config(), overrides=["experiment.runs=0"])
    assert issues[0].startswith("<--set>: experiment.runs:")


@pytest.mark.parametrize(
    "path", sorted((Path(__file__).parents[2] / "examples" / "configs").glob("*.yml"))
)
def test_example_configs_are_valid(path):
    env = {"GOOGLE_API_KEY": "x", "GEMINI_API_KEY": "x", "OPENAI_API_KEY": "x"}
    plan = load_plan(path, env=env)
    assert plan.n_runs > 0


@pytest.mark.parametrize(
    "relative",
    ["examples/configs/experiment.schema.json", "docs/_extra/experiment.schema.json"],
)
def test_checked_in_schema_is_up_to_date(relative):
    path = Path(__file__).parents[2] / relative
    assert (
        json.loads(path.read_text()) == json_schema()
    ), f"Regenerate with: uv run iohblade schema -o {relative}"


def _llamea(params, llm="a"):
    return config(
        methods=[{"type": "llamea", "name": "L-{llm}", "llm": llm, "params": params}]
    )


def test_llamea_operators_become_operator_objects():
    from llamea import Operator

    params = {
        "n_parents": 2,
        "operators": [
            {"name": "refine", "prompt": "Refine it.", "weight": 0.7},
            {
                "name": "cx",
                "prompt": "Combine them.",
                "weight": 0.3,
                "number_of_parents": 2,
            },
            "A plain mutation prompt.",
        ],
    }
    plan = load_plan(_llamea(params, llm=["a", "b"]), env={})
    ops_a = plan.methods[0].kwargs["operators"]
    ops_b = plan.methods[1].kwargs["operators"]
    assert isinstance(ops_a[0], Operator)
    assert (
        ops_a[0].name,
        ops_a[0].prompt,
        ops_a[0].weight,
        ops_a[0].number_of_parents,
    ) == ("refine", "Refine it.", 0.7, 1)
    assert ops_a[1].number_of_parents == 2 and ops_a[1].weight == 0.3
    assert ops_a[2] == "A plain mutation prompt."  # llamea turns it into a mutation
    # Each method gets its own Operator objects (they keep per-run state).
    assert ops_a[0].id != ops_b[0].id


def test_llamea_operators_are_accepted_by_llamea():
    from llamea import LLaMEA as LLAMEA_Algorithm

    from iohblade.llm import Dummy_LLM

    params = {
        "n_parents": 2,
        "operators": [{"prompt": "Refine it.", "number_of_parents": 2}],
    }
    plan = load_plan(_llamea(params), env={})
    algo = LLAMEA_Algorithm(
        f=lambda *a: None, llm=Dummy_LLM(), log=False, **plan.methods[0].kwargs
    )
    assert [o.prompt for o in algo.operators] == ["Refine it."]


def test_llamea_operator_errors():
    params = {
        "n_parents": 1,
        "operators": [
            {"name": "a", "promt": "typo"},
            {"prompt": "x", "weight": -1},
            {"prompt": "x", "number_of_parents": 2},
            {"prompt": "x", "number_of_parents": 0},
            42,
        ],
    }
    issues = "\n".join(issues_of(_llamea(params)))
    p = "methods[0].params.operators"
    assert (
        f"{p}[0].promt: Unknown operator field 'promt'. Did you mean 'prompt'?"
        in issues
    )
    assert f"{p}[0]: An operator needs a 'prompt'." in issues
    assert f"{p}[1].weight: 'weight' must be a number >= 0" in issues
    assert (
        f"{p}[2].number_of_parents: An operator cannot use more parents (2) than "
        "n_parents (1)." in issues
    )
    assert (
        f"{p}[3].number_of_parents: 'number_of_parents' must be an integer >= 1"
        in issues
    )
    assert f"{p}[4]: An operator is a mapping" in issues


def test_llamea_empty_operators_and_default_n_parents():
    issues = "\n".join(issues_of(_llamea({"operators": []})))
    assert "'operators' is empty" in issues
    # llamea's default n_parents (5) applies when n_parents is not given.
    params = {"operators": [{"prompt": "x", "number_of_parents": 6}]}
    assert "than n_parents (5)" in "\n".join(issues_of(_llamea(params)))


# ------------------------------------------- resuming an output directory ---


def _resume_config(runs=2, methods=None):
    return {
        "experiment": {"output_dir": "out", "runs": runs, "budget": 1},
        "llms": {"d": {"provider": "dummy", "model": "m"}},
        "methods": methods or [{"type": "random_search", "name": "rs", "llm": "d"}],
        "problems": [{"type": "circle_packing", "name": "c"}],
    }


def _write_yaml(directory, data):
    path = directory / "exp.yml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    (directory / "out").mkdir(exist_ok=True)
    return path


def _record_runs(out: Path, seeds, finished=(), budget=1):
    """Write a progress.json as the logger would after a run."""
    runs = [
        {
            "method_name": "rs",
            "llm_name": "m",
            "problem_name": "c",
            "seed": s,
            "budget": budget,
            "evaluations": 1 if s in finished else 0,
            "start_time": "t" if s in finished else None,
            "end_time": "t" if s in finished else None,
            "log_dir": None,
        }
        for s in seeds
    ]
    progress = {"id": "x", "start_time": "t", "end_time": None, "runs": runs}
    progress["current"] = len(finished)
    progress["total"] = len(runs)
    (out / "progress.json").write_text(json.dumps(progress), encoding="utf-8")


def test_run_with_fewer_runs_is_a_config_error_and_keeps_record(tmp_path, capsys):
    path = _write_yaml(tmp_path, _resume_config(runs=2))
    load_plan(path, env={}).make_experiment()  # writes blade_config/
    out = tmp_path / "out"
    _record_runs(out, [0, 1], finished=[0, 1])
    record = (out / "blade_config" / "resolved.yml").read_text(encoding="utf-8")
    progress = (out / "progress.json").read_text(encoding="utf-8")

    code = cli.main(["run", str(path), "--set", "experiment.runs=1"])

    assert code == cli.EXIT_CONFIG
    err = capsys.readouterr().err
    assert "experiment.output_dir" in err
    assert "already holds 2 run(s)" in err and "plans 1" in err
    assert "rs (m) on c, seed 1" in err
    assert "Seeds recorded: [0, 1]; planned: [0]" in err
    assert "new output directory" in err and "restore the previous" in err
    # Nothing was archived or overwritten.
    assert not list(out.glob("blade_config-*"))
    assert (out / "blade_config" / "resolved.yml").read_text(encoding="utf-8") == record
    assert (out / "progress.json").read_text(encoding="utf-8") == progress

    (out / "progress.json").write_text("{broken", encoding="utf-8")
    assert cli.main(["run", str(path)]) == cli.EXIT_CONFIG
    assert "Could not read the experiment progress file" in capsys.readouterr().err


def test_make_experiment_rejects_renamed_method(tmp_path):
    path = _write_yaml(tmp_path, _resume_config(runs=1))
    _record_runs(tmp_path / "out", [0])
    with pytest.raises(ConfigError) as exc:
        load_plan(path, env={}, overrides=["methods.0.name=other"]).make_experiment()
    assert "Methods recorded: ['rs']; planned: ['other']" in str(exc.value)
    assert not (tmp_path / "out" / "blade_config").exists()


def test_adding_runs_resumes_and_extends_progress(tmp_path):
    path = _write_yaml(tmp_path, _resume_config(runs=2))
    out = tmp_path / "out"
    _record_runs(out, [0, 1], finished=[0])

    plan = load_plan(path, env={}, overrides=["experiment.runs=3"])
    status = resume_status(plan)
    assert status.compatible and status.finished == 1
    assert status.added == {("rs", "m", "c", 2)}

    experiment = plan.make_experiment()
    assert any("1 run(s) new" in w for w in plan.warnings)
    data = json.loads((out / "progress.json").read_text(encoding="utf-8"))
    assert [r["seed"] for r in data["runs"]] == [0, 1, 2]
    assert data["runs"][0]["end_time"] == "t"  # finished run kept
    assert data["total"] == 3

    logger = experiment.exp_logger
    logger.start_progress(
        experiment.id,
        3,
        methods=experiment.methods,
        problems=experiment.problems,
        seeds=experiment.seeds,
        budget=1,
    )
    method = experiment.methods[0]
    problem = experiment.problems[0]
    assert not logger.is_run_pending(method, "m", problem, 0)
    assert logger.is_run_pending(method, "m", problem, 2)


def test_same_method_name_with_a_new_llm_is_added(tmp_path):
    # Adding a second LLM to an experiment recorded with the first adds its runs.
    data = _resume_config(
        methods=[{"type": "random_search", "name": "rs", "llm": ["d", "e"]}]
    )
    data["llms"]["e"] = {"provider": "dummy", "model": "m2"}
    path = _write_yaml(tmp_path, data)
    out = tmp_path / "out"
    _record_runs(out, [0, 1], finished=[0, 1])  # recorded with LLM "m" only

    plan = load_plan(path, env={})
    status = resume_status(plan)
    assert status.compatible and status.finished == 2
    assert status.added == {("rs", "m2", "c", 0), ("rs", "m2", "c", 1)}

    plan.make_experiment()
    data = json.loads((out / "progress.json").read_text(encoding="utf-8"))
    assert sorted((r["llm_name"], r["seed"]) for r in data["runs"]) == [
        ("m", 0),
        ("m", 1),
        ("m2", 0),
        ("m2", 1),
    ]
    assert data["total"] == 4


def test_changed_budget_is_a_config_error(tmp_path, capsys):
    """Resuming used to mix budgets: finished runs kept the old one."""
    path = _write_yaml(tmp_path, _resume_config(runs=2))
    out = tmp_path / "out"
    _record_runs(out, [0, 1], finished=[0])  # recorded with budget 1
    progress = (out / "progress.json").read_text(encoding="utf-8")

    plan = load_plan(path, env={}, overrides=["experiment.budget=5"])
    status = resume_status(plan)
    assert not status.compatible
    # Only the started run counts; seed 1 never ran with budget 1.
    assert status.budget_changed == {("rs", "m", "c", 0): (1, 5)}
    assert "Cannot resume" in status.summary()[0]
    assert "--extend" in status.mismatch_message()

    code = cli.main(["run", str(path), "--set", "experiment.budget=5"])
    assert code == cli.EXIT_CONFIG
    err = capsys.readouterr().err
    assert "Budget changed for 1 started run(s)" in err
    assert "rs (m) on c, seed 0: 1 recorded, 5 planned" in err
    assert "restore the previous budget" in err
    assert (out / "progress.json").read_text(encoding="utf-8") == progress

    # Removed runs and a changed budget are both listed.
    _record_runs(out, [0, 1], finished=[0, 1])
    plan = load_plan(
        path, env={}, overrides=["experiment.runs=1", "experiment.budget=5"]
    )
    text = resume_status(plan).mismatch_message()
    assert "Recorded but no longer planned" in text
    assert "Budget changed for 1 started run(s)" in text


def test_extend_allows_only_a_larger_budget(tmp_path, capsys):
    path = _write_yaml(tmp_path, _resume_config(runs=2))
    out = tmp_path / "out"
    _record_runs(out, [0, 1], finished=[0])  # recorded with budget 1

    plan = load_plan(path, env={}, overrides=["experiment.budget=5"])
    status = resume_status(plan, extend=True)
    assert status.compatible and not status.budget_changed
    assert status.extended == {("rs", "m", "c", 0): (1, 5)}
    summary = "\n".join(status.summary())
    assert "Extending 1 finished run(s)" in summary
    assert "replays their logged LLM calls" in summary  # the warning

    code = cli.main(
        ["run", str(path), "--set", "experiment.budget=5", "--extend", "--dry-run"]
    )
    assert code == cli.EXIT_OK
    assert "Extending 1 finished run(s)" in capsys.readouterr().out

    plan = load_plan(path, env={}, overrides=["experiment.budget=5"])
    with pytest.warns(UserWarning, match="replays their logged LLM calls"):
        experiment = plan.make_experiment(extend=True)
    assert experiment.extend and experiment.exp_logger.extend

    _record_runs(out, [0, 1], finished=[0], budget=5)
    plan = load_plan(path, env={}, overrides=["experiment.budget=2"])
    status = resume_status(plan, extend=True)
    assert not status.compatible
    assert "can only make runs longer" in status.mismatch_message()


def test_method_budget_is_the_run_budget(tmp_path):
    """A method's own budget is what runs, is recorded and is compared."""
    methods = [{"type": "random_search", "name": "rs", "llm": "d", "budget": 3}]
    path = _write_yaml(tmp_path, _resume_config(methods=methods))
    out = tmp_path / "out"
    _record_runs(out, [0, 1], finished=[0], budget=3)
    status = resume_status(load_plan(path, env={}))
    assert status.compatible and not status.budget_changed

    _record_runs(out, [0, 1], finished=[0], budget=1)  # the experiment budget
    status = resume_status(load_plan(path, env={}))
    assert status.budget_changed == {("rs", "m", "c", 0): (1, 3)}

    logger = ExperimentLogger(str(tmp_path / "exp"))
    method = SimpleNamespace(name="rs", llm=SimpleNamespace(model="m"), budget=3)
    problem = SimpleNamespace(name="c", set_logger=lambda _logger: None)
    logger.start_progress(
        "x", 1, methods=[method], problems=[problem], seeds=[0], budget=1
    )
    assert logger.progress["runs"][0]["budget"] == 3  # the method's budget
    method.budget = 5  # the configuration changed before this run started
    run = logger.open_run(method, problem, budget=5, seed=0)
    assert logger.progress["runs"][0]["budget"] == 5
    assert run.budget == 5


# ------------------------------------------------------------- redaction ---


def test_secret_keys_are_redacted():
    secret = ["api_key", "apiKey", "openai_api_key", "access_token", "authToken"]
    secret += ["client_secret", "db_password"]
    harmless = ["max_tokens", "maxTokens", "tokenizer", "secretary", "keyword"]
    harmless += ["passwords_allowed", "budget"]
    for key in secret:
        assert is_secret_key(key), key
        assert redact({key: "v"}, set()) == {key: "<redacted>"}
    for key in harmless:
        assert not is_secret_key(key), key
        assert redact({key: 5}, set()) == {key: 5}

    # Values from ${env:...} are redacted by path, whatever their key.
    data = {"experiment": {"runs": 3}, "methods": [{"params": {"seed": [1, 2]}}]}
    secrets = {("experiment", "runs"), ("methods", 0, "params", "seed")}
    out = redact(data, secrets)
    assert out["experiment"]["runs"] == "<redacted>"
    assert out["methods"][0]["params"]["seed"] == "<redacted>"
    assert data["experiment"]["runs"] == 3  # the input is not changed


def test_typed_env_value_is_redacted_in_resolved_yml(tmp_path):
    text = yaml.safe_dump(_resume_config(runs="${env:RUNS}"), sort_keys=False)
    path = tmp_path / "exp.yml"
    path.write_text(text.replace("'${env:RUNS}'", "${env:RUNS}"), encoding="utf-8")
    plan = load_plan(path, env={"RUNS": "2"})
    assert plan.config.experiment.runs == 2
    plan.make_experiment()
    resolved = (tmp_path / "out" / "blade_config" / "resolved.yml").read_text(
        encoding="utf-8"
    )
    assert "runs: <redacted>" in resolved
