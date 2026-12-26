"""Record what the original ATLAS does with the scripted LLM.

Writes ``trace.json``, which ``tests/unit/test_atlas_parity.py`` compares with
BLADE's port. It needs a clone of https://github.com/Danial-Yazdani/ATLAS at
the commit in ``iohblade.methods.atlas.ATLAS_COMMIT`` and an environment with
its requirements:

    python tests/unit/atlas_parity/generate_trace.py /path/to/ATLAS

Only the LLM calls, the evaluator, the embedding model and the algorithm ids
are replaced; the search, archive and clustering code runs unchanged.
"""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ATLAS = Path(sys.argv[1]).resolve()
sys.path[:0] = [str(HERE), str(ATLAS)]

import scripted  # noqa: E402
from framework import atlas_search  # noqa: E402
from framework.atlas_config import ATLAS_config  # noqa: E402
from framework.core_models import (  # noqa: E402
    AlgorithmResponse,
    CandidateAlgorithm,
)


class SearchDone(Exception):
    """Stops before the post-search validation and test evaluation."""


class FakeEmbedding:
    def __init__(self, config):
        pass

    def generate_embedding(self, data):
        return scripted.embedding(scripted.number(data["name"]))

    def cleanup(self):
        pass


class FakeEvaluator:
    fss_instances_cache = []

    def __init__(self, config):
        pass

    def evaluate(self, code):
        n = scripted.number(code)
        error = scripted.error(n)
        if error:
            return {"success": False, "error": error, "traceback": None}
        value = scripted.objective(n)
        return {
            "success": True,
            "instances": 1,
            "objective_value": value,
            "avg": value,
        }


def record(seed: int, budget: int) -> dict:
    calls, archives = [], []

    def operator(name):
        def call(*args, **kwargs):
            references = args[0] if args else []
            if not isinstance(references, list):
                references = [references]
            calls.append([name, [r.algorithm_name for r in references]])
            return AlgorithmResponse(**scripted.algorithm(len(calls))), ""

        return call

    for name in ("create", "improve", "tune", "simplify", "repair"):
        setattr(atlas_search, f"{name}_algorithm", operator(name))
    for name in ("combine", "diverge"):
        setattr(atlas_search, f"{name}_algorithms", operator(name))

    def snapshot(search):
        archives.append([a.algorithm_name for a in search.archive])

    def stop(self, *args, **kwargs):
        snapshot(self)
        raise SearchDone

    atlas_search.AlgorithmEmbeddingSystem = FakeEmbedding
    atlas_search.PersistentEvaluator = FakeEvaluator
    # The original ids depend on the clock and on the global random state.
    CandidateAlgorithm.get_id = lambda self: self.algorithm_name
    atlas_search.ATLASSearch._run_post_search_validation_selection = stop

    config = ATLAS_config(
        seed=seed,
        max_evaluated_alg=budget,
        max_archive_size=scripted.MAX_ARCHIVE_SIZE,
        embedding_device="cpu",
        export_algorithm_repository=False,
        save_run_logs=False,
        save_convergence_data=False,
        plot_results=False,
        periodic_archive_every=0,
    )
    search = atlas_search.ATLASSearch(config)
    try:
        search.run(checkpoint_callback=snapshot)
    except SearchDone:
        pass
    return {
        "seed": seed,
        "budget": budget,
        "evaluations": search.evaluated_alg_count,
        "repair_classes": {
            k: v["attempts"] for k, v in search.repair_stats_by_class.items()
        },
        "calls": calls,
        "archives": archives,
    }


def main():
    commit = subprocess.check_output(
        ["git", "-C", str(ATLAS), "rev-parse", "HEAD"], text=True
    ).strip()
    with tempfile.TemporaryDirectory() as folder:
        os.chdir(folder)
        with contextlib.redirect_stdout(io.StringIO()):
            runs = [record(*run) for run in scripted.RUNS]
        os.chdir(HERE)
    lines = ",\n".join(json.dumps(run) for run in runs)
    (HERE / "trace.json").write_text(
        f'{{"commit": "{commit}", "runs": [\n{lines}\n]}}\n', encoding="utf-8"
    )
    for run in runs:
        print(
            run["seed"],
            f"{len(run['calls'])} calls, {run['evaluations']} evaluations,",
            f"archive sizes {[len(a) for a in run['archives']]}",
            run["repair_classes"],
        )


if __name__ == "__main__":
    main()
