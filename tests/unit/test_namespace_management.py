import numpy as np
import pytest

from iohblade.misc.prepare_namespace import (
    clean_local_namespace,
    prepare_namespace,
    run_as_module,
)


def test_prepare_namespace_imports_allowed_and_blocks_other_modules():
    code = "import numpy as np\nimport random\nimport scipy\nimport json\n"
    ns = prepare_namespace(code, ["numpy>=0.1.0"])
    assert ns["np"] is np
    assert ns["random"].__name__ == "random"  # allowed standard library
    assert ns["scipy"] is object and ns["json"] is object
    ns = prepare_namespace("from numpy import linalg\n", ["scipy>=1"])
    assert ns["linalg"] is object
    ns = prepare_namespace("from numpy import linalg\n", ["numpy>=2"])
    assert ns["linalg"] is np.linalg


@pytest.mark.parametrize("requirement", ["numpy<3", "numpy~=2.1", "numpy[extra]"])
def test_prepare_namespace_strips_version_specifiers(requirement):
    ns = prepare_namespace("import numpy as np\n", [requirement])
    assert ns["np"] is np


def test_prepare_namespace_skips_star_and_relative_imports():
    code = "from math import *\nfrom . import sibling\nfrom .pkg import thing\n"
    assert prepare_namespace(code, ["numpy"]) == {}


def test_run_as_module_returns_the_names_the_code_binds():
    code = "import numpy as np\nimport math\nX = 1\nclass A: pass\n"
    namespace = prepare_namespace(code, ["numpy"])
    bound = run_as_module(compile(code, "A", "exec"), namespace)
    assert list(bound) == ["X", "A"]  # not the prepared imports or builtins
    assert namespace["A"] is bound["A"]


def test_clean_local_namespace_generates_purely_local_namespace():
    global_ns = {
        "imported_library_a": object,
        "imported_library_b": object,
    }
    # Simulating exec returns local_ns += global_ns
    local_ns = {
        "imported_library_a": object,
        "imported_library_b": object,
        "instantiated_object": object,
        "local_list": [1, 2, 34, 101],
    }
    local_ns2 = clean_local_namespace(local_ns, global_ns)
    for key in global_ns:
        assert key not in local_ns2
        assert key not in local_ns  # Reference semantics.
    assert "local_list" in local_ns2
