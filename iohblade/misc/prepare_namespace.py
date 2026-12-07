import ast
import importlib
import re
from typing import Any


def _collect_imports(code: str):
    """Collect import info from code using AST."""
    tree = ast.parse(code)
    imports = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(
                    {"type": "import", "module": alias.name, "alias": alias.asname}
                )
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imports.append(
                    {
                        "type": "from",
                        "module": node.module,
                        "level": node.level,
                        "name": alias.name,
                        "alias": alias.asname,
                    }
                )
    return imports


def _add_builtins_into(allowed_list):
    allowed_list += [
        "copy",
        "math",
        "heapq",
        "cmath",
        "random",
        "bisect",
        "typing",
        "pprint",
        "decimal",
        "operator",
        "functools",
        "fractions",
        "itertools",
        "statistics",
        "collections",
        "dataclasses",
    ]


def _requirement_name(requirement: str) -> str:
    """Distribution name of a requirement such as ``"numpy>=2"``.

    Version specifiers, extras, markers and direct references are removed:
    ``"pkg==1.0"``, ``"pkg<2"``, ``"pkg[extra]"``, ``"pkg; python_version>'3'"``
    and ``"pkg @ git+https://..."`` all give ``"pkg"``.
    """
    return re.split(r"[<>=!~\[; @]", requirement.strip(), maxsplit=1)[0]


def _is_allowed(module: str, allowed: list[str]) -> bool:
    return any(module == a or module.startswith(a + ".") for a in allowed)


def prepare_namespace(code: str, allowed: list[str]) -> dict[str, Any]:
    """Prepare the globals for ``exec`` with the modules that `code` imports.

    Modules that are allowed (in `allowed` or a few standard library
    modules) are imported and put in the namespace; for any other module a
    generic ``object`` placeholder is used. This is a convenience, **not** a
    restriction: the import statements still run when the code is executed
    and then bind the real modules, and the code runs with full Python
    access. Isolation comes from evaluating solutions in a separate
    subprocess, with a minimal environment and its own working folder (see
    ``Problem.__call__``).

    Star imports (``from math import *``) and relative imports
    (``from . import x``) are not resolved here; they are left to the
    ``exec`` of the code itself.

    Args:
        `code: str`: Code parameter that is to be passed to `exec` function.
        `allowed: list[str]`: Requirements (e.g. ``"numpy>=2"``) whose
            modules may be imported; version specifiers are ignored.

    Returns:
        Returns a prepared global_namespace dictionary for exec, of type `dict[str, Any]`.
    """
    ns = {}
    imports = _collect_imports(code)

    allowed = [_requirement_name(a) for a in (allowed or [])]
    allowed = [a for a in allowed if a]
    _add_builtins_into(allowed)
    for imp in imports:
        if imp["type"] == "import":
            module = imp["module"]

            if allowed and not _is_allowed(module, allowed):
                ns[imp["alias"] or module.split(".")[0]] = object
            else:
                mod = importlib.import_module(module)
                ns[imp["alias"] or module.split(".")[0]] = mod

        elif imp["type"] == "from":
            module = imp["module"]
            if module is None or imp.get("level", 0) or imp["name"] == "*":
                # relative or star import: left to the exec of the code
                continue

            if allowed and not _is_allowed(module, allowed):
                ns[imp["alias"] or imp["name"]] = object
            else:
                mod = importlib.import_module(module)
                try:
                    obj = getattr(mod, imp["name"])
                except AttributeError:
                    # a submodule that the package does not import itself
                    obj = importlib.import_module(f"{module}.{imp['name']}")
                ns[imp["alias"] or imp["name"]] = obj

    return ns


def code_namespace(
    code: str, allowed: list[str] | None = None, imports: str = ""
) -> dict[str, Any]:
    """The starting globals for generated code, for :func:`run_as_module`.

    Holds the names that the problem's ``imports`` block binds (the modules
    the prompt tells the LLM it may use, e.g. ``np``), and the modules that
    `code` imports (see :func:`prepare_namespace`). Every benchmark builds
    the namespace of generated code this way.

    Args:
        code: The generated code.
        allowed: Requirements whose modules are imported up front, as for
            :func:`prepare_namespace` (typically ``Problem.dependencies``).
        imports: Import statements run first, typically ``Problem.imports``.

    Returns:
        dict: The namespace.
    """
    namespace: dict[str, Any] = {}
    if imports:
        exec(compile(imports, "<problem.imports>", "exec"), namespace)
    namespace.update(prepare_namespace(code, list(allowed or [])))
    return namespace


def clean_local_namespace(
    local_namespace: dict[str, Any], global_namespace: dict[str, Any]
):
    """The exec command upon execution, adds global_namespace parameters to local_namespace parameters.
    This function returns local_ns - gobal_ns, so that sweeping for object type never returns a library imported objects.

    Args:
        `local_namespace : dict[str, Any]`: Dictionary that was passed as local_namespace to `exec` block.
        `global_namespace : dict[str, Any]`: Dictionary/Mapping passed as global_namespace to `exec` block.

    Returns:
        Original `local_namespace`, that is `local_namespace` - `global_namespace`.
    """
    for key in global_namespace:
        if key in local_namespace:
            local_namespace.pop(key)
    return local_namespace


def run_as_module(code, namespace: dict[str, Any]) -> dict[str, Any]:
    """Execute generated code in one namespace, as Python runs a module.

    ``exec(code, globals, locals)`` with two different dicts runs the code
    like a class body: names it defines at the top level (helper functions
    and classes, imports) go to ``locals`` and are invisible inside its
    functions and methods, which look names up in ``globals``. Valid code
    such as::

        from scipy.stats import qmc

        class Optimiser:
            def __call__(self, func):
                sampler = qmc.Sobol(d=2)  # NameError with two dicts

    then fails. Here the code runs with ``namespace`` as both, so it sees
    its own definitions. This changes nothing about what the code may do:
    the starting names are the same, and with either form the code has the
    builtins and can import any installed module (see
    :func:`prepare_namespace`; isolation comes from the evaluation
    subprocess).

    Args:
        code: Source code or a code object from ``compile``.
        namespace: The starting globals, e.g. from :func:`prepare_namespace`;
            updated in place.

    Returns:
        The names the code bound or rebound (what ``locals`` held with two
        dicts), in the order of ``namespace``.
    """
    before = dict(namespace)
    exec(code, namespace)
    return {
        k: v
        for k, v in namespace.items()
        if k != "__builtins__" and (k not in before or before[k] is not v)
    }
