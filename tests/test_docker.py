"""Check that the Docker inputs stay in step with the code and the pinned requirements."""
import ast
import re
from pathlib import Path

import yaml

from test_dependencies import normalise, read_requirements

ROOT = Path(__file__).resolve().parent.parent
SERVING_ENTRY = "infer"  # src/api.py predicts through src/infer.py


def src_imports(module: str) -> set[str]:
    """Return the ``src`` modules one module imports directly.

    Args:
        module: Module name inside ``src/``, e.g. ``"infer"``.

    Returns:
        Imported module names, e.g. ``{"train", "utils"}``.
    """
    tree = ast.parse((ROOT / "src" / f"{module}.py").read_text(encoding="utf-8"))
    return {node.module.split(".")[1] for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("src.")}


def serving_modules() -> set[str]:
    """Return every ``src`` module prediction needs, following imports from ``src/infer.py``.

    Returns:
        Module names, e.g. ``{"infer", "train", "features", ...}``.
    """
    needed, todo = set(), [SERVING_ENTRY]
    while todo:
        module = todo.pop()
        if module not in needed:
            needed.add(module)
            todo.extend(src_imports(module))
    return needed


def test_dockerignore_lets_in_every_module_prediction_imports():
    """A new import in the serving code fails here, not in the image build."""
    allowed = set(re.findall(r"^!src/(\w+)\.py$", (ROOT / ".dockerignore").read_text(encoding="utf-8"), re.M))
    assert serving_modules() <= allowed
    assert {"__init__", "api"} <= allowed


def test_dockerignore_starts_by_excluding_everything():
    """The context is an allow-list: everything is excluded before files are added back."""
    lines = [line.strip() for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()]
    assert [line for line in lines if line and not line.startswith("#")][0] == "*"


def test_conda_lock_matches_every_pinned_requirement():
    """conda-lock.yml installs exactly the versions requirements*.txt pin, for linux-64."""
    lock = yaml.safe_load((ROOT / "conda-lock.yml").read_text(encoding="utf-8"))
    assert lock["metadata"]["platforms"] == ["linux-64"]
    locked = {normalise(package["name"]): package["version"] for package in lock["package"]}
    pins = read_requirements(ROOT / "requirements-dev.txt")
    assert {name: f"=={locked.get(name)}" for name in pins} == pins


def test_conda_lock_uses_the_python_of_python_version():
    """The image runs the same Python as development and CI."""
    lock = yaml.safe_load((ROOT / "conda-lock.yml").read_text(encoding="utf-8"))
    python = [package["version"] for package in lock["package"] if package["name"] == "python"]
    assert python == [(ROOT / ".python-version").read_text(encoding="utf-8").strip()]
