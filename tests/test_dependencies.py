"""The simulator installs from ``requirements.txt`` alone; training's packages stay in ``training/``."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRAINING_ONLY = {"torch", "torchvision", "lightning", "pytorch_lightning", "onnx", "onnxscript", "training"}
DEV_ONLY = {"matplotlib", "pytest", "xdist"}


def _imports(path: Path, top_level_only: bool = False) -> set[str]:
    """The packages a file imports: everywhere in it, or only as it is loaded."""
    tree = ast.parse(path.read_text(), str(path))
    nodes = tree.body if top_level_only else ast.walk(tree)
    names: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


def _files(*folders: str) -> list[Path]:
    return [p for folder in folders for p in sorted((ROOT / folder).rglob("*.py"))]


def test_requirements_txt_is_the_runtime_list():
    listed = {line.split("#")[0].split(">=")[0].strip().lower()
              for line in (ROOT / "requirements.txt").read_text().splitlines() if line.split("#")[0].strip()}
    assert listed == {"numpy", "noise", "scipy", "moderngl", "pygame", "pillow"}


def test_nothing_outside_training_imports_its_packages():
    found = {str(p.relative_to(ROOT)): sorted(_imports(p) & TRAINING_ONLY) for p in _files("src", "tools", "tests")}
    assert {name: used for name, used in found.items() if used} == {}


def test_the_simulator_loads_without_the_test_and_plot_packages():
    found = {str(p.relative_to(ROOT)): sorted(_imports(p, top_level_only=True) & DEV_ONLY)
             for p in _files("src") if not p.name.startswith(("test_", "conftest"))}
    assert {name: used for name, used in found.items() if used} == {}
