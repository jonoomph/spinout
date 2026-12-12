"""Pytest configuration shared across test suites."""

import importlib
import sys
from pathlib import Path
import types

# Ensure the repository root (containing ``src``) is importable regardless of
# how the tests are invoked.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Provide a lightweight alias so both ``sim`` and ``src.sim`` resolve to the
# same module instance.  The interactive game used to import ``sim`` directly
# while the refactor switched to ``src.sim``.
try:
    importlib.import_module("sim")
except ModuleNotFoundError:
    src_sim = importlib.import_module("src.sim")
    alias = types.ModuleType("sim")
    alias.__dict__.update(src_sim.__dict__)
    sys.modules["sim"] = alias


# -- How the suite runs ---------------------------------------------------------
#
#   pytest                 every test, fast-forward, in parallel (``-n auto``)
#   SLOW=1 pytest          also the long drives marked ``slow`` (whole routes)
#   VISUALIZE=1 pytest -k NAME
#                          watch in a window at real speed, one test at a time
#
# Every test is seeded: an Environment made without a seed gets seed 0, and the
# global random generators are reset before each test, so a test sees the same
# world and the same numbers every run, on any worker.

import os
import random

import numpy as np
import pytest

VISUALIZE = os.environ.get("VISUALIZE", "0") not in ("", "0")
SLOW = os.environ.get("SLOW", "0") not in ("", "0")
DEFAULT_SEED = 0


@pytest.hookimpl(tryfirst=True)  # before xdist sets up its workers
def pytest_configure(config):
    config.addinivalue_line("markers", "slow: a long drive, run with SLOW=1 (or -m slow)")
    if VISUALIZE and getattr(config.option, "numprocesses", None):
        # Windows at real speed: one test at a time.
        config.option.numprocesses = 0
        config.option.dist = "no"
        config.option.tx = []



def pytest_collection_modifyitems(config, items):
    if SLOW or "slow" in (config.getoption("markexpr") or ""):
        return
    skip = pytest.mark.skip(reason="a long drive: run with SLOW=1")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _seeded(monkeypatch):
    np.random.seed(DEFAULT_SEED)
    random.seed(DEFAULT_SEED)
    from src.sim import environment

    made = environment.Environment.__init__

    def seeded_init(self, cfg=None, *args, **kwargs):
        cfg = {} if cfg is None else cfg
        cfg.setdefault("seed", DEFAULT_SEED)
        made(self, cfg, *args, **kwargs)

    monkeypatch.setattr(environment.Environment, "__init__", seeded_init)
    yield
