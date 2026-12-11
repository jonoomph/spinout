"""Lets comma's openpilot driving model drive the simulated car.

The model itself lives in a separate checkout (``~/apps/openpilot``) with its
own small Python environment; see :mod:`.model` for how the two are joined.
"""

from .controller import OpenpilotController
from .model import OpenpilotModel

__all__ = ["OpenpilotController", "OpenpilotModel"]
