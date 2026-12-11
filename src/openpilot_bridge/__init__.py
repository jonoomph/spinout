"""Lets comma's openpilot drive the simulated car.

Two ways, both using a separate openpilot checkout (``~/apps/openpilot``)
with its own Python environment:

* :mod:`.stack`: the whole of openpilot, as in a real car.  The simulator is
  a Toyota Corolla and a comma device to it: cameras, motion sensors, GPS and
  CAN messages go in, steering torque and acceleration come back over CAN.
* :mod:`.controller`: only openpilot's neural network, whose plan is turned
  straight into steering and pedals.  Needs no build of openpilot.
"""

from .controller import OpenpilotController
from .model import OpenpilotModel
from .stack import OpenpilotStack, OpenpilotStackController

__all__ = ["OpenpilotController", "OpenpilotModel", "OpenpilotStack", "OpenpilotStackController"]
