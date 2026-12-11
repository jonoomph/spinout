"""Talks to openpilot's driving model, which runs in its own process.

openpilot is a separate checkout with its own Python environment, so the
simulator does not need its packages.  :class:`OpenpilotModel` starts
``worker.py`` under that environment and passes it camera pictures::

    model = OpenpilotModel()
    out = model.run(frame)          # a DeviceFrame with pictures
    out["curvature"], out["accel"]  # what openpilot wants the car to do
    out["lane_lines"]               # what it sees

Set ``OPENPILOT_DIR`` if the checkout is not at ``~/apps/openpilot``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from multiprocessing.connection import Listener
from pathlib import Path
from typing import Optional

import numpy as np

WORKER = Path(__file__).with_name("worker.py")


class OpenpilotModel:
    def __init__(self, openpilot_dir: Optional[str] = None, start_timeout: float = 60.0) -> None:
        self.dir = Path(openpilot_dir or os.environ.get("OPENPILOT_DIR", "~/apps/openpilot")).expanduser()
        python = self.dir / ".venv" / "bin" / "python"
        if not python.exists():
            raise FileNotFoundError(f"no openpilot environment at {python}")
        self._tmp = tempfile.mkdtemp(prefix="spinout-openpilot-")
        address = os.path.join(self._tmp, "model.sock")
        listener = Listener(address, family="AF_UNIX")
        self._process = subprocess.Popen([str(python), str(WORKER), str(self.dir), address])
        listener._listener._socket.settimeout(start_timeout)
        try:
            self._connection = listener.accept()
        finally:
            listener.close()
        self._connection.recv()   # the worker says when the model is loaded
        self._reset = True

    def reset(self) -> None:
        """Forget the frames seen so far (start of a new drive)."""
        self._reset = True

    def send(self, frame, road_intrinsics: np.ndarray, wide_intrinsics: np.ndarray, *, desire: int = 0,
             lat_delay: float = 0.2, long_delay: float = 0.15, views: bool = False) -> None:
        """Hand the model a :class:`~src.sim.device.DeviceFrame`; it works on it meanwhile."""
        self.receive()   # one frame at a time
        self._connection.send({
            "road_image": frame.road_image, "wide_image": frame.wide_image,
            "road_intrinsics": np.asarray(road_intrinsics, dtype=float),
            "wide_intrinsics": np.asarray(wide_intrinsics, dtype=float),
            "v_ego": float(frame.velocity[0]), "desire": int(desire),
            "lat_delay": lat_delay, "long_delay": long_delay,
            "reset": self._reset, "views": views,
        })
        self._reset = False
        self._pending = True

    @property
    def busy(self) -> bool:
        """Whether the model is still working on the frame last sent."""
        return getattr(self, "_pending", False) and not self._connection.poll()

    def receive(self, wait: bool = True) -> Optional[dict]:
        """The answer to the frame last sent, or None if none is due.

        With ``wait=False`` it is also None while the model is still working.
        """
        if not getattr(self, "_pending", False) or (not wait and self.busy):
            return None
        self._pending = False
        reply = self._connection.recv()
        if "error" in reply:
            raise RuntimeError(f"openpilot model failed: {reply['error']}")
        return reply

    def run(self, frame, road_intrinsics: np.ndarray, wide_intrinsics: np.ndarray, **options) -> dict:
        """One step of the model, waiting for the answer."""
        self.send(frame, road_intrinsics, wide_intrinsics, **options)
        return self.receive()

    def close(self) -> None:
        if getattr(self, "_connection", None) is not None:
            try:
                self.receive()   # let it finish the frame it has
                self._connection.send(None)
            except (OSError, ValueError, EOFError, RuntimeError):
                pass
            self._connection.close()
            self._connection = None
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
            shutil.rmtree(self._tmp, ignore_errors=True)

    def __enter__(self) -> "OpenpilotModel":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
