"""Import this before numpy: its matrix library then works on one thread.

Left alone it spreads each piece of work over every core.  The simulator's are
tiny (a curve of a hundred points), and on a machine with many cores the
threads spent far longer waiting for each other than working: a line round a
few potholes took twice as long, with every core busy.

Programs started from here (openpilot, a trainer) are not told to do the same.
"""

from __future__ import annotations

import os

_NAME = "OPENBLAS_NUM_THREADS"

if _NAME not in os.environ:
    os.environ[_NAME] = "1"
    try:
        import numpy  # noqa: F401  (each has a library of its own, and reads this as it loads)
        import scipy.linalg  # noqa: F401
    finally:
        del os.environ[_NAME]
