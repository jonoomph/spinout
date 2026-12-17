"""A few numpy calls without their wrappers, for what runs every step.

numpy spends several microseconds preparing a call, which is most of the time
it takes on one number or a few dozen.  These give the same answers, bit for
bit, for less.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

try:
    # The functions ``np.clip`` and ``np.interp`` themselves end up calling.
    from numpy._core.multiarray import interp       # numpy 2
    from numpy._core.umath import clip
except ImportError:
    try:
        from numpy.core.multiarray import interp    # numpy 1.17 on
        from numpy.core.umath import clip
    except ImportError:                             # pragma: no cover - somewhere else again
        clip, interp = np.clip, np.interp


def isin(values: np.ndarray, options: Sequence[int]) -> np.ndarray:
    """``np.isin`` for an array of whole numbers and a handful of options."""
    found = values == options[0]
    for option in options[1:]:
        found = found | (values == option)
    return found


def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``np.cross`` of two vectors of three."""
    a0, a1, a2 = a.tolist()
    b0, b1, b2 = b.tolist()
    return np.array([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0])


__all__ = ["clip", "cross", "interp", "isin"]
