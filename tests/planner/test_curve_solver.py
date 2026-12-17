"""The solver under the curve round things in the road."""

from __future__ import annotations

import numpy as np
import pytest

from src.controllers import weave
from src.controllers.weave import Shape


def _problem(rng, n):
    """A curve's equations among ``n`` metres of things on either side, as ``_solve`` makes them."""
    rows, target = weave._rows(n, 1.0, float(rng.uniform(8.0, 14.0)), float(rng.uniform(-0.05, 0.05)), Shape(), 1.0)
    lo, hi = np.full(n, -1.8), np.full(n, 3.0)
    for at in range(8, n - 15, 14):
        if rng.random() < 0.5:
            lo[at:at + 7] = rng.uniform(0.1, 0.6)
        else:
            hi[at:at + 7] = -rng.uniform(0.1, 0.6)
    lo[0], hi[0] = -1e-3, 1e-3
    lo[-3:], hi[-3:] = -1e-3, 1e-3
    return rows.T @ rows, rows.T @ target, lo, hi


@pytest.mark.parametrize("n", [30, 80, 140, 300])
def test_the_answer_is_the_best_one_and_the_same_however_it_is_reached(n, monkeypatch):
    rng = np.random.default_rng(n)
    for _ in range(6):
        hess, lin, lo, hi = _problem(rng, n)
        d = weave._box_qp(hess, lin, lo, hi)
        assert (d >= lo).all() and (d <= hi).all()
        # Nothing to be gained: no slope where it is free, and pushed onto the bound where held.
        slope = hess @ d - lin
        small = 1e-6 * np.abs(hess).sum(axis=1).max()
        assert (np.abs(slope[(d > lo + 1e-7) & (d < hi - 1e-7)]) < small).all()
        assert (slope[d <= lo + 1e-12] > -small).all() and (slope[d >= hi - 1e-12] < small).all()
        # From another start, or straight from the interior-point method: the same to the bit.
        with monkeypatch.context() as m:
            m.setattr(weave, "QUICK", 0)
            assert np.array_equal(weave._box_qp(hess, lin, lo, hi), d)
        held = np.where(rng.random(n) < 0.1, 1, 0).astype(np.int8)
        assert np.array_equal(weave._box_qp(hess, lin, lo, hi, at=held), d)


def test_a_long_curve_among_many_things_takes_few_rounds(monkeypatch):
    # (Held one at a time, it took hundreds, and the picture stood still meanwhile.)
    hess, lin, lo, hi = _problem(np.random.default_rng(5), 300)
    solves = []
    real = weave._settle
    monkeypatch.setattr(weave, "_settle", lambda *a, **k: solves.append(a[5]) or real(*a, **k))
    weave._box_qp(hess, lin, lo, hi)
    assert len(solves) <= 2
