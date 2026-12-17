"""A way through things lying in the road: one smooth curve, as little off the plan as it can be.

The line's offset from the road's own line is laid every metre ahead and fitted, as a
bounded least-squares problem, to

  * keep near the plan (a small detour, and back as soon as it can be),
  * keep out of the other half of the road (every centimetre of the car over the middle
    costs far more than one in its own lane),
  * be comfortable at the speed it is driven at: little sideways acceleration, and little
    change in it (jerk),

while passing each thing on one side of it, with air to spare, all the while the car is
alongside it; or, if it is low (a strip of tread, a pothole), with it between the wheels.  Which side each is passed on is tried every way (a few at a time), and the
cheapest curve that fits is the one taken: round one, between two, along a heap.

    d = fit(blocks, here=0.0, slope=0.0, lo=-1.8, hi=3.9, speed=9.0, side=-1.0)
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from src.sim.fast import clip


@dataclass
class Block:
    """Something to pass: along the road from the front of the car now (its near and far end),
    across it from the road's own line (its right and left side), and the air it is wanted."""

    a_lo: float
    a_hi: float
    b_lo: float
    b_hi: float
    margin: float
    low: bool = False           # it may pass between the wheels


@dataclass
class Shape:
    """What the curve is to be like.

    step: spacing of the offsets laid [m]
    off: a detour this far over [m] costs as much as ...
    over: ... this far over the middle of the road [m]
    accel / jerk: ... and this much sideways acceleration [m/s^2] or jerk [m/s^3]
    lane_half: how far from the road's own line the middle of the road is [m]
    car_half / car_len: the car's half width and length [m]
    track_inner: from the car's middle to the inside of a tyre [m]
    tail: least road taken to come back after the last thing passed [m], and the time [s]
    most: the most things (the nearest) one curve is fitted through
    tries: how many of the ways round them, the likeliest first, are looked at for one that can be
      driven: the first that can is fitted, and no other
    tyre: the width of a tyre: two low things closer than this (and their margins) are one [m]
    bend_most: the sharpest the curve may bend at all [1/m]: about the tightest the car turns
        at full lock.  A sharper one cannot be driven at any speed, and a car sent along one
        stood where it was.
    lat_most: the sideways acceleration the curve may peak at; more, and it is made gentler, or
      failing that driven slower [m/s^2]
    v_shape: its shape is judged as if driven at least this fast: drivable, however slow [m/s]
    switch: what passing something on the other side from the curve already laid costs
    """

    step: float = 1.0
    off: float = 0.8
    over: float = 0.08
    accel: float = 0.9
    jerk: float = 3.0
    lane_half: float = 1.8
    car_half: float = 0.92
    car_len: float = 4.6
    track_inner: float = 0.66
    tail: Tuple[float, float] = (12.0, 2.5)
    most: int = 7
    tries: int = 6
    tyre: float = 0.25
    lat_most: float = 2.5
    bend_most: float = 0.2
    v_shape: float = 8.0
    switch: float = 1e4


def _sides(b: Block, half: float) -> Tuple[float, float]:
    """The furthest left the line may be to pass on the right, and the least to pass on the left."""
    return b.b_lo - half - b.margin, b.b_hi + half + b.margin


def merged(blocks: Sequence[Block], g: Shape) -> List[Block]:
    """Things too close together for the car to go between them, as one."""
    out: List[Block] = []
    for b in sorted(blocks, key=lambda b: b.a_lo):
        for k, o in enumerate(out):
            along = b.a_lo <= o.a_hi + 1.0 and o.a_lo <= b.a_hi + 1.0     # side by side, not one after the other
            gap = max(b.b_lo - o.b_hi, o.b_lo - b.b_hi)
            # What stands up, too close for the car to go between; two low things, too close for
            # a wheel to.  (One of each stay two: the car may pass the one with the other under it.)
            between = 2.0 * g.car_half if not (b.low or o.low) else g.tyre if b.low and o.low else -math.inf
            if along and gap < between + b.margin + o.margin:
                out[k] = Block(min(o.a_lo, b.a_lo), max(o.a_hi, b.a_hi), min(o.b_lo, b.b_lo), max(o.b_hi, b.b_hi),
                               max(o.margin, b.margin), b.low and o.low)
                break
        else:
            out.append(b)
    if len(out) < len(blocks):
        return merged(out, g)                 # one grown may now reach another
    return out


def fit(blocks: Sequence[Block], here: float, slope: float, lo: float, hi: float, speed: float, side: float,
        shape: Optional[Shape] = None, before: Optional[np.ndarray] = None) -> Optional[Tuple[np.ndarray, float, float]]:
    """The offsets every ``shape.step`` metres from the front of the car, what they cost, and the speed
    to drive them at (``speed``, or less if they bend more sharply than ``shape.lat_most`` allows at it);
    or None.

    ``here`` and ``slope`` are where the line is now and how it is heading, ``lo`` and ``hi`` how
    far right and left it may go at all, ``speed`` what the car would pass at [m/s], ``side`` -1
    where traffic keeps right.  ``before`` is the curve already being driven, on the same
    spacing from here: whichever side it passes each thing on is kept to, if that still fits.
    """
    g = shape or Shape()
    if not blocks:
        return None
    # (The nearest few: what lies beyond them is fitted to when it is nearer.)
    blocks = sorted(merged(blocks, g), key=lambda b: b.a_lo)[:g.most]
    v = max(speed, 3.0)
    got, stiff = None, 1.0
    for _ in range(6):
        got = _fit(blocks, here, slope, lo, hi, v, side, g, before, stiff)
        if got is None:
            return None
        bend = np.abs(np.diff(got[0], 2)).max() / (g.step * g.step) if len(got[0]) > 2 else 0.0
        if bend > g.bend_most:
            # Tighter than the car can turn at all: only the gentlest shape might do (and slower
            # never helps: judged at a lower speed the curve comes out sharper).  Failing that,
            # given up at once: tried every way, a curve no car could drive cost a tenth of a
            # second, again and again, as the car came up on potholes it could not get round.
            if stiff >= 16.0:
                return None
            stiff = 16.0
            continue
        if v * v * bend <= g.lat_most * 1.05 or v <= 3.0 + 1e-6:
            return got[0], got[1], v
        if stiff < 16.0:
            stiff *= 4.0                     # too sharp at that speed: gentler, begun sooner
        else:
            v = max(3.0, 0.95 * math.sqrt(g.lat_most / bend))       # and if it cannot be: slower
    return got[0], got[1], v


def _way(before: Optional[np.ndarray], k: np.ndarray, b: Block, g: Shape) -> Optional[str]:
    """Which way the curve already laid passes ``b``, if it clearly does."""
    if before is None or not len(before):
        return None
    m = min(len(k), len(before))
    k = k[:m]
    if not k.any():
        return None
    d = before[:m][k]
    if (d + g.car_half <= b.b_lo + 0.05).all():
        return "r"
    if (d - g.car_half >= b.b_hi - 0.05).all():
        return "l"
    if b.low and (d - g.track_inner <= b.b_lo + 0.05).all() and (d + g.track_inner >= b.b_hi - 0.05).all():
        return "s"
    return None


def _fit(blocks: Sequence[Block], here: float, slope: float, lo: float, hi: float, v: float, side: float,
         g: Shape, before: Optional[np.ndarray], stiff: float = 1.0) -> Optional[Tuple[np.ndarray, float]]:
    h = g.step
    reach = max(b.a_hi for b in blocks) + g.car_len + max(g.tail[0], g.tail[1] * v)
    n = int(min(math.ceil(reach / h), 300)) + 1
    e = np.arange(n) * h
    base_lo = np.full(n, min(lo, here))
    base_hi = np.full(n, max(hi, here))
    base_lo[0] = here - 1e-3
    base_hi[0] = here + 1e-3
    base_lo[-3:], base_hi[-3:] = -1e-3, 1e-3                     # back on the plan by the end
    spans = []
    for b in blocks:
        k = (e >= b.a_lo - 0.5) & (e <= b.a_hi + g.car_len + 0.5)  # while the car is alongside it
        spans.append((k, *_sides(b, g.car_half)))
    # Every way round each, as long as that way leaves room at all; past a few, the nearer side.
    options = []
    for b, (k, right, left) in zip(blocks, spans):
        under = (b.b_hi + b.margin - g.track_inner, b.b_lo - b.margin + g.track_inner)
        ways = [w for w, ok in (("r", right >= lo - 1e-6), ("l", left <= hi + 1e-6),
                                ("s", b.low and under[0] <= under[1] and under[1] >= lo and under[0] <= hi)) if ok]
        if not ways:
            return None
        options.append(ways)
    a = _rows(n, h, max(v, g.v_shape), slope, g, stiff)
    kept = [_way(before, sp[0], b, g) for b, sp in zip(blocks, spans)]
    # Every combination is looked at roughly (how far from the plan its room is, and how much
    # it jumps about); only the likeliest that can be driven is fitted.
    rough = []
    for combo in itertools.product(*options):
        b_lo, b_hi = base_lo.copy(), base_hi.copy()
        for b, (k, right, left), way in zip(blocks, spans, combo):
            if way == "r":
                b_hi[k] = np.minimum(b_hi[k], right)
            elif way == "l":
                b_lo[k] = np.maximum(b_lo[k], left)
            else:
                b_lo[k] = np.maximum(b_lo[k], b.b_hi + b.margin - g.track_inner)
                b_hi[k] = np.minimum(b_hi[k], b.b_lo - b.margin + g.track_inner)
        if (b_lo > b_hi + 1e-6).any() or not _drivable(blocks, spans, combo, lo, hi, g):
            continue
        near = clip(0.0, b_lo, b_hi)
        rough.append((float(near @ near) + 4.0 * float(np.abs(np.diff(near)).sum()) ** 2
                      + g.switch * sum(1 for w, k in zip(combo, kept) if k is not None and w != k), combo))
    rough.sort(key=lambda r: r[0])
    for _, combo in rough[:g.tries]:
        b_lo, b_hi = base_lo.copy(), base_hi.copy()
        for b, (k, right, left), way in zip(blocks, spans, combo):
            if way == "r":
                b_hi[k] = np.minimum(b_hi[k], right)
            elif way == "l":
                b_lo[k] = np.maximum(b_lo[k], left)
            else:
                b_lo[k] = np.maximum(b_lo[k], b.b_hi + b.margin - g.track_inner)
                b_hi[k] = np.minimum(b_hi[k], b.b_lo - b.margin + g.track_inner)
        # No leaning the other way first: up to the first thing, only ever towards the side it is passed on.
        # (The first that asks anything of the line, that is.  A car parked across the road,
        # a few metres nearer than the one on this side, asks nothing: taken as the first, it
        # forbade moving over until the car was level with it, and the curve swung in towards
        # the kerb for a run-up and then out sharply in the couple of metres left.)
        asks = [i for i, (b, (k, right, left), way) in enumerate(zip(blocks, spans, combo))
                if (way == "r" and right < 0.0) or (way == "l" and left > 0.0) or way == "s"]
        first = min(asks, key=lambda i: blocks[i].a_lo) if asks else None
        early = e < blocks[first].a_lo - 0.5 if first is not None else np.zeros(n, dtype=bool)
        if first is not None and combo[first] == "l":
            b_lo[early] = np.maximum(b_lo[early], min(here, 0.0) - 0.02)
        elif first is not None and combo[first] == "r":
            b_hi[early] = np.minimum(b_hi[early], max(here, 0.0) + 0.02)
        b_lo[0], b_hi[0] = here - 1e-3, here + 1e-3
        if (b_lo > b_hi + 1e-6).any():
            continue
        b_hi = np.maximum(b_hi, b_lo + 1e-6)
        # The likeliest that can be driven at all is the one: good enough, and the rest are not
        # fitted to be compared with it.  (Fitting the likeliest six of every way round, each
        # time the car looked, stuttered the picture among a few potholes.)
        got = _solve(a, b_lo, b_hi, side, g)
        return got[0], got[1] + g.switch * sum(1 for w, k in zip(combo, kept) if k is not None and w != k)
    return None


def _drivable(blocks, spans, combo, lo: float, hi: float, g: Shape) -> bool:
    """Whether the car could get from passing each of ``blocks`` the way ``combo`` has it to
    passing the next, with a curve no sharper than ``g.bend_most`` (c): a quick look, which
    never turns away a curve that can be driven.

    Kept within a band W wide for a stretch L, a curve can leave it heading across at most
    min(sqrt(2cW), W/L + cL/2) (turned its hardest from one side of the band to the other);
    over a gap G after it, it then moves over at most that times G, plus cG^2/2.  Where two
    things passed on opposite sides need more than that, that way round them is no way at all,
    and is not fitted.  (Fitted, such a curve came out too sharp to drive only after a solve or
    two, each time the car looked: a car level with a few potholes it could not get round
    stuttered.)
    """
    bands = []
    for b, (k, right, left), way in zip(blocks, spans, combo):
        at = np.flatnonzero(k)
        if not at.size:
            continue
        if way == "r":
            band = (lo, right)
        elif way == "l":
            band = (left, hi)
        else:
            band = (b.b_hi + b.margin - g.track_inner, b.b_lo - b.margin + g.track_inner)
        bands.append((at[0] * g.step, at[-1] * g.step, band))
    bands.sort(key=lambda x: x[0])
    c = g.bend_most
    for (s0, e0, (lo0, hi0)), (s1, e1, (lo1, hi1)) in zip(bands, bands[1:]):
        move = max(lo1 - hi0, lo0 - hi1, 0.0)
        if move <= 0.0:
            continue
        wide, run, gap = max(hi0 - lo0, 0.0), max(e0 - s0, g.step), max(s1 - e0, 0.0)
        heading = math.sqrt(2.0 * c * wide) if math.sqrt(2.0 * wide / c) <= run else wide / run + 0.5 * c * run
        if move > heading * gap + 0.5 * c * gap * gap + 0.05:
            return False
    return True


def _rows(n: int, h: float, v: float, slope: float, g: Shape, stiff: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """The least-squares rows for nearness to the plan and comfort (``stiff`` times as much), and their targets."""
    rows, target = [], []
    eye = np.eye(n)
    rows.append(eye * (math.sqrt(h) / g.off))
    target.append(np.zeros(n))
    if n >= 3:
        second = (eye[2:] - 2.0 * eye[1:-1] + eye[:-2]) * (v * v / (h * h) * math.sqrt(h * stiff) / g.accel)
        rows.append(second)
        target.append(np.zeros(n - 2))
    if n >= 4:
        third = (eye[3:] - 3.0 * eye[2:-1] + 3.0 * eye[1:-2] - eye[:-3]) * (v ** 3 / h ** 3 * math.sqrt(h * stiff) / g.jerk)
        rows.append(third)
        target.append(np.zeros(n - 3))
    # Leaving the way the line is heading now.
    start = np.zeros((1, n))
    start[0, 0], start[0, 1] = -1.0 / h, 1.0 / h
    rows.append(start * 20.0)
    target.append(np.array([slope * 20.0]))
    return np.vstack(rows), np.concatenate(target)


def _solve(a: Tuple[np.ndarray, np.ndarray], lo: np.ndarray, hi: np.ndarray, side: float,
           g: Shape) -> Optional[Tuple[np.ndarray, float]]:
    """Fit within the bounds; every bit of the car over the middle of the road weighed as well."""
    rows, target = a
    n = len(lo)
    h0 = rows.T @ rows
    q0 = rows.T @ target
    middle = g.lane_half - g.car_half                    # the line further over than this puts the car over the middle
    w = g.step / (g.over * g.over)
    over = np.zeros(n, dtype=bool)
    d, at = None, np.zeros(n, dtype=np.int8)             # (what one round holds is where the next starts)
    for _ in range(3):
        hess = h0 + np.diag(np.where(over, w, 0.0))
        lin = q0 + np.where(over, -side * w * middle, 0.0)
        d = _box_qp(hess, lin, lo, hi, at=at)
        now = -side * d > middle + 1e-3
        if np.array_equal(now, over):
            break
        over = now
    r = rows @ d - target
    cost = float(r @ r) + float(np.sum(np.where(-side * d > middle, w * (-side * d - middle) ** 2, 0.0)))
    return d, cost


def _box_qp(hess: np.ndarray, lin: np.ndarray, lo: np.ndarray, hi: np.ndarray, band: int = 3,
            at: Optional[np.ndarray] = None) -> np.ndarray:
    """``min 1/2 d'Hd - lin'd`` with ``lo <= d <= hi``, H banded.

    There is one answer, and it follows from which offsets are held at a bound and at which:
    the rest is one banded solve.  Those held are looked for one at a time first, which is
    soon done when they are few; a long curve among many things holds dozens, and for it they
    are found all together (:func:`_held`).  Either way what is found is checked, and put
    right, by the same steps (:func:`_settle`), so the answer is the same whichever way it was
    reached.  ``at``, when given, is where to start from, and is left as what was held.
    """
    n = len(lin)
    bands = [np.diagonal(hess, k).copy() for k in range(band + 1)]
    if at is None:
        at = np.zeros(n, dtype=np.int8)
    d = _settle(bands, lin, lo, hi, at, QUICK, MANY)
    if d is None:
        at[:] = _held(bands, lin, lo, hi)
        d = _settle(bands, lin, lo, hi, at, 60)
    if d is None:
        at[:] = 0
        d = _settle(bands, lin, lo, hi, at, 4 * n, last=True)
    return d


QUICK = 10                  # rounds of holding one more offset before they are looked for all together...
MANY = 25                   # ...and not even those with this many past their bounds at the start
CLEAR = 1e-10               # how far the interior-point method's gap closes before it is clear what is held


def _times(bands: List[np.ndarray], x: np.ndarray) -> np.ndarray:
    y = bands[0] * x
    for k in range(1, len(bands)):
        y[:-k] += bands[k] * x[k:]
        y[k:] += bands[k] * x[:-k]
    return y


def _settle(bands: List[np.ndarray], lin: np.ndarray, lo: np.ndarray, hi: np.ndarray, at: np.ndarray, rounds: int,
            many: Optional[int] = None, last: bool = False) -> Optional[np.ndarray]:
    """The answer, from a first idea ``at`` of what is held (-1 at lo, +1 at hi, 0 free), which is put right.

    Solved for the offsets left free, the one furthest past a bound is held to it, or the one
    held that would most rather move back in let go, until nothing changes.  None if that
    takes more than ``rounds``, or more than ``many`` are past their bounds at once (or, if
    this is the ``last`` resort, as far as it got).
    """
    from scipy.linalg.lapack import dpbsv        # what ``solveh_banded`` calls, without its checks

    band = len(bands) - 1
    near = np.zeros((band + 2, len(lin)))                # near[m, i]: what couples i and i + m
    for m in range(1, band + 1):
        near[m, :-m] = bands[m]
    d = clip(np.zeros(len(lin)), lo, hi)
    for _ in range(rounds):
        free = at == 0
        d = np.where(free, 0.0, np.where(at < 0, lo, hi))
        f = np.flatnonzero(free)
        if f.size:
            rhs = (lin - _times(bands, d))[f]
            ab = np.zeros((band + 1, len(f)))
            ab[band] = bands[0][f]
            for k in range(1, min(band, len(f) - 1) + 1):
                # (Free offsets k apart among the free are coupled only if within the band.)
                ab[band - k, k:] = near[np.minimum(f[k:] - f[:-k], band + 1), f[:-k]]
            _, found, failed = dpbsv(ab, rhs)
            if failed:
                raise np.linalg.LinAlgError("the curve's equations have no single answer")
            d[f] = found
        below, above = free & (d < lo - 1e-9), free & (d > hi + 1e-9)
        if below.any() or above.any():
            if many is not None and np.count_nonzero(below | above) > many:
                return None
            # The furthest past its bound is held there first, then the rest looked at again.
            i = int(np.argmax(np.where(below, lo - d, np.where(above, d - hi, 0.0))))
            at[i] = -1 if below[i] else 1
            continue
        grad = _times(bands, d) - lin
        loose = ((at < 0) & (grad < -1e-9)) | ((at > 0) & (grad > 1e-9))
        if not loose.any():
            return clip(d, lo, hi)
        at[int(np.argmax(np.abs(np.where(loose, grad, 0.0))))] = 0
    return clip(d, lo, hi) if last else None


def _held(bands: List[np.ndarray], lin: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Which offsets the answer holds at a bound: an interior-point method (Mehrotra's), about a
    dozen rounds however many there are, stopped once it is clear which they are."""
    from scipy.linalg.lapack import dpbtrf, dpbtrs

    n, band = len(lin), len(bands) - 1
    ab0 = np.zeros((band + 1, n))
    for k in range(band + 1):
        ab0[band - k, k:] = bands[k]
    below = 0.5 * (hi - lo)                              # room to each bound, and how hard each pushes back
    d, above = lo + below, below.copy()
    grad = _times(bands, d) - lin
    push = max(1.0, 0.1 * float(np.abs(grad).mean()))
    up, down = np.maximum(grad, 0.0) + push, np.maximum(-grad, 0.0) + push

    def most(now: np.ndarray, way: np.ndarray) -> float:
        """How much of ``way`` can be gone with ``now`` staying above nothing."""
        fastest = float((-way / now).max())
        return 1.0 / fastest if fastest > 1.0 else 1.0

    for _ in range(30):
        gap = float(below @ up + above @ down) / (2 * n)
        if gap < CLEAR:
            break
        off = lin - _times(bands, d)
        ab = ab0.copy()
        ab[band] += up / below + down / above
        c, failed = dpbtrf(ab)
        if failed:
            break
        # Straight for the answer first, to see how far that gets; then kept off the bounds by as much as that says.
        dx, _ = dpbtrs(c, off)
        d_up, d_down = -up - up * dx / below, -down + down * dx / above
        p, q = min(most(below, dx), most(above, -dx)), min(most(up, d_up), most(down, d_down))
        after = float((below + p * dx) @ (up + q * d_up) + (above - p * dx) @ (down + q * d_down)) / (2 * n)
        aim = gap * (after / gap) ** 3
        to_up, to_down = aim - dx * d_up, aim + dx * d_down
        dx, _ = dpbtrs(c, off + to_up / below - to_down / above)
        d_up, d_down = (to_up - up * dx) / below - up, (to_down + down * dx) / above - down
        p, q = 0.995 * min(most(below, dx), most(above, -dx)), 0.995 * min(most(up, d_up), most(down, d_down))
        d, below, above = d + p * dx, below + p * dx, above - p * dx
        up, down = up + q * d_up, down + q * d_down
    return np.where(up > below * bands[0], -1, np.where(down > above * bands[0], 1, 0)).astype(np.int8)


__all__ = ["Block", "Shape", "fit"]
