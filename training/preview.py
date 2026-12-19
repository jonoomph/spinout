"""Render a frozen pair of plans from the same camera pose, on the spectator view only."""

import numpy as np

from src.sim.device import INTENTS
from .plan import METRES, TIME_INDEX

CYAN = (.02, .72, 1., 1.)
GREEN = (.36, 1., .18, 1.)
WHITE = (.90, .96, 1., 1.)
GOLD = (1., .65, .06, 1.)
RED = (1., .08, .12, 1.)


def ribbon(points, width, colour, height, *, dashed=False, lift=.08):
    """Densify in metres so long spans follow the terrain. NaNs split lines."""
    vertices = []
    distance = 0.
    for a, b in zip(points, points[1:]):
        dx, dz = b - a
        length = np.hypot(dx, dz)
        if not np.isfinite(length) or length < .01 or length > 35:
            continue
        normal = np.array([-dz, dx]) * (.5 * width / length)
        previous = None
        for point in np.linspace(a, b, 1 + int(np.ceil(length))):
            x, z = point
            y = height(x, z) + lift
            left, right = point + normal, point - normal
            pair = ((left[0], y, left[1], *colour), (right[0], y, right[1], *colour))
            if previous is not None:
                if not dashed or distance % 3 < 1.5:
                    vertices.extend((previous[0], previous[1], pair[0], pair[0], previous[1], pair[1]))
                distance += length / np.ceil(length)
            previous = pair
    return vertices


class Preview:
    modes = ("Blue model / dashed green planner", "Model only", "Model + white lane lines",
             "Model + gold road edges", "Original planner")

    def __init__(self):
        self.mode = 0
        self.clear()

    def clear(self):
        self.sample = None
        self.cached = None

    def cycle(self):
        self.mode = (self.mode + 1) % len(self.modes)
        self.cached = None
        return self.modes[self.mode]

    def update(self, frame, plan, reference):
        self.sample = frame, plan, reference
        self.cached = None

    def label(self):
        if self.sample is None:
            return "Model"
        frame = self.sample[0]
        intent = INTENTS[int(np.argmax(frame.intent))]
        if intent == "none":
            return "Model · no maneuver"
        distance = min(frame.intent_distance, 200.)
        name = intent.replace("lane_change", "change").replace("_", " ")
        return f"Model · {name} {distance:.0f} m"

    def guide(self, origin, axes, reference):
        return origin + reference[TIME_INDEX, :2] @ axes

    def boundaries(self, frame, plan):
        start = 0 if self.mode == 2 else 2
        for k in (start, start + 1):
            lateral = np.where(plan[:, 9+k] >= .5, plan[:, 5+k], np.nan)
            yield np.column_stack((METRES, lateral))

    def vertices(self, env):
        if self.mode == 4:
            return None
        if self.sample is None:
            return np.empty(0, dtype="f4")
        if self.cached is not None:
            return self.cached
        frame, plan, reference = self.sample
        origin = frame.position[[0, 2]]
        axes = frame.axes[:2, :][:, [0, 2]]

        def height(x, z):
            return env.terrain.get_height(x, z, y=frame.position[1])

        path = origin + plan[:, :2] @ axes
        # Hide points under the car, but retain the rest of a sharp turn.
        visible = np.flatnonzero(plan[:, 0] > 1.5)
        out = ribbon(path[visible[0]:], .32, CYAN, height) if visible.size else []
        if self.mode == 0:
            guide = self.guide(origin, axes, reference)
            out.extend(ribbon(guide, .13, GREEN, height, dashed=True, lift=.115))
        if self.mode in (2, 3):
            for line in self.boundaries(frame, plan):
                border = origin + line @ axes
                out.extend(ribbon(border, .09, WHITE if self.mode == 2 else GOLD, height))
        # A predicted transition to rest, independent of the planner's stop bars.
        stops = np.flatnonzero((plan[:-1, 2] > .5) & (plan[1:, 2] <= .5))
        if stops.size:
            i = stops[0] + 1
            heading = plan[i, 4]
            across = np.array([-np.sin(heading), np.cos(heading)]) @ axes
            out.extend(ribbon([path[i] - across, path[i] + across], .22, RED, height, lift=.14))
        self.cached = np.asarray(out, dtype="f4").ravel()
        return self.cached
