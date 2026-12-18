"""Future supervision in device coordinates. Planner data never enters the policy."""

import numpy as np

from src.sim.device import T_IDXS, X_IDXS

# Time follows the car through turns. Boundaries stay visible even at a stop.
TIME_INDEX = np.round(np.linspace(0, 22, 13)).astype(int)
SECONDS = T_IDXS[TIME_INDEX]
METRES = X_IDXS[1:14]
# forward, right, speed, acceleration, heading, four lateral offsets and their validity
SCALE = np.array([40, 8, 20, 3, 1, 5, 5, 10, 10, 1, 1, 1, 1], dtype=np.float32)
SHAPE = (len(SECONDS), len(SCALE))
SIZE = int(np.prod(SHAPE))


def targets(device):
    path, speed = device.future_path()
    lines, edges = device.lane_lines()
    borders = np.concatenate((lines[1:3], edges))[:, 1:14, 0].T
    xy = path[TIME_INDEX, :2]
    velocity = np.gradient(xy, SECONDS, axis=0)
    heading = np.arctan2(velocity[:, 1], velocity[:, 0])
    heading[np.linalg.norm(velocity, axis=1) < .25] = np.nan
    v = speed[TIME_INDEX]
    return np.column_stack((xy, v, np.gradient(v, SECONDS), heading, borders,
                            np.isfinite(borders))).astype(np.float32)


def track(future, speed, lateral, accel, stop, *, pedals):
    """Pure pursuit in forward/right coordinates, with optional one-second speed tracking."""
    # Take the first crossing, since a path can turn back on itself.
    lookahead = np.clip(speed * 1.05, 5., 22.)
    for a, b in zip(future, future[1:]):
        if a[0] < lookahead <= b[0] and np.isfinite([a[1], b[1]]).all():
            right = np.interp(lookahead, [a[0], b[0]], [a[1], b[1]])
            curvature = 2 * right / (lookahead**2 + right**2)
            lateral = float(np.clip(curvature * max(speed, 2.5)**2, -5., 5.))
            break
    # Near a stop the predicted path can be shorter than the lookahead.
    # Leave the direct steering request intact in that case.
    if pedals:
        target = np.interp(1., SECONDS, future[:, 2])
        if np.isfinite(target):
            accel = float(np.clip(target - speed, -5., 2.5))
            stop = bool(target < .35 and speed < .5)
    return lateral, accel, stop


# Signed route-line offset (m), heading error (rad), and curvature (1/m).
ROAD_DISTANCES = np.array([5., 15., 30.])
ROAD_SCALE = np.array([1., .1, .02, .02, .02], dtype=np.float32)


def road_state(planner, target):
    """Teacher-only geometry of the underlying route, independent of the merge path."""
    ahead = np.full(len(ROAD_DISTANCES), np.nan)
    if planner._last_projection is not None and len(planner.s):
        stations = planner._last_projection[0] + ROAD_DISTANCES
        ahead = planner._curvatures_at(stations)
        ahead[stations > planner.s[-1]] = np.nan
    return np.array([target.road_lateral_error, target.road_heading_error, *ahead], dtype="f")
