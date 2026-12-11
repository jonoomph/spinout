"""Let openpilot's driving model watch or drive the car, and score it.

    python -m tools.openpilot_drive --world country --mode shadow --seconds 60
    python -m tools.openpilot_drive --world town --mode full --out debug/op_town

``--mode`` is how much openpilot does: ``shadow`` (the built-in driver drives,
openpilot only watches), ``steer`` (openpilot steers, built-in pedals) or
``full`` (openpilot steers and works the pedals).

Writes to OUT:

    log.npz          one row per model frame: what openpilot saw and asked
                     for, what the simulator knows to be true, and the car
    view_000123.png  every so often, the two pictures as the model saw them
                     with its lane lines (green), road edges (red) and path
                     (blue) drawn over the simulator's own (white / yellow)
    summary.json     the scores printed at the end

No window is opened.  Needs the openpilot checkout (see
``src/openpilot_bridge/model.py``).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

LOST_METRES = 6.0          # this far from the driving line counts as off the road
# The model's two views, as openpilot defines them (common/transformations/model.py).
VIEWS = {"road_view": (910.0, 256.0, 47.6), "wide_view": (455.0, 256.0, 151.8)}


def _project(points: np.ndarray, view: tuple) -> np.ndarray:
    """Device-frame points (x forward, y right, z down) as pixels of a model view."""
    focal, cx, cy = view
    x = np.where(points[:, 0] > 0.5, points[:, 0], np.nan)
    return np.column_stack([focal * points[:, 1] / x + cx, focal * points[:, 2] / x + cy])


def _overlay(out: dict, frame, x_idxs: np.ndarray, mount_height: float):
    """The model's two views, stacked, with its lines and the true ones drawn on."""
    from PIL import Image, ImageDraw

    zoom = 2
    panels = []
    for name, view in VIEWS.items():
        image = Image.fromarray(out[name]).resize((512 * zoom, 256 * zoom), Image.NEAREST)
        draw = ImageDraw.Draw(image)

        def line(points, colour, width=2):
            pixels = _project(np.asarray(points, dtype=float), view) * zoom
            for a, b in zip(pixels[:-1], pixels[1:]):
                if np.isfinite(a).all() and np.isfinite(b).all() and max(abs(a).max(), abs(b).max()) < 4000:
                    draw.line([tuple(a), tuple(b)], fill=colour, width=width)

        def with_x(yz):
            return np.column_stack([x_idxs, yz])

        down = np.array([0.0, 0.0, mount_height])
        for k in range(4):
            line(with_x(frame.lane_lines[k]), (255, 255, 255), 1)
        for k in range(2):
            line(with_x(frame.road_edges[k]), (255, 255, 255), 1)
        line(frame.path + down, (255, 220, 0), 1)
        for k in range(4):
            if out["lane_line_probs"][k] > 0.3:
                line(with_x(out["lane_lines"][k]), (0, 255, 0))
        for k in range(2):
            line(with_x(out["road_edges"][k]), (255, 0, 0))
        line(out["position"] + down, (0, 120, 255), 3)
        panels.append(image)
    sheet = Image.new("RGB", (512 * zoom, 512 * zoom))
    sheet.paste(panels[0], (0, 0))
    sheet.paste(panels[1], (0, 256 * zoom))
    return sheet


def drive(world: str, seed: int, seconds: float, mode: str, out: Path, *, weather: str | None = "dry",
          turn_desires: bool = False, cruise_mph: float | None = None, picture_every: float = 2.0,
          road_scale: float | None = None, wide_scale: float | None = None, hour: float | None = 13.0) -> dict:
    os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame

    from src.openpilot_bridge import OpenpilotController
    from src.sim.device import T_IDXS, X_IDXS
    from src.sim.environment import Environment

    pygame.init()
    pygame.display.set_mode((320, 200), pygame.OPENGL | pygame.DOUBLEBUF)
    cfg = {"seed": seed, "world": world, "dt": 0.01, "substeps": 3, "realtime": False}
    if weather:
        cfg["weather"] = weather
    if hour is not None:
        cfg["sun_time_hours"] = hour
    env = Environment(cfg, mode="eval")
    env.reset(seed=seed)
    env.init_renderer()
    controller = OpenpilotController(mode=mode, turn_desires=turn_desires, views=True, labels=True, road_scale=road_scale,
                                     wide_scale=wide_scale,
                                     cruise_speed=None if cruise_mph is None else cruise_mph * 0.44704)
    env.attach_controller(controller)
    controller.enable()
    route = env.world.route

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    lost = False
    next_picture = 0.0
    seen = None
    try:
        while env.time < seconds:
            env.step(None, [])
            if controller.last is seen or not controller.last:
                continue
            seen = model = controller.last
            frame = controller.last_frame
            telemetry = env._telemetry
            command = env._controller_last_command
            projection = env._planner._last_projection
            station = float(projection[0]) if projection is not None else np.nan
            rows.append({
                "time": env.time, "station": station, "speed": telemetry.state.v_ego,
                "plan_speed": telemetry.target.speed, "long_accel": telemetry.state.long_accel,
                "lateral_error": telemetry.target.road_lateral_error,
                "true_curvature": telemetry.target.curvature,          # left positive
                "stop_distance": min(telemetry.target.stop_distance, 1e6),
                "stop_kind": telemetry.target.stop_kind, "signal_state": telemetry.target.signal_state,
                "steer": command.steer, "throttle": command.throttle, "brake": command.brake,
                "op_curvature": -model["curvature"],                   # as left positive
                "op_accel": model["accel"], "op_should_stop": model["should_stop"],
                "op_desire": controller.last_desire, "op_engaged_prob": model["engaged_prob"],
                "op_path": model["position"], "op_path_std": model["position_std"],
                "op_speed": model["velocity"][:, 0],
                "op_lane_lines": model["lane_lines"], "op_lane_line_probs": model["lane_line_probs"],
                "op_road_edges": model["road_edges"], "op_road_edge_stds": model["road_edge_stds"],
                "true_path": frame.path, "true_path_speed": frame.path_speed,
                "true_lane_lines": frame.lane_lines, "true_road_edges": frame.road_edges,
                "model_seconds": model["model_seconds"],
            })
            if picture_every > 0 and env.time >= next_picture:
                next_picture = env.time + picture_every
                _overlay(model, frame, X_IDXS, controller.device.config.mount_height).save(
                    out / f"view_{len(rows) - 1:06d}.png")
            if abs(telemetry.target.road_lateral_error) > LOST_METRES:
                lost = True
                break
            if station > route.length - 15.0:
                break
    finally:
        controller.openpilot.close()

    log = {key: np.array([row[key] for row in rows]) for key in rows[0]}
    np.savez_compressed(out / "log.npz", **log)
    stops = [{"kind": stop["kind"], "s": float(stop["s"])} for stop in route.stops]
    maneuvers = [{"kind": m["kind"], "s": float(m["s"])} for m in route.maneuvers]
    summary = {"world": world, "seed": seed, "mode": mode, "turn_desires": turn_desires, "lost": lost,
               "hour": hour, "nudges": controller.nudges,
               "route_metres": route.length, **score(log, stops, maneuvers, T_IDXS, X_IDXS)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def score(log: dict, stops: list, maneuvers: list, t_idxs: np.ndarray, x_idxs: np.ndarray) -> dict:
    """Scores for a drive: how well openpilot saw the road, and how the car drove."""
    def mean_abs(a, b, keep):
        error = np.abs(a - b)[keep & np.isfinite(a) & np.isfinite(b)]
        return float(error.mean()) if error.size else None

    moving = log["speed"] > 2.0
    near = x_idxs <= 50.0
    grid = moving[:, None] & near[None, :]
    result: dict = {
        "seconds": float(log["time"][-1]),
        "metres_driven": float(np.nanmax(log["station"]) - np.nanmin(log["station"])),
        "model_ms": float(np.mean(log["model_seconds"]) * 1000.0),
        "mean_speed_mph": float(np.mean(log["speed"]) / 0.44704),
        "max_speed_mph": float(np.max(log["speed"]) / 0.44704),
        # Seeing: sideways error of each line over the first 50 m, in metres.
        "lane_line_prob": [float(p) for p in log["op_lane_line_probs"][moving].mean(axis=0)] if moving.any() else None,
        "left_line_error_m": mean_abs(log["op_lane_lines"][:, 1, :, 0], log["true_lane_lines"][:, 1, :, 0], grid),
        "right_line_error_m": mean_abs(log["op_lane_lines"][:, 2, :, 0], log["true_lane_lines"][:, 2, :, 0], grid),
        "left_edge_error_m": mean_abs(log["op_road_edges"][:, 0, :, 0], log["true_road_edges"][:, 0, :, 0], grid),
        "right_edge_error_m": mean_abs(log["op_road_edges"][:, 1, :, 0], log["true_road_edges"][:, 1, :, 0], grid),
        # Planning: where it would go against where the route goes.
        "path_error_2s_m": mean_abs(log["op_path"][:, 14, 1], log["true_path"][:, 14, 1], moving),
        "path_error_4s_m": mean_abs(log["op_path"][:, 20, 1], log["true_path"][:, 20, 1], moving),
        "plan_speed_error_4s_mph": mean_abs(log["op_speed"][:, 20], log["true_path_speed"][:, 20], moving),
        "curvature_correlation": float(np.corrcoef(log["op_curvature"][moving], log["true_curvature"][moving])[0, 1])
        if moving.sum() > 10 else None,
        # Driving: distance of the car from the middle of its lane.
        "lane_offset_mean_m": float(np.mean(np.abs(log["lateral_error"]))),
        "lane_offset_p95_m": float(np.percentile(np.abs(log["lateral_error"]), 95)),
        "lane_offset_max_m": float(np.max(np.abs(log["lateral_error"]))),
        "max_braking": float(-np.min(log["long_accel"][log["time"] > 2.0], initial=0.0)),
    }
    # Stops: the slowest the car went in the 25 m before each stop line.
    reached = np.nanmax(log["station"])
    result["stops"] = []
    for stop in stops:
        if stop["s"] > reached:
            continue
        before = (log["station"] > stop["s"] - 25.0) & (log["station"] < stop["s"] + 2.0)
        if before.any():
            slowest = float(log["speed"][before].min())
            where = float(log["station"][before][np.argmin(log["speed"][before])] - stop["s"])
            item = {"kind": stop["kind"], "s": stop["s"], "slowest_mph": slowest / 0.44704,
                    "at_metres_from_line": where, "stopped": slowest < 0.3}
            if stop["kind"] == "signal":
                # The light's colour as the car reached the line.
                approach = before & (log["stop_kind"] == "signal")
                item["light_at_line"] = str(log["signal_state"][approach][-1]) if approach.any() else ""
            result["stops"].append(item)
    # Turns: the worst the car strayed from the line through each junction.
    result["turns"] = []
    for m in maneuvers:
        if m["kind"] not in ("left", "right") or m["s"] > reached:
            continue
        through = (log["station"] > m["s"] - 5.0) & (log["station"] < m["s"] + 30.0)
        if through.any():
            result["turns"].append({"kind": m["kind"], "s": m["s"],
                                    "max_offset_m": float(np.abs(log["lateral_error"][through]).max())})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--world", default="country", help="crossroad, interchange, town or country")
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--mode", default="shadow", choices=("shadow", "steer", "full"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--weather", default="dry")
    parser.add_argument("--turn-desires", action="store_true", help="tell openpilot about the route's turns")
    parser.add_argument("--cruise-mph", type=float, default=None, help="top speed openpilot may choose (full mode)")
    parser.add_argument("--picture-every", type=float, default=2.0, help="seconds between saved views (0: none)")
    parser.add_argument("--hour", type=float, default=13.0, help="time of day (24 h clock)")
    parser.add_argument("--road-scale", type=float, default=None,
                        help="use the device's road camera at this share of full size")
    parser.add_argument("--wide-scale", type=float, default=None)
    args = parser.parse_args()
    out = args.out or Path(f"debug/openpilot/{args.world}_{args.seed}_{args.mode}")
    summary = drive(args.world, args.seed, args.seconds, args.mode, out, weather=args.weather,
                    turn_desires=args.turn_desires, cruise_mph=args.cruise_mph, picture_every=args.picture_every,
                    road_scale=args.road_scale, wide_scale=args.wide_scale, hour=args.hour)
    print(json.dumps(summary, indent=1))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
