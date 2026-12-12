# car.py
import math
import numpy as np
from .colors import (
    CAR_BODY_COLOR,
    WHEEL_DEFAULT_COLOR,
    WIND_COLOR,
    AMBIENT_WIND_COLOR,
)
from .constants import AIR_DENSITY
from .carmodel import car_model, wire_vertices
from .physics import _cross3


def _wheel_points(offset_pos, axle_dir, v1, v2, angle, radius, num):
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    t = np.linspace(0, 2 * math.pi, num, endpoint=False)
    local = np.outer(np.cos(t), v1) + np.outer(np.sin(t), v2)
    ax, ay, az = axle_dir.tolist()
    lx, ly, lz = local[:, 0], local[:, 1], local[:, 2]
    turned = np.stack([ay * lz - az * ly, az * lx - ax * lz, ax * ly - ay * lx], axis=1)  # axle x local
    rot = (
        local * cos_a
        - turned * sin_a
        + np.outer(np.dot(local, axle_dir), axle_dir) * (1 - cos_a)
    )
    return offset_pos + rot * radius


def collect_car_vertices(car, car_up, car_dir, dt, wheel_spin_accum, wire=True, sensors=()):
    """Line segments for the car: ``(main, shocks)`` as flat x y z r g b a lists.

    With ``wire`` the body, tyres and shocks are drawn as lines; without it
    only the wind arrows are (the solid car is drawn from ``carmodel``).
    Either way the wheels' spin in ``wheel_spin_accum`` moves on by ``dt``.
    """
    main_vertices = []  # Car body, tires, wind lines
    shock_vertices = []  # Shocks for thicker rendering

    # Car body using dimensions from car, offset by body_offset
    half_length = car.dimensions["length"] / 2
    half_width = car.dimensions["width"] / 2
    half_height = car.dimensions["height"] / 2
    corners_rel = [
        np.array([half_width, half_height + car.body_offset, half_length]),
        np.array([half_width, half_height + car.body_offset, -half_length]),
        np.array([half_width, -half_height + car.body_offset, half_length]),
        np.array([half_width, -half_height + car.body_offset, -half_length]),
        np.array([-half_width, half_height + car.body_offset, half_length]),
        np.array([-half_width, half_height + car.body_offset, -half_length]),
        np.array([-half_width, -half_height + car.body_offset, half_length]),
        np.array([-half_width, -half_height + car.body_offset, -half_length]),
    ]
    if wire:
        main_vertices.extend(wire_vertices(car, car_model(car, sensors), CAR_BODY_COLOR).ravel().tolist())

    # Wheels
    for idx, wheel in enumerate(car.wheels):
        rel = wheel.rel_pos + np.array([0.0, wheel.compression, 0.0])
        hub_pos = car.body.pos + car.body.rot.rotate(rel)
        # Suspension compression is computed during physics update and stored on
        # each wheel. Use that value for consistent visualization.
        compression = wheel.compression
        compression_ratio = max(0.0, min(1.0, compression / wheel.suspension_travel))
        suspension_length = max(0.05, wheel.suspension_travel - compression)
        # Color shocks from green (fully extended) to red (fully compressed)
        # to visualize suspension travel clearly.
        susp_color = [compression_ratio, 1 - compression_ratio, 0.0, 1.0]
        if wheel.is_grounded:
            slip = max(0.0, min(1.0, wheel.slip_ratio))
            base = WHEEL_DEFAULT_COLOR
            tire_color = [
                base[0] + (1.0 - base[0]) * slip,
                base[1] * (1.0 - slip),
                base[2] * (1.0 - slip),
                1.0,
            ]
        else:
            tire_color = list(WHEEL_DEFAULT_COLOR)

        if not wire:
            wheel_spin_accum[idx] -= wheel.ang_vel * dt
            continue

        local_steer = wheel.steer_angle
        local_axle = np.array([math.cos(local_steer), 0, -math.sin(local_steer)])
        axle_dir = car.body.rot.rotate(local_axle)
        axle_dir_norm = np.linalg.norm(axle_dir)
        axle_dir = axle_dir / axle_dir_norm if axle_dir_norm > 0 else axle_dir
        arbitrary = np.array([0, 1, 0]) if abs(axle_dir[1]) < 0.9 else np.array([1, 0, 0])
        v1 = _cross3(axle_dir, arbitrary)
        v1_norm = np.linalg.norm(v1)
        v1 = v1 / v1_norm if v1_norm > 0 else v1
        v2 = _cross3(axle_dir, v1)
        v2_norm = np.linalg.norm(v2)
        v2 = v2 / v2_norm if v2_norm > 0 else v2
        tire_width = car.tire_width
        offsets = [-tire_width / 2, tire_width / 2]
        num_points = 16
        spin_angle = wheel_spin_accum[idx]
        points_lists = [
            _wheel_points(
                hub_pos + axle_dir * off,
                axle_dir,
                v1,
                v2,
                spin_angle,
                wheel.radius,
                num_points,
            )
            for off in offsets
        ]
        # Each rim as segments from one point to the next, then the treads across.
        across = slice(0, num_points, num_points // 8)
        ends = [np.stack([points, np.roll(points, -1, axis=0)], axis=1).reshape(-1, 3) for points in points_lists]
        ends.append(np.stack([points_lists[0][across], points_lists[1][across]], axis=1).reshape(-1, 3))
        ends = np.concatenate(ends)
        rows = np.empty((len(ends), 7))
        rows[:, :3] = ends
        rows[:, 3:] = tire_color
        main_vertices.extend(rows.ravel().tolist())
        # Flip sign so visual spin matches forward travel direction
        wheel_spin_accum[idx] = spin_angle - wheel.ang_vel * dt

        shock_start = hub_pos + car_up * wheel.radius
        shock_end = shock_start + car_up * suspension_length
        shock_vertices.extend(list(shock_start) + susp_color)
        shock_vertices.extend(list(shock_end) + susp_color)

    show_wind_vectors = bool(getattr(car, "show_wind_vectors", False))
    wind_vec = car.wind_velocity
    wind_mag = float(np.linalg.norm(wind_vec))

    if show_wind_vectors:
        # Wind resistance lines follow the relative airflow acting on the car body.
        rel_air = car.body.vel - wind_vec
        rel_speed = np.linalg.norm(rel_air)
        if rel_speed > 5.0:
            drag_mag = (
                0.5
                * AIR_DENSITY
                * car.drag_coeff
                * car.frontal_area
                * rel_speed**2
            )
            drag_dir = rel_air / rel_speed
            line_length = min(drag_mag / 100, 5)
            rear_top_left = car.body.pos + car.body.rot.rotate(
                np.array([half_width, half_height + car.body_offset, -half_length])
            )
            rear_top_right = car.body.pos + car.body.rot.rotate(
                np.array([-half_width, half_height + car.body_offset, -half_length])
            )
            wind_color = list(WIND_COLOR)
            for start_pos in [rear_top_left, rear_top_right]:
                end_pos = start_pos - drag_dir * line_length
                main_vertices.extend(list(start_pos) + wind_color)
                main_vertices.extend(list(end_pos) + wind_color)

        # Ambient wind indicator arrows rendered along the top edges for quick cues.
        if wind_mag > 0.05:
            wind_dir = wind_vec / wind_mag
            indicator_length = min(0.6 + wind_mag * 0.45, 3.2)
            ambient_color = list(AMBIENT_WIND_COLOR)
            top_edges = ((0, 1), (1, 5), (5, 4), (4, 0))
            world_corners = [car.body.pos + car.body.rot.rotate(c) for c in corners_rel]
            for a, b in top_edges:
                start_pos = 0.5 * (world_corners[a] + world_corners[b])
                end_pos = start_pos + wind_dir * indicator_length
                main_vertices.extend(list(start_pos) + ambient_color)
                main_vertices.extend(list(end_pos) + ambient_color)

    return main_vertices, shock_vertices
