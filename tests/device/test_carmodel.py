"""The cars' bodies and where their sensors sit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.sim.car import collect_car_vertices
from src.sim.carmodel import body_vertices, car_model, mount_height, mount_pose, wheel_vertices, wire_vertices
from src.sim.device import Device, DeviceConfig
from src.sim.environment import Environment
from src.sim.physics import Car

CARS = json.loads((Path(__file__).resolve().parents[2] / "data" / "cars.json").read_text())


class _Flat:
    width = height = 100.0

    def get_height(self, x, z):
        return 0.0


@pytest.fixture(params=range(len(CARS)), ids=[c["model"] for c in CARS])
def car(request):
    return Car(_Flat(), CARS[request.param])


def test_each_category_gets_its_own_shape():
    shapes = {c["category"]: car_model(Car(_Flat(), c)).style.name for c in CARS}
    assert shapes["economy"] == "sedan" and shapes["truck"] == "pickup"
    assert shapes["sports_car"] == "coupe" and shapes["full_size_SUV"] == "suv"


def test_body_is_the_size_of_the_car(car):
    model = car_model(car)
    points = model.triangles[:, :3]
    dims = car.dimensions
    assert model.nose_z - model.tail_z == pytest.approx(dims["length"])
    # Mirrors stand a little proud of the body's width.
    assert dims["width"] <= 2.0 * np.abs(points[:, 0]).max() < dims["width"] + 0.3
    assert points[:, 1].max() + car.cg_height_m == pytest.approx(dims["height"], abs=0.06)
    assert points[:, 1].min() + car.cg_height_m == pytest.approx(car.ground_clearance, abs=0.01)
    # Both axles are under the body, with some of it beyond each.
    for wheel in car.wheels:
        assert model.tail_z + 0.4 < wheel.rel_pos[2] < model.nose_z - 0.4
    # Normals are unit length, and the two sides mirror each other.
    assert np.allclose(np.linalg.norm(model.triangles[:, 3:6], axis=1), 1.0, atol=1e-4)
    assert abs(points[:, 0].mean()) < 0.01


def test_wheels_sit_in_their_arches(car):
    """No part of the body is inside the space a tyre turns in."""
    model = car_model(car)
    points = model.triangles[:, :3]
    for wheel in car.wheels:
        hub = wheel.rel_pos
        beside = np.abs(np.abs(points[:, 0]) - abs(hub[0])) < 0.5 * car.tire_width
        reach = np.hypot(points[:, 1] - hub[1], points[:, 2] - hub[2])
        assert not (beside & (reach < wheel.radius + 0.02)).any()


def test_sensor_mounts_are_where_they_belong(car):
    model = car_model(car)
    camera, radar, lidar = (model.mounts[name] for name in ("camera", "radar", "lidar"))
    roof = car.dimensions["height"] - car.cg_height_m
    assert camera[0] == radar[0] == lidar[0] == 0.0                # all on the centre line
    # Camera: just under the front of the roof, behind the windscreen.
    assert roof - 0.25 < camera[1] < roof
    assert lidar[2] < camera[2] < radar[2]
    # Radar: at the nose, at hood height.
    assert model.nose_z - 0.15 < radar[2] <= model.nose_z
    assert 0.45 * car.dimensions["height"] < radar[1] + car.cg_height_m < 0.75 * car.dimensions["height"]
    # Lidar: clear above the roof.
    assert roof < lidar[1] < roof + 0.25
    above = model.triangles[np.hypot(model.triangles[:, 0], model.triangles[:, 2] - lidar[2]) < 1.0, 1]
    assert lidar[1] > above.max()
    assert mount_height(car, "camera") == pytest.approx(camera[1] + car.cg_height_m)


def test_fitted_sensors_are_drawn_and_kept_apart(car):
    bare, fitted = car_model(car), car_model(car, ("radar", "lidar"))
    assert len(fitted.triangles) > len(bare.triangles)
    assert car_model(car) is bare and car_model(car, ["lidar", "radar"]) is fitted
    assert all(np.allclose(bare.mounts[k], fitted.mounts[k]) for k in bare.mounts)


def test_body_and_wheels_follow_the_car(car):
    model = car_model(car)
    car.body.pos = np.array([10.0, 2.0, -5.0])
    car.body.rot.from_axis_angle(np.array([0.0, 1.0, 0.0]), np.pi / 2)      # facing +x
    body = body_vertices(car, model)
    assert body.shape == model.triangles.shape and body.dtype == np.float32
    # The nose, straight ahead in the car's frame, is now towards +x.
    assert body[:, 0].max() == pytest.approx(10.0 + model.nose_z, abs=0.01)
    assert np.allclose(np.linalg.norm(body[:, 3:6], axis=1), 1.0, atol=1e-4)
    position, forward, right, up = mount_pose(car, "radar")
    assert np.allclose(forward, [1.0, 0.0, 0.0], atol=1e-9) and np.allclose(up, [0.0, 1.0, 0.0], atol=1e-9)
    assert np.allclose(position, [10.0 + model.mounts["radar"][2], 2.0 + model.mounts["radar"][1], -5.0], atol=1e-9)
    wheels = wheel_vertices(car, model, [0.0] * 4)
    assert len(wheels) == 4 * len(model.wheel)
    for k, wheel in enumerate(car.wheels):
        mine = wheels[k * len(model.wheel):(k + 1) * len(model.wheel), :3]
        hub = car.body.pos + car.body.rot.rotate(wheel.rel_pos + np.array([0.0, wheel.compression, 0.0]))
        assert np.linalg.norm(mine - hub, axis=1).max() == pytest.approx(
            np.hypot(wheel.radius, 0.5 * car.tire_width), abs=0.01)
    wire = wire_vertices(car, model)
    assert wire.shape[1] == 7 and len(wire) % 2 == 0


def test_car_lines_draw_the_body_or_only_advance_the_wheels(car):
    up, ahead = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
    for wheel in car.wheels:
        wheel.ang_vel = 10.0
    spin = [0.0] * 4
    main, shocks = collect_car_vertices(car, up, ahead, 0.1, spin)
    assert len(main) > 7 * len(car_model(car).edges) and len(shocks) == 4 * 2 * 7
    assert spin == pytest.approx([-1.0] * 4)
    main, shocks = collect_car_vertices(car, up, ahead, 0.1, spin, wire=False)
    assert main == [] and shocks == []
    assert spin == pytest.approx([-2.0] * 4)


def test_device_sits_at_the_top_of_the_windscreen():
    env = Environment({"seed": 4, "flat": True, "dt": 0.01, "substeps": 3}, mode="train")
    env.reset(seed=4)
    device = Device(env)
    camera = car_model(env.car).mounts["camera"]
    position, forward, right, up = device.pose()
    assert np.allclose(position, env.car.body.pos + up * camera[1] + forward * camera[2])
    assert 1.2 < device.mount_height < 1.45                       # a Corolla
    # A mount given by hand still wins.
    fixed = Device(env, DeviceConfig(mount_height=1.22, mount_forward=0.0))
    assert fixed.mount_height == pytest.approx(1.22)
    assert np.allclose(fixed.pose()[0], env.car.body.pos + up * (1.22 - env.car.cg_height_m))


def test_compact_model_draws_the_same_body_and_lamps(car):
    from src.sim.carmodel import GLASS, render_model, signal_lamps

    full = car_model(car)
    draw = render_model(car)
    assert draw is render_model(car)
    assert draw.triangles.nbytes + draw.indices.nbytes < full.triangles.nbytes
    indices = draw.indices[:len(full.triangles)]
    np.testing.assert_array_equal(draw.triangles[indices], full.triangles)
    for side, mask in signal_lamps(full).items():
        np.testing.assert_array_equal(signal_lamps(draw)[side][indices], mask)
    outside = ~np.all(np.isclose(full.triangles[:, 6:10], GLASS), axis=1)
    np.testing.assert_array_equal(draw.inside_indices[:outside.sum()], indices[outside])
