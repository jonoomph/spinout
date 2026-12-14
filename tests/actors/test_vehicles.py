"""Traffic vehicles: random specifications and the meshes built from them."""

from __future__ import annotations

import numpy as np
import pytest

from src.sim.actors import (
    CAR_KINDS, VEHICLE_MIX, Part, assembled, build_vehicle, pedal_pose, random_vehicle_spec, trailer_offset,
    wheel_pose,
)
from src.sim.actors.preview import render
from src.sim.actors.vehicles import VEHICLE_KINDS, pedal_positions

MOTOR_KINDS = tuple(k for k in VEHICLE_KINDS if k != "bicycle")


@pytest.mark.parametrize("kind", VEHICLE_KINDS)
def test_a_seed_always_gives_the_same_vehicle(kind):
    assert random_vehicle_spec(5, kind) == random_vehicle_spec(5, kind)
    assert random_vehicle_spec(5, kind) != random_vehicle_spec(6, kind)


@pytest.mark.parametrize("kind", VEHICLE_KINDS)
@pytest.mark.parametrize("seed", range(4))
def test_mesh_is_sound_and_the_size_of_its_spec(kind, seed):
    spec = random_vehicle_spec(seed, kind)
    model = build_vehicle(spec)
    tris = model.triangles
    assert tris.shape[1] == 10 and len(tris) % 3 == 0 and np.isfinite(tris).all()
    assert len(model.parts) == len(model.bones) == len(tris)
    assert model.bones.max() < len(model.bone_names)
    assert np.allclose(np.linalg.norm(tris[:, 3:6], axis=1), 1.0, atol=1e-3)
    width, height, length = model.size
    assert length == pytest.approx(spec.length, abs=0.45)
    assert width <= spec.width + 0.55
    if kind in CAR_KINDS:
        assert spec.width <= width
        assert spec.height - 0.05 <= height <= spec.height + 0.75        # racks and boxes ride on the roof
    # It stands on its wheels: nothing under the road, every tyre down to it.
    assert tris[:, 1].min() > -0.01
    for wheel in model.wheels:
        assert tris[model.bones == wheel.bone, 1].min() == pytest.approx(0.0, abs=0.01)
    assert model.triangle_count < 4000


@pytest.mark.parametrize("kind", MOTOR_KINDS)
def test_lights_are_at_the_right_ends(kind):
    model = build_vehicle(random_vehicle_spec(1, kind))
    heads = [lamp for lamp in model.lamps if lamp.kind == "head"]
    tails = [lamp for lamp in model.lamps if lamp.kind == "tail"]
    assert heads and tails
    assert all(lamp.position[2] > 0.0 for lamp in heads) and all(lamp.position[2] < 0.0 for lamp in tails)
    if kind != "motorcycle":
        assert len(heads) == len(tails) == 2
        assert heads[0].position[0] == pytest.approx(-heads[1].position[0], abs=0.02)
    # Headlights face forward and tail lights back.
    for part, facing in ((Part.HEADLIGHT, 1.0), (Part.TAILLIGHT, -1.0)):
        normals = model.triangles[model.parts == int(part), 5]
        assert (normals * facing > 0.0).mean() > 0.6


def test_one_kind_comes_in_many_sizes_and_colours():
    specs = [random_vehicle_spec(seed, "sedan") for seed in range(200)]
    lengths = np.array([s.length for s in specs])
    assert lengths.max() - lengths.min() > 0.5
    assert len({s.paint_name for s in specs}) >= 8
    assert len({s.opts["style"].tail for s in specs}) == 3
    assert len({s.paint for s in specs}) > 0.95 * len(specs)        # hardly two the same shade
    assert any(s.accessories for s in specs) and any(s.lights_out for s in specs)
    masses = np.array([s.mass_kg for s in specs])
    assert 1100.0 < masses.min() and masses.max() < 2600.0


def test_the_mix_has_every_kind_in_its_share():
    kinds = [random_vehicle_spec(seed).kind for seed in range(3000)]
    assert set(kinds) == set(VEHICLE_MIX)
    assert 0.17 < kinds.count("sedan") / len(kinds) < 0.27
    assert 0.02 < kinds.count("semi") / len(kinds) < 0.06


def test_trucks_come_in_many_sizes():
    boxes = [random_vehicle_spec(seed, "box_truck") for seed in range(120)]
    assert min(s.length for s in boxes) < 6.5 and max(s.length for s in boxes) > 10.0
    assert {s.opts["cab"] for s in boxes} == {"conventional", "cabover"}
    semis = [random_vehicle_spec(seed, "semi") for seed in range(200)]
    assert {s.trailer.opts["type"] for s in semis if s.trailer} == {"dry_van", "reefer", "flatbed", "tanker"}
    assert any(s.trailer is None for s in semis)
    assert 17.0 < max(s.overall_length for s in semis) < 24.5


@pytest.mark.parametrize("seed", range(6))
def test_a_trailer_stays_on_its_hitch(seed):
    spec = random_vehicle_spec(seed, "semi")
    if spec.trailer is None:
        pytest.skip("a tractor on its own")
    model = build_vehicle(spec)
    for angle in (0.0, 0.4, -0.7):
        position, yaw = trailer_offset(model, angle)
        c, s = np.cos(yaw), np.sin(yaw)
        kingpin = model.trailer.anchors["kingpin"]
        placed_pin = position + np.array([c * kingpin[0] + s * kingpin[2], kingpin[1], -s * kingpin[0] + c * kingpin[2]])
        assert np.allclose(placed_pin, model.anchors["hitch"], atol=1e-6)
    tris = assembled(model)
    assert tris[:, 2].max() - tris[:, 2].min() == pytest.approx(spec.overall_length, abs=0.4)
    # Straight, the trailer's nose clears the back of the cab.
    cab = model.triangles[(model.parts == int(Part.PAINT)) & (model.triangles[:, 1] > 2.0), 2].min()
    box = model.trailer.triangles[model.trailer.triangles[:, 1] > 1.4, 2].max() + trailer_offset(model)[0][2]
    assert box < cab + 0.05


def test_turning_the_wheels_moves_only_the_wheels():
    model = build_vehicle(random_vehicle_spec(2, "pickup"))
    posed = model.posed(wheel_pose(model, spin=1.0, steer=0.3))
    body = model.bones == 0
    assert np.array_equal(posed[body], model.triangles[body])
    for wheel in model.wheels:
        mine = model.bones == wheel.bone
        assert not np.allclose(posed[mine, :3], model.triangles[mine, :3])
        reach = np.linalg.norm(posed[mine, :3] - np.asarray(wheel.hub), axis=1)
        assert reach.max() == pytest.approx(np.hypot(wheel.radius, 0.5 * model.spec.tyre_width), abs=0.02)
    assert [w.steers for w in model.wheels] == [True, True, False, False]


def test_repainting_changes_only_the_paint():
    model = build_vehicle(random_vehicle_spec(3, "suv"))
    painted = model.recoloured(Part.PAINT, (0.1, 0.9, 0.2))
    paint = model.parts == int(Part.PAINT)
    assert paint.mean() > 0.3
    assert np.allclose(painted[paint, 6:9], (0.1, 0.9, 0.2))
    assert np.array_equal(painted[~paint], model.triangles[~paint])


def test_pedals_go_round_and_stay_level():
    model = build_vehicle(random_vehicle_spec(4, "bicycle"))
    bb, crank = model.anchors["bb"], model.rig["crank"]
    for angle in np.linspace(0.0, 2.0 * np.pi, 9):
        matrices = pedal_pose(model, angle)
        for name, point in pedal_positions(model, angle).items():
            bone = model.bone_names.index(name.replace("foot", "pedal"))
            assert np.allclose(matrices[bone][:3, :3], np.eye(3))
            assert np.hypot(point[1] - bb[1], point[2] - bb[2]) == pytest.approx(crank)
            assert point[1] > 0.04                                     # clear of the ground
            pedal = model.posed(matrices)[model.bones == bone, :3]
            assert np.allclose(pedal.mean(axis=0), point, atol=0.01)


def test_pictures_can_be_drawn_without_a_graphics_card():
    image = render(build_vehicle(random_vehicle_spec(0, "hatchback")).triangles, size=(120, 80))
    pixels = np.asarray(image)
    assert pixels.shape == (80, 120, 3)
    assert (np.abs(pixels.astype(int) - pixels[0, 0]).sum(axis=2) > 30).mean() > 0.15


def test_the_players_car_gets_a_colour_by_the_drive_and_is_drawn_painted():
    import numpy as np

    from src.sim.carmodel import _paint, random_paint
    from src.sim.environment import Environment
    from src.sim.paint import gloss

    # The same for a seed, different from drive to drive, and of every kind: greys and colours.
    assert random_paint(12) == random_paint(12)
    many = np.array([random_paint(seed) for seed in range(400)])
    assert ((many >= 0.0) & (many <= 1.0)).all()
    spread = many.max(axis=1) - many.min(axis=1)
    assert 0.15 < (spread < 0.08).mean() < 0.45                    # some are white, silver, grey or black
    hues = np.argmax(many[spread > 0.2], axis=1)
    assert all((hues == k).mean() > 0.15 for k in range(3))        # reds, greens and blues alike
    shine = np.array([gloss("sedan", seed) for seed in range(400)])
    assert shine.min() < 0.25 and shine.max() > 0.9                # from barely shiny to near a mirror

    one = Environment({"seed": 5, "dt": 0.01, "substeps": 3, "realtime": False}, mode="train")
    one.reset(seed=5)
    other = Environment({"seed": 6, "dt": 0.01, "substeps": 3, "realtime": False}, mode="train")
    other.reset(seed=6)
    assert _paint(one.car) == random_paint(5) != _paint(other.car)
    assert one.car_wire is False
