"""People for traffic: bodies, clothes, and how they walk, run and ride."""

from __future__ import annotations

import numpy as np
import pytest

from src.sim.actors import (
    build_person, build_rider, build_vehicle, cycle_rate, gait_for, pose_person, pose_rider, random_cyclist,
    random_group, random_motorcyclist, random_person_spec, stride_length,
)
from src.sim.actors.people import BONES
from src.sim.actors.vehicles import pedal_positions

SEEDS = range(8)


def _at(matrix, point):
    return matrix[:3, :3] @ np.asarray(point, dtype=float) + matrix[:3, 3]


def test_a_seed_always_gives_the_same_person():
    assert random_person_spec(3) == random_person_spec(3)
    assert random_person_spec(3) != random_person_spec(4)


@pytest.mark.parametrize("seed", SEEDS)
def test_figure_is_sound_and_as_tall_as_its_spec(seed):
    spec = random_person_spec(seed)
    model = build_person(spec)
    tris = model.triangles
    assert np.isfinite(tris).all() and len(tris) % 3 == 0
    assert model.bone_names == BONES and set(np.unique(model.bones)) == set(range(len(BONES)))
    assert np.allclose(np.linalg.norm(tris[:, 3:6], axis=1), 1.0, atol=1e-3)
    width, height, depth = model.size
    assert spec.height - 0.02 <= height <= spec.height * 1.09          # hats and helmets add a little
    assert tris[:, 1].min() == pytest.approx(0.0, abs=0.005)
    assert abs(tris[:, 0].mean()) < 0.04
    assert model.triangle_count < 1200


def test_people_differ():
    specs = [random_person_spec(seed) for seed in range(400)]
    heights = np.array([s.height for s in specs])
    assert heights.min() < 1.3 and heights.max() > 1.88
    assert {s.age for s in specs} == {"child", "teen", "adult", "elder"}
    for name in ("hair_style", "headwear", "top_style", "bottom_style"):
        assert len({getattr(s, name) for s in specs}) >= 4
    assert len({s.skin for s in specs}) == len(specs) and len({s.top for s in specs}) == len(specs)
    assert {a for s in specs for a in s.accessories} == {"backpack", "bag", "phone"}
    builds = np.array([s.build for s in specs])
    assert builds.min() < 0.85 and builds.max() > 1.3
    assert any(s.limp for s in specs) and any(s.sway > 0.3 for s in specs)
    elders = [s for s in specs if s.age == "elder"]
    assert np.mean([s.walk_speed for s in elders]) < np.mean([s.walk_speed for s in specs if s.age == "adult"])


@pytest.mark.parametrize("gait", ["stand", "walk", "run"])
@pytest.mark.parametrize("seed", SEEDS)
def test_feet_stay_on_the_ground_and_limbs_stay_joined(gait, seed):
    model = build_person(random_person_spec(seed))
    joints = model.rig["joints"]
    for phase in np.linspace(0.0, 1.0, 17)[:-1]:
        matrices = pose_person(model, gait, phase)
        lowest = model.posed(matrices)[:, 1].min()
        if gait == "run":
            assert -0.02 < lowest < 0.16 * model.spec.height           # in the air between steps
        else:
            assert lowest == pytest.approx(0.0, abs=0.02)
        for parent, child in (("thigh", "shin"), ("shin", "foot"), ("arm", "forearm")):
            for tag in ("l", "r"):
                joint = joints[f"{child}_{tag}"]
                a = _at(matrices[BONES.index(f"{parent}_{tag}")], joint)
                b = _at(matrices[BONES.index(f"{child}_{tag}")], joint)
                assert np.allclose(a, b, atol=1e-6)
        # Every bone only turns and moves: no stretching.
        assert np.allclose(np.einsum("nij,nkj->nik", matrices[:, :3, :3], matrices[:, :3, :3]), np.eye(3), atol=1e-9)
    assert np.allclose(pose_person(model, gait, 0.0), pose_person(model, gait, 1.0), atol=1e-9)


@pytest.mark.parametrize("gait", ["walk", "run"])
def test_a_stride_moves_the_legs_in_turn(gait):
    model = build_person(random_person_spec(0))
    ankle_l, ankle_r = model.rig["joints"]["foot_l"], model.rig["joints"]["foot_r"]
    ahead = []
    for phase in np.linspace(0.0, 1.0, 33)[:-1]:
        m = pose_person(model, gait, phase)
        ahead.append(_at(m[BONES.index("foot_l")], ankle_l)[2] - _at(m[BONES.index("foot_r")], ankle_r)[2])
    ahead = np.array(ahead)
    assert ahead[0] > 0.2 and ahead[16] < -0.2                         # left foot leads, then the right
    assert np.allclose(ahead[:16], -ahead[16:], atol=0.02 if not model.spec.limp else 0.3)


def test_cadence_matches_speed():
    model = build_person(random_person_spec(1, "adult"))
    for gait, speed, steps in (("walk", 1.4, (95.0, 135.0)), ("run", 4.0, (150.0, 195.0))):
        rate = cycle_rate(model, gait, speed)
        assert rate * stride_length(model, gait, speed) == pytest.approx(speed)
        assert steps[0] < 2.0 * rate * 60.0 < steps[1]
    assert cycle_rate(model, "stand", 0.0) == 0.0
    assert [gait_for(model, v) for v in (0.0, 1.2, 5.0)] == ["stand", "walk", "run"]
    # A longer stride at speed, and the legs open wider for it.
    slow = pose_person(model, "walk", 0.0, speed=0.8)
    fast = pose_person(model, "walk", 0.0, speed=1.9)
    ankle = model.rig["joints"]["foot_l"]
    assert _at(fast[BONES.index("foot_l")], ankle)[2] > _at(slow[BONES.index("foot_l")], ankle)[2] + 0.05


@pytest.mark.parametrize("seed", range(6))
def test_a_cyclist_holds_the_bars_and_follows_the_pedals(seed):
    bike_spec, person = random_cyclist(seed)
    bike = build_vehicle(bike_spec)
    rider = build_rider(bike, person)
    figure = rider.rig["people"][0][0]
    rig, joints, first = figure.rig, figure.rig["joints"], len(bike.bone_names)
    assert rider.bone_names == bike.bone_names + BONES
    knees = []
    for angle in np.linspace(0.0, 2.0 * np.pi, 13)[:-1]:
        matrices = pose_rider(rider, angle)
        assert matrices.shape == (len(rider.bone_names), 4, 4)
        pedals = pedal_positions(bike, angle)
        for tag in ("l", "r"):
            ankle = _at(matrices[first + BONES.index(f"foot_{tag}")], joints[f"foot_{tag}"])
            pedal = pedals[f"foot_{tag}"]
            assert ankle[1] == pytest.approx(pedal[1] + rig["ankle"], abs=0.03)
            assert ankle[2] == pytest.approx(pedal[2] - 0.03 * rig["height"], abs=0.03)
            hand = joints[f"forearm_{tag}"] - np.array([0.0, rig["fore"] + 0.03 * rig["height"], 0.0])
            grip = bike.anchors[f"grip_{tag}"]
            assert np.allclose(_at(matrices[first + BONES.index(f"forearm_{tag}")], hand)[1:], grip[1:], atol=0.05)
        knees.append(_at(matrices[first + BONES.index("shin_l")], joints["shin_l"])[1])
    assert max(knees) - min(knees) > 0.12                              # the knees go up and down
    # Sat on the saddle, head above it, nothing through the road.
    posed = rider.posed(pose_rider(rider, 0.0))
    assert posed[:, 1].min() > -0.01
    assert posed[:, 1].max() > bike.anchors["seat"][1] + 0.4 * person.height


def test_a_motorcycle_carries_a_rider_and_sometimes_a_passenger():
    seen = set()
    for seed in range(40):
        bike_spec, rider_spec, passenger = random_motorcyclist(seed)
        seen.add((bike_spec.opts["style"], passenger is not None))
        if seed < 6 or passenger is not None:
            bike = build_vehicle(bike_spec)
            model = build_rider(bike, rider_spec, passenger)
            people = 2 if passenger is not None else 1
            assert len(model.bone_names) == len(bike.bone_names) + people * len(BONES)
            posed = model.posed(pose_rider(model, 0.7))
            assert np.isfinite(posed).all() and posed[:, 1].min() > -0.01
            assert 1.1 < posed[:, 1].max() < 2.0
    assert {style for style, _ in seen} == {"standard", "sport", "cruiser", "scooter"}
    assert any(two for _, two in seen)


@pytest.mark.parametrize("seed", range(12))
def test_groups_walk_side_by_side_without_overlapping(seed):
    members = random_group(seed)
    assert 2 <= len(members) <= 9
    spots = np.array([spot for _, spot in members])
    for i in range(len(spots)):
        for j in range(i):
            assert np.linalg.norm(spots[i] - spots[j]) > 0.4
    assert np.abs(spots[:, 0]).max() < 1.4
