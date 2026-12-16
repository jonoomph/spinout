"""Animals and birds: built and posed soundly for every species and loop, the same for a seed every
time, and placed about a world (with its power lines) the same way every time."""

from __future__ import annotations

import numpy as np
import pytest

from src.sim.actors.animals import (
    ANIMALS, BIRDS, CYCLE_ROWS, GAITS, SPECIES, build_animal, loop_rate, pose_animal, random_animal_spec,
    random_temperament,
)


@pytest.mark.parametrize("species", SPECIES)
def test_every_species_builds_soundly_and_every_loop_poses(species):
    for seed in range(3):
        spec = random_animal_spec(seed, species)
        model = build_animal(spec)
        tri = model.triangles
        assert len(tri) > 50 and np.isfinite(tri).all()
        assert model.bones.max() < len(model.rig["joints"])
        # Standing on the ground and about as big as its spec says.
        idle = model.posed(pose_animal(model, "idle", 0.0))
        low, high = idle[:, :3].min(axis=0), idle[:, :3].max(axis=0)
        assert -0.03 < low[1] < 0.05
        assert 0.4 * spec.length < max(high[0] - low[0], high[2] - low[2]) < 1.8 * spec.length + 0.05
        for gait in GAITS:
            for k in range(CYCLE_ROWS):
                m = np.asarray(pose_animal(model, gait, k / CYCLE_ROWS))
                assert m.shape == (len(model.rig["joints"]), 4, 4) and np.isfinite(m).all()


@pytest.mark.parametrize("species", ["dog", "cow", "squirrel", "alligator", "frog", "crow", "duck"])
def test_walking_and_running_loops_move_the_legs_and_close_on_themselves(species):
    model = build_animal(random_animal_spec(0, species))
    for gait in ("walk", "run"):
        a = model.posed(pose_animal(model, gait, 0.0))
        b = model.posed(pose_animal(model, gait, 0.5))
        c = model.posed(pose_animal(model, gait, 1.0))
        assert np.abs(a[:, :3] - b[:, :3]).max() > 0.01, "the loop moves"
        assert np.allclose(a[:, :3], c[:, :3], atol=1e-4), "and ends where it began"


def test_birds_spread_their_wings_to_fly_and_fold_them_at_rest():
    for species in BIRDS:
        model = build_animal(random_animal_spec(1, species))
        rest = model.posed(pose_animal(model, "idle", 0.0))
        glide = model.posed(pose_animal(model, "glide", 0.0))
        span = lambda t: np.ptp(t[:, 0])                       # across the bird (it faces +z)
        assert span(glide) > 1.8 * span(rest), species


def test_a_seed_always_gives_the_same_animal_and_seeds_differ():
    for species in SPECIES:
        assert random_animal_spec(5, species) == random_animal_spec(5, species)
        assert random_temperament(5, species) == random_temperament(5, species)
    sizes = {random_animal_spec(s, "dog").size for s in range(12)}
    coats = {tuple(np.round(random_animal_spec(s, "cat").coat, 3)) for s in range(12)}
    assert len(sizes) > 6 and len(coats) > 3


def test_loops_are_paced_by_speed_and_size():
    small, big = random_animal_spec(0, "squirrel"), random_animal_spec(0, "moose")
    assert loop_rate(small, "run", 4.0) > loop_rate(big, "run", 4.0)
    assert loop_rate(big, "walk", 2.0) > loop_rate(big, "walk", 1.0)
    assert loop_rate(random_animal_spec(0, "songbird"), "fly", 0.0) > loop_rate(random_animal_spec(0, "vulture"), "fly", 0.0)


@pytest.fixture(scope="module")
def town():
    from src.sim.roads.world import build_world

    return build_world(np.random.default_rng(4), template="town")      # (test worlds draw no power lines)


def test_power_lines_stand_clear_of_the_road_with_perches_on_them(town):
    lines = town.powerlines
    assert lines is not None and len(lines.poles) > 4
    perches = lines.perches
    assert len(perches) > 10 and np.isfinite(perches).all()
    from src.sim.wildlife import _Roads

    roads = _Roads(town.built)
    for x, y, z in lines.poles[:, :3]:
        off, _, _, _ = roads.near(x, z)
        assert off > 0.5, "a pole off the paving"
    # Wires sag between the poles, and stay well over the ground.
    wires = perches[perches[:, 4] == 0]
    over = wires[:, 1] - np.array([town.terrain.get_height(x, z) for x, _, z, _, _ in wires])
    assert over.min() > 4.0 and np.median(over) > 7.0


def test_wildlife_is_placed_the_same_way_every_time_and_by_level(town):
    from src.sim.wildlife import Wildlife

    a = Wildlife.of(town, 7, "some")
    b = Wildlife.of(town, 7, "some")
    assert a.n == b.n > 0 and list(a.species) == list(b.species)
    assert np.allclose(a.x, b.x) and np.allclose(a.z, b.z)
    assert Wildlife.of(town, 7, "none") is None or Wildlife.of(town, 7, "none").n == 0
    assert Wildlife.of(town, 7, "many").n > a.n
    assert set(a.species) & set(BIRDS) and set(a.species) & set(ANIMALS)


def test_wildlife_steps_the_same_way_every_time(town):
    from src.sim.wildlife import Wildlife

    runs = []
    for _ in range(2):
        w = Wildlife.of(town, 3, "many")
        for k in range(300):
            w.step(0.01, 0.01 * k, None)
        runs.append((w.x.copy(), w.z.copy(), w.alt.copy(), w.state.copy()))
    for p, q in zip(*runs):
        assert np.array_equal(p, q)
    assert np.isfinite(runs[0][0]).all()
