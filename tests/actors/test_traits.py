"""How drivers, walkers and cyclists behave: the spread of their traits."""

from __future__ import annotations

from dataclasses import fields

import numpy as np
import pytest

from src.sim.actors import random_cyclist_traits, random_driver, random_person_spec, random_walker
from src.sim.actors.traits import MPH

DRIVERS = [random_driver(seed) for seed in range(3000)]


def test_a_seed_always_gives_the_same_driver():
    assert random_driver(9) == random_driver(9)
    assert random_driver(9) != random_driver(10)
    with pytest.raises(ValueError):
        random_driver(1, mix="mad")


def test_every_number_is_sane():
    for driver in DRIVERS:
        for f in fields(driver):
            value = getattr(driver, f.name)
            if isinstance(value, float):
                assert np.isfinite(value), f.name
        assert 0.4 <= driver.headway_s <= 4.0 and 0.4 <= driver.reaction_s <= 3.5
        assert 0.3 < driver.accel_mps2 < 5.5 and driver.decel_mps2 < driver.max_brake_mps2
        assert 0.0 <= driver.politeness <= 1.0 and 0.0 <= driver.signals <= 1.0
        assert 0.0 <= driver.red_run_per_light <= 0.5
        assert driver.stop_sign in ("full", "rolling", "run")


def test_most_drivers_keep_within_ten_mph_of_the_limit():
    offsets = np.array([d.speed_offset_mph for d in DRIVERS])
    assert np.mean(np.abs(offsets) <= 10.0) > 0.93
    assert offsets.min() < -8.0 and offsets.max() > 15.0                 # with a crawler and a speeder among them
    assert 0.0 < np.median(offsets) < 5.0
    driver = DRIVERS[0]
    assert driver.target_speed(45.0 * MPH) == pytest.approx((45.0 + driver.speed_offset_mph) * MPH)


def test_most_drivers_obey_and_a_few_do_not():
    stops = [d.stop_sign for d in DRIVERS]
    assert stops.count("full") / len(stops) > 0.55
    assert 0.003 < stops.count("run") / len(stops) < 0.05
    profiles = [d.profile for d in DRIVERS]
    assert 0.6 < profiles.count("ordinary") / len(profiles) < 0.85
    assert 0.005 < profiles.count("drunk") / len(profiles) < 0.05
    assert 0.04 < profiles.count("distracted") / len(profiles) < 0.14
    assert np.median([d.red_run_per_light for d in DRIVERS]) < 0.01


def test_drunk_and_distracted_drivers_drive_worse():
    by = lambda profile: [d for d in DRIVERS if d.profile == profile]
    ordinary, drunk, distracted = by("ordinary"), by("drunk"), by("distracted")
    mean = lambda group, name: float(np.mean([getattr(d, name) for d in group]))
    assert mean(drunk, "wander_m") > 3.0 * mean(ordinary, "wander_m")
    assert mean(drunk, "reaction_s") > mean(ordinary, "reaction_s") + 0.3
    assert mean(drunk, "red_run_per_light") > 5.0 * mean(ordinary, "red_run_per_light")
    assert mean(distracted, "glance_s") > 2.0 * mean(ordinary, "glance_s")
    assert mean(by("aggressive"), "headway_s") < mean(by("timid"), "headway_s")
    assert mean(by("aggressive"), "speed_offset_mph") > mean(by("timid"), "speed_offset_mph") + 4.0


def test_the_mix_turns_trouble_up_and_down():
    share = lambda mix: np.mean([random_driver(seed, mix=mix).profile in ("drunk", "distracted") for seed in range(2000)])
    assert share("calm") < share("normal") < share("chaotic")
    assert share("chaotic") > 0.25


def test_heavy_vehicles_are_driven_gently():
    cars = [random_driver(seed, "sedan") for seed in range(300)]
    semis = [random_driver(seed, "semi") for seed in range(300)]
    for name in ("accel_mps2", "max_brake_mps2", "speed_offset_mph", "corner_g"):
        assert np.mean([getattr(d, name) for d in semis]) < np.mean([getattr(d, name) for d in cars])
    assert np.mean([d.headway_s for d in semis]) > np.mean([d.headway_s for d in cars])


def test_walkers_follow_their_person():
    people = [random_person_spec(seed) for seed in range(600)]
    walkers = [random_walker(seed, person) for seed, person in enumerate(people)]
    assert random_walker(4, people[4]) == walkers[4]
    for person, walker in zip(people, walkers):
        assert walker.walk_mps == person.walk_speed and walker.run_mps > walker.walk_mps
        assert 0.0 <= walker.waits_for_signal <= 1.0 and 1.0 <= walker.gap_s <= 12.0
        if "phone" in person.accessories:
            assert walker.distraction >= 0.5
        if person.age == "child":
            assert walker.impairment == 0.0
    careful = lambda age: np.mean([w.looks for p, w in zip(people, walkers) if p.age == age])
    assert careful("child") < careful("adult") < careful("elder")
    assert {w.profile for w in walkers} == {"ordinary", "distracted", "drunk", "child"}


def test_cyclists_differ_and_children_keep_to_the_sidewalk():
    riders = [random_cyclist_traits(seed) for seed in range(400)]
    assert {r.rides_on for r in riders} == {"road", "sidewalk", "either"}
    speeds = np.array([r.cruise_mps for r in riders])
    assert speeds.min() < 4.0 and speeds.max() > 7.5
    assert any(r.wrong_way for r in riders) and not all(r.lights_at_night for r in riders)
    child = random_cyclist_traits(1, random_person_spec(1, "child"))
    assert child.rides_on == "sidewalk" and child.cruise_mps < 6.0
