"""Animals and birds about the road: given room, waited for, never hit; and hitting one costs, though the drive goes on."""

import numpy as np

from src.sim.control_api import DriverCommand
from src.sim.wildlife import FLY, PERCH, WALKOFF
from tests.scenes import Animal, Start, play

AT_30 = Start(100.0, speed=13.0)


def straight_on(speed: float):
    """Driving by hand: straight down the lane, holding ``speed``."""
    def command(env):
        v = float(np.hypot(env.car.body.vel[0], env.car.body.vel[2]))
        return DriverCommand(steer=0.0, throttle=0.4 if v < speed else 0.0, brake=0.0)
    return command


def _hits(run):
    return [s for s in run.struck if s["kind"] == "animal"]


def test_hitting_an_animal_costs_and_the_drive_goes_on():
    run = play("test_flat", 8.0, start=Start(100.0, speed=12.0), command=straight_on(12.0),
               animals=[Animal("cow", 140.0, 0.0, turn=90.0, temper={"calm": True, "notice": 0.0, "flee": 0.0})])
    assert run.crash is None and run.s[-1] > 160.0, "on past where it was"
    hit, = _hits(run)
    assert hit["what"] == "cow" and hit["penalty"] > 100.0
    w = run.env.wildlife
    assert w.gone[0] and not len(w.boxes()["x"]), "and it is gone from the world"


def test_a_frog_between_the_wheels_is_missed_and_one_under_a_wheel_is_not():
    still = {"freeze": 1.0, "toward": 0.0, "notice": 0.0, "flee": 0.0}
    clear = play("test_flat", 5.0, start=Start(100.0, speed=10.0), command=straight_on(10.0), until=140.0,
                 animals=[Animal("frog", 125.0, 0.0, temper=still)])
    assert clear.crash is None and not _hits(clear)
    run_over = play("test_flat", 5.0, start=Start(100.0, speed=10.0), command=straight_on(10.0), until=140.0,
                    animals=[Animal("frog", 125.0 + k, left, seed=k, temper=still)
                             for k, left in enumerate((-0.5, -0.7, -0.9, -1.1))])   # across the wheel's track
    assert run_over.crash is None and [h["what"] for h in _hits(run_over)] == ["frog"]


def test_a_cow_standing_in_the_lane_is_not_hit_and_the_car_gets_by():
    cow = Animal("cow", 165.0, 0.0, turn=90.0, temper={"calm": True, "patience": 3.0})
    run = play("test_flat", 25.0, start=AT_30, animals=[cow], until=190.0)
    assert run.crash is None and run.closest > 0.5
    assert run.s[-1] >= 185.0, "past it, round it or once it has moved"
    assert run.slowest < 9.0, "not driven past at speed"


def test_a_dog_dashing_over_the_road_late_is_braked_hard_for_and_not_hit():
    # Out from the verge at a run, 30 m ahead of a car doing 30 mph.
    dog = Animal("dog", 150.0, -6.0, act="cross", to=6.0, speed=5.0, go=30.0)
    run = play("test_flat", 7.0, start=AT_30, animals=[dog])
    assert run.crash is None and run.closest > 1.0
    assert run.hardest_brake() > 4.0 and "braking hard for an animal" in run.reasons


def test_a_dog_crossing_well_ahead_is_given_way_to_gently():
    dog = Animal("dog", 175.0, -6.0, act="cross", to=6.0, speed=1.6, go=65.0)
    run = play("test_flat", 11.0, start=AT_30, animals=[dog])
    assert run.crash is None and run.closest > 2.0
    assert "giving way to an animal" in run.reasons and "braking hard for an animal" not in run.reasons
    assert run.v[-1] > run.slowest + 4.0, "on its way again once the dog is over"


def test_a_crow_in_the_road_is_slowed_for_and_given_its_chance_to_fly_off():
    run = play("test_flat", 16.0, start=AT_30, animals=[Animal("crow", 160.0, 0.0, temper={"stubborn": False})])
    w = run.env.wildlife
    assert run.crash is None
    assert w.state[0] in (FLY, PERCH) or w.alt[0] > 1.0, "it took off"
    assert "slowing for a bird" in run.reasons and "waiting for a bird to fly off" in run.reasons
    # Not swerved round at speed: slowed right down, in its own lane, until the bird had gone.
    t, s, left, v = run.arrays()
    near = (s > 140.0) & (s < 158.0)                  # (the bird at 160)
    assert v[near].max() < 5.0 and np.abs(left[s < 150.0]).max() < 0.5
    assert run.s[-1] > 165.0, "and on its way again"


def test_a_vulture_that_will_not_fly_is_waited_for_then_gone_round_slowly():
    vulture = Animal("vulture", 160.0, 0.0, temper={"stubborn": True, "patience": 60.0, "flee": 0.0})
    run = play("test_flat", 18.0, start=AT_30, animals=[vulture])
    assert run.crash is None and run.closest > 0.3
    assert run.env.wildlife.alt[0] < 0.5, "never took to the air"
    assert "waiting for a bird to fly off" in run.reasons and "going slowly round a bird" in run.reasons
    t, s, left, v = run.arrays()
    level = (s > 150.0) & (s < 159.0)                  # (the bird at 160; the car's front past it at ~158)
    assert level.any() and v[level].max() < 4.0, "by it at a crawl"
    assert run.s[-1] > 170.0


def test_a_turtle_on_the_road_hides_and_is_not_run_over():
    run = play("test_flat", 14.0, start=AT_30, animals=[Animal("turtle", 160.0, -0.4, turn=90.0)], until=185.0)
    assert run.crash is None and run.closest > 0.2
    assert run.s[-1] >= 180.0


def test_animals_well_off_the_road_are_passed_without_fuss():
    sheep = [Animal("sheep", 150.0 + 3.0 * k, -14.0 - 1.5 * k, seed=k, temper={"calm": True}) for k in range(4)]
    run = play("test_flat", 6.0, start=AT_30, animals=sheep)
    assert run.crash is None
    assert run.slowest > 11.5 and run.widest < 0.3


def test_birds_up_on_a_wire_are_no_business_of_the_driver():
    birds = [Animal("songbird", 150.0 + k, -6.0, act="perch", height=8.5, seed=k) for k in range(3)]
    run = play("test_flat", 5.0, start=AT_30, animals=birds)
    assert run.crash is None and not run.reasons
    assert run.slowest > 12.5


def test_an_animal_the_car_stands_over_walks_off_the_road():
    # Calm, in the lane, and the car stopped short of it by hand: it moves off once its patience is gone.
    sheep = Animal("sheep", 125.0, 0.0, turn=90.0, temper={"calm": True, "patience": 2.0, "notice": 0.0})

    def stop(env):
        return DriverCommand(steer=0.0, throttle=0.0, brake=1.0)

    run = play("test_flat", 9.0, start=Start(110.0, speed=0.0), command=stop, animals=[sheep])
    w = run.env.wildlife
    off, _, _, _ = w.roads.near(w.x[0], w.z[0])
    assert run.crash is None
    assert w.state[0] != 0 or off > 0.0
    assert off > -1.0 or w.state[0] == WALKOFF, "on its way off the road"


def test_an_animal_bolting_at_the_car_jinks_aside_at_the_last_moment():
    # A cat already running flat out at the car, head on (as one did, out of a scare, in a drive):
    # a metre or two out it swerves off the car's line instead of running into its front.
    from src.sim.wildlife import FLEE
    from tests.scenes import make

    for left in (0.0, -0.4, 0.4):
        env = make("test_flat", drive=False, start=Start(100.0, speed=11.0),
                   animals=[Animal("cat", 135.0, left, turn=180.0, temper={"freeze": 0.0, "zigzag": 0.0})])
        w = env.wildlife
        w.state[0], w.timer[0] = FLEE, 5.0
        w.want[0] = w.speed[0] = 6.0
        w.heading[0] = w.yaw[0]
        run = play("test_flat", 4.0, env=env, command=straight_on(11.0))
        assert not _hits(run), f"hit, from {left} m"
        assert run.closest > 0.0


def _bolting_cat(env):
    from src.sim.wildlife import FLEE

    w = env.wildlife
    w.state[0], w.timer[0] = FLEE, 8.0
    w.want[0] = w.speed[0] = 6.0
    w.heading[0] = w.yaw[0]
    return env


def test_an_animal_bolting_at_the_car_may_instead_freeze_right_in_front_of_it():
    # One that freezes in a fright (here, always) stops dead in the lane, a few metres ahead.
    from src.sim.wildlife import FROZEN
    from tests.scenes import make

    env = _bolting_cat(make("test_flat", drive=False, start=Start(100.0, speed=11.0),
                            animals=[Animal("cat", 135.0, 0.0, turn=180.0, temper={"freeze": 1.0, "zigzag": 0.0})]))
    w, sc = env.wildlife, env.scenario
    froze = None
    for _ in range(240):
        env.step(DriverCommand(steer=0.0, throttle=0.0, brake=0.0), [])
        if w.state[0] == FROZEN and w.speed[0] < 0.05:
            froze = sc.locate((w.x[0], w.z[0]))
            break
    assert froze is not None, "it froze"
    gap = froze[0] - sc.locate((env.car.body.pos[0], env.car.body.pos[2]))[0]
    assert abs(froze[1]) < 0.6 and 2.0 < gap < 12.0, "in the lane, right in front of the car"


def test_an_animal_freezing_in_front_of_the_car_is_stopped_for_or_gone_round():
    from tests.scenes import make

    env = _bolting_cat(make("test_flat", start=Start(100.0, speed=8.0),
                            animals=[Animal("cat", 150.0, 0.0, turn=180.0, temper={"freeze": 1.0, "zigzag": 0.0})]))
    run = play("test_flat", 10.0, env=env)
    assert run.crash is None and not _hits(run)
    assert run.slowest < 1.0 or run.widest > 1.0, "stopped for it, or went right round it"
