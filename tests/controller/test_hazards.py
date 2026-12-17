"""Keeping clear of everything else on the road (src/controllers/hazards.py).

One question is asked of everything: will it and the car be in the same place at the
same time?  These tests hold the answer to that, and the least the car then does.
"""

import math

import numpy as np
import pytest

from src.controllers.hazards import CYCLIST, PERSON, THING, VEHICLE, Decider, Path, Turns
from src.sim.truth import Known
from src.controllers.pid import stops_ahead
from src.sim.speed_plan import SpeedPlanner, StopPoint

RIGHT = -1.0          # traffic keeps right: the car's own side is to the right (negative)
DT = 0.1
SIZE = {VEHICLE: (2.3, 0.95), PERSON: (0.25, 0.25), CYCLIST: (0.9, 0.3), THING: (0.3, 0.3)}


ROAD = Path.straight()


def users(*rows) -> Known:
    """Road users on a straight road, the car on its line: ``(kind, ahead, left, speed along the road,
    speed to the left[, gaining speed])``.  Each points the way it is going, a vehicle along its road."""
    cols = [np.array([float(r[k]) if len(r) > k else 0.0 for r in rows]) for k in range(6)]
    kind = cols[0].astype(int)
    size = np.array([SIZE[int(k)] for k in kind]).reshape(-1, 2)
    ahead, left, speed, cross = cols[1:5]
    along_road = (kind == VEHICLE) & (np.abs(speed) >= np.abs(cross))
    heading = np.where(along_road, np.where(speed < 0.0, np.pi, 0.0), np.arctan2(-cross, speed))
    return Known(uid=np.arange(len(rows)) + 1, kind=kind, ahead=ahead, left=left, centre_ahead=ahead, centre_left=left,
                 speed=speed, cross=cross, half_len=size[:, 0], half_wid=size[:, 1], heading=heading, accel=cols[5])


def decide(who, v=13.0, steps=8, decider=None, **kw):
    """What the car does about ``who`` once they have been there a moment."""
    decider = decider or Decider()
    for _ in range(steps):
        out = decider.step(who, ROAD, 100.0, v, 13.0, RIGHT, DT, **kw)
    return out, decider


def left_alone(out) -> bool:
    return out.nudge is None and not out.stops and out.cap is None and out.joining is None


# ---------------------------------------------------------------------- what is no risk is not acted on
def test_nothing_about_leaves_the_car_alone():
    out, _ = decide(None)
    assert left_alone(out)


def test_an_oncoming_car_that_keeps_to_its_lane_is_never_acted_on():
    # However narrow the road (its side as near as 30 cm from the car's), however fast
    # either is going, and however it wobbles in its lane.
    rng = np.random.default_rng(7)
    for _ in range(400):
        beside = float(rng.uniform(0.92 + 0.3 + 0.95, 4.5))
        who = users((VEHICLE, rng.uniform(5.0, 150.0), beside, -rng.uniform(3.0, 30.0), rng.uniform(-0.5, 0.5)))
        out, d = decide(who, v=float(rng.uniform(0.0, 30.0)), steps=4)
        assert left_alone(out) and d.reason == "", (who, out)


def test_traffic_in_the_next_lane_going_the_same_way_is_never_acted_on():
    rng = np.random.default_rng(8)
    for _ in range(200):
        side = float(rng.choice([-1.0, 1.0]))
        speed = float(rng.uniform(0.0, 30.0))
        who = users((VEHICLE, rng.uniform(-3.0, 120.0), side * rng.uniform(2.6, 4.0), speed,
                     float(np.clip(rng.uniform(-0.1, 0.1) * speed, -0.5, 0.5))))
        out, _ = decide(who, v=float(rng.uniform(0.0, 30.0)), steps=4)
        assert left_alone(out), (who, out)


def test_people_on_the_sidewalk_are_no_reason_to_slow_or_move():
    walkers = [(PERSON, 10.0 + 3.0 * k, -3.0 - 0.1 * (k % 5), 1.4 * (-1) ** k, 0.0) for k in range(40)]
    out, d = decide(users(*walkers))
    assert left_alone(out)


def corner(at: float = 40.0, radius: float = 7.0, side: float = -1.0) -> Path:
    """A road that runs straight for ``at`` metres, turns a quarter circle (to the right), and runs on."""
    turn = np.linspace(0.0, math.pi / 2.0, 12)[1:]
    pts = [(float(a), 0.0) for a in np.arange(-10.0, at + 1e-9, 1.0)]
    pts += [(at + radius * math.sin(a), side * radius * (1.0 - math.cos(a))) for a in turn]
    pts += [(at + radius, side * (radius + float(d))) for d in np.arange(1.0, 80.0, 1.0)]
    pts = np.array(pts)
    along = np.gradient(pts, axis=0)
    along /= np.hypot(*along.T)[:, None]
    return Path(pts, np.column_stack([-along[:, 1], along[:, 0]]))


def pace_round(road_speed: float = 11.0, turn_speed: float = 4.0, at: float = 40.0, radius: float = 7.0):
    """The speed that road allows: its limit, and less round the turn."""
    ahead = np.arange(0.0, 160.0, 2.0)
    return ahead, np.where((ahead > at) & (ahead < at + 0.5 * math.pi * radius), turn_speed, road_speed)


def test_someone_on_the_sidewalk_by_a_corner_does_not_move_the_line():
    # Riding the same way beside the road as the car comes up to its right turn: where the
    # car passes them it is at turning speed, and for that there is room enough.  It never
    # swings out over the middle of the road for them.
    for ahead in (15.0, 22.0, 30.0):
        d = Decider()
        for _ in range(12):
            out = d.step(users((CYCLIST, ahead, -5.3, 3.3, 0.0)), corner(), 100.0, 11.0, 11.0, RIGHT, DT,
                         pace=pace_round())
            assert out.nudge is None, (ahead, d.reason)


def test_room_wanted_goes_by_the_speed_the_car_will_pass_at():
    # Someone standing 1.9 m off the line round the corner: too near to pass at road speed,
    # room enough at the speed the turn is taken at.  Nothing is done about them.
    standing = users((PERSON, 45.1, -11.0, 0.0, 0.0))
    path = corner()
    _, off, _ = path.place(np.array([45.1]), np.array([-11.0]))
    assert 0.6 < abs(off[0]) - 0.25 - 0.92 < 0.9
    d = Decider()
    for _ in range(12):
        out = d.step(standing, path, 100.0, 11.0, 11.0, RIGHT, DT, pace=pace_round())
    assert left_alone(out) and d.reason == ""
    # With no slowing for the turn planned, the same person is slowed for.
    d = Decider()
    for _ in range(12):
        out = d.step(standing, path, 100.0, 11.0, 11.0, RIGHT, DT)
    assert out.cap is not None or out.stops or out.nudge is not None


def test_a_vehicle_turning_through_the_junction_is_waited_for_never_gone_round():
    # Coming round out of the side road ahead, across the car's path and towards it: where
    # it ends up is its own lane.  The car may wait; it does not dive for the kerb.
    for ahead, left, speed, cross in ((11.3, 10.0, -0.7, -4.2), (10.5, 7.0, -2.0, -3.8), (9.0, 4.5, -3.0, -3.0)):
        who = users((VEHICLE, ahead, left, speed, cross))
        who.turn[:] = 0.3
        d = Decider()
        for _ in range(15):
            out = d.step(who, ROAD, 100.0, 0.9, 11.0, RIGHT, DT)
            assert out.nudge is None, (ahead, d.reason)


def test_an_oncoming_car_in_its_own_lane_round_the_corner_is_left_alone():
    # In the far lane of the street the car is turning into, facing the way it will come
    # out of it: 3 m from the car's path all the way, however the path curls round beside it.
    path = corner(at=8.0)
    for along in (12.0, 16.0, 22.0, 30.0):
        j = int(np.argmin(np.abs(path.along - along)))
        x, y = path.points[j] + 3.0 * path.normal[j]
        for speed in (1.5, 6.0):
            vx, vy = -speed * path.tangent[j]
            who = users((VEHICLE, x, y, vx, vy))
            who.heading[:] = math.atan2(-vy, vx)
            d = Decider()
            for _ in range(10):
                out = d.step(who, path, 100.0, 3.0, 11.0, RIGHT, DT, pace=pace_round(at=8.0))
            assert left_alone(out) and d.reason == "", (along, speed, d.reason)


def test_oncoming_traffic_on_the_road_the_car_turns_off_is_not_waited_for():
    # Turning right off the road, oncoming cars in the far lane go by 3.3 m to the left of where
    # the car is: a pass, not a crossing, however far down the turn the car's path has gone
    # by the time they are level.  (The car once sat at a green light for every one of them.)
    for ahead in (12.0, 25.0, 45.0, 70.0):
        for v in (0.5, 3.0):
            who = users((VEHICLE, ahead, 3.3, -13.0, 0.0))
            d = Decider()
            for _ in range(10):
                out = d.step(who, corner(at=4.0), 100.0, v, 11.0, RIGHT, DT, pace=pace_round(at=4.0))
            assert not out.stops and out.nudge is None, (ahead, v, d.reason)


def bend(radius: float = 150.0, side: float = -1.0) -> Path:
    """A road bending steadily (to the right)."""
    angle = np.arange(-10.0, 200.0, 1.0) / radius
    pts = np.column_stack([radius * np.sin(angle), side * radius * (1.0 - np.cos(angle))])
    along = np.column_stack([np.cos(angle), side * np.sin(angle)])
    return Path(pts, np.column_stack([-along[:, 1], along[:, 0]]))


def beside_the_road(path: Path, ahead: float, off: float, speed: float, kind: int = PERSON) -> Known:
    """Someone ``off`` metres left of the path ``ahead`` metres along it, going along it at ``speed``."""
    j = int(np.argmin(np.abs(path.along - ahead)))
    x, y = path.points[j] + off * path.normal[j]
    vx, vy = speed * path.tangent[j]
    return users((kind, x, y, vx, vy))


def test_people_walking_along_a_bending_road_stay_beside_it():
    # Carried on in a straight line, someone on the inside of a bend seems to walk into
    # the lane.  They follow the road round, either way they are walking.
    path = bend()
    for ahead in (30.0, 60.0, 90.0):
        for speed in (1.4, -1.4):
            d = Decider()
            for _ in range(12):
                out = d.step(beside_the_road(path, ahead, -3.3, speed), path, 100.0, 18.0, 22.0, RIGHT, DT)
            assert left_alone(out) and d.reason == "", (ahead, speed, d.reason)


def test_someone_on_the_sidewalk_is_passed_in_lane_however_fast_the_road():
    # Half a metre beyond the kerb, walking along the road: the kerb keeps the car from
    # them.  The line is not moved towards the middle of the road for them, nor the car slowed.
    path = bend()
    kerb = lambda s0, s1: 1.89
    for speed in (1.4, -1.4):
        d = Decider()
        for _ in range(12):
            out = d.step(beside_the_road(path, 60.0, -2.4, speed), path, 100.0, 20.0, 22.0, RIGHT, DT, kerb=kerb)
        assert left_alone(out) and d.reason == "", (speed, d.reason)
    # The same person in the road itself, with no kerb between, is given more room at that speed.
    d = Decider()
    for _ in range(12):
        out = d.step(beside_the_road(path, 60.0, -2.4, 1.4), path, 100.0, 20.0, 22.0, RIGHT, DT)
    assert out.nudge is not None and out.nudge.offset > 0.0
    # And one who turns to face the road is no longer walking along it.
    j = int(np.argmin(np.abs(path.along - 40.0)))
    x, y = path.points[j] - 2.4 * path.normal[j]
    vx, vy = 1.4 * path.normal[j]
    d = Decider()
    for _ in range(12):
        out = d.step(users((PERSON, x, y, vx, vy)), path, 100.0, 20.0, 22.0, RIGHT, DT, kerb=kerb)
    assert out.stops or out.cap is not None


def test_the_line_is_not_moved_out_while_a_vehicle_ahead_is_turning():
    # Something well into the lane would be gone round, out over the middle of the road.
    thing = (THING, 45.0, -0.6, 0.0, 0.0)
    out, _ = decide(users(thing))
    assert out.nudge is not None and out.nudge.offset > 0.9
    # Not while a vehicle is coming round out of a side road ahead: where it will end up is
    # not known, and the other lane is one of the places.  The car slows or stops instead.
    who = users(thing, (VEHICLE, 70.0, 12.0, -1.0, -3.5))
    who.turn[:] = (0.0, 0.3)
    out, d = decide(who, steps=12)
    assert out.nudge is None, d.reason
    assert out.stops or out.cap is not None
    # A little room made within its own lane, well short of the middle, is another matter.
    who = users((THING, 45.0, -1.4, 0.0, 0.0), (VEHICLE, 70.0, 12.0, -1.0, -3.5))
    who.turn[:] = (0.0, 0.3)
    out, d = decide(who, steps=12)
    assert out.nudge is not None and 0.0 < out.nudge.offset < 0.6, d.reason


def test_the_line_comes_back_as_soon_as_what_it_went_round_has_gone():
    d = Decider()
    for _ in range(8):
        out = d.step(users((THING, 55.0, -1.1, 0.0, 0.0)), ROAD, 100.0, 13.0, 13.0, RIGHT, DT)
    assert out.nudge is not None and abs(out.nudge.sample(150.0)[0]) > 0.3      # held till it is past it
    for _ in range(15):                                                           # it is taken away
        out = d.step(users(), ROAD, 102.0, 13.0, 13.0, RIGHT, DT)
    assert out.nudge is None or abs(out.nudge.sample(150.0)[0]) < 0.02


def test_a_move_that_puts_the_car_in_the_way_of_oncoming_traffic_is_given_up():
    # Round someone standing at the edge of the road, with the other lane empty...
    standing = (PERSON, 55.0, -1.9, 0.0, 0.0)
    d = Decider()
    for _ in range(8):
        out = d.step(users(standing), ROAD, 100.0, 13.0, 13.0, RIGHT, DT)
    assert out.nudge is not None and out.nudge.offset > 0.3
    # ...until a car comes the other way, in its own lane, where the car now is.  The car goes
    # back to its lane and slows for the person: it does not brake for the car coming.
    for _ in range(6):
        out = d.step(users(standing, (VEHICLE, 110.0, 2.5, -13.0, 0.0)), ROAD, 100.0, 13.0, 13.0, RIGHT, DT)
    assert out.nudge is not None and out.nudge.sample(100.0 + 60.0)[0] < 0.05
    assert 2 not in (out.stops or {})
    assert out.cap is not None and out.cap < 0.0


def test_what_cannot_matter_is_thrown_out_before_anything_is_worked_out():
    far = [(PERSON, 20.0 + k, 9.0 + (k % 7), 0.0, 0.0) for k in range(100)]          # well off to the side
    behind = [(VEHICLE, -30.0 - k, 0.0, 10.0, 0.0) for k in range(20)]
    out, d = decide(users(*far, *behind))
    assert left_alone(out) and d.weighed == 0


def test_someone_too_far_off_to_reach_the_path_in_time_is_left_alone():
    out, _ = decide(users((PERSON, 60.0, -12.0, 0.0, 1.4)))
    assert left_alone(out)


def test_the_car_goes_on_when_it_will_be_well_past_before_they_get_there():
    out, _ = decide(users((PERSON, 8.0, -6.0, 0.0, 1.2)))
    assert left_alone(out)


# ---------------------------------------------------------------------- oncoming traffic
def test_room_is_made_for_an_oncoming_car_over_the_line_and_the_line_comes_back():
    out, d = decide(users((VEHICLE, 70.0, 1.6, -12.0, 0.0)))
    assert out.nudge is not None and out.nudge.offset < -0.2            # over to its own side
    assert d.reason == "making room for oncoming traffic"
    assert out.cap is None and not out.stops                            # with no slowing, where there is room
    assert math.isfinite(out.nudge.back_s) and out.nudge.sample(out.nudge.end_s)[0] == pytest.approx(0.0, abs=1e-6)


def test_a_steady_drift_towards_the_car_counts_but_a_wobble_does_not():
    drifting, _ = decide(users((VEHICLE, 90.0, 2.75, -12.0, -1.6)))
    assert drifting.nudge is not None and drifting.nudge.offset < 0.0
    wobbling, _ = decide(users((VEHICLE, 40.0, 2.75, -12.0, -0.5)))
    assert left_alone(wobbling)


def test_with_no_room_to_make_it_stops_short_and_never_mounts_the_kerb():
    wrong_way = users((VEHICLE, 60.0, 0.5, -8.0, 0.0))
    out, d = decide(wrong_way, kerb=lambda s0, s1: 1.4)
    assert out.stops and (out.nudge is None or out.nudge.offset > -(1.4 - 0.92) + 1e-6)
    open_road, _ = decide(wrong_way)
    assert open_road.nudge is not None and open_road.nudge.offset < -1.0


def test_a_glimpse_is_not_acted_on():
    d = Decider()
    over = users((VEHICLE, 90.0, 1.6, -12.0, 0.0))
    out, _ = decide(over, steps=1, decider=d)
    assert left_alone(out)                                              # one look is not enough
    out, _ = decide(None, steps=1, decider=d)
    out, _ = decide(over, steps=1, decider=d)
    assert left_alone(out)                                              # nor one look now and then


# ---------------------------------------------------------------------- things and people in the road
def test_eases_round_something_standing_half_in_the_lane_and_back_after_it():
    out, d = decide(users((THING, 40.0, -0.9, 0.0, 0.0)), v=8.0)
    assert out.nudge is not None and 0.0 < out.nudge.offset <= 1.0       # the least that clears it
    assert out.nudge.back_s > 100.0 + 40.0 and math.isfinite(out.nudge.end_s)
    assert not out.stops and d.reason == "going round something in the road"


def test_more_room_for_a_person_than_for_a_thing():
    thing, _ = decide(users((THING, 40.0, -1.0, 0.0, 0.0)), v=8.0)
    person, _ = decide(users((PERSON, 40.0, -1.0, 0.0, 0.0)), v=8.0)
    assert person.nudge.offset > thing.nudge.offset > 0.0


def test_with_no_way_round_it_stops_short():
    wall = users(*[(THING, 60.0, x, 0.0, 0.0) for x in np.arange(-3.0, 3.01, 0.5)])
    out, d = decide(wall)
    assert out.nudge is None and out.stops and min(out.stops.values()) < 60.0
    assert d.reason.startswith("stopping for")


def test_something_filling_the_lane_is_gone_round_in_the_next_lane_when_that_is_clear():
    # A mattress across the lane (2.4 m of it): no way by inside the lane or a nudge over, so
    # the car goes round it a lane over, as it would a parked van, and comes back after.
    mattress = [(THING, 60.0, x, 0.0, 0.0) for x in np.arange(-1.2, 1.21, 0.4)]
    out, d = decide(users(*mattress))
    assert out.nudge is not None and 2.0 < out.nudge.offset <= 3.8 and not out.stops, d.reason
    assert d.reason == "going round something in the road"
    # With a car coming the other way in that lane, it waits behind it instead.
    out, d = decide(users(*mattress, (VEHICLE, 90.0, 3.5, -13.0, 0.0)))
    assert (out.nudge is None or out.nudge.offset < 1.0) and out.stops, d.reason


def test_junk_is_gone_round_late_and_briefly_slowing_a_little_for_it():
    # A box in the lane 60 m on: it is going nowhere, so the car need not move over yet.  It
    # eases off a little, curves out to be by it just in time, and back once its tail is by.
    out, d = decide(users((THING, 60.0, -0.2, 0.0, 0.0)), v=13.0)
    n = out.nudge
    assert n is not None and d.reason == "going round something in the road"
    at = lambda ahead: n.sample(100.0 + ahead)[0]
    assert abs(at(20.0)) < 0.15                                # hardly over yet, 40 m short of it
    need = 0.1 + 0.92 + 0.4                                    # its far side, half the car, the air
    assert abs(at(59.0)) >= need and abs(at(65.0)) >= need     # by it all the while it is alongside
    assert abs(at(60.3 + 4.6 + 30.0)) < 0.1                     # and soon back
    # Smooth: no more sideways than a calm driver's, at the speed it passes at.
    bend = max(abs(n.sample(100.0 + e)[2]) for e in np.arange(0.0, 100.0, 0.5))
    assert bend * 10.0 ** 2 < 3.0
    assert out.cap is not None and out.cap < 0.0 and not out.stops


def test_junk_leaving_only_a_little_room_is_crept_by_not_waited_behind():
    # A branch from just left of the car's line out across most of the other lane, the kerb close
    # on the right: no way by with the usual room either side, but a hand's width at a crawl.
    branch = [(THING, 30.0, x, 0.0, 0.0) for x in np.arange(0.69, 2.81, 0.3)]
    out, d = decide(users(*branch), v=6.0, steps=12, kerb=lambda a, b: 1.875, far=lambda a, b: 5.15)
    assert out.nudge is not None and out.nudge.offset < -0.6 and not out.stops, d.reason
    assert out.cap is not None and out.cap < 0.0              # slowly


def test_keeps_to_the_side_it_chose():
    d = Decider()
    out, _ = decide(users((THING, 20.0, -0.3, 0.0, 0.0)), v=3.0, decider=d)
    first = out.nudge.offset
    assert first > 0.0                                      # the only way round it
    # Seen a little differently, so that the other side is now open too, and a little the cheaper.
    fresh, _ = decide(users((THING, 20.0, 0.1, 0.0, 0.0)), v=3.0)
    assert fresh.nudge.offset < 0.0
    out, _ = decide(users((THING, 20.0, 0.1, 0.0, 0.0)), v=3.0, decider=d)
    assert np.sign(out.nudge.offset) == np.sign(first)


def test_a_vehicle_standing_in_the_road_is_followed_not_gone_round_or_stopped_for():
    out, _ = decide(users((VEHICLE, 40.0, 0.3, 0.0, 0.0)))
    assert left_alone(out)                    # the cruise control's to stop behind (follow.py)


def _standing_turned(ahead, left_of_side, heading_deg, half_len=2.3, half_wid=0.95) -> Known:
    """A vehicle standing still, turned ``heading_deg`` off the road, its nearest side
    ``left_of_side`` m right of the car's side (negative: in its path)."""
    h = math.radians(heading_deg)
    across = half_len * abs(math.sin(h)) + half_wid * abs(math.cos(h))
    beside = -(0.92 + left_of_side + across)
    one = lambda x: np.array([float(x)])
    return Known(uid=one(1).astype(int), kind=np.array([VEHICLE]), ahead=one(ahead), left=one(beside),
                 centre_ahead=one(ahead), centre_left=one(beside), speed=one(0.0), cross=one(0.0),
                 half_len=one(half_len), half_wid=one(half_wid), heading=one(h), accel=one(0.0))


def test_a_vehicle_standing_turned_out_of_a_side_road_is_kept_clear_of_at_speed():
    # Waiting to pull out, its tail out past its line, 60 cm from the car's side: at 40 mph
    # the car slows (or eases over), as for a parked car; with room to spare it does nothing.
    out, d = decide(_standing_turned(40.0, 0.6, 50.0), v=18.0, steps=10)
    assert (out.cap is not None and out.cap < 0.0) or (out.nudge is not None and out.nudge.offset > 0.0)
    assert d.reason and "oncoming" not in d.reason
    out, _ = decide(_standing_turned(40.0, 1.8, 50.0), v=18.0, steps=10)
    assert left_alone(out)
    # Lined up with the road (a queue in the next lane), it is traffic, and left alone.
    out, _ = decide(_standing_turned(40.0, 0.6, 0.0), v=18.0, steps=10)
    assert left_alone(out)


def test_someone_riding_or_walking_on_ahead_is_followed_not_stopped_for():
    out, _ = decide(users((CYCLIST, 30.0, 0.2, 5.0, 0.0)))
    assert not out.stops and out.nudge is None


def test_does_not_go_round_into_the_way_of_oncoming_traffic():
    cone = (THING, 40.0, -0.2, 0.0, 0.0)
    alone, _ = decide(users(cone), v=8.0)
    assert alone.nudge is not None and alone.nudge.offset > 1.0          # out towards the middle
    out, _ = decide(users(cone, (VEHICLE, 80.0, 2.9, -12.0, 0.0)), v=8.0)
    assert out.nudge is None or out.nudge.offset < 0.0                   # not with a car coming
    assert out.stops or (out.nudge is not None and out.nudge.offset < 0.0)


def test_what_is_merely_close_never_takes_the_car_out_of_its_lane():
    # Someone standing or walking near the edge of the road, however near and however fast
    # the car: a little room within the lane and a gentle easing of speed, never a move over
    # the middle of the road, never a stop, never hard braking.
    rng = np.random.default_rng(11)
    for _ in range(300):
        off = -float(rng.uniform(0.92 + 0.25 + 0.45, 3.5))          # clear of the car's side, by a little or a lot
        who = users((PERSON, rng.uniform(15.0, 90.0), off, rng.choice([-1.4, 0.0, 1.4]), 0.0))
        v = float(rng.uniform(3.0, 25.0))
        out, d = decide(who, v=v, steps=10)
        assert out.nudge is None or 0.0 <= out.nudge.offset <= 0.5 + 1e-9, (who, out)
        assert not out.stops and (out.cap is None or out.cap >= -1.2 - 1e-9), (who, v, out)
        assert "hard" not in d.reason and "swerv" not in d.reason


def test_what_is_in_the_way_is_gone_round_as_far_as_it_takes():
    # Standing in the lane itself: the car would hit it.  Out over the middle, the road being clear.
    out, _ = decide(users((PERSON, 45.0, -0.6, 0.0, 0.0)), v=10.0)
    assert out.nudge is not None and out.nudge.offset > 0.9


def test_someone_close_beside_the_path_is_passed_slowly_not_stopped_for():
    out, d = decide(users((PERSON, 40.0, -1.75, 0.0, 0.0), (VEHICLE, 60.0, 2.4, -10.0, 0.0)))
    # Eased for, and given what little more room the lane has with a car coming: no more.
    assert not out.stops and out.cap is not None and -1.2 <= out.cap < 0.0
    assert out.nudge is None or 0.0 < out.nudge.offset <= 0.5
    crawling, _ = decide(users((PERSON, 40.0, -1.75, 0.0, 0.0), (VEHICLE, 60.0, 2.4, -10.0, 0.0)), v=2.0)
    assert crawling.cap is None and not crawling.stops


# ---------------------------------------------------------------------- whatever crosses the path
def test_someone_crossing_well_ahead_is_stopped_for_gently():
    out, d = decide(users((PERSON, 55.0, -4.0, 0.0, 1.4)))
    assert out.stops and out.cap is None and out.nudge is None
    assert 40.0 < min(out.stops.values()) < 55.0 and d.reason == "giving way to someone in the road"


def test_someone_stepping_out_close_gets_the_brakes_at_once():
    out, d = decide(users((PERSON, 14.0, -2.0, 0.0, 2.5)), steps=1)
    assert out.cap is not None and out.cap < -3.5 and d.reason.startswith("braking hard for")


def test_a_vehicle_crossing_is_given_way_to():
    out, d = decide(users((VEHICLE, 40.0, -25.0, 0.0, 9.0)))
    assert out.stops and d.reason == "giving way to a vehicle"


def test_hard_braking_is_for_what_it_would_hit_not_for_good_manners():
    # A car crossing that will get there two seconds after the car has gone by: nearer
    # than manners like, but much too near to give way to gently.  The car goes on.
    out, d = decide(users((VEHICLE, 15.0, -30.0, 0.0, 8.0)))
    assert left_alone(out) and "braking" not in d.reason
    # One that will be there when the car is, it brakes hard for.
    out, d = decide(users((VEHICLE, 15.0, -9.0, 0.0, 8.0)), steps=1)
    assert out.cap is not None and out.cap < -3.5 and d.reason == "braking hard for a vehicle"


def test_a_vehicle_braking_to_a_stop_short_of_the_path_is_not_given_way_to():
    # Coming to its own stop line: at 8 m/s, 27 m off, slowing at 1.5 m/s^2, it stops in 21 m.
    out, _ = decide(users((VEHICLE, 16.0, -27.0, 0.0, 8.0, -1.5)), v=0.0)
    assert left_alone(out)
    careering, _ = decide(users((VEHICLE, 16.0, -27.0, 0.0, 8.0, 0.0)), v=0.0)
    assert careering.stops


def test_whatever_crosses_beyond_where_the_car_stops_anyway_is_not_its_to_meet_yet():
    crossing = users((VEHICLE, 30.0, -20.0, 0.0, 9.0))
    out, _ = decide(crossing, stop_ahead=12.0, line_ahead=12.0)
    assert left_alone(out)


def test_it_waits_at_the_stop_line_not_out_in_the_junction():
    crossing = users((VEHICLE, 30.0, -20.0, 0.0, 9.0))
    out, _ = decide(crossing, line_ahead=12.0)                     # a green light, say
    assert out.stops and max(out.stops.values()) <= 12.0
    crossing = users((VEHICLE, 9.0, -30.0, 0.0, 9.0))
    standing, _ = decide(crossing, v=0.0, line_ahead=0.0)          # let go from a stop sign, still at it
    assert standing.stops and max(standing.stops.values()) == 0.0


def test_a_stop_is_held_a_moment_after_the_way_last_seemed_blocked():
    d = Decider()
    walker = users((PERSON, 55.0, -4.0, 0.0, 1.4))
    out, _ = decide(walker, decider=d)
    where = min(out.stops.values())
    out, _ = decide(None, steps=3, decider=d)
    assert out.stops and min(out.stops.values()) == pytest.approx(where)
    out, _ = decide(None, steps=15, decider=d)
    assert not out.stops


# ---------------------------------------------------------------------- emergencies
def test_swerves_only_when_braking_cannot_stop_it():
    out, d = decide(users((PERSON, 9.0, -0.3, 0.0, 0.0)), steps=1)
    assert d.cannot_stop and out.cap is not None and out.cap <= -7.9
    assert out.nudge is not None and abs(out.nudge.offset) > 0.4 and d.reason == "swerving round someone"
    out, d = decide(users((PERSON, 30.0, -0.3, 0.0, 0.0)), steps=1)
    assert not d.cannot_stop and "swerving" not in d.reason


def test_with_no_way_through_it_takes_the_one_that_misses_the_person():
    # Too close to stop for, a person one side and a barrel the other, and not room between
    # them: staying put would brush both.  It goes for the barrel.
    out, d = decide(users((PERSON, 9.0, 1.25, 0.0, 0.0), (THING, 9.0, -1.25, 0.0, 0.0)), steps=1)
    assert d.cannot_stop and out.cap is not None and out.cap <= -7.9
    assert out.nudge is not None and out.nudge.offset < -0.1
    # The other way about, it goes the other way.
    out, _ = decide(users((PERSON, 9.0, -1.25, 0.0, 0.0), (THING, 9.0, 1.25, 0.0, 0.0)), steps=1)
    assert out.nudge is not None and out.nudge.offset > 0.1


def test_it_hits_junk_before_property_and_property_before_a_person():
    # Too fast to stop: something dead ahead, a parked car to the left of it, the kerb to the right.
    kerb = dict(kerb=lambda s0, s1: 1.2)
    parked = (VEHICLE, 40.0, 2.2, 0.0, 0.0)
    out, d = decide(users((THING, 40.0, 0.0, 0.0, 0.0), parked), v=25.0, steps=1, **kerb)
    assert d.cannot_stop
    assert out.nudge is None or -1e-6 <= out.nudge.offset < 0.3       # a barrel: it stays on the road and off the car
    out, d = decide(users((PERSON, 40.0, 0.0, 0.0, 0.0), parked), v=25.0, steps=1, **kerb)
    assert d.cannot_stop and out.nudge is not None and abs(out.nudge.offset) >= 1.4    # a person: anything but
    # With open road beside it, that is where it goes, whatever is in the way.
    out, _ = decide(users((THING, 40.0, 0.0, 0.0, 0.0)), v=25.0, steps=1)
    assert out.nudge is not None and abs(out.nudge.offset) >= 1.4


def test_junk_too_near_to_miss_is_braked_for_in_a_straight_line():
    # Seen 20 m off at 60 mph (at night): no swerve gets the car clear of it by then.  It brakes
    # and holds its line, rather than swerve, strike it all the same and leave the road.
    out, d = decide(users((THING, 20.0, 0.0, 0.0, 0.0)), v=26.5, steps=1)
    assert d.cannot_stop and out.nudge is None and out.cap is not None and out.cap <= -7.9
    assert "swerv" not in d.reason
    # Nor is it worth going up the kerb for.
    out, d = decide(users((THING, 40.0, 0.0, 0.0, 0.0), (VEHICLE, 40.0, 2.2, 0.0, 0.0)), v=25.0, steps=1,
                    kerb=lambda s0, s1: 1.2)
    assert d.cannot_stop and out.nudge is None


def test_a_swerve_under_way_is_not_brought_back_towards_what_it_is_round():
    # The nearer the car, the less it could still move over; a swerve begun is seen through.
    d = Decider()
    first = d.step(users((PERSON, 9.0, -0.3, 0.0, 0.0)), ROAD, 100.0, 13.0, 13.0, RIGHT, DT).nudge.offset
    s, least = 100.0, abs(first)
    for ahead in (7.8, 6.6, 5.5, 4.4):
        s += 9.0 - ahead - (s - 100.0)
        out = d.step(users((PERSON, ahead, -0.3, 0.0, 0.0)), ROAD, s, 12.0, 13.0, RIGHT, DT)
        assert out.nudge is not None and np.sign(out.nudge.offset) == np.sign(first)
        least = min(least, abs(out.nudge.offset))
    assert abs(first) > 0.4 and least >= abs(first) - 0.05


def test_a_vehicle_cutting_in_is_followed_as_soon_as_it_is_seen_to_be_coming():
    out, _ = decide(users((VEHICLE, 18.0, 3.2, 10.0, -1.6)))
    assert out.joining is not None and out.joining[0] == pytest.approx(18.0 - 2.3) and out.joining[1] == 10.0
    assert not out.stops and out.nudge is None
    staying, _ = decide(users((VEHICLE, 18.0, 3.2, 10.0, -0.3)))
    assert staying.joining is None


# ---------------------------------------------------------------------- stops, as the plan has them
def _stop(s, kind, cleared=False):
    p = StopPoint(s=s, kind=kind)
    p.cleared = cleared
    return p


def test_the_car_is_carried_on_no_further_than_where_the_plan_stops_it():
    stops = [_stop(80.0, "stop_sign", cleared=True), _stop(150.0, "signal"), _stop(260.0, "stop_sign")]
    assert stops_ahead(stops, 100.0, lambda p: False) == (160.0, 50.0)      # a green light: the line, but no stop
    assert stops_ahead(stops, 100.0, lambda p: True) == (50.0, 50.0)
    assert stops_ahead([], 100.0) == (math.inf, math.inf)
    # Let go from a stop sign and still standing at it: that is where it waits for a gap.
    assert stops_ahead([_stop(100.5, "stop_sign", cleared=True)], 100.0)[1] == 0.0


def _planner() -> SpeedPlanner:
    sp = SpeedPlanner()
    s = np.linspace(0.0, 400.0, 401)
    sp.set_route(s, np.full_like(s, 13.0))
    return sp


def test_the_plan_stops_short_of_them_and_goes_when_they_have_gone():
    sp = _planner()
    sp.update(0.0, 13.0, 0.0, 0.0, following=True)
    assert sp.profile.speed_at(80.0) > 12.0
    sp.set_hazards({1: 80.0})
    sp.update(0.0, 13.0, 0.0, 0.1, following=True)
    assert sp.profile.speed_at(80.0) == pytest.approx(0.0, abs=0.05)
    assert sp.status.stop_kind == "yield" and sp.status.stop_distance == pytest.approx(80.0)
    for k in range(20):
        sp.set_hazards({1: 80.0})
        sp.update(80.0, 0.0, 0.0, 1.0 + 0.1 * k, following=True)
    assert sp.target(80.0)[0] == 0.0
    sp.set_hazards({})
    sp.update(80.0, 0.0, 0.0, 4.0, following=True)
    assert sp.profile.speed_at(120.0) > 5.0


def test_a_stop_that_moves_with_them_redraws_the_plan():
    sp = _planner()
    sp.set_hazards({1: 80.0})
    sp.update(0.0, 13.0, 0.0, 0.0, following=True)
    before = sp.replans
    sp.set_hazards({1: 80.2})
    sp.update(0.5, 13.0, 0.0, 0.1, following=True)
    assert sp.replans == before
    sp.set_hazards({1: 70.0})
    sp.update(1.0, 13.0, 0.0, 0.2, following=True)
    assert sp.replans == before + 1


# ---------------------------------------------------------------------- taking turns
# A crossroads at the origin where every road stops: the car comes north up the z axis.
LINES = np.array([[1.5, -6.0, 0.0, 1.0, 7, 1], [-1.5, 6.0, 0.0, -1.0, 7, 1],
                  [-6.0, -1.5, 1.0, 0.0, 7, 1], [6.0, 1.5, -1.0, 0.0, 7, 1]])


def _turn(turns, v, cars, dt=DT):
    """``cars``: (uid, x, z, yaw, speed) of the vehicles the driver knows of."""
    c = np.array(cars, dtype=float).reshape(-1, 5)
    turns.step(LINES, (1.5, -6.5), (0.0, 1.0), v, c[:, 0].astype(int), c[:, 1], c[:, 2], c[:, 3],
               np.full(len(c), 2.3), c[:, 4], dt)


def test_whoever_was_standing_at_their_line_first_goes_first():
    turns = Turns()
    waiting = (5, -9.0, -1.5, math.pi / 2.0, 0.0)             # at the line on the left, facing in
    _turn(turns, 0.3, [waiting])
    assert not turns.clear and turns.waiting == {5}
    _turn(turns, 0.0, [(5, -7.0, -1.5, math.pi / 2.0, 2.0)])   # it sets off
    assert not turns.clear                                     # ...and is let through first
    _turn(turns, 0.0, [(5, 0.0, -1.5, math.pi / 2.0, 5.0)])
    assert not turns.clear
    _turn(turns, 0.0, [(5, 9.0, -1.5, math.pi / 2.0, 6.0)])    # out the far side
    assert turns.clear


def test_one_that_sets_off_and_stalls_is_not_waited_for_for_ever():
    turns = Turns()
    _turn(turns, 0.3, [(5, -9.0, -1.5, math.pi / 2.0, 0.0)])
    for _ in range(int(Turns.through / DT) + 2):
        _turn(turns, 0.0, [(5, -2.0, -1.5, math.pi / 2.0, 0.8)])
    assert turns.clear


def test_one_who_arrives_after_the_car_waits_for_the_car():
    turns = Turns()
    _turn(turns, 0.3, [(5, -30.0, -1.5, math.pi / 2.0, 8.0)])  # still on its way
    _turn(turns, 0.0, [(5, -9.0, -1.5, math.pi / 2.0, 0.0)])   # stops after the car has
    assert turns.clear


def test_a_parked_car_or_one_at_another_junction_is_not_waited_for():
    turns = Turns()
    _turn(turns, 0.3, [(5, -20.0, -4.0, math.pi / 2.0, 0.0), (6, 4.5, -30.0, 0.0, 0.0)])
    assert turns.clear


def test_it_does_not_wait_for_ever():
    turns = Turns()
    stuck = (5, -9.0, -1.5, math.pi / 2.0, 0.0)
    _turn(turns, 0.3, [stuck])
    for _ in range(int(Turns.patience / DT) - 1):
        assert not turns.clear
        _turn(turns, 0.0, [stuck])
    for _ in range(4):
        _turn(turns, 0.0, [stuck])
    assert turns.clear


# ---------------------------------------------------------------------- potholes and what lies flat
def low(who: Known, height: float = -0.06) -> Known:
    """``who`` as things lower than the underside of the car: a pothole, a strip of tread."""
    from dataclasses import replace

    return replace(who, height=np.full(len(who.uid), height))


def _wheels_clear(nudge, ahead: float, left: float, half: float = 0.3) -> bool:
    """Whether both wheel tracks miss something ``half`` wide at ``left``, ``ahead`` of where the car was."""
    at = 0.0 if nudge is None else float(nudge.sample(100.0 + ahead)[0])
    return all(abs(at + side * 0.8 - left) > half + 0.1 for side in (-1.0, 1.0))


def test_a_small_pothole_under_the_middle_of_the_car_is_driven_over():
    out, _ = decide(low(users((THING, 25.0, 0.0, 0.0, 0.0))), v=10.0)
    assert not out.stops and out.cap is None
    assert _wheels_clear(out.nudge, 25.0, 0.0)
    assert out.nudge is None or abs(out.nudge.offset) < 0.2


def test_a_pothole_near_a_wheel_track_is_missed_with_a_small_correction_inside_the_lane():
    for left in (0.45, 0.6, 1.0, -1.0):
        out, _ = decide(low(users((THING, 25.0, left, 0.0, 0.0))), v=10.0)
        assert not out.stops and out.cap is None, left
        assert out.nudge is not None and 0.1 < abs(out.nudge.offset) <= Decider().gains.low_shift, left
    # A barrel in the same place takes a good deal more.
    tall, _ = decide(users((THING, 25.0, 0.6, 0.0, 0.0)), v=10.0)
    hole, _ = decide(low(users((THING, 25.0, 0.6, 0.0, 0.0))), v=10.0)
    assert abs(tall.nudge.offset) > abs(hole.nudge.offset) + 0.3


def _wide_hole(*more) -> Known:
    """One too wide for a tyre to miss inside the lane or to pass between the wheels (1.1 m, at +0.3)."""
    from dataclasses import replace

    who = low(users((THING, 40.0, 0.3, 0.0, 0.0), *more), height=-0.08)
    half = who.half_wid.copy()
    half[0] = 0.55
    return replace(who, half_wid=half)


def test_a_pothole_no_small_move_misses_gets_a_wider_one_only_on_an_empty_road():
    g = Decider().gains
    # The road to itself: a metre and more over, at speed, and no slowing.
    out, _ = decide(_wide_hole(), v=13.0, steps=12)
    assert not out.stops and out.cap is None and out.nudge is not None
    assert g.low_shift < abs(out.nudge.offset) <= g.low_wide + 0.05
    assert _wheels_clear(out.nudge, 40.0, 0.3, 0.55)
    # Something coming the other way, or someone about: no such move.  Rolled over.
    for other in ((VEHICLE, 90.0, 3.4, -13.0, 0.0), (PERSON, 60.0, -4.5, 0.0, 0.0)):
        out, _ = decide(_wide_hole(other), v=13.0, steps=12)
        assert not out.stops and (out.nudge is None or abs(out.nudge.offset) < 0.3), other
    # ...eased to four fifths of the road's speed, no lower.
    eased, v = Decider(), 13.0
    for _ in range(60):
        step = eased.step(_wide_hole((VEHICLE, 90.0, 3.4, -13.0, 0.0)), ROAD, 100.0, v, 13.0, RIGHT, DT)
        v = max(v + (step.cap or 0.0) * DT, 0.0) if step.cap is not None else v
    assert 0.78 * 13.0 < v < 13.0
    # A shallow one is not worth the wider move even then.
    from dataclasses import replace

    shallow = replace(_wide_hole(), height=np.array([-0.03]))
    out, _ = decide(shallow, v=13.0, steps=12)
    assert not out.stops and out.nudge is None


def test_a_huge_hole_is_gone_round_like_anything_standing_in_the_road():
    from dataclasses import replace

    g = Decider().gains
    for height, half in ((-0.15, 0.3), (-0.07, 0.65)):         # deep; or too wide to pass between the wheels
        hole = replace(low(users((THING, 40.0, 0.0, 0.0, 0.0)), height=height), half_wid=np.array([half]))
        out, _ = decide(hole, v=10.0, steps=12, far=lambda a, b: 5.0)
        assert out.nudge is not None and not out.stops, (height, half)
        at = float(out.nudge.sample(140.0)[0])
        assert abs(at) > half + g.car_half + 0.1, (height, half)          # right round it: nothing between the wheels
        # With a car coming the other way and no room in the lane, it is waited behind.
        if half > 0.6:
            blocked = replace(low(users((THING, 40.0, 0.0, 0.0, 0.0), (VEHICLE, 90.0, 3.4, -10.0, 0.0)), height=height),
                              half_wid=np.array([half, 0.95]))
            out, _ = decide(blocked, v=10.0, steps=12, far=lambda a, b: 5.0, kerb=lambda a, b: 1.8)
            assert out.stops, (height, half)


def test_the_car_never_stops_for_a_pothole_it_cannot_miss():
    wide = low(users((THING, 6.0, -1.2, 0.0, 0.0), (THING, 6.0, -0.6, 0.0, 0.0), (THING, 6.0, 0.0, 0.0, 0.0),
                     (THING, 6.0, 0.6, 0.0, 0.0), (THING, 6.0, 1.2, 0.0, 0.0)))
    out, _ = decide(wide, v=3.0, steps=30)
    assert not out.stops


def test_a_pothole_is_never_a_reason_to_leave_the_lane():
    # Too wide a patch to miss inside the lane: rolled over a little slower, not gone round
    # into the next lane (a closed one, or one with traffic coming).
    patch = low(users((THING, 25.0, -0.9, 0.0, 0.0), (THING, 25.0, 0.0, 0.0, 0.0), (THING, 25.0, 0.9, 0.0, 0.0)))
    out, _ = decide(patch, v=10.0, steps=12)
    assert not out.stops
    assert out.nudge is None or abs(out.nudge.offset) < 0.95
    # ...and no slower than fits the road: nowhere near a stop on a fast one.
    fast, d = decide(patch, v=13.0, steps=12)
    assert fast.cap is None or fast.cap >= -Decider().gains.ease_decel - 1e-9


def test_a_pothole_is_not_missed_by_steering_towards_people():
    from dataclasses import replace

    hole = (THING, 25.0, 1.0, 0.0, 0.0)
    # Alone, it is missed by a small move towards the kerb.
    alone, _ = decide(low(users(hole)), v=13.0, steps=12)
    assert alone.nudge is not None and -0.6 <= alone.nudge.offset < -0.2
    # With people walking at the kerb, the car keeps its line and takes the pothole.
    who = users(hole, (PERSON, 22.0, -2.3, 1.2, 0.0), (PERSON, 26.0, -2.4, 1.2, 0.0))
    who = replace(who, height=np.array([-0.06, 1.7, 1.7]))
    out, _ = decide(who, v=13.0, steps=12)
    assert not out.stops
    assert out.nudge is None or out.nudge.offset > -0.05


def test_where_no_small_move_misses_every_pothole_the_fewest_are_taken():
    from dataclasses import replace

    def holes(*at):
        """Potholes at ``(ahead, left)``; anything longer is another road user, as ``users`` takes them."""
        spots = [a for a in at if len(a) == 2]
        rest = [a for a in at if len(a) != 2]
        who = low(users(*[(THING, ahead, left, 0.0, 0.0) for ahead, left in spots], *rest))
        n = len(spots)
        return replace(who, half_len=np.concatenate([np.full(n, 0.3), who.half_len[n:]]),
                       half_wid=np.concatenate([np.full(n, 0.22), who.half_wid[n:]]),
                       height=np.concatenate([who.height[:n], np.full(len(rest), 1.5)]))

    # Three under the left wheel's track and one just outside it: straight on drops into
    # three, a little to the left into one.  That one, not a wide move round them all.
    g = Decider().gains
    coming = (VEHICLE, 90.0, 3.4, -13.0, 0.0)
    cluster = [(40.0, 0.55), (40.0, 1.17), (41.0, 0.45), (42.0, 0.41)]
    out, _ = decide(holes(*cluster, coming), v=10.0, steps=12)
    assert not out.stops and out.nudge is not None and abs(out.nudge.offset) <= g.low_shift + 0.05
    assert sum(_wheels_clear(out.nudge, ahead, left, 0.22) for ahead, left in cluster) >= 3
    # With the road to itself it may go a little wider, and misses them all.
    out, _ = decide(holes(*cluster), v=10.0, steps=12)
    assert not out.stops and abs(out.nudge.offset) <= g.low_wide + 0.05
    assert all(_wheels_clear(out.nudge, ahead, left, 0.22) for ahead, left in cluster)
    # Never a move that only trades one for another: both missed, or the line kept.
    out, _ = decide(holes((40.0, 0.6), (40.5, 1.4)), v=10.0, steps=12)
    assert not out.stops and all(_wheels_clear(out.nudge, ahead, left, 0.22) for ahead, left in [(40.0, 0.6), (40.5, 1.4)])


def test_a_pothole_beyond_junk_does_not_swing_the_line_back_across_the_lane():
    from dataclasses import replace

    # Junk in the kerb side of the lane, then a pothole out towards the middle: the curve
    # round the junk is the curve, give or take a little; no S across the lane after it.
    junk = users((THING, 20.0, -1.2, 0.0, 0.0))
    alone, _ = decide(junk, v=7.0, steps=12)
    both = replace(users((THING, 20.0, -1.2, 0.0, 0.0), (THING, 44.0, 1.9, 0.0, 0.0)), height=np.array([1.0, -0.06]))
    out, _ = decide(both, v=7.0, steps=12)
    assert not out.stops and out.nudge is not None
    line = np.array([float(out.nudge.sample(100.0 + a)[0]) for a in np.arange(0.0, 70.0, 2.0)])
    assert line.max() < alone.nudge.offset + 0.3 and line.min() > -Decider().gains.low_shift - 0.05


def test_the_edge_of_the_paving_is_a_limit_where_there_is_no_kerb():
    # Junk towards the middle, the edge of the shoulder 1.6 m from the line: not round it on
    # the grass (the car's side would be 0.4 m past the edge), but the other way.
    out, _ = decide(users((THING, 25.0, 0.9, 0.0, 0.0)), v=13.0, steps=12, kerb=lambda a, b: 1.6)
    assert out.nudge is None or out.nudge.offset > -(1.6 - 0.9) + 0.25


# ---------------------------------------------------------------------- parked vehicles
def parked(who: Known, *rows: int) -> Known:
    """``who`` with the vehicles at ``rows`` known to be parked."""
    from dataclasses import replace

    flag = np.zeros(len(who.uid))
    flag[list(rows)] = 1.0
    return replace(who, parked=flag)


def test_a_vehicle_standing_in_the_edge_of_the_lane_is_waited_behind_as_a_queue_would_be():
    out, d = decide(users((VEHICLE, 30.0, -1.3, 0.0, 0.0)), v=8.0)
    assert out.nudge is None or abs(out.nudge.offset) < 0.5


def test_one_known_to_be_parked_is_gone_round_with_a_small_curve_and_never_waited_behind():
    out, d = decide(parked(users((VEHICLE, 30.0, -1.3, 0.0, 0.0)), 0), v=8.0)
    assert not out.stops, d.reason
    assert out.nudge is not None and 0.5 < out.nudge.offset < 1.6
    assert d.reason == "going round a parked vehicle"
    # A row of them is one curve, held alongside them all.
    row = parked(users((VEHICLE, 30.0, -1.3, 0.0, 0.0), (VEHICLE, 36.0, -1.3, 0.0, 0.0), (VEHICLE, 42.0, -1.3, 0.0, 0.0)),
                 0, 1, 2)
    out, d = decide(row, v=8.0)
    assert not out.stops and d.reason == "going round parked vehicles"
    line = [float(out.nudge.sample(100.0 + a)[0]) for a in (30.0, 36.0, 42.0, 46.0)]
    assert min(line) > 0.5 and max(line) - min(line) < 0.25


def test_one_parked_clear_of_the_lane_is_driven_past_without_a_thought():
    out, _ = decide(parked(users((VEHICLE, 30.0, -2.9, 0.0, 0.0)), 0), v=8.0)
    assert left_alone(out)


def test_a_parked_vehicle_is_given_more_room_the_faster_it_is_passed():
    # On the shoulder, clear of the lane: in town it is all but ignored, at speed the car drifts wide of it.
    slow, _ = decide(parked(users((VEHICLE, 40.0, -2.9, 0.0, 0.0)), 0), v=8.0)
    fast, _ = decide(parked(users((VEHICLE, 70.0, -2.9, 0.0, 0.0)), 0), v=25.0)
    assert slow.nudge is None or abs(slow.nudge.offset) < 0.15
    assert fast.nudge is not None and 0.3 < fast.nudge.offset < 0.95 and not fast.stops
    # Nearer the lane than the car can make room for inside it: gone wider still, and slowed for.
    near, _ = decide(parked(users((VEHICLE, 70.0, -2.4, 0.0, 0.0)), 0), v=25.0)
    assert near.nudge.offset > fast.nudge.offset and near.cap is not None and near.cap < 0.0


def test_a_parked_vehicle_is_still_property_and_is_stopped_for_where_there_is_no_way_round():
    # Square in the lane with a car coming the other way: the car waits short of it.
    who = parked(users((VEHICLE, 30.0, 0.0, 0.0, 0.0), (VEHICLE, 60.0, 3.5, -10.0, 0.0)), 0)
    out, d = decide(who, v=8.0)
    assert out.stops and "parked vehicle" in d.reason
