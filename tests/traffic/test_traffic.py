"""Traffic: vehicles and people moving through a world, without physics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.sim.roads.world import build_world
from src.sim.traffic import CYCLIST, PERSON, VEHICLE, Ego, Traffic, TrafficConfig, build_paths, traffic_config
from src.sim.traffic.render import INSTANCE_FLOATS, TrafficView, mesh_of, pose_rows
from src.sim.traffic.sim import WALKER_CLEAR, person_model, vehicle_model

DT = 1.0 / 60.0


@pytest.fixture(scope="module")
def town():
    return build_world(np.random.default_rng(4), template="test_city")


@pytest.fixture(scope="module")
def crossroad():
    return build_world(np.random.default_rng(6), template="test_stop")


@pytest.fixture(scope="module")
def side_road():
    """A side road that stops at a main road that does not."""
    return build_world(np.random.default_rng(6), template="test_side_road")


def far_away() -> Ego:
    return Ego(np.array([-500.0, 0.0, -500.0]), np.zeros(3), 0.0)


def run(traffic: Traffic, seconds: float, ego: Ego, each=None) -> None:
    for k in range(int(seconds / DT)):
        traffic.step(DT, k * DT, ego)
        if each is not None:
            each(k)


# -- the lines traffic follows ---------------------------------------------------


@pytest.mark.parametrize("template", ["test_city", "test_country", "test_highway", "test_stop"])
def test_every_world_has_routes_to_drive(template):
    world = build_world(np.random.default_rng(3), template=template)
    paths = build_paths(world, seed=1)
    assert paths.count >= 2
    assert (paths.length >= 60.0).all()
    # A metre between samples, a sensible limit everywhere, and no kinks.
    x, z, y, yaw = paths.sample(np.zeros(50, dtype=int), np.linspace(0.0, paths.length[0] - 1.0, 50))
    assert np.isfinite([x, z, y, yaw]).all()
    assert (paths.limit > 4.0).all() and (paths.limit < 40.0).all()
    assert (paths.bend < 0.5).all()


def test_routes_keep_to_their_own_side_of_the_road(town):
    paths = build_paths(town, seed=7)
    side = town.convention.side_sign
    edges = [e for e in town.network.edges.values() if not e.spec.one_way]
    wrong = total = 0
    for r in range(0, paths.count, 5):
        for s in np.arange(10.0, paths.length[r] - 10.0, 25.0):
            x, z, _, yaw = (float(v[0]) for v in paths.sample(np.array([r]), np.array([s])))
            for edge in edges:
                at, off = edge.locate((x, z))
                if not (2.0 < at < edge.length - 2.0) or abs(off) > edge.spec.half_width:
                    continue
                d = edge.direction_at(at)
                along = math.sin(yaw) * d[0] + math.cos(yaw) * d[1]
                if abs(along) > 0.95:
                    total += 1
                    wrong += off * math.copysign(1.0, along) * side < -1.5
                break
    assert total > 50
    assert wrong / total < 0.02


# -- how much of it ---------------------------------------------------------------


def test_density_runs_from_empty_roads_to_dozens(town):
    assert Traffic(town, TrafficConfig(density=0.0), seed=1).summary() == {"vehicles": 0, "people": 0, "models": 0}
    busy = Traffic(town, TrafficConfig(density=1.0), seed=1)
    run(busy, 1.0, far_away())
    assert busy.summary()["vehicles"] >= 15                # (four blocks: a big town holds dozens)
    assert busy.summary()["people"] >= 8
    one = Traffic(town, TrafficConfig(vehicles=1, walkers=0), seed=1)
    run(one, 1.0, far_away())
    assert one.summary()["vehicles"] == 1


def test_config_from_a_settings_value():
    rng = np.random.default_rng(0)
    assert traffic_config(None, rng) is None and traffic_config(False, rng) is None
    assert traffic_config(0.25, rng).density == 0.25
    assert traffic_config({"vehicles": 3, "mix": "chaotic"}, rng).mix == "chaotic"
    densities = [traffic_config("random", np.random.default_rng(k)).density for k in range(60)]
    assert min(densities) == 0.0 and max(densities) > 0.7          # empty roads to a crowd


def test_only_a_handful_of_meshes_are_made_however_many_drive(town):
    traffic = Traffic(town, TrafficConfig(vehicles=60, walkers=40, vehicle_models=5, walker_models=4), seed=2)
    assert len(traffic.models) == 9
    run(traffic, 0.5, far_away())
    # ...and each vehicle still has paint and a driver of its own.
    assert len(np.unique(traffic.paint.round(3), axis=0)) > 30
    assert len(np.unique(traffic.trait["headway"].round(3))) > 30


# -- how it moves -----------------------------------------------------------------


def test_same_seed_same_traffic(crossroad):
    a, b = (Traffic(crossroad, TrafficConfig(density=0.8, mix="chaotic"), seed=5) for _ in range(2))
    run(a, 20.0, far_away())
    run(b, 20.0, far_away())
    assert np.array_equal(a.x, b.x) and np.array_equal(a.v, b.v)
    other = Traffic(crossroad, TrafficConfig(density=0.8, mix="chaotic"), seed=6)
    run(other, 20.0, far_away())
    assert not np.array_equal(a.x, other.x)


def test_traffic_keeps_within_ten_mph_of_the_limit(crossroad):
    traffic = Traffic(crossroad, TrafficConfig(density=0.6), seed=3)
    over = []

    def note(k):
        on = traffic.active & (traffic.klass == VEHICLE)
        i, _ = traffic.paths.index(traffic.route[on], traffic.s[on])
        over.append(float(np.max(traffic.v[on] - traffic.paths.limit[i], initial=-99.0)))

    run(traffic, 60.0, far_away(), note)
    assert max(over) < 10.5 * 0.44704
    assert traffic.v[traffic.active].mean() > 5.0


def test_a_busy_town_keeps_flowing(town):
    traffic = Traffic(town, TrafficConfig(density=1.0), seed=7)
    run(traffic, 60.0, far_away())
    on = traffic.active
    assert on.sum() >= 0.9 * traffic.n
    assert traffic.v[on].mean() > 3.0
    assert (traffic.v[on] < 0.2).mean() < 0.45


def test_vehicles_do_not_drive_through_each_other(crossroad):
    traffic = Traffic(crossroad, TrafficConfig(density=0.8, mix="calm"), seed=4)
    overlaps = []

    def note(k):
        if k % 6:
            return
        on = np.where(traffic.active)[0]
        d = np.hypot(traffic.x[on][:, None] - traffic.x[on][None, :], traffic.z[on][:, None] - traffic.z[on][None, :])
        np.fill_diagonal(d, 99.0)
        overlaps.append(int((d < 1.2).sum()))

    run(traffic, 90.0, far_away(), note)
    assert np.mean(np.array(overlaps) > 0) < 0.02


def test_traffic_stops_behind_a_car_standing_in_its_lane(crossroad):
    traffic = Traffic(crossroad, TrafficConfig(vehicles=10, walkers=0, mix="calm"), seed=2)
    run(traffic, 2.0, far_away())
    # Stand a car 40 m ahead of one of them, on its own line.
    i = int(np.argmax(traffic.active & (traffic.paths.length[traffic.route] - traffic.s > 120.0) & (traffic.v > 5.0)))
    route, at = traffic.route[[i]], traffic.s[[i]] + 40.0
    x, z, y, yaw = (float(v[0]) for v in traffic.paths.sample(route, at))
    ego = Ego(np.array([x, y, z]), np.zeros(3), yaw)
    traffic.glance[:] = 0.0
    traffic.trait["glance_rate"][:] = 0.0            # everyone is watching the road
    closest = []
    run(traffic, 20.0, ego, lambda k: closest.append(float(np.hypot(traffic.x[i] - x, traffic.z[i] - z))))
    gap = min(closest) - traffic.half_len[i] - 0.5 * ego.length
    assert 0.3 < gap < 12.0
    assert traffic.v[i] < 0.3


def test_red_lights_and_stop_signs_are_obeyed_by_those_who_obey_them(town):
    traffic = Traffic(town, TrafficConfig(density=0.7, walkers=0), seed=9)
    run(traffic, 0.1, far_away())
    for stops in traffic.paths.stops:
        for stop in stops:
            if stop.kind == "signal":
                stop.state = lambda time: "red"
    traffic.trait["red_run"][:] = 0.0
    traffic.runs_red[:] = False
    traffic.stop_mode[:] = 0
    passed = []

    def note(k):
        # (Whoever has since joined the road obeys too.)
        traffic.stop_mode[:] = 0
        traffic.trait["red_run"][:] = 0.0
        joined = traffic.uid != note.uid
        traffic.runs_red[joined] = False
        note.uid = traffic.uid.copy()
        if k * DT < 8.0:                # those too close to stop when it changed have gone through
            return
        for i in np.where(traffic.active)[0]:
            stops = traffic.paths.stops[traffic.route[i]]
            n = int(traffic.next_stop[i])
            if n < len(stops) and stops[n].kind == "signal":
                passed.append(traffic.s[i] + traffic.half_len[i] - stops[n].s)

    note.uid = traffic.uid.copy()
    run(traffic, 45.0, far_away(), note)
    assert passed and max(passed) < 1.0
    assert not [e for e in traffic.events if e["kind"] in ("ran_red_light", "ran_stop_sign")]


def test_a_chaotic_mix_breaks_the_rules(town):
    traffic = Traffic(town, TrafficConfig(density=1.0, mix="chaotic"), seed=11)
    for _ in range(10):                                        # (until somebody does: up to 150 s)
        run(traffic, 15.0, far_away())
        kinds = {event["kind"] for event in traffic.events}
        if kinds & {"ran_red_light", "ran_stop_sign"}:
            break
    assert kinds & {"ran_red_light", "ran_stop_sign"}
    assert len(set(traffic.profile)) >= 3                      # drunk, distracted, aggressive, ...


def test_people_walk_the_sidewalks_and_cross(town):
    traffic = Traffic(town, TrafficConfig(vehicles=0, walkers=40, mix="chaotic"), seed=3)
    walks = traffic.sidewalks
    in_road = []

    def note(k):
        if k % 30 == 0:
            in_road.append(int((np.abs(traffic.wacross) < walks.half[traffic.wstretch] - 0.3).sum()))

    start = np.column_stack([traffic.wx, traffic.wz]).copy()
    run(traffic, 120.0, far_away(), note)
    moved = np.hypot(traffic.wx - start[:, 0], traffic.wz - start[:, 1])
    assert np.median(moved) > 10.0
    assert max(in_road) >= 1                       # somebody crossed
    assert np.mean(in_road) < 0.5 * traffic.wn     # but mostly they are on the paving
    assert set(np.unique(traffic.wklass)) <= {PERSON, CYCLIST}
    assert np.isfinite(traffic.wy).all()


def test_boxes_cover_vehicles_trailers_and_people(town):
    traffic = Traffic(town, TrafficConfig(vehicles=30, walkers=12), seed=5)
    run(traffic, 1.0, far_away())
    boxes = traffic.boxes()
    trailers = len(traffic.trailers()[0])
    assert len(boxes["x"]) == int(traffic.active.sum()) + trailers + traffic.wn
    assert all(np.isfinite(values).all() for values in boxes.values())
    assert set(np.unique(boxes["klass"])) <= {VEHICLE, PERSON, CYCLIST}


# -- drawing data (no GPU) ---------------------------------------------------------


def test_meshes_carry_every_pose_they_will_take():
    car, _ = mesh_of(vehicle_model(3, "sedan"))
    assert car.vertices.shape[1] == 12 and car.cycle == "wheel"
    assert car.poses.shape[1:] == (5, 3, 4)
    person, _ = mesh_of(person_model(4))
    assert person.cycle == "stride" and len(person.poses) == 49
    rider, _ = mesh_of(vehicle_model(5, "bicycle"))
    assert rider.cycle == "pedal"
    semi, trailer = mesh_of(vehicle_model(6, "semi"))
    assert trailer is not None and len(trailer.vertices) > 100
    # Paint is left to each instance: those vertices hold a shade, not a colour.
    tagged = car.vertices[car.vertices[:, 10] == 1.0]
    assert len(tagged) and np.allclose(tagged[:, 6], tagged[:, 7])


def test_pose_rows_follow_distance_and_gait():
    car, _ = mesh_of(vehicle_model(3, "sedan"))
    turn = 2.0 * math.pi * car.wheel_radius
    rows = pose_rows(car, np.array([0.0, 0.25 * turn, 0.999 * turn]))
    assert np.allclose(rows[0], [0, 1, 0]) and np.allclose(rows[1], [8, 9, 0])
    assert rows[2, 0] == 31 and rows[2, 1] == 0                 # wraps to the first pose
    person, _ = mesh_of(person_model(4))
    rows = pose_rows(person, np.array([0.5, 0.5, 0.5]), np.array([0, 1, 2]))
    assert np.allclose(rows[0], [48, 48, 0])                    # standing
    assert rows[1, 0] == 12 and rows[2, 0] == 36                # mid-stride, walking and running


def test_instances_are_only_what_is_near(town):
    traffic = Traffic(town, TrafficConfig(density=1.0), seed=7)
    run(traffic, 2.0, far_away())
    view = TrafficView(traffic)
    centre = (traffic.x[0], 0.0, traffic.z[0])
    near = view.instances(centre, radius=60.0)
    everything = view.instances(centre, radius=5000.0)
    count = lambda rows: sum(len(r) for r in rows.values())
    assert 0 < count(near) < count(everything)
    assert all(r.shape[1] == INSTANCE_FLOATS for r in everything.values())
    assert len(view.velocity) == count(everything) + 1          # slot 0 is the still world
    assert set(np.unique(view.kinds[1:])) <= {VEHICLE, PERSON, CYCLIST}


# -- stop signs: no sliding, looking before pulling out, taking turns ------------


def test_a_standing_vehicle_does_not_slide_sideways(town):
    """A vehicle moves across its lane only as it rolls forward (they used to slide while stopped)."""
    traffic = Traffic(town, TrafficConfig(density=0.9, walkers=0, mix="chaotic"), seed=3)
    run(traffic, 1.0, far_away())
    worst = []

    def note(k):
        before = note.lat
        note.lat = traffic.lat.copy()
        ok = traffic.active & (traffic.crashed <= 0.0) & (note.route == traffic.route)
        note.route = traffic.route.copy()
        allowed = 0.30 * traffic.v * DT + 1e-9
        worst.append(float(np.max(np.where(ok, np.abs(traffic.lat - before) - allowed, 0.0))))

    note.lat, note.route = traffic.lat.copy(), traffic.route.copy()
    run(traffic, 60.0, far_away(), note)
    assert max(worst) < 1e-6


def _waiting_at_a_stop_sign(traffic: Traffic, all_way: bool) -> int:
    """Run until some driver has stopped at a stop sign and waited its wait out; all else is cleared away."""
    traffic.stop_mode[:] = 0
    for k in range(int(200.0 / DT)):
        traffic.step(DT, k * DT, far_away())
        for i in np.where(traffic.active & (traffic.dwell >= 0.0) & (traffic.v < 0.2))[0]:
            stops = traffic.paths.stops[traffic.route[i]]
            stop = stops[int(traffic.next_stop[i])]
            if stop.kind == "stop_sign" and stop.all_way == all_way and traffic.paths.length[traffic.route[i]] - traffic.s[i] > 40.0:
                traffic.active[np.arange(traffic.n) != i] = False
                traffic.dwell[i] = 0.0
                return int(i)
    raise AssertionError("nobody stopped at such a stop sign")


def _crossing(traffic: Traffic, i: int, metres: float, speed: float, coming: bool = True) -> Ego:
    """The player's car ``metres`` to one side of where ``i`` will be 8 m on, driving across its way."""
    x, z, y, yaw = (float(v[0]) for v in traffic.paths.sample(traffic.route[[i]], traffic.s[[i]] + traffic.half_len[[i]] + 8.0))
    side = np.array([math.cos(yaw), 0.0, -math.sin(yaw)])
    heading = -side if coming else side
    return Ego(np.array([x, y, z]) + side * metres, heading * speed, math.atan2(heading[0], heading[2]))


def test_a_driver_at_a_stop_sign_waits_for_what_is_coming(side_road):
    traffic = Traffic(side_road, TrafficConfig(vehicles=24, walkers=0, mix="calm"), seed=5)
    i = _waiting_at_a_stop_sign(traffic, all_way=False)
    stop = traffic.paths.stops[traffic.route[i]][int(traffic.next_stop[i])]
    traffic.pushy[i] = False
    traffic._ego = far_away()
    assert traffic._may_pull_out(i, stop)
    traffic._ego = _crossing(traffic, i, 45.0, 11.0)                    # four seconds off, coming at speed
    assert not traffic._may_pull_out(i, stop)
    traffic._ego = _crossing(traffic, i, 12.0, 1.0)                     # close and creeping forward: still its road
    assert not traffic._may_pull_out(i, stop)
    traffic._ego = _crossing(traffic, i, 45.0, 11.0, coming=False)      # going away
    assert traffic._may_pull_out(i, stop)
    traffic._ego = _crossing(traffic, i, 300.0, 11.0)                   # a long way off
    assert traffic._may_pull_out(i, stop)
    # One stopped in the road is waited for, but not for ever.
    traffic._ego, traffic.ego_still = _crossing(traffic, i, 12.0, 0.0), 1.0
    assert not traffic._may_pull_out(i, stop)
    traffic.ego_still = 8.0
    assert traffic._may_pull_out(i, stop)
    # The pushy sort go for a gap the others would not.
    traffic._ego = _crossing(traffic, i, 60.0, 11.0)
    assert not traffic._may_pull_out(i, stop)
    traffic.pushy[i] = True
    assert traffic._may_pull_out(i, stop)


@pytest.fixture(scope="module")
def all_way_world():
    """A world with a junction where every road stops."""
    world = build_world(np.random.default_rng(0), template="test_stop")
    assert any(j.control == "all_way" for j in world.network.junctions.values())
    return world


def test_drivers_take_turns_where_every_road_stops(all_way_world):
    world = all_way_world
    traffic = Traffic(world, TrafficConfig(density=1.0, walkers=0, mix="calm"), seed=2)
    run(traffic, 0.1, far_away())
    traffic.stop_mode[:] = 0
    traffic.pushy[:] = False
    went, out_of_turn = [0], [0]
    before = traffic.next_stop.copy()

    def note(k):
        for i in np.where(traffic.active & (traffic.next_stop == before + 1) & (traffic.turn_at >= 0))[0]:
            went[0] += 1
            line = traffic.queue.get(int(traffic.turn_at[i]), [])
            out_of_turn[0] += bool(line) and line[0] != i
        before[:] = traffic.next_stop
        traffic.stop_mode[:] = 0                        # (whoever has since joined the road takes turns too)
        traffic.pushy[:] = False

    for _ in range(12):                                 # (until a handful have been through: up to 240 s)
        run(traffic, 20.0, far_away(), note)
        if went[0] >= 5:
            break
    assert went[0] >= 5 and out_of_turn[0] == 0
    # ...and the junction keeps flowing: nobody is left waiting for a turn that never comes.
    assert all(len(line) <= 4 for line in traffic.queue.values())


def test_the_player_gets_a_turn_and_waits_for_one(all_way_world):
    world = all_way_world
    traffic = Traffic(world, TrafficConfig(density=1.0, walkers=0, mix="calm"), seed=2)
    i = _waiting_at_a_stop_sign(traffic, all_way=True)
    traffic.pushy[i] = False
    junction = int(traffic.turn_at[i])
    stop = traffic.paths.stops[traffic.route[i]][int(traffic.next_stop[i])]
    assert traffic.queue[junction] == [i]
    # The player stops at another line of the same junction: second in the queue.
    line = next(row for row in traffic.lines if int(row[4]) == junction
                and math.hypot(row[0] - traffic.x[i], row[1] - traffic.z[i]) > 6.0)
    back = 0.5 * 4.6 + 1.0
    ego = Ego(np.array([line[0] - line[2] * back, 0.0, line[1] - line[3] * back]), np.zeros(3), math.atan2(line[2], line[3]))
    traffic._ego = ego
    traffic._turns(DT)
    assert traffic.queue[junction] == [i, -1]
    assert traffic._may_pull_out(i, stop)
    # Had the player been there first, the driver would wait for it.
    traffic.queue[junction] = [-1, i]
    assert not traffic._may_pull_out(i, stop)
    traffic.pushy[i] = True
    assert traffic._may_pull_out(i, stop)               # ...unless it is the sort that just goes


def test_most_drivers_take_turns_and_some_do_not(town):
    shares = {}
    for mix in ("calm", "normal", "chaotic"):
        pushy = []
        for seed in (1, 2, 3, 4):                       # (a small town holds few at a time: several lots of them)
            traffic = Traffic(town, TrafficConfig(vehicles=60, walkers=0, mix=mix), seed=seed)
            run(traffic, 0.1, far_away())               # drivers are chosen as their vehicles are put on the road
            pushy.append(traffic.pushy)
        shares[mix] = float(np.concatenate(pushy).mean())
    assert shares["calm"] < shares["normal"] < shares["chaotic"]
    assert 0.15 < shares["normal"] < 0.45


def test_at_the_end_of_a_block_people_cross_the_side_street_and_carry_on(town):
    from src.sim.traffic.sim import CORNER, CORNER_WAIT

    traffic = Traffic(town, TrafficConfig(vehicles=12, walkers=40), seed=3)
    walks = traffic.sidewalks
    # Nearly every end of a block has a way on, over the street that crosses it.
    ways = traffic.onward[~walks.yard]
    assert (ways[:, :, 0] >= 0).mean() > 0.6
    centre = np.array([walks.cx.mean(), 0.0, walks.cz.mean()])
    ego = Ego(centre, np.zeros(3), 0.0)
    seen, landed, steps = {}, [], []
    before = traffic.wstate.copy()

    def look(k):
        now = traffic.wstate
        lead = traffic.wleader < 0                               # company follows its leader over
        for i in np.where(lead & (now == CORNER) & (before != CORNER))[0]:
            seen[i] = (int(traffic.wcorner[i, 6]), float(np.hypot(traffic.wcorner[i, 3] - traffic.wcorner[i, 0],
                                                                   traffic.wcorner[i, 4] - traffic.wcorner[i, 1])))
        for i in np.where(lead & (now != CORNER) & (before == CORNER))[0]:
            if i in seen:
                landed.append((int(traffic.wstretch[i]), seen[i][0]))
        steps.append(np.hypot(traffic.wvx, traffic.wvz)[(now == CORNER)].max(initial=0.0))
        before[:] = now

    for _ in range(10):                                          # (until enough have crossed: up to 150 s)
        run(traffic, 15.0, ego, look)
        if len(seen) >= 10 and landed:
            break
    assert len(seen) >= 10                                       # a lively town, not empty streets
    assert all(5.0 < length < 32.0 for _, length in seen.values()), sorted(seen.values())
    assert landed and all(now == meant for now, meant in landed), landed   # on along the next stretch
    assert max(steps) < 7.0                                      # walked (or run) over, not jumped


def test_brake_lights_do_not_flicker(town):
    traffic = Traffic(town, TrafficConfig(vehicles=30, walkers=0), seed=5)
    ego = far_away()
    was, held, quick, switches = traffic.brake_light.copy(), np.zeros(traffic.n), [0], [0]

    def look(k):
        now = traffic.brake_light
        changed = now != was
        quick[0] += int((changed & (held > 0.0) & (held < 0.3)).sum())
        switches[0] += int(changed.sum())
        held[:] = np.where(changed, 0.0, held + DT)
        was[:] = now

    run(traffic, 60.0, ego, look)
    assert switches[0] > 30
    assert quick[0] <= 0.03 * switches[0]


def test_people_walking_together_go_round_corners_at_a_walk(town):
    # Company keeps its place beside its leader; when the leader turns a corner they come
    # round after, at a walking pace, not swung sideways (which looks like running into the road).
    traffic = Traffic(town, TrafficConfig(vehicles=0, walkers=60), seed=8)
    walks = traffic.sidewalks
    ego = Ego(np.array([walks.cx.mean(), 0.0, walks.cz.mean()]), np.zeros(3), 0.0)
    follower = np.where(traffic.wleader >= 0)[0]
    assert len(follower) >= 3
    worst = [0.0]

    def look(k):
        if k < 10:
            return
        of = traffic.wleader[follower]
        mine = np.hypot(traffic.wvx[follower], traffic.wvz[follower])
        theirs = np.hypot(traffic.wvx[of], traffic.wvz[of])
        near = np.hypot(traffic.wx[follower] - traffic.wx[of], traffic.wz[follower] - traffic.wz[of]) < 6.0
        worst[0] = max(worst[0], float(np.max(np.where(near, mine - theirs, 0.0))))

    run(traffic, 120.0, ego, look)
    assert worst[0] < 0.9


# -- turn signals ------------------------------------------------------------------


def test_routes_signal_each_turn_the_right_way_in_good_time_and_cancel_after(town):
    # Where a route swings through a junction, the signal is on the side it turns to well before
    # (the swing is found up to 25 m early), and off again a little way past the end of the turn.
    paths = build_paths(town, seed=7)
    turns = good = cancelled = 0
    for r in range(paths.count):
        b, n = int(paths.base[r]), int(paths.length[r])
        yaw, signal = paths.yaw[b:b + n], paths.signal[b:b + n]
        k = 40
        while k < n - 70:
            swing = yaw[k + 25] - yaw[k]
            if abs(swing) < 1.2:
                k += 1
                continue
            turns += 1
            # Yaw grows turning right; the signal is +1 for left.
            side = -1 if swing > 0 else 1
            before = signal[k - 10:k]
            good += bool(np.all(before == side))
            cancelled += bool(np.all(signal[k + 45:k + 70] != side) or np.any(np.abs(np.diff(yaw[k + 30:k + 70])) > 0.02))
            k += 60
    assert turns >= 10
    assert good >= 0.9 * turns, (good, turns)
    assert cancelled >= 0.9 * turns, (cancelled, turns)


def test_vehicles_show_their_signals_blinking_and_the_driver_sees_them(town):
    from src.sim.truth import boxes_of

    traffic = Traffic(town, TrafficConfig(vehicles=40, walkers=0), seed=3)
    ego = Ego(np.array([-1e6, 0.0, -1e6]), np.zeros(3), 0.0)
    shown, lit_frames, frames = 0, 0, 0
    for k in range(int(30.0 / DT)):
        traffic.step(DT, k * DT, ego)
        on = traffic.signal != 0
        shown = max(shown, int(on.sum()))
        frames += int(on.sum())
        lit_frames += int((traffic.lamps() != 0).sum())
        # Only in a direction it signals, and only while it signals.
        assert np.all(traffic.lamps()[~on] == 0)
        assert np.all(np.isin(traffic.lamps()[on], [0]) | (traffic.lamps()[on] == traffic.signal[on]))
    assert shown >= 2
    # Lit about half the time: they blink.
    assert 0.35 < lit_frames / frames < 0.65
    env = type("E", (), {"traffic": traffic})()
    boxes = boxes_of(env)
    assert "signal" in boxes and len(boxes["signal"]) == len(boxes["x"])


def test_corner_lamps_of_a_car_are_its_turn_signals_and_the_middle_ones_are_not():
    from src.sim.traffic.render import HEAD_SIGNAL, TAIL_SIGNAL

    mesh, _ = mesh_of(vehicle_model(11, "sedan"))
    tags, x = mesh.vertices[:, 10], mesh.vertices[:, 0]
    for tag in (HEAD_SIGNAL, TAIL_SIGNAL):
        lamps = tags == tag
        assert (x[lamps] < -0.3).any() and (x[lamps] > 0.3).any()
    motorbike, _ = mesh_of(vehicle_model(11, "motorcycle"))
    assert not np.isin(motorbike.vertices[:, 10], [HEAD_SIGNAL, TAIL_SIGNAL]).any()


def test_nobody_walks_or_rides_into_the_players_car(town):
    # Whoever is crossing, with the car standing square across their way two metres on, stops short of it
    # (a hand's width off its side: by a car that stands still people may pass that near).
    traffic = Traffic(town, TrafficConfig(vehicles=0, walkers=40, mix="chaotic"), seed=3)
    for k in range(int(120.0 / DT)):
        traffic.step(DT, k * DT, far_away())
        crossing = np.flatnonzero((traffic.wstate == 2) & (traffic.wleader < 0) & (np.hypot(traffic.wvx, traffic.wvz) > 0.5))
        if crossing.size:
            break
    else:
        raise AssertionError("nobody crossed")
    i = int(crossing[0])
    way = np.array([traffic.wvx[i], traffic.wvz[i]]) / math.hypot(traffic.wvx[i], traffic.wvz[i])
    middle = np.array([traffic.wx[i], traffic.wz[i]]) + way * (2.0 + 0.5 * 1.8)
    side_on = math.atan2(way[1], -way[0])                      # the car's side to them
    ego = Ego(np.array([middle[0], 0.0, middle[1]]), np.zeros(3), side_on)
    gaps = []
    run(traffic, 6.0, ego, lambda k: gaps.append(float(traffic._ego_gap(traffic.wx[[i]], traffic.wz[[i]], traffic.wradius[[i]])[0])))
    assert min(gaps) > 0.1


def test_a_vehicle_does_not_drive_into_a_car_standing_turned_with_its_nose_in_the_lane(crossroad):
    # The player's car stands 40 m on, beside the lane and turned 30 degrees across it, its corner
    # in the way: the vehicle stops short of it rather than driving on along its line into it.
    traffic = Traffic(crossroad, TrafficConfig(vehicles=10, walkers=0, mix="calm"), seed=2)
    run(traffic, 2.0, far_away())
    i = int(np.argmax(traffic.active & (traffic.paths.length[traffic.route] - traffic.s > 120.0) & (traffic.v > 5.0)))
    x, z, y, yaw = (float(v[0]) for v in traffic.paths.sample(traffic.route[[i]], traffic.s[[i]] + 40.0))
    left = np.array([-math.cos(yaw), 0.0, math.sin(yaw)])
    ego = Ego(np.array([x, y, z]) + left * (traffic.lat[i] + 2.8), np.zeros(3), yaw + math.radians(30.0))
    traffic.glance[:] = 0.0
    traffic.trait["glance_rate"][:] = 0.0            # everyone is watching the road
    nearest = []

    def note(k):
        fx, fz = math.sin(traffic.yaw[i]), math.cos(traffic.yaw[i])
        a = np.repeat(np.linspace(-1.0, 1.0, 9), 2) * traffic.half_len[i]
        b = np.tile([-1.0, 1.0], 9) * traffic.half_wid[i]
        nearest.append(float(np.min(traffic._ego_gap(traffic.x[i] + a * fx + b * fz, traffic.z[i] + a * fz - b * fx, 0.0))))

    run(traffic, 20.0, ego, note)
    assert min(nearest) > 0.2
    assert traffic.v[i] < 0.3


def test_people_keep_off_the_road_a_creeping_car_is_about_to_cover(town):
    # By a car standing still people may pass close in front of its bumper; but one creeping up
    # to its stop (a few centimetres a second) will be there a while later, and they keep out of that.
    traffic = Traffic(town, TrafficConfig(vehicles=0, walkers=40, mix="calm"), seed=3)
    run(traffic, 1.0, far_away())
    i = int(np.flatnonzero(traffic.wklass == PERSON)[0])
    front = 0.5 * 4.6
    to_x, to_z = traffic.wx.copy(), traffic.wz.copy()
    traffic.wx[i], traffic.wz[i] = 2.5, front + 0.6         # off to the side, well clear
    to_x[i], to_z[i] = 0.0, front + 0.43 + 0.12             # a step to 12 cm before the bumper
    traffic._ego = Ego(np.zeros(3), np.zeros(3), 0.0)
    assert not traffic._into_ego(to_x, to_z)[i]
    traffic._ego = Ego(np.zeros(3), np.array([0.0, 0.0, 0.05]), 0.0)
    assert traffic._into_ego(to_x, to_z)[i]


def test_a_bicycle_is_reckoned_as_long_as_it_is(town):
    # A bike pointed at the side of the car, its front wheel 20 cm off it: near enough to stop
    # short, though the rider in the middle of it is a metre away.
    traffic = Traffic(town, TrafficConfig(vehicles=0, walkers=40, mix="calm"), seed=3)
    run(traffic, 1.0, far_away())
    bikes = np.flatnonzero(traffic.wklass == CYCLIST)
    if not bikes.size:
        traffic.wklass[0] = CYCLIST
        bikes = np.array([0])
    i = int(bikes[0])
    traffic._ego = Ego(np.zeros(3), np.zeros(3), 0.0)             # facing +z, its side towards +x
    traffic.wx[i], traffic.wz[i], traffic.wyaw[i] = 0.9 + 0.85 + 0.2, 0.0, -0.5 * math.pi
    gap = traffic._person_gap(traffic.wx, traffic.wz, 0.0)[i]
    assert gap < WALKER_CLEAR


# -- on the sidewalk: riders, and nobody turning or stopping in an instant --------------------


def _sidewalk_steps(world, seconds: float = 90.0, seed: int = 5, walkers: int = 50):
    """A town's sidewalks run for ``seconds`` near the player, every step kept."""
    traffic = Traffic(world, TrafficConfig(vehicles=0, walkers=walkers, walker_models=24), seed=seed)
    pts = np.asarray(world.route.points)
    p = pts[len(pts) // 3]
    ego = Ego(np.array([p[0], 0.0, p[1]]), np.zeros(3), 0.0)
    keep = {k: [] for k in ("wx", "wz", "wyaw", "wspeed", "wstate", "wdir", "wleader", "wdown")}

    def note(_):
        for k in keep:
            keep[k].append(np.array(getattr(traffic, k), copy=True))

    run(traffic, seconds, ego, note)
    return traffic, {k: np.asarray(v) for k, v in keep.items()}


def test_some_on_the_sidewalk_ride_scooters_and_boards_and_keep_to_the_paving(town):
    traffic, _ = _sidewalk_steps(town, 20.0)
    boards = np.where(traffic.wboard)[0]
    assert len(boards) >= 2 and all(traffic.wklass[i] == CYCLIST for i in boards)
    assert not traffic.sidewalks.yard[traffic.wstretch[boards]].any()
    assert (traffic.wradius[boards] < 0.55).all() and (traffic.whalf[boards] < 0.8).all()
    boxes = traffic.boxes()
    mine = np.isin(boxes["uid"], traffic.wuid[boards])
    assert mine.any() and (boxes["half_len"][mine] < 0.8).all()


def test_nobody_on_the_sidewalk_goes_backwards_or_turns_about_in_an_instant(town):
    traffic, s = _sidewalk_steps(town)
    vx, vz = np.diff(s["wx"], axis=0) / DT, np.diff(s["wz"], axis=0) / DT
    speed = np.hypot(vx, vz)
    real = speed < 15.0                             # (not someone put down again far off)
    lead = s["wleader"][1:] < 0
    fx, fz = np.sin(s["wyaw"][1:]), np.cos(s["wyaw"][1:])
    backwards = real & lead & (speed > 0.25) & ((vx * fx + vz * fz) < -0.3 * speed)
    assert backwards.sum() <= 0.0005 * backwards.size, int(backwards.sum())
    # Turning back at the end of a walk, they had come (nearly) to a stand first.
    flipped = (s["wdir"][1:] != s["wdir"][:-1]) & (s["wstate"][1:] == 0) & (s["wstate"][:-1] == 0) & lead
    steps, who = np.where(flipped)
    assert len(steps) >= 3
    assert (s["wspeed"][steps, who] < 0.2).all()
    # And they turn round no quicker than a person can step round.
    turn = np.abs((np.diff(s["wyaw"], axis=0) + np.pi) % (2.0 * np.pi) - np.pi) / DT
    assert turn[real & lead].max() <= 4.0 + 1e-6


def test_speed_comes_and_goes_and_a_stopped_rider_puts_a_foot_down(town):
    traffic, s = _sidewalk_steps(town)
    lead = s["wleader"][1:] < 0
    change = np.abs(np.diff(s["wspeed"], axis=0)) / DT
    moved = np.hypot(np.diff(s["wx"], axis=0), np.diff(s["wz"], axis=0)) < 0.5
    # No one jumps from a walk to a stand (or back): a quick step's worth at most.
    assert np.percentile(change[lead & moved], 99.9) < 7.0
    riders = traffic.wklass == CYCLIST
    stopped = (s["wspeed"] < 0.05) & riders
    assert (s["wdown"][-1][stopped[-1]] > 0.0).all() or not stopped[-1].any()
    long_stop = stopped[-60:].all(axis=0)
    assert (s["wdown"][-1][long_stop] > 0.99).all()


@pytest.mark.parametrize("kind", ["cyclist", "kick_scooter", "e_scooter", "skateboard", "onewheel"])
def test_wheels_keep_their_size_however_the_poses_are_blended(kind):
    """The game draws a pose between two baked ones by blending their matrices: a wheel turned
    far between the two would shrink and swell (pulse) as it went, or as a foot went down."""
    from src.sim.actors.people import random_cyclist
    from src.sim.traffic.sim import Model, board_model

    if kind == "cyclist":
        spec, rider = random_cyclist(5)
        model = Model("cyclist", CYCLIST, spec.length, 0.6, 1.75, spec, (rider,), mass_kg=90.0)
        wheels = [w.bone for w in __import__("src.sim.actors.vehicles", fromlist=["x"]).build_vehicle(spec).wheels]
    else:
        model = board_model(3, kind)
        wheels = [1, 2]
    mesh, _ = mesh_of(model)
    travelled = np.linspace(0.0, 7.3, 157)
    for gait in (1, 2):
        for down in (0.0, 0.3, 0.5, 0.8, 1.0):
            rows = pose_rows(mesh, travelled, np.full(len(travelled), gait), np.full(len(travelled), down))
            for r0, r1, b in rows:
                m = (1.0 - b) * mesh.poses[int(r0)] + b * mesh.poses[int(r1)]
                for bone in wheels:
                    scale = np.linalg.norm(m[bone, :, :3], axis=0)
                    assert scale.min() > 0.985, (gait, down, r0, r1, b, scale)


def test_indexing_preserves_material_and_pose_seams():
    from src.sim.traffic.render import _indexed

    model, _ = mesh_of(person_model(4))
    rows = model.vertices
    vertices, indices = _indexed(rows)
    np.testing.assert_array_equal(vertices[indices], rows)
    assert vertices.nbytes + indices.nbytes < rows.nbytes


def test_culling_keeps_partial_and_reflected_actors():
    from src.sim.traffic.render import _visible

    positions = np.array([[0, 0, 0], [1.1, 0, 0], [0, 1.5, 0], [0, 0, -2]])
    camera = np.eye(4)
    camera[1, 3] = 0.5
    radii = np.full(4, 0.25)
    assert _visible(positions, radii, camera, 1).tolist() == [True, True, False, False]
    assert _visible(positions, radii, camera, -1).tolist() == [True, True, True, False]
