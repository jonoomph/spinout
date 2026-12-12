"""Traffic: vehicles and people moving through a world, without physics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.sim.roads.world import build_world
from src.sim.traffic import CYCLIST, PERSON, VEHICLE, Ego, Traffic, TrafficConfig, build_paths, traffic_config
from src.sim.traffic.render import INSTANCE_FLOATS, TrafficView, mesh_of, pose_rows
from src.sim.traffic.sim import person_model, vehicle_model

DT = 1.0 / 60.0


@pytest.fixture(scope="module")
def town():
    return build_world(np.random.default_rng(4), template="town")


@pytest.fixture(scope="module")
def crossroad():
    return build_world(np.random.default_rng(6), template="crossroad")


def far_away() -> Ego:
    return Ego(np.array([-500.0, 0.0, -500.0]), np.zeros(3), 0.0)


def run(traffic: Traffic, seconds: float, ego: Ego, each=None) -> None:
    for k in range(int(seconds / DT)):
        traffic.step(DT, k * DT, ego)
        if each is not None:
            each(k)


# -- the lines traffic follows ---------------------------------------------------


@pytest.mark.parametrize("template", ["town", "country", "interchange", "crossroad"])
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
    assert busy.summary()["vehicles"] >= 36
    assert busy.summary()["people"] >= 20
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
    run(traffic, 150.0, far_away())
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
        if k * DT < 8.0:                # those too close to stop when it changed have gone through
            return
        for i in np.where(traffic.active)[0]:
            stops = traffic.paths.stops[traffic.route[i]]
            n = int(traffic.next_stop[i])
            if n < len(stops) and stops[n].kind == "signal":
                passed.append(traffic.s[i] + traffic.half_len[i] - stops[n].s)

    run(traffic, 45.0, far_away(), note)
    assert passed and max(passed) < 1.0
    assert not [e for e in traffic.events if e["kind"] in ("ran_red_light", "ran_stop_sign")]


def test_a_chaotic_mix_breaks_the_rules(town):
    traffic = Traffic(town, TrafficConfig(density=1.0, mix="chaotic"), seed=11)
    run(traffic, 150.0, far_away())
    kinds = {event["kind"] for event in traffic.events}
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
