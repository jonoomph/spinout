"""Road network pieces: geometry, lanes, junction rules and signal timing."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.sim.roads.conventions import UK, US, get_convention
from src.sim.roads.junctions import SignalProgram, approach_for, approaches, line_back, signal_program
from src.sim.roads.network import Edge, RoadNetwork, RoadSpec, resample, smooth_path
from src.sim.roads.route import travel_lanes


def _cross_network(control: str = "stop") -> RoadNetwork:
    """A straight north-south road with a side road on each side at its middle."""
    net = RoadNetwork(template="crossroad")
    major = net.add_edge([(100.0, float(z)) for z in range(0, 401, 2)], RoadSpec(lanes=2, lane_width=3.5))
    junction = net.add_junction("cross", major, 200.0, control=control, corner_radius=6.0, seed=5)
    half = major.spec.half_road
    # Left of a northbound road is west (-x).
    west = net.add_edge([(100.0 - half - float(d), 200.0) for d in range(0, 151, 2)], RoadSpec(lanes=2))
    east = net.add_edge([(100.0 + half + float(d), 200.0) for d in range(0, 151, 2)], RoadSpec(lanes=2))
    net.attach(junction, west, "start", 1)
    net.attach(junction, east, "start", -1)
    return net


def test_edge_stations_offsets_and_locate():
    edge = Edge(0, [(0.0, 0.0), (0.0, 50.0), (0.0, 100.0)], RoadSpec())
    assert edge.length == pytest.approx(100.0)
    assert edge.point_at(25.0) == pytest.approx([0.0, 25.0])
    # Offsets are to the left of travel: heading +z, left is -x.
    assert edge.offset_point(25.0, 2.0) == pytest.approx([-2.0, 25.0])
    s, offset = edge.locate((-3.0, 60.0))
    assert s == pytest.approx(60.0)
    assert offset == pytest.approx(3.0)
    many = edge.points_at(np.array([10.0, 20.0]), -1.5)
    assert many == pytest.approx(np.array([[1.5, 10.0], [1.5, 20.0]]))


def test_smooth_path_keeps_ends_and_spacing():
    rough = [(0.0, 0.0), (50.0, 0.0), (50.0, 50.0)]
    path = np.array(smooth_path(rough, step=2.0, rounds=3))
    assert path[0] == pytest.approx(rough[0])
    assert path[-1] == pytest.approx(rough[-1])
    gaps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    assert gaps.max() < 2.1
    # The corner is rounded: no step turns more than a few degrees.
    heading = np.unwrap(np.arctan2(np.diff(path[:, 1]), np.diff(path[:, 0])))
    assert np.abs(np.diff(heading)).max() < math.radians(20.0)
    assert len(resample(rough, 5.0)) == 21


@pytest.mark.parametrize("lanes,expected", [(1, 1), (2, 1), (3, 1), (4, 2), (5, 2), (6, 3)])
def test_travel_lanes_keep_to_the_driving_side(lanes, expected):
    spec = RoadSpec(lanes=lanes, lane_width=3.0)
    right = travel_lanes(spec, 1, US)
    assert len(right) == expected
    # Keeping right: no lane is left of the centreline, the kerb lane is last.
    assert all(o <= 1e-9 for o in right)
    assert right[-1] == min(right)
    # The middle lane of an odd number is nobody's: the two directions never share one.
    back = [-o for o in travel_lanes(spec, -1, US)]
    assert lanes == 1 or not any(abs(a - b) < 1.0 for a in right for b in back)
    left = travel_lanes(spec, 1, UK)
    assert left == pytest.approx([-o for o in right])


def test_one_way_road_uses_every_lane():
    spec = RoadSpec(lanes=2, lane_width=3.0, one_way=True)
    assert travel_lanes(spec, 1, US) == pytest.approx([1.5, -1.5])
    assert spec.lanes_each_way() == (2, 0)


def test_conventions_are_looked_up_by_name():
    assert get_convention("uk").drive_side == "left"
    assert get_convention(None) is US
    assert US.side_sign == -1.0 and UK.side_sign == 1.0
    assert US.speed_to_mps(10.0) == pytest.approx(4.4704)


def test_signal_program_cycles_and_never_shows_two_greens():
    program = SignalProgram(major_green=10.0, minor_green=6.0, yellow=3.0, all_red=1.0, offset=2.5)
    assert program.cycle == pytest.approx(24.0)
    seen = {"major": set(), "minor": set()}
    for t in np.arange(0.0, 2.0 * program.cycle, 0.1):
        major, minor = program.state("major", t), program.state("minor", t)
        seen["major"].add(major)
        seen["minor"].add(minor)
        # Whenever one direction may go (or is clearing), the other is held.
        assert "red" in (major, minor)
        assert program.state("major", t + program.cycle) == major
    assert seen["major"] == seen["minor"] == {"green", "yellow", "red"}
    # Yellow always follows green, red follows yellow.
    order = [program.state("major", t) for t in np.arange(0.0, program.cycle, 0.05)]
    changes = [(a, b) for a, b in zip(order, order[1:] + order[:1]) if a != b]
    assert set(changes) == {("green", "yellow"), ("yellow", "red"), ("red", "green")}


def test_signal_program_is_fixed_by_the_junction_seed():
    a = signal_program(_cross_network("signal").junctions[0])
    b = signal_program(_cross_network("signal").junctions[0])
    assert a == b
    assert a.state_fn("major")(12.0) == a.state("major", 12.0)


@pytest.mark.parametrize(
    "control,major_stops,minor_stops",
    [("stop", None, "stop_sign"), ("all_way", "stop_sign", "stop_sign"), ("signal", "signal", "signal"), ("none", None, None)],
)
def test_who_stops_depends_on_the_junction_control(control, major_stops, minor_stops):
    net = _cross_network(control)
    found = approaches(net, net.junctions[0])
    assert len(found) == 4
    for approach in found:
        assert approach.control == (major_stops if approach.is_major else minor_stops)


def test_stop_lines_sit_before_the_corner_on_every_approach():
    net = _cross_network("all_way")
    junction = net.junctions[0]
    back = line_back(junction)
    north = approach_for(net, junction, 0, 1)
    # Northbound: mouth of the side road, then the corner, then the stop line.
    assert north.corner_s == pytest.approx(200.0 - (net.edges[1].spec.half_road + 6.0))
    assert north.line_s == pytest.approx(north.corner_s - back)
    south = approach_for(net, junction, 0, -1)
    assert south.line_s > 200.0 and south.line_s == pytest.approx(south.corner_s + back)
    leg = approach_for(net, junction, 1, -1)   # the west road, driving towards its start
    assert leg.corner_s == pytest.approx(6.0)
    assert leg.line_s == pytest.approx(6.0 + back)
    # A crosswalk pushes the line further back than a plain stop.
    assert back > line_back(_cross_network("stop").junctions[0])
