"""Small worlds made by hand, for tests.

Each is a few hundred metres of road laid out exactly: nothing about its roads, its
hills or the way the drive goes through it is drawn at random, so a test can say
"forty metres short of the stop line" and mean the same place every time.  They are
quick to build, and a test run builds each only once (see ``tests/scenes.py``).

  test_flat           a straight, level two-lane road
  test_four_lane      the same with two lanes each way, faster
  test_hill           a straight road over a crest and through a dip
  test_bends          a level road through a right-hand bend and a left-hand one
  test_country        a winding road over rolling ground
  test_stop           a four-way stop on the level; ``_left`` and ``_right`` turn there
  test_stop_hill      a four-way stop part-way up a hill
  test_signal         a four-lane road meeting a two-lane one at traffic lights
  test_side_road      out of a side road at a stop sign, left onto the main road
  test_city           four blocks of town: kerbs, sidewalks, buildings, lights and stop signs
  test_highway        a highway past an exit and the on-ramp after it, staying on; a concrete
                      barrier stands at the edge of its shoulder from 40 m to 120 m along
  test_highway_exit   off at the exit, and right at the end of the ramp
  test_highway_on     off, straight over at the end of the ramp, and back on

Places on the map are ``(x, z)`` in metres; the main road of each runs towards +z.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..physics import Terrain
from .conventions import Convention, US
from .network import Edge, RoadNetwork, RoadSpec, resample

CELL_SIZE = 3.36
PREFIX = "test_"


# ---------------------------------------------------------------------------
# Ground and cross-sections


def _ground(width: float, depth: float, height: Optional[Callable] = None, **kwargs) -> Terrain:
    """Level ground of this size; ``height(x, z)`` shapes it."""
    kwargs.pop("relief", None)
    res = int(round(width / CELL_SIZE)) + 1
    terrain = Terrain(width=width, height=depth, res=res, height_scale=0.0, rng=np.random.default_rng(0), **kwargs)
    terrain.heights[:] = 0.0
    if height is not None:
        x = np.linspace(0.0, width, terrain.heights.shape[0])[:, None]
        z = np.linspace(0.0, depth, terrain.heights.shape[1])[None, :]
        terrain.heights[:] = height(x, z) + 0.0 * (x + z)
    return terrain


def _road(lanes: int = 2, mph: int = 30, road_class: str = "rural", **more) -> RoadSpec:
    spec = dict(road_class=road_class, lanes=lanes, lane_width=3.4, shoulder=1.0, cross_pitch=math.radians(1.5),
                embankment=0.05, ditch_width=2.0, ditch_depth=0.3, speed_mph=mph)
    spec.update(more)
    return RoadSpec(**spec)


def _street(lanes: int = 2, mph: int = 25) -> RoadSpec:
    return _road(lanes, mph, "street" if lanes <= 2 else "arterial", lane_width=3.3, shoulder=0.5,
                 embankment=0.03, ditch_width=1.5, ditch_depth=0.25)


def _ramp(mph: int = 30) -> RoadSpec:
    return _road(1, mph, "ramp", lane_width=4.3, shoulder=1.2, cross_pitch=math.radians(2.0),
                 cross_pitch_mode="bank", embankment=0.3, one_way=True)


def _line(a, b, step: float = 2.0) -> List[Tuple[float, float]]:
    return [tuple(p) for p in resample([np.asarray(a, dtype=float), np.asarray(b, dtype=float)], step)]


def _network(template: str, name: str, turns: Sequence[str] = (), lane: int = -1) -> RoadNetwork:
    network = RoadNetwork(template=template)
    network.name = name
    network.drive = {"turns": tuple(turns), "lane": lane}
    return network


def _curve(p0, d0, p1, d1) -> List[Tuple[float, float]]:
    from .templates import hermite_path

    return [tuple(p) for p in hermite_path(p0, d0, p1, d1, reach=0.33)]


# ---------------------------------------------------------------------------
# Plain roads


def straight(name: str, lanes: int = 2, mph: int = 30, length: float = 400.0, height: Optional[Callable] = None,
             shoulder: float = 1.0, **kwargs):
    terrain = _ground(120.0, length + 40.0, height, **kwargs)
    network = _network("country", name)
    road = network.add_edge(_line((60.0, 20.0), (60.0, length + 20.0)), _road(lanes, mph, shoulder=shoulder), name="road")
    network.entries = [(road.id, 1)]
    return terrain, network


def _crest_and_dip(x, z):
    # Up 6 m to a crest 150 m along, down into a dip 3 m below the start, and level again.
    return 6.0 * np.exp(-((z - 170.0) / 55.0) ** 2) - 3.0 * np.exp(-((z - 330.0) / 45.0) ** 2)


def bends(name: str, **kwargs):
    """Level: 100 m straight, a quarter turn to the right on a 45 m radius, 60 m, the same back to the left."""
    radius, step = 45.0, 2.0
    points = [np.array([70.0, 20.0])]
    heading = 0.0                                      # clockwise from +z
    def ahead(length: float, turn: float = 0.0) -> None:
        nonlocal heading
        for _ in range(int(round(length / step))):
            heading += turn * step
            points.append(points[-1] + step * np.array([math.sin(heading), math.cos(heading)]))
    ahead(100.0)
    ahead(0.5 * math.pi * radius, 1.0 / radius)
    ahead(60.0)
    ahead(0.5 * math.pi * radius, -1.0 / radius)
    ahead(100.0)
    terrain = _ground(300.0, 330.0, **kwargs)
    network = _network("country", name)
    road = network.add_edge([tuple(p) for p in points], _road(2, 35), name="road")
    network.entries = [(road.id, 1)]
    return terrain, network


def country(name: str, **kwargs):
    """A winding 45 mph road over rolling ground: bends of about 90 m, slopes of a few percent."""
    z = np.arange(20.0, 620.0 + 1e-6, 2.0)
    # (The swing grows from nothing over the first 160 m, so the road starts straight.)
    x = 110.0 + 38.0 * np.sin((z - 20.0) / 58.0) * (0.5 - 0.5 * np.cos(np.pi * np.clip((z - 20.0) / 160.0, 0.0, 1.0)))
    terrain = _ground(220.0, 640.0, lambda x, z: 4.0 * np.sin(z / 70.0) + 2.5 * np.cos(x / 45.0 + z / 110.0), **kwargs)
    network = _network("country", name)
    road = network.add_edge(list(zip(x.tolist(), z.tolist())), _road(2, 45), name="road")
    network.entries = [(road.id, 1)]
    return terrain, network


# ---------------------------------------------------------------------------
# Junctions


def cross(name: str, control: str = "all_way", lanes: int = 2, mph: int = 30, turns: Sequence[str] = (),
          slope: float = 0.0, from_side: bool = False, **kwargs):
    """A main road towards +z with a side road across it 180 m along.

    ``control`` is the junction's (``"all_way"``, ``"stop"``: the side road only, or
    ``"signal"``); ``slope`` the climb of the main road; ``from_side`` starts the drive
    on the side road, from the right of the main one.
    """
    terrain = _ground(340.0, 400.0, (lambda x, z: slope * (z - 20.0)) if slope else None, **kwargs)
    network = _network("crossroad", name, turns)
    main = network.add_edge(_line((170.0, 20.0), (170.0, 380.0)), _road(lanes, mph), name="main road")
    junction = network.add_junction("cross", main, 180.0, control=control, corner_radius=6.5, seed=11)
    legs = {}
    for side in (1, -1):
        out = main.left_at(180.0) * side
        start = main.point_at(180.0) + out * main.spec.half_road
        legs[side] = network.add_edge(_line(start, start + out * 150.0), _road(2, 30, shoulder=0.6), name="side road")
        network.attach(junction, legs[side], "start", side)
    network.entries = [(legs[-1].id, -1)] if from_side else [(main.id, 1)]
    return terrain, network


def city(name: str, turns: Sequence[str] = ("straight", "right", "left"), **kwargs):
    """Two avenues and two streets: four corners (lights, two four-way stops, a stop sign) and the blocks about them."""
    terrain = _ground(280.0, 330.0, **kwargs)
    network = _network("town", name, turns)
    avenues = [network.add_edge(_line((x, 0.0), (x, 330.0)), _street(), name="avenue") for x in (85.0, 195.0)]
    network.entries = [(avenues[0].id, 1)]
    controls = {(0, 0): "all_way", (0, 1): "signal", (1, 0): "stop", (1, 1): "all_way"}
    for row, z in enumerate((110.0, 220.0)):
        junctions = [network.add_junction("cross", avenue, z, control=controls[(row, i)], corner_radius=6.0, seed=21 + row)
                     for i, avenue in enumerate(avenues)]
        for i in range(3):
            left = avenues[i - 1] if i > 0 else None
            right = avenues[i] if i < 2 else None
            a = np.array([0.0, z]) if left is None else left.point_at(z) - left.left_at(z) * left.spec.half_road
            b = np.array([terrain.width, z]) if right is None else right.point_at(z) + right.left_at(z) * right.spec.half_road
            street = network.add_edge(_line(a, b), _street(), name="street")
            if left is not None:
                network.attach(junctions[i - 1], street, "start", -1)
            if right is not None:
                network.attach(junctions[i], street, "end", 1)
    return terrain, network


# ---------------------------------------------------------------------------
# A highway, an exit and the way back on


def highway(name: str, turns: Sequence[str] = (), **kwargs):
    """Four lanes at 60 mph towards +z.  An exit on the right 150 m along leads to a stop
    sign on a side road; the on-ramp opposite it joins the highway again 500 m on."""
    terrain = _ground(300.0, 800.0, **kwargs)
    network = _network("interchange", name, turns)
    spec = _road(4, 60, "highway", lane_width=3.6, shoulder=2.4, embankment=0.4)
    main = network.add_edge(_line((90.0, 20.0), (90.0, 780.0)), spec, name="highway")
    network.entries = [(main.id, 1)]
    from .barriers import SIDE_OFFSET, Wall

    network.walls = [Wall(edge=main.id, side=-1.0, start_s=40.0, end_s=120.0, offset=spec.half_width + SIDE_OFFSET)]
    # The side road: from 55 m right of the highway out to the edge of the map.
    s_side, taper, part = 400.0, 70.0, 60.0
    side_spec = _road(2, 35, "arterial", shoulder=0.8)
    side = network.add_edge(_line((145.0, 20.0 + s_side), (300.0, 20.0 + s_side)), side_spec, name="side road")
    terminal = network.add_junction("cross", side, 45.0, control="stop", corner_radius=8.0, seed=31)
    meet = side.point_at(45.0)
    north = np.array([0.0, 1.0])
    for leaving in (True, False):
        r_spec = _ramp()
        offset = -(spec.half_road + r_spec.half_road)
        s_far = s_side - 250.0 if leaving else s_side + 250.0
        s_near = s_far + taper if leaving else s_far - taper
        lane = [tuple(main.offset_point(s, offset)) for s in np.linspace(*((s_far, s_near) if leaving else (s_near, s_far)),
                                                                          int(taper / 2.0))]
        s_swing = s_near + part if leaving else s_near - part
        u = np.linspace(0.0, 1.0, int(part / 2.0))
        if leaving:
            swing = [tuple(p) for p in main.points_at(s_near + (s_swing - s_near) * u, offset - 13.0 * u * u)]
            tip = meet - north * side_spec.half_road
            link = _curve(swing[-1], np.subtract(swing[-1], swing[-2]) / np.linalg.norm(np.subtract(swing[-1], swing[-2])),
                          tip - north * 22.0, north)
            path = lane[:-1] + swing + link[1:] + _line(tip - north * 22.0, tip)[1:]
            ramp = network.add_edge(resample(path, 2.0), r_spec, name="off-ramp")
            split = network.add_junction("ramp", main, s_far, control="none", taper=taper)
            network.attach(split, ramp, "start", -1)
            network.attach(terminal, ramp, "end", -1)
        else:
            swing = [tuple(p) for p in main.points_at(s_swing + (s_near - s_swing) * u, offset - 13.0 * (u * u)[::-1])]
            tip = meet + north * side_spec.half_road
            link = _curve(tip + north * 22.0, north, swing[0],
                          np.subtract(swing[1], swing[0]) / np.linalg.norm(np.subtract(swing[1], swing[0])))
            path = _line(tip, tip + north * 22.0)[:-1] + link + swing[1:] + lane[1:]
            ramp = network.add_edge(resample(path, 2.0), r_spec, name="on-ramp")
            merge = network.add_junction("ramp", main, s_far, control="yield", taper=taper)
            network.attach(terminal, ramp, "start", 1)
            network.attach(merge, ramp, "end", -1)
    return terrain, network


# ---------------------------------------------------------------------------

WORLDS: Dict[str, Callable] = {
    "test_flat": lambda name, **kw: straight(name, **kw),
    "test_wide_shoulder": lambda name, **kw: straight(name, mph=45, shoulder=2.6, **kw),
    "test_four_lane": lambda name, **kw: straight(name, lanes=4, mph=45, length=500.0, **kw),
    "test_hill": lambda name, **kw: straight(name, mph=35, length=460.0, height=_crest_and_dip, **kw),
    "test_bends": bends,
    "test_country": country,
    "test_stop": lambda name, **kw: cross(name, **kw),
    "test_stop_left": lambda name, **kw: cross(name, turns=("left",), **kw),
    "test_stop_right": lambda name, **kw: cross(name, turns=("right",), **kw),
    "test_stop_hill": lambda name, **kw: cross(name, slope=0.07, **kw),
    "test_signal": lambda name, **kw: cross(name, control="signal", lanes=4, mph=40, **kw),
    "test_side_road": lambda name, **kw: cross(name, control="stop", from_side=True, turns=("left",), **kw),
    "test_city": city,
    "test_highway": highway,
    "test_highway_exit": lambda name, **kw: highway(name, turns=("exit", "right"), **kw),
    "test_highway_on": lambda name, **kw: highway(name, turns=("exit", "straight"), **kw),
}


def is_test_world(template) -> bool:
    return isinstance(template, str) and template.startswith(PREFIX)


def build(template: str, convention: Convention = US, **terrain_kwargs):
    """The terrain and road network of test world ``template``."""
    if template not in WORLDS:
        raise ValueError(f"unknown test world {template!r}; choose from {tuple(WORLDS)}")
    return WORLDS[template](template, **terrain_kwargs)


__all__ = ["WORLDS", "build", "is_test_world"]
