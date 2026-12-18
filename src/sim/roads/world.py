"""One call that makes a whole driving world.

    world = build_world(np.random.default_rng(seed))

gives the terrain with its roads built in, the route to drive, the plan record
for the planner, and everything that stands beside the road.  The same seed
always gives the same world.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import plan as cfg
from .assemble import BuiltNetwork, build_network
from .barriers import build_walls, plan_walls
from .conventions import Convention, US
from .furniture import Furniture, place_furniture
from .scenery import build_trees
from .roadworks import build_roadworks, plan_closures
from .streetscape import build_streetscape
from .mesh import build_network_vertices, tunnel_holes
from .network import RoadNetwork
from .route import Route, build_route, route_plan
from .templates import generate_world
from .trails import is_trail, lay_out as lay_out_trails, wear as trail_wear, TRAIL_TEMPLATES


@dataclass
class World:
    terrain: object
    network: RoadNetwork
    built: BuiltNetwork
    route: Route
    plan: Dict
    furniture: Furniture
    convention: Convention = US
    buildings: Optional[Dict] = None
    # Shifts which worn, faded or sprayed look each sign gets, world by world.
    look_seed: int = 0
    # Sidewalks, lamps, trees and tunnel lights: ``x y z nx ny nz r g b a``.
    streetscape: Optional[np.ndarray] = None
    # Things standing by the road that a car can hit: ``(kind, x, y, z)`` of each foot,
    # kind one of lamp, tree, bench, bin.  Signs and signal poles are in ``furniture``.
    sites: List[tuple] = field(default_factory=list)
    # Bushes, hedges and flower beds round homes: ``{shape: instance rows}`` (see sim/plants.py).
    plants: Dict[str, np.ndarray] = field(default_factory=dict)
    # Ponds dug in the low ground (see sim/water.py).
    ponds: List = field(default_factory=list)
    road_type: str = "asphalt"
    # Concrete walls beside the road (see barriers.py), and the boxes a car hits:
    # ``x z yaw half_len half_wid y0 y1``.
    walls: List = field(default_factory=list)
    wall_boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 7)))
    # ...and the boxes of every bridge's two parapets, the same way.
    parapet_boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 7)))
    # Power lines down the roads (see powerlines.py): their poles are in ``sites`` too.
    powerlines: Optional[object] = None
    # Snow on the roads of a snowy world, by edge id (see snow.py); None where there is none.
    snow: Optional[Dict] = None
    _meshes: Optional[Dict[str, np.ndarray]] = field(default=None, repr=False)

    def road_vertices(self) -> Dict[str, np.ndarray]:
        """Road meshes (built once, on first use)."""
        if self._meshes is None:
            self._meshes = build_network_vertices(
                self.terrain,
                self.built,
                road_color=self.plan.get("road_color", cfg.ROAD_COL),
                skirt_color=self.plan.get("skirt_color"),
                convention=self.convention,
                marks=self.road_type in ("asphalt", "concrete"),
                painted=self.road_type in ("asphalt", "concrete"),   # nobody paints lines on gravel or a trail
                trail=self.road_type if is_trail(self.road_type) else None,
                snow=self.snow,
            )
            if self.streetscape is not None and len(self.streetscape):
                self._meshes["structures"] = np.concatenate(
                    [self._meshes["structures"], self.streetscape.astype("f4").ravel()]
                )
            # Things lying in the road (see ``debris.py``) come last, so the radar can tell them.
            debris = getattr(self, "debris", None)
            if debris is not None and len(debris):
                self._meshes["structures"] = np.concatenate(
                    [self._meshes["structures"], np.asarray(debris, dtype="f4").ravel()]
                )
        return self._meshes

    # -- used by the picture tool --------------------------------------

    def meshes(self) -> List[np.ndarray]:
        """Everything as ``x y z r g b a`` triangles, for a plain preview."""
        from ..terrain import build_terrain_triangles

        road = self.road_vertices()
        out = [build_terrain_triangles(self.terrain)[0]]
        for name in ("skirt", "deck", "marks", "lines"):
            out.append(road[name].reshape(-1, 7))
        if road["relief"].size:
            out.append(road["relief"].reshape(-1, 10)[:, :7])
        for lit in (road["structures"].reshape(-1, 10), self.furniture.signal_static):
            if len(lit):
                out.append(np.hstack([lit[:, :3], lit[:, 6:10]]))
        if self.buildings is not None and len(self.buildings["vertices"]):
            verts = self.buildings["vertices"]
            out.append(np.hstack([verts[:, :3], verts[:, 6:10]]))
        out.append(self.furniture.posts.reshape(-1, 7))
        out.append(self.furniture.lamp_vertices(0.0))
        # Sign faces as flat colour cards (the preview has no textures).
        from ..signs.build import generate_sign

        cards = []
        for sign in self.furniture.signs:
            image = generate_sign(sign.kind, seed=sign.seed, text=sign.text, sign_set=self.convention.sign_set)
            pixels = np.asarray(image.convert("RGBA"), dtype=float) / 255.0
            solid = pixels[pixels[..., 3] > 0.5]
            colour = solid[:, :3].mean(axis=0) if len(solid) else np.array([1.0, 1.0, 1.0])
            cards.append(np.hstack([sign.verts.reshape(6, 5)[:, :3], np.tile([*colour, 1.0], (6, 1))]))
        if cards:
            out.append(np.vstack(cards))
        return out

    def viewpoints(self) -> List[Tuple[str, np.ndarray, np.ndarray]]:
        """Camera positions worth a picture: ``(name, eye, target)``."""
        terrain = self.terrain
        views = []
        mid = np.array([0.5 * terrain.width, 0.0, 0.5 * terrain.height])
        span = max(terrain.width, terrain.height)
        views.append(("overview", mid + np.array([-0.25 * span, 0.62 * span, -0.5 * span]), mid))

        def at(xz, y, back, up, name):
            target = np.array([xz[0], y, xz[1]])
            views.append((name, target + np.array([back[0], up, back[1]]), target))

        for junction in list(self.network.junctions.values())[:6]:
            major = self.built.edges[junction.major]
            p = major.edge.point_at(junction.major_s)
            direction = major.edge.direction_at(junction.major_s)
            y = major.height_at(junction.major_s)
            at(p, y, -direction * 38.0 + np.array([14.0, 9.0]), 22.0, f"junction{junction.id}_{junction.kind}_{junction.control}")
            at(p + direction * 6.0, y + 1.5, -direction * 34.0, 1.6, f"junction{junction.id}_driver")
        for b in self.built.edges.values():
            for k, span in enumerate(b.edge.spans):
                s = 0.5 * (span.start_s + span.end_s)
                p, direction = b.edge.point_at(s), b.edge.direction_at(s)
                left = np.array([-direction[1], direction[0]])
                y = b.height_at(s)
                if span.kind == "bridge":
                    at(p, y - 2.0, left * 55.0 - direction * 30.0, 10.0, f"edge{b.edge.id}_bridge{k}")
                else:
                    q = b.edge.point_at(span.start_s)
                    d0 = b.edge.direction_at(span.start_s)
                    at(q, b.height_at(span.start_s) + 2.0, -d0 * 40.0, 3.0, f"edge{b.edge.id}_tunnel{k}_portal")
                    at(b.edge.point_at(span.start_s + 30.0), b.height_at(span.start_s + 30.0) + 1.5, -d0 * 22.0, 0.2, f"edge{b.edge.id}_tunnel{k}_inside")
        side = self.convention.side_sign
        for k, closure in enumerate(self.network.closures):
            b = self.built.edges[closure.edge]
            d = closure.direction
            lane = closure.lane * d
            for label, back, up in (("approach", 75.0, 1.5), ("above", 30.0, 14.0)):
                s_eye = float(np.clip(closure.start_s - d * back, 2.0, b.edge.length - 2.0))
                s_to = float(np.clip(closure.start_s + d * 25.0, 2.0, b.edge.length - 2.0))
                eye, to = b.edge.offset_point(s_eye, lane), b.edge.offset_point(s_to, lane)
                views.append((
                    f"edge{b.edge.id}_closure{k}_{label}",
                    np.array([eye[0], b.height_at(s_eye) + up, eye[1]]),
                    np.array([to[0], b.height_at(s_to) + 0.8, to[1]]),
                ))
        for junction in self.network.junctions.values():
            if junction.kind != "ramp" or junction.legs[0].end != "start":
                continue
            b = self.built.edges[junction.major]
            d = int(junction.legs[0].side * side)
            off = d * side * (b.edge.spec.half_road - 0.5 * b.edge.spec.lane_width)
            s_eye = float(np.clip(junction.major_s - d * 215.0, 2.0, b.edge.length - 2.0))
            s_to = float(np.clip(junction.major_s - d * 120.0, 2.0, b.edge.length - 2.0))
            eye, to = b.edge.offset_point(s_eye, off), b.edge.offset_point(s_to, off)
            views.append((
                f"junction{junction.id}_exit_signs",
                np.array([eye[0], b.height_at(s_eye) + 1.6, eye[1]]),
                np.array([to[0], b.height_at(s_to) + 1.6, to[1]]),
            ))
        # Trees: look along the first road towards where most of them stand.
        if len(self.streetscape) and self.network.template != "town":
            b = self.built.edges[min(self.built.edges)]
            sample = self.streetscape[::30, [0, 2]]
            picks = range(0, len(b.s), max(1, len(b.s) // 60))
            best = max(picks, key=lambda i: int((np.hypot(*(sample - b.centers[i]).T) < 90.0).sum()))
            s_to = float(b.s[best])
            s_eye = float(np.clip(s_to - 70.0, 2.0, b.edge.length - 2.0))
            if s_to - s_eye > 20.0:
                eye, to = b.edge.offset_point(s_eye, -3.0), b.edge.offset_point(s_to, -3.0)
                views.append((
                    "trees",
                    np.array([eye[0], b.height_at(s_eye) + 2.2, eye[1]]),
                    np.array([to[0], b.height_at(s_to) + 2.0, to[1]]),
                ))
        return views


def _lay_sidewalks(network: RoadNetwork) -> None:
    """Give some two and three lane roads outside a town a sidewalk.

    Decided from the network itself, with a generator of its own, so the same
    network always gets the same sidewalks and nothing else about it moves.
    """
    if network.template == "town":
        return
    rng = np.random.default_rng([int(network.total_length() * 10.0) & 0x7FFFFFFF, len(network.edges), 2203])
    # Some places have hardly any, some have them on most roads.
    share = float(rng.choice([0.2, 0.45, 0.75]))
    for key in sorted(network.edges):
        edge = network.edges[key]
        spec = edge.spec
        draw = rng.random(3)
        if spec.road_class in ("highway", "ramp") or spec.lanes > 3 or draw[0] > share:
            continue
        edge.spec = replace(spec, sidewalk=float(1.8 + 0.8 * draw[1]), sidewalk_side=int(0 if draw[2] < 0.45 else (1 if draw[2] < 0.72 else -1)))


def _plant(terrain, built: BuiltNetwork, buildings: Dict, seed: int) -> Dict[str, np.ndarray]:
    """Bushes, hedges and flower beds round the homes, clear of roads and paving."""
    from scipy.spatial import cKDTree

    from ..plants import plant_buildings
    from .assemble import TOWN_SIDEWALK
    from .scenery import autumn_share

    town = built.network.template == "town"
    points, reach = [], []
    for b in built.edges.values():
        spec = b.edge.spec
        points.append(b.centers[::2])
        reach.append(np.full(len(b.centers[::2]), spec.half_width + (TOWN_SIDEWALK if town else spec.sidewalk + 1.0) + 0.6))
    points, reach = np.vstack(points), np.concatenate(reach)
    tree = cKDTree(points)

    def clear(x: float, z: float) -> bool:
        dist, idx = tree.query((x, z))
        return bool(dist > reach[idx])

    rng = np.random.default_rng(int(seed) + 9151)
    return plant_buildings(terrain, buildings.get("instances", []), rng, clear, town=town, autumn=autumn_share(seed))


def build_world(
    rng,
    template: Optional[str] = None,
    *,
    convention: Convention = US,
    road_type: str = "asphalt",
    road_friction: float = 1.0,
    road_color=None,
    skirt_color=None,
    wear: Optional[Tuple[float, float]] = None,
    buildings: bool = True,
    frozen: Optional[bool] = None,
    stay_in_lane: bool = False,
    **terrain_kwargs,
) -> World:
    """Generate, build and furnish a world.

    ``template`` is one of :data:`src.sim.roads.templates.TEMPLATES` (drawn at
    random if left out); ``wear`` is ``(bump_amp, hole_amp)`` for the road
    surface, drawn from the road type's usual range if left out.

    A trail (``road_type`` one of :data:`.trails.TRAIL_TYPES`) is a country road
    or a crossroad, drawn at random if no template is given; every road of it is
    a trail, with no sidewalks, roadworks or walls.

    On snowy ground (``terrain_type="snow"``) the roads have snow on them, and
    some worlds are frozen as well (see ``snow.py``); ``frozen`` decides, left
    out it is drawn.
    """
    trail = is_trail(road_type)
    if trail and template is None:
        names, weights = zip(*TRAIL_TEMPLATES)
        template = str(rng.choice(names, p=np.asarray(weights) / np.sum(weights)))
    terrain, network = generate_world(rng, template, convention, **terrain_kwargs)
    plain = network.drive is not None            # made by hand for tests: a clean road, nothing drawn
    if plain and wear is None:
        wear = (0.0, 0.0)
    if wear is None:
        if trail:
            wear = trail_wear(road_type, rng)
        elif road_type == "asphalt":
            wear = (float(rng.uniform(0.0, 0.02)), float(rng.uniform(0.0, 0.06)))
        elif road_type == "gravel":
            wear = (float(rng.uniform(0.05, 0.15)), float(rng.uniform(0.02, 0.08)))
        else:
            wear = (float(rng.uniform(0.05, 0.20)), float(rng.uniform(0.02, 0.08)))
    if trail and not plain:
        lay_out_trails(network, road_type)
    else:
        _lay_sidewalks(network)
    built = build_network(terrain, network, road_friction=road_friction, road_type=road_type, wear=wear)
    terrain.hole_mask = tunnel_holes(terrain, built)
    snow = None
    if terrain_kwargs.get("terrain_type") == "snow" and not plain:
        from .roadworks import network_seed
        from .snow import fill_holes, lay_banks, plan_snow, stamp_grip

        snow = plan_snow(built, network_seed(network), frozen)
        stamp_grip(terrain, built, snow, road_friction)
        lay_banks(built, snow)
        fill_holes(built, snow)
    network.closures = [] if plain or trail or stay_in_lane else plan_closures(network, convention)
    route = build_route(built, rng, terrain, convention=convention, stay_in_lane=stay_in_lane)
    plan = route_plan(built, route)
    plan["road_color"] = list(road_color) if road_color is not None else list(cfg.ROAD_COL)
    plan["skirt_color"] = list(skirt_color) if skirt_color is not None else list(terrain.color)
    plan["bump_amp"], plan["hole_amp"] = wear
    furniture = place_furniture(terrain, built, convention)
    world = World(terrain, network, built, route, plan, furniture, convention)
    world.snow = snow
    world.road_type = road_type
    world.look_seed = int(rng.integers(0, 2**30))
    world.streetscape, furniture.glow = build_streetscape(terrain, built, world.look_seed, world.sites, furniture.signs)
    world.streetscape = np.concatenate([world.streetscape, build_roadworks(built, convention)])
    if buildings:
        from ..buildings import generate_network_buildings

        world.buildings = generate_network_buildings(terrain, built, rng, furniture)
        world.plants = _plant(terrain, built, world.buildings, world.look_seed)
    # Walls keep clear of the buildings, so they come after them.
    homes = [b.center for b in (world.buildings or {}).get("instances", [])]
    world.walls = list(getattr(network, "walls", ())) if plain else [] if trail else plan_walls(built, convention, np.asarray(homes, dtype=float).reshape(-1, 2))
    wall_mesh, world.wall_boxes = build_walls(built, world.walls)
    # A bridge's parapets are as solid as the walls (see Obstacles).
    from .mesh import parapet_boxes

    world.parapet_boxes = parapet_boxes(built)
    # Room beside the line to go round things in ends at a wall, wherever it stands.
    route.narrow_for_walls(world.wall_boxes, convention)
    world.streetscape = np.concatenate([world.streetscape, wall_mesh])
    # Ponds go where nothing else is, after the buildings and before the trees.
    from ..water import dig_ponds

    world.ponds = dig_ponds(terrain, built, world.buildings, np.random.default_rng(world.look_seed + 3301))
    world.streetscape = np.concatenate(
        [world.streetscape,
         build_trees(terrain, built, world.buildings, world.look_seed, sites_out=world.sites, ponds=world.ponds)]
    )
    if not plain:
        # Power lines last: their poles keep clear of everything else.
        from .powerlines import build_powerlines

        world.powerlines = build_powerlines(terrain, built, world.look_seed, world.sites, world.buildings, world.ponds)
        world.streetscape = np.concatenate([world.streetscape, world.powerlines.mesh.astype(world.streetscape.dtype)])
    return world


__all__ = ["World", "build_world"]
