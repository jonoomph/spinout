"""Traffic: vehicles on the roads and people on the sidewalks, without physics.

    traffic = Traffic(world, TrafficConfig(density=0.6), seed=3)
    traffic.step(dt, time, ego)          # once per simulation step

Each vehicle is a point on a route of its own (see ``paths.py``) with a speed
and a sideways offset; everything about all of them is held in arrays and
moved together.  A few times a second each one looks along its route for
whatever is, or soon will be, in its way (another vehicle, the player's car,
a person, a stop line) and from then on follows the nearest with the
"intelligent driver" car-following rule.  Its driver's traits (``actors/
traits.py``) set how fast, how close, how attentive and how law-abiding it is.

People walk the sidewalks of a town, wait for a gap, and cross: over the street they are
on, or, at the end of a block, over the side street to carry on along the next one.  Some
ride bicycles, scooters, electric scooters, skateboards or one-wheeled boards along them.
Nobody on the sidewalk changes speed or way at once: they speed up and slow down, slow to a
stop at the end of a stretch, and turn round where they stand (a rider with a foot down)
before setting off the other way.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Sequence, Dict, List, Optional, Tuple

import numpy as np

from ..fast import clip
from ..actors.boards import POWERED, loop_length, random_board_rider
from ..actors.people import PersonSpec, random_cyclist, random_group, random_motorcyclist, random_person_spec, stride_length
from ..actors.traits import MIXES, random_cyclist_traits, random_driver, random_walker
from ..actors.vehicles import CAR_PAINTS, FLEET_PAINTS, VEHICLE_MIX, VehicleSpec, _paint, random_vehicle_spec
from ..indicators import lit
from .parked import Parked, park
from .paths import PathTable, Sidewalks, build_paths, build_sidewalks

# What a thing is, as radar and lidar report it (continuing ``ranging.py``'s kinds).  Someone on a
# scooter, a skateboard or a one-wheel is a cyclist too: a rider on wheels.
VEHICLE, PERSON, CYCLIST = 4, 5, 6
# How those on the sidewalk change speed and turn: on foot, on a bicycle, on a board.
#   speeding up, slowing down [m/s^2]; turning where they stand [rad/s]; sideways in a bend [m/s^2]
WALKER_MOVES = {"person": (1.2, 1.6, 2.4, 4.0), "cyclist": (1.0, 1.8, 2.0, 2.2), "board": (0.8, 1.5, 2.4, 2.0)}
FOOT_DOWN_RATE = 2.5                  # how fast a stopping rider puts a foot down, and lifts it [1/s]

PARKED_AIR = 0.4                      # metres a driver leaves beside a parked vehicle
PARKED_MOST = 1.1                     # ...and the furthest over in the lane it goes to
PERCEIVE_EVERY = 3                    # steps between one driver's looks at the road
LOOK_STEP = 4.0                       # metres between the points looked at
LOOK_COUNT = 18
AHEAD = np.array([0.0, 0.7, 1.4, 2.1])   # seconds ahead others are expected at
LIMIT_AHEAD = np.arange(0.0, 260.0, 10.0)   # metres ahead the speed limit is read at
CROSSING_COS = math.cos(math.radians(35.0))
NEAR_EGO = 150.0                      # metres within which a collision between others is acted out
WALK, WAIT, CROSS, STAND, IDLE = 0, 1, 2, 3, 4     # IDLE: stopping a while in the yard
CORNER_WAIT, CORNER = 5, 6    # at the end of a block, waiting to cross the side street; crossing it
GRAVITY = 9.81
EGO = -1                              # the player's car, in a junction's queue
PULL_OUT_REACH = 26.0                 # metres of its way ahead a driver at a stop sign checks before pulling out
PULL_OUT_MARGIN = 3.0                 # seconds clear of anything coming that it wants
TURN_CLEAR = 10.0                     # metres past the line at which the next in the queue may go
TURN_PATIENCE = 10.0                  # seconds the others wait for whoever's turn it is
PUSHY = {"calm": 0.15, "normal": 0.30, "chaotic": 0.50}   # the share of drivers who go out of turn
PUSHY_MARGIN = 0.4                    # seconds clear of anything coming that such a driver settles for
EGO_CLEAR = 0.3                       # metres a vehicle keeps between its side and the player's car, passing
EGO_LOOK_S = 1.5                      # seconds ahead a vehicle checks its own way is clear of the player's car
EGO_BESIDE = 0.8                      # metres: alongside the player's car nearer than this, a vehicle steers no nearer
WALKER_AHEAD_S = 1.0  # seconds of the player's car's travel ahead of it that nobody on foot or on a bike steps into
WALKER_CLEAR = 0.4                   # metres nobody on foot or on a bike steps nearer the player's car than
WALKER_STILL_CLEAR = 0.03            # ...when it is standing still: they pass in front of it this near (the rings are wider than a bike)
EGO_STILL = 0.3                      # m/s: the player's car slower than this is standing still
EGO_STILL_ENDS = 0.4                 # m: how far in from each end of it that is (a corner is rounded closer)
WALKER_STILL_AHEAD_S = 6.0           # ...and the seconds of its creeping on that they keep out of
BIKE_RING, BIKE_RING_AT = 0.43, 0.55  # m: a bicycle's ends, as rings this wide this far from its middle
WALKER_BOX_RING = 0.43               # m: the ring round someone on foot's box (0.6 m square) as the car meets it
SIDEWAYS_PER_FORWARD = 0.12   # a vehicle moves sideways at most this share of its forward speed (about 7 degrees off its heading)


@dataclass
class TrafficConfig:
    """How much traffic, and how well it behaves.

      density: 0 (empty roads) to 1 (busy); sets the counts below when they are left out
      people: the same for people alone (left out: as ``density``), so that
        empty roads need not mean empty sidewalks
      vehicles, walkers: how many of each
      mix: ``"calm"``, ``"normal"`` or ``"chaotic"``: how common bad driving is
      vehicle_models, walker_models: how many different meshes are drawn
        (each is repainted for every vehicle or person that uses it)
    """

    density: float = 0.5
    people: Optional[float] = None
    vehicles: Optional[int] = None
    walkers: Optional[int] = None
    mix: str = "normal"
    vehicle_models: int = 14
    walker_models: int = 12


def traffic_config(value, rng) -> Optional[TrafficConfig]:
    """A :class:`TrafficConfig` from what a config file may say: ``None``/``False``
    (no traffic), ``True``, ``"random"``, a density, or a mapping of fields."""
    if value is None or value is False:
        return None
    if isinstance(value, TrafficConfig):
        return value
    if value is True:
        return TrafficConfig()
    if value == "random":
        # A fifth of drives have the road to themselves; the rest run from one car to a crowd.
        density = 0.0 if rng.random() < 0.2 else float(rng.beta(1.2, 1.6))
        mix = str(rng.choice(["calm", "normal", "chaotic"], p=[0.25, 0.55, 0.20]))
        # People are about whatever the traffic: there is always someone at home or on the street.
        return TrafficConfig(density=density, mix=mix, people=float(rng.uniform(0.35, 1.0)))
    if isinstance(value, (int, float)):
        return TrafficConfig(density=float(value))
    return TrafficConfig(**dict(value))


@dataclass
class Model:
    """One mesh of traffic and what the simulation needs to know of it."""

    kind: str
    klass: int
    length: float
    width: float
    height: float
    spec: Optional[VehicleSpec] = None
    people: Tuple[PersonSpec, ...] = ()
    trailer: Optional[VehicleSpec] = None
    hitch: float = 0.0                 # where a trailer couples, along the vehicle from its middle
    rear: float = 0.0                  # how far behind its middle the back of it all is
    mass_kg: float = 1500.0


@dataclass
class Ego:
    """The player's car as traffic sees it."""

    position: np.ndarray               # x, y, z
    velocity: np.ndarray               # x, y, z
    yaw: float
    length: float = 4.6
    width: float = 1.8


def stride_rate(person: PersonSpec, gait: str, speed: float) -> float:
    """Strides a second ``person`` takes at ``speed``, so that their feet do not slide."""
    body = SimpleNamespace(spec=person, rig={"hip_y": (0.50 if person.age == "child" else 0.53) * person.height})
    return speed / stride_length(body, gait, speed)


def vehicle_model(seed: int, kind: str) -> Model:
    """A vehicle of ``kind`` (with its rider, on two wheels) as traffic holds it."""
    return _vehicle_model(seed, kind)


def person_model(seed: int) -> Model:
    """Someone on foot."""
    person = random_person_spec(seed)
    return Model("person", PERSON, 0.5, 0.5, person.height, people=(person,), mass_kg=75.0 * person.build)


def board_model(seed: int, kind: Optional[str] = None) -> Model:
    """Someone on a scooter, electric scooter, skateboard or one-wheel (``boards.BOARD_KINDS``)."""
    spec, person = random_board_rider(seed, kind)
    return Model("board", CYCLIST, spec.length, 0.5, person.height + spec.deck_top, spec, (person,),
                 mass_kg=75.0 * person.build + 10.0)


def _vehicle_model(seed: int, kind: str) -> Model:
    if kind == "motorcycle":
        spec, rider, passenger = random_motorcyclist(seed)
        people = (rider,) + ((passenger,) if passenger is not None else ())
        return Model(kind, VEHICLE, spec.length, 0.8, 1.7, spec, people, rear=0.5 * spec.length, mass_kg=spec.mass_kg + 80.0)
    if kind == "bicycle":
        spec, rider = random_cyclist(seed)
        return Model(kind, CYCLIST, spec.length, 0.6, 1.75, spec, (rider,), rear=0.5 * spec.length, mass_kg=90.0)
    spec = random_vehicle_spec(seed, kind)
    model = Model(kind, VEHICLE, spec.length, spec.width, spec.height, spec, rear=0.5 * spec.length, mass_kg=spec.mass_kg)
    if spec.trailer is not None:
        model.trailer = spec.trailer
        model.hitch = -0.5 * spec.length + (1.5 if spec.opts["axles"] == 3 else 0.9) + 0.15
        model.rear = -model.hitch + spec.trailer.length - 0.95
        model.mass_kg += spec.trailer.mass_kg
    return model


class Traffic:
    """All the vehicles and people of a world.  See the module docstring."""

    def __init__(self, world, config: Optional[TrafficConfig] = None, seed: int = 0, parked=None) -> None:
        self.config = config = config or TrafficConfig()
        if config.mix not in MIXES:
            raise ValueError(f"unknown mix {config.mix!r}; choose from {tuple(MIXES)}")
        self.world = world
        self.rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 5501])
        self.seed = int(seed)
        self.paths: PathTable = build_paths(world, seed)
        self.sidewalks: Optional[Sidewalks] = build_sidewalks(world, seed)
        self.side = float(world.convention.side_sign)        # -1 where traffic keeps right
        self.width, self.height = float(world.terrain.width), float(world.terrain.height)
        self.time = 0.0
        self.tick = 0
        self.events: List[dict] = []                         # what went wrong lately, for labels

        town = self.town = world.network.template == "town"
        roads = world.network.total_length()
        count = config.vehicles
        if count is None:
            count = int(round(float(clip(config.density, 0.0, 1.0)) * min(64.0, roads / 60.0)))
            if config.density > 0.0:
                count = max(count, 1)
        walkers = config.walkers
        if walkers is None:
            walks = self.sidewalks
            busy = float(clip(config.density if config.people is None else config.people, 0.0, 1.0))
            if walks is None or busy <= 0.0:
                walkers = 0
            elif town:
                # A town with traffic always has people about.
                walkers = max(int(round((0.3 + 0.7 * busy) * min(80.0, walks.total / 45.0))), 16)
            else:
                # Out of town: people at home, and on what sidewalk there is.
                homes, paved = int(walks.yard.sum()), float(np.sum((walks.hi - walks.lo)[~walks.yard]))
                walkers = int(clip(round((0.6 + 0.6 * busy) * (1.3 * homes + paved / 22.0)), min(8, 2 * walks.count), 48))
        self._models(int(count), int(walkers), town)
        self._init_vehicles(int(count))
        self._init_walkers(int(walkers) if self.sidewalks is not None else 0)
        # Vehicles left at the side of the road (``parked``: a level of ``parked.LEVELS``, "random", or none).
        self.parked: Parked = park(world, self.seed, parked, self.models, _vehicle_model)
        self._ego = Ego(np.array([-1e6, 0.0, -1e6]), np.zeros(3), 0.0)
        self._placed_all = False
        # Stop signs: every line there is (for knowing when the player waits at one),
        # and at junctions where every road stops, who is waiting in the order they came.
        lines = [(float(x), float(z), math.sin(float(yaw)), math.cos(float(yaw)), stop.junction, stop.all_way)
                 for r in range(self.paths.count) for stop in self.paths.stops[r] if stop.kind == "stop_sign"
                 for x, z, _, yaw in [self.paths.sample(np.array(r), np.array(stop.s))]]
        self.lines = np.unique(np.round(np.array(lines, dtype=float).reshape(-1, 6), 1), axis=0)
        # Every stop line of the map, signs and signals: where it is, the way it faces, and which
        # approach it is for.  What the car's driver knows of each is for ``sightline.py`` to say.
        seen, self.control_lines, self.control_refs = set(), [], []
        for r in range(self.paths.count):
            for stop in self.paths.stops[r]:
                x, z, _, yaw = self.paths.sample(np.array(r), np.array(stop.s))
                row = (round(float(x), 1), round(float(z), 1), round(math.sin(float(yaw)), 2), round(math.cos(float(yaw)), 2))
                if row not in seen:
                    seen.add(row)
                    self.control_lines.append(row)
                    self.control_refs.append(stop.ref)
        self.control_lines = np.array(self.control_lines, dtype=float).reshape(-1, 4)
        self.queue: Dict[int, List[int]] = {}
        self.queue_since: Dict[int, float] = {}
        self.ego_at_line = (-1, False)                       # the junction whose line the player waits at, if all stop
        self.ego_still = 0.0                                 # seconds the player's car has stood still
        self.ego_turn: Optional[Tuple[int, float, float]] = None   # the queue it is in, and the line it joined at
        self.scripted = False                                # people moved by a scenario, not by _walk

    # -- what there is --------------------------------------------------------

    def _models(self, vehicles: int, walkers: int, town: bool) -> None:
        rng = self.rng
        mix = dict(VEHICLE_MIX)
        mix["bicycle"] = 0.09 if town else 0.04
        if town:
            mix["semi"] *= 0.4
        kinds = list(mix)
        weights = np.array([mix[k] for k in kinds])
        self.models: List[Model] = []
        for _ in range(min(vehicles, self.config.vehicle_models)):
            kind = kinds[int(rng.choice(len(kinds), p=weights / weights.sum()))]
            self.models.append(_vehicle_model(int(rng.integers(1 << 30)), kind))
        self.vehicle_models = len(self.models)
        # People: singles, and now and then someone on a bicycle.
        self.walker_models: List[int] = []
        for k in range(min(walkers, self.config.walker_models)):
            seed = int(rng.integers(1 << 30))
            # One in four rides a bicycle, where there is paving to ride on, and about one in six
            # a scooter or a board.
            paving = not bool(np.all(self.sidewalks.yard))
            if k % 4 == 3 and paving:
                spec, rider = random_cyclist(seed)
                model = Model("cyclist", CYCLIST, spec.length, 0.6, 1.75, spec, (rider,), mass_kg=90.0)
            elif k % 6 == 1 and paving:
                model = board_model(seed)
            else:
                person = random_person_spec(seed)
                model = Model("person", PERSON, 0.5, 0.5, person.height, people=(person,), mass_kg=75.0 * person.build)
            self.walker_models.append(len(self.models))
            self.models.append(model)

    def _init_vehicles(self, n: int, models: Optional[Sequence[int]] = None) -> None:
        self.n = n
        f = lambda value=0.0: np.full(n, value, dtype=float)
        self.route, self.model = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)
        self.active = np.zeros(n, dtype=bool)
        self.s, self.v, self.acc, self.lat, self.lat_bias = f(), f(), f(), f(), f()
        self.x, self.y, self.z, self.yaw, self.pitch, self.roll = f(), f(), f(), f(), f(), f()
        self.vx, self.vz = f(), f()
        self.odo = f()                                        # metres rolled, for turning the wheels
        self.paint, self.paint2 = np.zeros((n, 3)), np.zeros((n, 3))
        self.half_len, self.rear, self.half_wid = f(2.3), f(2.3), f(0.9)
        self.klass = np.full(n, VEHICLE, dtype=np.int64)
        # What each driver last saw: the gap to and speed of what it follows, and the
        # nearest thing it must stop for.
        self.lead_gap, self.lead_v, self.wall, self.v0 = f(1e3), f(), f(1e3), f(10.0)
        self.lead_side, self.oncoming, self.stuck, self.push = f(), np.zeros(n, dtype=bool), f(), f()
        self.stop_wall = f(1e3)
        self.turn = f()                                       # how fast its road is turning it [rad/s]
        self.turn_at = np.full(n, -1, dtype=np.int64)         # the all-way stop it is queued at, and
        self.turn_line = f()                                  # ...where on its route that stop's line is
        self.at_line = np.zeros(n, dtype=bool)
        self.pushy = np.zeros(n, dtype=bool)                  # goes when it likes at a stop sign, turn or no turn
        self.next_stop = np.zeros(n, dtype=np.int64)
        self.dwell, self.runs_red = f(-1.0), np.zeros(n, dtype=bool)
        self.glance, self.phantom, self.swerve = f(), f(), f()
        self.crashed, self.retry, self.pull = f(), f(), f()
        self.brake_light = np.zeros(n, dtype=bool)
        self.signal = np.zeros(n, dtype=np.int8)             # turn signal on: +1 left, -1 right
        self.signal_on = f()                                  # ...for how long [s]
        self.signals = np.ones(n, dtype=bool)                 # whether the driver uses them at all
        self._brake_off = np.zeros(n)            # how long each has been off the brake [s]
        self.wander_phase = self.rng.uniform(0.0, 2.0 * math.pi, (n, 2))
        self.trait: Dict[str, np.ndarray] = {name: f() for name in (
            "offset", "accel", "decel", "max_brake", "corner", "headway", "min_gap", "reaction", "wander",
            "wander_period", "glance_rate", "glance_s", "phantom_rate", "rolling", "red_run", "cap", "distraction")}
        self.stop_mode = np.zeros(n, dtype=np.int64)          # 0 full, 1 rolling, 2 run
        self.profile: List[str] = ["ordinary"] * n
        self.uid = np.arange(n, dtype=np.int64)
        self._next_uid = n
        for i in range(n):
            self.model[i] = int(self.rng.integers(self.vehicle_models)) if models is None else int(models[i])
            m = self.models[self.model[i]]
            self.half_len[i], self.rear[i], self.half_wid[i], self.klass[i] = 0.5 * m.length, m.rear, 0.5 * m.width, m.klass
        # Discs standing in for each vehicle (and its trailer) when others look for it.
        owner, offset = [], []
        for i in range(n):
            reach = self.half_len[i] + self.rear[i]
            count = max(2, int(math.ceil(reach / (2.0 * self.half_wid[i] * 1.3))) + 1)
            for off in np.linspace(self.half_len[i] - self.half_wid[i], -self.rear[i] + self.half_wid[i], count):
                owner.append(i)
                offset.append(off)
        self.disc_owner = np.asarray(owner, dtype=np.int64)
        self.disc_off = np.asarray(offset, dtype=float)
        self.disc_x, self.disc_z = np.zeros(len(owner)), np.zeros(len(owner))

    def _new_driver(self, i: int) -> None:
        rng = self.rng
        seed = int(rng.integers(1 << 30))
        m = self.models[self.model[i]]
        t = self.trait
        if m.kind == "bicycle":
            c = random_cyclist_traits(seed, m.people[0], self.config.mix)
            values = dict(offset=0.0, accel=1.0, decel=1.8, max_brake=4.5, corner=0.25, headway=1.2, min_gap=1.0,
                          reaction=0.9, wander=c.wobble_m, wander_period=5.0, glance_rate=0.3, glance_s=0.6,
                          phantom_rate=0.0, rolling=2.5, red_run=1.0 - c.stops_at_red, cap=c.cruise_mps, distraction=0.0)
            self.stop_mode[i] = 0 if rng.random() < c.stops_at_signs else 1
            self.profile[i] = c.profile
            self.lat_bias[i] = self.side * 1.3
        else:
            d = random_driver(seed, m.kind, self.config.mix)
            # Nobody cruises more than ten miles an hour either side of the limit.
            values = dict(offset=float(clip(d.speed_offset_mph, -10.0, 9.0)) * 0.44704, accel=d.accel_mps2, decel=d.decel_mps2,
                          max_brake=d.max_brake_mps2, corner=d.corner_g, headway=d.headway_s, min_gap=d.min_gap_m,
                          reaction=d.reaction_s, wander=d.wander_m, wander_period=d.wander_period_s,
                          glance_rate=d.glance_per_min / 60.0, glance_s=d.glance_s,
                          phantom_rate=d.phantom_brake_per_hour / 3600.0, rolling=d.rolling_mps,
                          red_run=d.red_run_per_light, cap=1e3, distraction=d.distraction)
            self.stop_mode[i] = {"full": 0, "rolling": 1, "run": 2}[d.stop_sign]
            self.profile[i] = d.profile
            self.lat_bias[i] = 0.25 * self.side if m.kind == "motorcycle" and rng.random() < 0.5 else 0.0
        for name, value in values.items():
            t[name][i] = value
        # Most drivers take their turn at a stop sign; some just go.  (Chance of the driver's own, so
        # that nothing else about the traffic changes with it.)
        self.pushy[i] = np.random.default_rng([seed, 7717]).random() < PUSHY.get(self.config.mix, 0.3)
        # A few never signal (and nobody on a bicycle does here).
        self.signals[i] = m.kind != "bicycle" and np.random.default_rng([seed, 7718]).random() < 0.93
        spec = m.spec
        table = FLEET_PAINTS if m.kind in ("van", "step_van", "box_truck") else CAR_PAINTS
        if m.people:
            # On two wheels: the machine's paint and the rider's top.
            self.paint[i] = spec.paint if rng.random() < 0.3 else _paint(rng, CAR_PAINTS)[1]
            self.paint2[i] = random_person_spec(seed).top
        else:
            self.paint[i] = spec.paint if rng.random() < 0.25 else _paint(rng, table)[1]
            cargo = spec.trailer.opts["cargo"] if spec.trailer is not None else spec.opts.get("cargo", self.paint[i])
            self.paint2[i] = cargo if rng.random() < 0.4 else _paint(rng, FLEET_PAINTS)[1]
        self.uid[i] = self._next_uid
        self._next_uid += 1

    # -- placing --------------------------------------------------------------

    def _place(self, i: int, first: bool) -> bool:
        """Put vehicle ``i`` on a route clear of the player and of the others."""
        rng, paths, ego = self.rng, self.paths, self._ego
        borders = np.where(paths.at_border)[0]
        for attempt in range(12):
            if not first and len(borders) and attempt < 8:
                r = int(borders[rng.integers(len(borders))])
                s = self.rear[i] + 2.0
            else:
                r = int(rng.integers(paths.count))
                s = float(rng.uniform(self.rear[i] + 2.0, max(self.rear[i] + 3.0, paths.length[r] - 40.0)))
            if paths.length[r] < s + 30.0:
                continue
            x, z, _, _ = paths.sample(np.array([r]), np.array([s]))
            x, z = float(x[0]), float(z[0])
            if math.hypot(x - ego.position[0], z - ego.position[2]) < (45.0 if first else 90.0) + self.rear[i]:
                continue
            # Not beside something parked: it would start with a wing in it.
            parked = getattr(self, "parked", None)
            if parked is not None and len(parked) and (np.hypot(parked.x - x, parked.z - z) < 12.0 + self.rear[i]).any():
                continue
            others = self.active.copy()
            others[i] = False
            if others.any():
                clear = 9.0 + self.rear[i] + self.rear[others] + 0.5 * self.v[others]
                if (np.hypot(self.x[others] - x, self.z[others] - z) < clear).any():
                    continue
            self.route[i], self.s[i] = r, s
            self._new_driver(i)
            i_, _ = paths.index(np.array([r]), np.array([s]))
            limit = float(paths.limit[i_[0]])
            self.v[i] = min(self.trait["cap"][i], max(3.0, 0.75 * (limit + self.trait["offset"][i]))) * (1.0 if first else 0.8)
            self.acc[i] = self.lat[i] = self.swerve[i] = self.phantom[i] = self.glance[i] = self.crashed[i] = 0.0
            self.stuck[i] = self.push[i] = 0.0
            self.oncoming[i] = False
            self.lead_gap[i] = self.wall[i] = self.stop_wall[i] = 1e3
            self.dwell[i] = -1.0
            if self.turn_at[i] >= 0:
                self._leave(int(self.turn_at[i]), i)
                self.turn_at[i] = -1
            stops = paths.stops[r]
            self.next_stop[i] = next((k for k, stop in enumerate(stops) if stop.s > s + self.half_len[i]), len(stops))
            self.runs_red[i] = rng.random() < self.trait["red_run"][i]
            self.active[i] = True
            self.x[i], self.z[i] = x, z
            return True
        self.active[i] = False
        self.retry[i] = 1.5
        self.x[i] = self.z[i] = -1e6
        return False

    # -- put there on purpose (a scene: see ``src.sim.scenario``) -----------------

    def put_drivers(self, x, z, speed, cap=None, kinds=None, seed: int = 0) -> None:
        """Vehicles driving from chosen places, in place of any drawn at random.

        Each starts in the lane nearest ``(x, z)``, going that lane's way at ``speed``, and
        keeps to no more than its ``cap`` [m/s] where one is given (0: it stands where it is).
        From there it drives as any other does.  Traffic's own lines run down one lane each
        way; a place in another lane of the road is kept to as a set distance to the side.
        """
        n = len(x)
        first = len(self.models)
        for k in range(n):
            self.models.append(_vehicle_model(int(seed) * 131 + 17 * k + 7, kinds[k] if kinds else "sedan"))
        self._init_vehicles(n, models=range(first, first + n))
        paths = self.paths
        for i in range(n):
            at = int(np.argmin(np.hypot(paths.x - float(x[i]), paths.z - float(z[i]))))
            r = int(np.searchsorted(paths.base, at, side="right")) - 1
            s = float(clip(at - paths.base[r], self.rear[i] + 1.0, paths.length[r] - 2.0))
            self.route[i], self.s[i] = r, s
            self._new_driver(i)
            self.v[i] = float(speed[i])
            if cap is not None and cap[i] is not None:
                self.trait["cap"][i] = float(cap[i])
            # An ordinary, attentive driver: what a scene is about is where it is and how fast.
            for name in ("wander", "glance_rate", "phantom_rate", "distraction", "offset"):
                self.trait[name][i] = 0.0
            self.pushy[i], self.stop_mode[i], self.runs_red[i] = False, 0, False
            stops = paths.stops[r]
            self.next_stop[i] = next((k for k, stop in enumerate(stops) if stop.s > s + self.half_len[i]), len(stops))
            self.lead_gap[i] = self.wall[i] = self.stop_wall[i] = 1e3
            self.active[i] = True
            px, pz, _, yaw = (float(c[0]) for c in paths.sample(np.array([r]), np.array([s])))
            aside = -(float(x[i]) - px) * math.cos(yaw) + (float(z[i]) - pz) * math.sin(yaw)
            if abs(aside) > 0.5:
                self.lat[i] = self.lat_bias[i] = aside
            self.x[i], self.z[i] = px, pz
        self._placed_all = True
        self._poses()

    def leave_parked(self, kinds, x, z, y, yaw, hazard, seed: int = 0) -> None:
        """Vehicles left standing at chosen places, in place of any drawn at random."""
        n = len(kinds)
        first = len(self.models)
        for k, kind in enumerate(kinds):
            self.models.append(_vehicle_model(int(seed) * 977 + 31 * k + 5, kind))
        models = [self.models[first + k] for k in range(n)]
        paint = np.array([m.spec.paint for m in models], dtype=float).reshape(n, 3)
        f = lambda values: np.asarray(values, dtype=float)
        self.parked = Parked(x=f(x), y=f(y), z=f(z), yaw=f(yaw), roll=np.zeros(n),
                             model=np.arange(first, first + n, dtype=np.int64), paint=paint, paint2=paint.copy(),
                             half_len=f([0.5 * m.length for m in models]), half_wid=f([0.5 * m.width for m in models]),
                             hazard=np.asarray(hazard, dtype=bool), row=np.arange(n, dtype=np.int64),
                             takes=np.zeros(n), on_route=np.ones(n, dtype=bool), level="some")

    # -- one step -------------------------------------------------------------

    def step(self, dt: float, time: float, ego: Optional[Ego] = None) -> None:
        """Move everything on by ``dt`` seconds; ``ego`` is the player's car."""
        if ego is not None:
            # (How fast it is turning, from its heading step to step: where it is going next.)
            was = self._ego
            if dt > 0.0 and was.position[0] > -1e5:
                turn = (ego.yaw - was.yaw + math.pi) % (2.0 * math.pi) - math.pi
                self._ego_turn = min(max(turn / dt, -1.5), 1.5)
            self._ego = ego
        self.time = float(time)
        if not self._placed_all:
            for i in range(self.n):
                self._place(i, True)
            self._placed_all = True
            self._poses()
        if self.n:
            self._events(dt)
            # A third of the drivers look at the road each step, so the cost is even.
            self._perceive(np.arange(self.tick % PERCEIVE_EVERY, self.n, PERCEIVE_EVERY))
            if self.tick % PERCEIVE_EVERY == 0:
                self._collisions()
            self._turns(dt)
            self._stops(dt)
            self._drive(dt)
            self._poses()
            self._signals(dt)
        if self.wn and not self.scripted:
            self._gather()
            self._walk(dt)
        self.tick += 1

    def _signals(self, dt: float) -> None:
        """Turn signals on where each route turns or changes lane, off once it has."""
        table = self.paths.signal
        if len(table) == 0:
            return
        at, _ = self.paths.index(self.route, self.s)
        want = np.where(self.active & self.signals, table[at], 0).astype(np.int8)
        self.signal_on = np.where((want != 0) & (want == self.signal), self.signal_on + dt, 0.0)
        self.signal = want

    def _round_parked(self) -> Tuple[np.ndarray, np.ndarray]:
        """How far to one side, at least and at most, each vehicle must keep to pass what is parked beside its lane."""
        p = self.parked
        least, most = np.full(self.n, -np.inf), np.full(self.n, np.inf)
        if not len(p) or not self.n:
            return least, most
        fx, fz = np.sin(self.yaw)[:, None], np.cos(self.yaw)[:, None]
        dx, dz = p.x[None, :] - self.x[:, None], p.z[None, :] - self.z[:, None]
        ahead = dx * fx + dz * fz
        across = -dx * fz + dz * fx + self.lat[:, None]                 # from its lane's own line
        reach = self.half_len[:, None] + p.half_len[None, :]
        near = self.active[:, None] & (ahead > -reach - 3.0) & (ahead < reach + 6.0 + 2.0 * self.v[:, None])
        room = self.half_wid[:, None] + p.half_wid[None, :] + PARKED_AIR
        low = np.where(near & (across <= 0.0), across + room, -np.inf).max(axis=1)
        high = np.where(near & (across > 0.0), across - room, np.inf).min(axis=1)
        # (No further than a lane allows: what is right in its way is braked for by whoever is behind it.)
        return np.where(low > 0.0, np.minimum(low, PARKED_MOST), least), np.where(high < 0.0, np.maximum(high, -PARKED_MOST), most)

    def hazard_lamps(self) -> np.ndarray:
        """Whether each parked vehicle's hazard lights are lit this moment."""
        p = self.parked
        return p.hazard & lit(self.time + 0.37 * np.arange(len(p)))

    def lamps(self) -> np.ndarray:
        """Which way each vehicle's signal lamps are lit this moment (+1 left, -1 right, 0 dark)."""
        return np.where(lit(self.signal_on), self.signal, 0).astype(np.int8)

    def _events(self, dt: float) -> None:
        rng, t = self.rng, self.trait
        on = self.active & (self.crashed <= 0.0)
        self.glance = np.maximum(self.glance - dt, 0.0)
        self.phantom = np.maximum(self.phantom - dt, 0.0)
        roll = rng.random((2, self.n))
        look_away = on & (self.glance <= 0.0) & (roll[0] < t["glance_rate"] * dt)
        self.glance[look_away] = t["glance_s"][look_away] * rng.uniform(0.6, 1.4, int(look_away.sum()))
        brake = on & (self.phantom <= 0.0) & (roll[1] < t["phantom_rate"] * dt) & (self.v > 6.0)
        if brake.any():
            self.phantom[brake] = rng.uniform(1.0, 2.5, int(brake.sum()))
            for i in np.where(brake)[0]:
                self.events.append({"time": self.time, "kind": "phantom_brake", "uid": int(self.uid[i])})
        waiting = ~self.active
        if waiting.any():
            self.retry[waiting] -= dt
            for i in np.where(waiting & (self.retry <= 0.0))[0]:
                self._place(int(i), False)

    def _perceive(self, rows: np.ndarray) -> None:
        """Drivers ``rows`` look along their routes: what to follow, what to give way to, how fast to go."""
        paths, t, ego = self.paths, self.trait, self._ego
        n = len(rows)
        look = np.arange(LOOK_COUNT) * LOOK_STEP + 0.5 * LOOK_STEP
        ps = (self.s[rows] + self.half_len[rows])[:, None] + look[None, :]
        route = self.route[rows][:, None]
        valid = ps < paths.length[self.route[rows]][:, None]
        px, pz, _, pyaw = paths.sample(route, ps)
        dir_x, dir_z = np.sin(pyaw), np.cos(pyaw)
        lat = self.lat[rows][:, None]
        px, pz = px - dir_z * lat, pz + dir_x * lat
        v = self.v[rows][:, None]
        accel, decel = t["accel"][rows][:, None], t["decel"][rows][:, None]

        # Speed: the limit, the driver's own margin over it, and the bends ahead.
        i_now, _ = paths.index(self.route[rows], self.s[rows])
        i_look, _ = paths.index(route, ps)
        bend_speed = np.sqrt(t["corner"][rows][:, None] * GRAVITY / np.maximum(paths.bend[i_look], 2e-4))
        reach = np.sqrt(bend_speed ** 2 + 2.0 * decel * look[None, :])
        # ...and a lower limit further on is slowed for before it is reached.
        i_far, _ = paths.index(route, self.s[rows][:, None] + LIMIT_AHEAD[None, :])
        # (Never slower than a crawl, unless it is kept slower: a scene's car held still.)
        posted = np.maximum(np.minimum(2.5, t["cap"][rows][:, None]),
                            np.minimum(paths.limit[i_far] + t["offset"][rows][:, None], t["cap"][rows][:, None]))
        # (The limit may change anywhere in the ten metres before a reading.)
        room = np.maximum(LIMIT_AHEAD - 10.0, 0.0)[None, :]
        cruise = np.sqrt(posted ** 2 + 1.6 * decel * room).min(axis=1)
        self.v0[rows] = np.minimum(cruise, reach.min(axis=1))

        # Everything that could be in the way, now and a little ahead: vehicles
        # (as discs along their length), the player's car and people.
        owner = self.disc_owner
        qs = self.s[owner, None] + self.disc_off[:, None] + self.v[owner, None] * AHEAD[None, :]
        qx, qz, _, qyaw = paths.sample(self.route[owner, None], qs)
        qdx, qdz = np.sin(qyaw), np.cos(qyaw)
        qx, qz = qx - qdz * self.lat[owner, None], qz + qdx * self.lat[owner, None]
        gone = ~self.active[owner]
        qx[gone], qz[gone] = -1e6, -1e6
        self.disc_x, self.disc_z = qx[:, 0].copy(), qz[:, 0].copy()
        e_fx, e_fz = math.sin(ego.yaw), math.cos(ego.yaw)
        e_speed = math.hypot(ego.velocity[0], ego.velocity[2])
        e_off = np.array([0.33, 0.0, -0.33]) * ego.length
        ex = ego.position[0] + e_fx * e_off[:, None] + ego.velocity[0] * AHEAD[None, :]
        ez = ego.position[2] + e_fz * e_off[:, None] + ego.velocity[2] * AHEAD[None, :]
        if e_speed > 0.5:
            e_fx, e_fz = ego.velocity[0] / e_speed, ego.velocity[2] / e_speed
        wx = self.wx[:, None] + self.wvx[:, None] * AHEAD[None, :]
        wz = self.wz[:, None] + self.wvz[:, None] * AHEAD[None, :]
        ones = lambda count, value: np.full((count, len(AHEAD)), value)
        ax = np.concatenate([qx, ex, wx])
        az = np.concatenate([qz, ez, wz])
        adx = np.concatenate([qdx, ones(3, e_fx), ones(self.wn, 0.0)])
        adz = np.concatenate([qdz, ones(3, e_fz), ones(self.wn, 0.0)])
        radius = np.concatenate([self.half_wid[owner], np.full(3, 0.5 * ego.width), self.wradius])
        speed = np.concatenate([self.v[owner], np.full(3, e_speed), np.hypot(self.wvx, self.wvz)])
        who = np.concatenate([owner, np.full(3, -1), np.full(self.wn, -2)])

        # Pair each driver only with what is near enough to matter to it.
        person = who == -2
        lead_gap, lead_v, lead_side = np.full(n, 1e3), np.zeros(n), np.zeros(n)
        wall, oncoming = np.full(n, 1e3), np.zeros(n, dtype=bool)
        far = LOOK_COUNT * LOOK_STEP + self.half_len[rows][:, None] + 6.0 + speed[None, :] * AHEAD[-1]
        apart = np.hypot(ax[None, :, 0] - self.x[rows][:, None], az[None, :, 0] - self.z[rows][:, None])
        ri, oj = np.nonzero((apart < far) & (who[None, :] != rows[:, None]))
        if len(ri):
            pair = np.arange(len(ri))
            starts = np.flatnonzero(np.r_[True, ri[1:] != ri[:-1]])       # pairs come grouped by driver
            drivers = ri[starts]
            px, pz, dir_x, dir_z, valid = px[ri], pz[ri], dir_x[ri], dir_z[ri], valid[ri]
            rad, on_foot, their_speed, them = radius[oj], person[oj], speed[oj], who[oj]
            reach_r = self.half_wid[rows][ri] + rad + 0.25 + 0.4 * on_foot
            v = self.v[rows][ri]
            root = np.maximum(2.0 * np.sqrt(t["accel"][rows] * t["decel"][rows]), 0.1)[ri]
            headway, min_gap = t["headway"][rows][ri], t["min_gap"][rows][ri]
            pair_wall = np.full(len(ri), 1e3)
            for k, tau in enumerate(AHEAD):
                rel_x = ax[oj, k][:, None] - px
                rel_z = az[oj, k][:, None] - pz
                along = rel_x * dir_x + rel_z * dir_z
                side = rel_z * dir_x - rel_x * dir_z                              # left of the route is positive
                hit = (np.abs(along) <= 0.5 * LOOK_STEP + 0.01) & (np.abs(side) < reach_r[:, None]) & valid
                gap = np.where(hit, look[None, :] + along - rad[:, None], 1e3)
                at = gap.argmin(axis=1)                                         # the sample it is met at
                gap = gap[pair, at]
                cos = adx[oj, k] * dir_x[pair, at] + adz[oj, k] * dir_z[pair, at]
                if k == 0:
                    # What is there now: follow it at the speed it is making along this route.
                    v_obs = np.where(on_foot, 0.0, np.maximum(their_speed * cos, 0.0))
                    want = min_gap + np.maximum(0.0, v * headway + v * (v - v_obs) / root)
                    term = np.where(gap < 900.0, (want / np.maximum(gap, 0.3)) ** 2, 0.0)
                    best = np.lexsort((-term, ri))[starts]                      # each driver's most pressing
                    has = term[best] > 0.0
                    lead_gap[drivers] = np.where(has, gap[best], 1e3)
                    lead_v[drivers] = np.where(has, v_obs[best], 0.0)
                    lead_side[drivers] = np.where(has, side[best, at[best]], 0.0)
                    oncoming[drivers] = has & (cos[best] < -0.5) & ~on_foot[best]
                else:
                    # What will be there: give way to whatever crosses and gets there first, and to people.
                    crossing = (cos < CROSSING_COS) | on_foot
                    mine_time = gap / np.maximum(v, 2.0)
                    both_slow = (v < 0.6) & (their_speed < 0.6)
                    first = np.where(both_slow, them < rows[ri], tau < mine_time - 0.3)
                    first = first | on_foot | ((them == -1) & (tau < mine_time + 0.3))
                    pair_wall = np.minimum(pair_wall, np.where(crossing & first & (gap < 900.0), gap, 1e3))
            wall[drivers] = np.minimum.reduceat(pair_wall, starts)
        # The player's car straight ahead of the vehicle itself, whatever its route says: through
        # a turn, part way out of its lane, or straddling the line between lanes, it is stopped
        # for or followed, not driven into or squeezed past.
        ahead, left, along_speed, _, across = self._ego_from(rows)
        reach = self.half_wid[rows] + across + EGO_CLEAR
        there = (np.abs(left) < reach) & (ahead > -self.half_len[rows]) \
            & (ahead < self.v[rows] * EGO_LOOK_S + 4.0) & (ahead < lead_gap)
        lead_gap = np.where(there, np.maximum(ahead, 0.05), lead_gap)
        lead_v = np.where(there, np.maximum(along_speed, 0.0), lead_v)
        lead_side = np.where(there, left, lead_side)
        # A driver looking away keeps what it last saw.
        seeing = (self.glance[rows] <= 0.0) & self.active[rows]
        rows = rows[seeing]
        self.lead_gap[rows], self.lead_v[rows] = lead_gap[seeing], lead_v[seeing]
        self.lead_side[rows], self.wall[rows] = lead_side[seeing], wall[seeing]
        self.oncoming[rows] = oncoming[seeing]

    def _stops(self, dt: float) -> None:
        """Stop signs and signals: the line each vehicle has to stop at, if any."""
        paths, t, rng = self.paths, self.trait, self.rng
        self.at_line = self.stop_wall < 900.0                 # as of the last step: has a line of its own to stop at
        self.stop_wall[:] = 1e3
        for i in np.where(self.active)[0]:
            stops = paths.stops[self.route[i]]
            k = int(self.next_stop[i])
            if k >= len(stops):
                continue
            stop = stops[k]
            gap = stop.s - (self.s[i] + self.half_len[i])
            if gap > 90.0:
                continue
            passed = gap < -1.5
            if stop.kind == "signal":
                state = stop.state(self.time) if stop.state is not None else "green"
                if state == "green" or self.runs_red[i] or gap < -0.3:
                    pass
                elif state == "yellow" and self.v[i] ** 2 / (2.0 * max(gap, 0.5)) > 1.3 * t["decel"][i]:
                    pass                                         # too close to stop for it: carry on
                else:
                    self.stop_wall[i] = max(gap, 0.0)
                if passed and state == "red" and self.runs_red[i]:
                    self.events.append({"time": self.time, "kind": "ran_red_light", "uid": int(self.uid[i])})
            elif self.stop_mode[i] == 2:
                if passed:
                    self.events.append({"time": self.time, "kind": "ran_stop_sign", "uid": int(self.uid[i])})
            elif self.dwell[i] >= 0.0:
                self.dwell[i] = max(self.dwell[i] - dt, 0.0)
                # Waited long enough: go when it is its turn and nothing is coming.
                if self.dwell[i] > 0.0 or not self._may_pull_out(i, stop):
                    self.stop_wall[i] = max(gap, 0.0)
                else:
                    passed = True
            else:
                self.stop_wall[i] = max(gap, 0.0)
                rolling = self.stop_mode[i] == 1
                if (self.v[i] < 0.4 and gap < 3.0) or (rolling and self.v[i] < t["rolling"][i] and gap < 5.0):
                    self.dwell[i] = 0.0 if rolling else float(rng.uniform(0.6, 2.2))
                    if stop.all_way and self.turn_at[i] != stop.junction:
                        self._join(stop.junction, i)
                        self.turn_at[i], self.turn_line[i] = stop.junction, stop.s
            if passed:
                self.next_stop[i] = k + 1
                self.dwell[i] = -1.0
                self.runs_red[i] = rng.random() < t["red_run"][i]

    # -- whose turn it is ------------------------------------------------------

    def _join(self, junction: int, who: int) -> None:
        line = self.queue.setdefault(junction, [])
        if who not in line:
            line.append(who)
            if len(line) == 1:
                self.queue_since[junction] = self.time

    def _leave(self, junction: int, who: int) -> None:
        line = self.queue.get(junction)
        if line and who in line:
            front = line[0] == who
            line.remove(who)
            if front:
                self.queue_since[junction] = self.time

    def _turns(self, dt: float) -> None:
        """Keep each all-way stop's queue: who has left, whether the player waits at one, and nobody hogging a turn."""
        ego = self._ego
        speed = math.hypot(ego.velocity[0], ego.velocity[2])
        self.ego_still = self.ego_still + dt if speed < 0.3 else 0.0
        # The player's car is at a stop line when its nose is just short of one it is facing.
        at, all_way = -1, False
        if len(self.lines):
            fx, fz = math.sin(ego.yaw), math.cos(ego.yaw)
            dx = self.lines[:, 0] - (ego.position[0] + fx * 0.5 * ego.length)
            dz = self.lines[:, 1] - (ego.position[2] + fz * 0.5 * ego.length)
            along = dx * self.lines[:, 2] + dz * self.lines[:, 3]
            across = np.abs(dz * self.lines[:, 2] - dx * self.lines[:, 3])
            facing = fx * self.lines[:, 2] + fz * self.lines[:, 3] > 0.7
            near = np.where(facing & (along > -1.5) & (along < 6.0) & (across < 2.5))[0]
            if len(near) and speed < 1.5:
                k = int(near[np.argmin(along[near])])
                at, all_way = int(self.lines[k, 4]), bool(self.lines[k, 5])
        self.ego_at_line = (at, all_way)
        if all_way and speed < 0.7 and self.ego_turn is None:
            self._join(at, EGO)
            self.ego_turn = (at, float(self.lines[k, 0]), float(self.lines[k, 1]))
        if self.ego_turn is not None:
            # Its turn lasts until it is through the junction (or has gone some other way).
            junction, lx, lz = self.ego_turn
            if math.hypot(ego.position[0] - lx, ego.position[2] - lz) > TURN_CLEAR + 0.5 * ego.length:
                self._leave(junction, EGO)
                self.ego_turn = None
        for i in np.where(self.turn_at >= 0)[0]:
            if not self.active[i] or self.s[i] + self.half_len[i] - self.turn_line[i] > TURN_CLEAR or self.s[i] < self.turn_line[i] - 60.0:
                self._leave(int(self.turn_at[i]), int(i))
                self.turn_at[i] = -1
        for junction, line in self.queue.items():
            if len(line) > 1 and self.time - self.queue_since.get(junction, self.time) > TURN_PATIENCE:
                line.append(line.pop(0))                     # whoever would not go loses the turn
                self.queue_since[junction] = self.time

    def _may_pull_out(self, i: int, stop) -> bool:
        """A driver who has stopped at a stop sign: is it its turn, and is the way clear of anything coming?"""
        if stop.all_way and not self.pushy[i]:
            line = self.queue.get(stop.junction)
            if line and line[0] != i and i in line:
                return False
        margin = PUSHY_MARGIN if self.pushy[i] else PULL_OUT_MARGIN
        t, ego = self.trait, self._ego
        # Its way through the junction, and when it would be at each point of it.
        reach = np.arange(2.0, PULL_OUT_REACH, 3.0)
        px, pz, _, _ = self.paths.sample(np.full(len(reach), self.route[i]), self.s[i] + self.half_len[i] + reach)
        mine = np.sqrt(2.0 * reach / max(t["accel"][i], 0.5)) + 0.5
        # Everything else that is moving, as it is going now.  What has a line of its own to stop
        # at does not count (they take turns, or it goes after); nor does what is on this route.
        others = np.where(self.active & ~self.at_line & (self.v > 0.3) & (np.arange(self.n) != i)
                          & ((self.route != self.route[i]) | (np.abs(self.s - self.s[i]) > 60.0)))[0]
        # Nor does whoever is queued behind it in its own lane.
        mx, mz = math.sin(self.yaw[i]), math.cos(self.yaw[i])
        back_x, back_z = self.x[others] - self.x[i], self.z[others] - self.z[i]
        behind = (back_x * mx + back_z * mz < 0.0) & (np.abs(back_z * mx - back_x * mz) < 2.5)
        others = others[~behind]
        ox, oz = self.x[others], self.z[others]
        odx, odz = np.sin(self.yaw[others]), np.cos(self.yaw[others])
        ov, ohw = np.maximum(self.v[others], 3.0), self.half_wid[others]
        e_speed = math.hypot(ego.velocity[0], ego.velocity[2])
        ego_waits = self.ego_at_line[0] >= 0
        # The player's car, unless it is waiting at a stop line itself; one stopped in the road is
        # waited for a while (it has the right of way), then driven round.
        if not ego_waits and (e_speed > 0.3 or self.ego_still < 5.0):
            ox, oz = np.append(ox, ego.position[0]), np.append(oz, ego.position[2])
            odx, odz = np.append(odx, math.sin(ego.yaw)), np.append(odz, math.cos(ego.yaw))
            ov, ohw = np.append(ov, max(e_speed, 4.0)), np.append(ohw, 0.5 * ego.width)
        if not len(ox):
            return True
        rel_x, rel_z = px[None, :] - ox[:, None], pz[None, :] - oz[:, None]
        along = rel_x * odx[:, None] + rel_z * odz[:, None]
        across = np.abs(rel_z * odx[:, None] - rel_x * odz[:, None])
        theirs = along / ov[:, None]
        coming = (along > -2.0) & (across < ohw[:, None] + self.half_wid[i] + 0.8) & (theirs < mine[None, :] + margin)
        return not bool(coming.any())

    def _drive(self, dt: float) -> None:
        t, paths = self.trait, self.paths
        on = self.active
        v = self.v
        # Between looks, what was seen carries on as it was going.
        self.lead_gap = np.maximum(self.lead_gap - (v - self.lead_v) * dt, 0.05)
        self.wall = np.maximum(self.wall - v * dt, 0.0)
        root = np.maximum(2.0 * np.sqrt(t["accel"] * t["decel"]), 0.1)
        free = 1.0 - (v / np.maximum(self.v0, 0.5)) ** 4
        # Over the speed it wants (the limit has dropped, a bend is coming): brake as it normally would.
        free = np.where(v > self.v0, -(t["decel"] / np.maximum(t["accel"], 0.1)) * clip((v - self.v0) / 0.5, 0.0, 1.0), free)
        want = t["min_gap"] + np.maximum(0.0, v * t["headway"] + v * (v - self.lead_v) / root)
        follow = (want / np.maximum(self.lead_gap, 0.3)) ** 2
        stop_want = np.maximum(0.0, v * 0.6 + v * v / root)
        give_way = np.where(self.push > 0.0, 0.0, ((1.5 + stop_want) / np.maximum(self.wall, 0.3)) ** 2)
        line = ((0.4 + stop_want) / np.maximum(self.stop_wall, 0.25)) ** 2
        acc = t["accel"] * (free - np.maximum(follow, np.maximum(give_way, line)))
        acc = np.where(self.phantom > 0.0, np.minimum(acc, -0.6 * t["max_brake"]), acc)
        acc = np.where(self.crashed > 0.0, -3.5, acc)
        acc = clip(acc, -t["max_brake"], t["accel"])
        # Too close to stop: brake as hard as it can and pull away from what is ahead.
        need = (v - self.lead_v).clip(min=0.0) ** 2 / (2.0 * np.maximum(self.lead_gap - 0.5, 0.2))
        emergency = on & (need > 0.85 * t["max_brake"]) & (self.lead_gap < 40.0) & (self.crashed <= 0.0)
        acc = np.where(emergency, -t["max_brake"], acc)
        away = np.where(self.lead_side > 0.0, -1.0, 1.0)
        # Nose to nose with something coming the other way: both keep to their own side to pass.
        facing = on & self.oncoming & (self.lead_gap < 25.0) & (self.crashed <= 0.0)
        away = np.where(facing, self.side, away)
        self.swerve = np.where(emergency | facing, clip(self.swerve + away * 2.5 * dt, -1.9, 1.9),
                               self.swerve * (1.0 - min(1.0, 0.25 * dt)))
        # Brake lights as a driver's foot works them: on at a firm press or when stopped, and off
        # only once off the brake for a moment, not flicking with every small change of pace.
        pressed = on & ((acc < -0.7) | ((v < 0.3) & (acc <= 0.0)))
        self._brake_off = np.where(pressed | (on & (acc < -0.25) & self.brake_light), 0.0, self._brake_off + dt)
        self.brake_light = on & (pressed | (self.brake_light & (self._brake_off < 0.4)))
        self.acc = np.where(on, acc, 0.0)
        self.v = np.where(on, np.maximum(v + self.acc * dt, 0.0), 0.0)
        self.s = self.s + self.v * dt
        self.odo = (self.odo + self.v * dt) % 1.0e4

        # Sideways: the driver's drift in the lane, plus any swerve or pulling over.
        period = np.maximum(t["wander_period"], 1.0)
        drift = t["wander"] * (0.65 * np.sin(2.0 * math.pi * self.time / period + self.wander_phase[:, 0])
                               + 0.35 * np.sin(2.0 * math.pi * self.time / (0.37 * period) + self.wander_phase[:, 1]))
        # A wide vehicle has little lane to drift in: a truck keeps to under half what a car does.
        drift = drift * clip((1.5 - self.half_wid) / 0.6, 0.25, 1.0)
        target = self.lat_bias + drift * clip(v / 4.0, 0.0, 1.0) + self.swerve
        # Round whatever is parked at the edge of its lane.
        least, most = self._round_parked()
        target = np.minimum(np.maximum(target, least), most)
        # After a crash it eases towards the kerb while it is still rolling.
        target = np.where(self.crashed > 0.0, self.pull, target)
        # Sideways only as fast as it is rolling forward allows: a car that is standing cannot slide.
        rate = np.minimum(np.where(self.crashed > 0.0, 1.2, 1.6), SIDEWAYS_PER_FORWARD * self.v) * dt
        moved = clip(target - self.lat, -rate, rate)
        if self.n:
            # Never over into the player's car alongside: a swerve, a drift or going round
            # something parked waits until it has gone by, or is given up.
            ahead, left, _, along, across = self._ego_from(np.arange(self.n))
            beside = (ahead < 1.0) & (ahead > -2.0 * (self.half_len + along)) \
                & (np.abs(left) - self.half_wid - across < EGO_BESIDE) & (self.crashed <= 0.0)
            moved = np.where(beside & (left > 0.0), np.minimum(moved, 0.0),
                             np.where(beside & (left <= 0.0), np.maximum(moved, 0.0), moved))
        self.lat = self.lat + moved

        # Stuck with nothing to wait for (each waiting on the other): out of the player's
        # sight start again somewhere else, in sight edge through.
        held = on & (self.v < 0.2) & (self.stop_wall > 5.0) & (self.crashed <= 0.0)
        self.stuck = np.where(held, self.stuck + dt, 0.0)
        self.push = np.maximum(self.push - dt, 0.0)
        ego = self._ego
        for i in np.where(self.stuck > 40.0)[0]:
            self.stuck[i] = 0.0
            if math.hypot(self.x[i] - ego.position[0], self.z[i] - ego.position[2]) > 110.0:
                self._place(int(i), False)
            else:
                self.push[i] = 5.0
        # A crash near the player: stand a while, then clear away.
        hit = self.crashed > 0.0
        if hit.any():
            self.crashed[hit] -= dt
            for i in np.where(hit & (self.crashed <= 0.0))[0]:
                self._place(int(i), False)
        # The end of the route: start again somewhere else.
        for i in np.where(on & (self.s + self.half_len > paths.length[self.route] - 2.0))[0]:
            self._place(int(i), False)

    def _poses(self) -> None:
        paths = self.paths
        x, z, y, yaw = paths.sample(self.route, self.s)
        i, _ = paths.index(self.route, self.s)
        ahead, _ = paths.index(self.route, self.s + 2.0)
        behind, _ = paths.index(self.route, self.s - 2.0)
        run = np.maximum(np.hypot(paths.x[ahead] - paths.x[behind], paths.z[ahead] - paths.z[behind]), 0.5)
        self.pitch = -np.arctan2(paths.y[ahead] - paths.y[behind], run)
        self.roll = paths.roll[i]
        # The bend it is on, from the way its path points a little ahead and a little behind.
        bend = (paths.sample(self.route, self.s + 3.0)[3] - paths.sample(self.route, self.s - 3.0)[3] + math.pi) % (2.0 * math.pi) - math.pi
        self.turn = np.where(self.active, self.v * bend / 6.0, 0.0)
        # A long vehicle on a bend is a chord of it.  Stood square on the lane at
        # its middle, a truck's corners swing a wheel's width over the line; laid
        # from its front to its back, its middle cuts as far the other way.  So
        # it takes the heading of the chord and stands halfway between the two.
        fx_, fz_, _, _ = paths.sample(self.route, self.s + self.half_len)
        bx_, bz_, _, _ = paths.sample(self.route, self.s - self.half_len)      # its own back, not a trailer's
        span = np.hypot(fx_ - bx_, fz_ - bz_)
        long = span > 3.0
        yaw = np.where(long, np.arctan2(fx_ - bx_, fz_ - bz_), yaw)
        fx, fz = np.sin(yaw), np.cos(yaw)
        x = np.where(long, 0.5 * (x + 0.5 * (fx_ + bx_)), x)
        z = np.where(long, 0.5 * (z + 0.5 * (fz_ + bz_)), z)
        self.x = np.where(self.active, x - fz * self.lat, -1e6)
        self.z = np.where(self.active, z + fx * self.lat, -1e6)
        self.y, self.yaw = y, yaw
        self.vx, self.vz = fx * self.v, fz * self.v

    def _collisions(self) -> None:
        """Vehicles that have run into each other: near the player they stop and pull over."""
        owner = self.disc_owner
        if len(owner) < 2:
            return
        dx = self.disc_x[:, None] - self.disc_x[None, :]
        dz = self.disc_z[:, None] - self.disc_z[None, :]
        touch = np.hypot(dx, dz) < (self.half_wid[owner][:, None] + self.half_wid[owner][None, :]) * 0.85
        touch &= (owner[:, None] < owner[None, :]) & self.active[owner][:, None] & self.active[owner][None, :]
        if not touch.any():
            return
        ego = self._ego
        for a, b in {(int(owner[i]), int(owner[j])) for i, j in zip(*np.where(touch))}:
            near = math.hypot(self.x[a] - ego.position[0], self.z[a] - ego.position[2]) < NEAR_EGO
            if not near:
                continue                                       # far away, they sort themselves out
            fresh = self.crashed[a] <= 0.0 or self.crashed[b] <= 0.0
            for i, j in ((a, b), (b, a)):
                if self.crashed[i] <= 0.0:
                    self.crashed[i] = float(self.rng.uniform(25.0, 45.0))
                    # Part of the way towards the kerb, not neatly out of the road.
                    self.pull[i] = self.lat[i] + self.side * float(self.rng.uniform(0.7, 1.7))
                # Ease apart along and across their own routes until they no longer overlap.
                ux, uz = self.x[i] - self.x[j], self.z[i] - self.z[j]
                size = math.hypot(ux, uz) or 1.0
                fx, fz = math.sin(self.yaw[i]), math.cos(self.yaw[i])
                push = 0.6 * PERCEIVE_EVERY / 60.0
                self.s[i] += push * (ux * fx + uz * fz) / size
                self.lat[i] += push * (uz * fx - ux * fz) / size
            if fresh:
                self.events.append({"time": self.time, "kind": "collision", "uids": (int(self.uid[a]), int(self.uid[b]))})

    # -- people ---------------------------------------------------------------

    def _init_walkers(self, count: int) -> None:
        rng, walks = self.rng, self.sidewalks
        leaders: List[dict] = []
        people: List[dict] = []
        while len(people) < count and self.walker_models:
            model = self.walker_models[int(rng.integers(len(self.walker_models)))]
            m = self.models[model]
            lead = len(people)
            people.append({"model": model, "leader": -1, "off": (0.0, 0.0)})
            if m.klass == PERSON and rng.random() < 0.3:
                # Company: others who keep to this one's side.
                on_foot = [k for k in self.walker_models if self.models[k].klass == PERSON]
                for _, spot in random_group(int(rng.integers(1 << 30)))[1:]:
                    if len(people) < count:
                        people.append({"model": on_foot[int(rng.integers(len(on_foot)))], "leader": lead, "off": spot})
        self.wn = n = len(people)
        f = lambda value=0.0: np.full(n, value, dtype=float)
        self.wmodel = np.array([p["model"] for p in people], dtype=np.int64)
        self.wleader = np.array([p["leader"] for p in people], dtype=np.int64)
        self.woff = np.array([p["off"] for p in people], dtype=float).reshape(n, 2)
        self.wklass = np.array([self.models[k].klass for k in self.wmodel], dtype=np.int64)
        self._walker_moves()
        self.wstretch = np.zeros(n, dtype=np.int64)
        self.ws, self.wacross, self.wdir, self.wtarget = f(), f(), f(1.0), f()
        self.wstate = np.zeros(n, dtype=np.int64)
        self.wtimer, self.wspeed, self.wphase, self.wrun = f(), f(), rng.random(n), np.zeros(n, dtype=bool)
        self.wodo = f()
        self.wx, self.wy, self.wz, self.wyaw = f(-1e6), f(), f(-1e6), f()
        self.wvx, self.wvz = f(), f()
        self.wtop, self.wbottom = np.zeros((n, 3)), np.zeros((n, 3))
        self.wtrait = {name: f() for name in ("pace", "run", "gap", "looks", "hesitates", "runs", "jaywalk", "stands",
                                              "wander", "rate", "run_rate", "waits")}
        self.wprofile: List[str] = ["ordinary"] * n
        self.wuid = np.arange(n, dtype=np.int64) + 100000
        for i in range(n):
            m = self.models[self.wmodel[i]]
            person = m.people[0]
            seed = int(rng.integers(1 << 30))
            w = self.wtrait
            if m.kind == "board":
                pace = float(m.spec.cruise)
                values = dict(pace=pace, run=pace, gap=4.0, looks=1.0, hesitates=0.0, runs=0.0, jaywalk=0.0, stands=0.0,
                              wander=0.08, rate=1.0, run_rate=1.0, waits=1.0)
            elif m.klass == CYCLIST:
                c = random_cyclist_traits(seed, person, self.config.mix)
                values = dict(pace=min(c.cruise_mps, 5.5), run=c.cruise_mps, gap=4.0, looks=1.0, hesitates=0.0, runs=0.0,
                              jaywalk=0.0, stands=0.0, wander=c.wobble_m, rate=min(c.cruise_mps, 5.5) / 5.5, run_rate=1.0, waits=1.0)
            else:
                k = random_walker(seed, person, self.config.mix)
                run = min(k.run_mps, 2.9 * k.walk_mps)
                values = dict(pace=k.walk_mps, run=run, gap=k.gap_s, looks=k.looks, hesitates=k.hesitates, runs=k.runs_across,
                              jaywalk=k.jaywalk_per_km / 1000.0, stands=k.stands_in_road_per_hour / 3600.0,
                              wander=k.wander_m, rate=stride_rate(person, "walk", k.walk_mps),
                              run_rate=stride_rate(person, "run", run), waits=k.waits_for_signal)
                self.wprofile[i] = k.profile
            for name, value in values.items():
                w[name][i] = value
            # Clothes: this model's own, or a fresh set on the same body.
            fresh = random_person_spec(seed) if rng.random() < 0.7 else person
            if m.kind == "board":
                self.wtop[i], self.wbottom[i] = m.spec.paint, fresh.top
            elif m.klass == CYCLIST:
                self.wtop[i], self.wbottom[i] = _paint(rng, CAR_PAINTS)[1], fresh.top
            else:
                self.wtop[i], self.wbottom[i] = fresh.top, fresh.bottom
        paved = np.where(~walks.yard)[0] if n else np.zeros(0, dtype=np.int64)
        for i in np.where(self.wleader < 0)[0]:
            # Bicycles keep to the paving; a yard is for the people who live there.
            k = int(rng.choice(paved)) if self.wklass[i] == CYCLIST else int(rng.integers(walks.count))
            self.wstretch[i] = k
            self.ws[i] = rng.uniform(walks.lo[k], walks.hi[k])
            self.wdir[i] = rng.choice([-1.0, 1.0])
            self.wacross[i] = walks.across(k, rng)
            self.wspeed[i] = self.wtrait["pace"][i]
        # In a town, people cross where they like more often than in the country.
        if self.town:
            self.wtrait["jaywalk"] *= 3.0
        self.onward = self._onward()
        self.wcorner = np.zeros((n, 10))        # x0 z0 y0 x1 z1 y1, then the stretch, station, across and way on
        if n:
            self._walk(0.0)

    def _walker_moves(self) -> None:
        """How each of those on the sidewalk moves: their size, how fast they change speed and turn."""
        n = len(self.wmodel)
        kinds = [self.models[k].kind for k in self.wmodel]
        sort = ["board" if kind == "board" else ("cyclist" if self.models[k].klass == CYCLIST else "person")
                for kind, k in zip(kinds, self.wmodel)]
        moves = np.array([WALKER_MOVES[v] for v in sort], dtype=float).reshape(n, 4)
        self.wacc, self.wdec, self.wturn, self.wbend = (moves[:, k].copy() for k in range(4))
        board = np.array([v == "board" for v in sort], dtype=bool)
        self.wboard = board
        powered = np.array([b and self.models[k].spec.kind in POWERED for b, k in zip(board, self.wmodel)], dtype=bool)
        self.wacc[powered] = 1.3
        self.wradius = np.where(board, 0.45, np.where(self.wklass == CYCLIST, 0.55, 0.32))
        self.whalf = np.array([0.5 * self.models[k].length if b else (0.85 if c == CYCLIST else 0.3)
                               for b, c, k in zip(board, self.wklass, self.wmodel)], dtype=float).reshape(n)
        # A board's two loops (a push, a ride) and how far each goes [m].
        self.wloop = np.ones((n, 2))
        for i in np.where(board)[0]:
            spec = self.models[self.wmodel[i]].spec
            self.wloop[i] = (loop_length(spec, "kick"), loop_length(spec, "ride"))
        self.wkicks = board & ~powered            # pushes itself along
        self.wfacing = np.ones(n)                 # how squarely each faces the way it wants to go
        self.wmove = np.zeros(n)                  # how fast it is actually going
        self.wgait = np.zeros(n, dtype=np.int64)  # 0 standing, 1 walking (or pushing), 2 running (or riding)
        self.wdown = np.zeros(n)                  # a rider's foot on the ground (0 up, 1 down); on foot, how settled to standing
        self.wsway = np.ones(n)                   # how much of their side-to-side wander they show
        self.waim = np.zeros(n)                   # the way each wanted to go, last step

    def _onward(self) -> np.ndarray:
        """For each end of each stretch of sidewalk, the stretch that carries on beyond the side street.

        ``[k, end]`` (end 0 at ``lo``, 1 at ``hi``) is ``(stretch, its end)`` or ``(-1, -1)``: the
        nearest stretch end 5 to 32 m on, straight ahead and going the same way, as at a corner
        of a block where the walk goes on over the street that crosses it.
        """
        walks = self.sidewalks
        if walks is None:
            return np.zeros((0, 2, 2), dtype=np.int64)
        n = len(walks.lo)
        out = np.full((n, 2, 2), -1, dtype=np.int64)
        ks = np.where(~walks.yard)[0]
        if not len(ks):
            return out
        stretch = np.repeat(ks, 2)
        at = np.where(np.arange(len(stretch)) % 2 == 0, walks.lo[stretch], walks.hi[stretch])
        mid = walks.side[stretch] * (walks.half[stretch] + 0.5 * (walks.inner[stretch] + walks.outer[stretch]))
        x, z, dx, dz = walks.point(stretch, at, mid)
        sign = np.where(np.arange(len(stretch)) % 2 == 0, -1.0, 1.0)
        ox, oz = dx * sign, dz * sign                       # the way out of the stretch at that end
        rx, rz = x[None, :] - x[:, None], z[None, :] - z[:, None]
        dist = np.hypot(rx, rz)
        ahead = (rx * ox[:, None] + rz * oz[:, None]) / np.maximum(dist, 1e-6)
        same_way = -(ox[:, None] * ox[None, :] + oz[:, None] * oz[None, :])   # their way in is our way out
        other = walks.other[stretch]
        fits = (dist > 5.0) & (dist < 32.0) & (ahead > 0.9) & (same_way > 0.8)
        fits &= (stretch[None, :] != stretch[:, None]) & (stretch[None, :] != other[:, None])
        for a in np.where(fits.any(axis=1))[0]:
            b = int(np.argmin(np.where(fits[a], dist[a], np.inf)))
            out[stretch[a], a % 2] = (stretch[b], b % 2)
        return out

    def script_people(self, klasses, seed: int = 0) -> None:
        """Put people and bicycles that a scenario moves in place of the walkers.

        ``klasses`` holds :data:`PERSON` or :data:`CYCLIST` for each.  They
        stand off the map until :meth:`place_people` puts them somewhere.
        """
        rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 9907])
        people = []
        for klass in klasses:
            if klass == CYCLIST:
                model = _vehicle_model(int(rng.integers(1 << 30)), "bicycle")
                rate = 1.0
            else:
                model = person_model(int(rng.integers(1 << 30)))
                rate = stride_rate(model.people[0], "walk", 1.4) / 1.4
            self.models.append(model)
            people.append((len(self.models) - 1, model, rate))
        self.wn = n = len(people)
        f = lambda value=0.0: np.full(n, value, dtype=float)
        self.wmodel = np.array([k for k, _, _ in people], dtype=np.int64)
        self.wleader, self.woff = np.full(n, -1, dtype=np.int64), np.zeros((n, 2))
        self.wklass = np.array([m.klass for _, m, _ in people], dtype=np.int64)
        self._walker_moves()
        self.wstretch, self.wstate = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)
        self.ws, self.wacross, self.wdir, self.wtarget = f(), f(), f(1.0), f()
        self.wtimer, self.wspeed, self.wphase, self.wrun, self.wodo = f(), f(), f(), np.zeros(n, dtype=bool), f()
        self.wx, self.wy, self.wz, self.wyaw, self.wvx, self.wvz = f(-1e6), f(), f(-1e6), f(), f(), f()
        self.wtop = np.array([_paint(rng, CAR_PAINTS)[1] if m.klass == CYCLIST else m.people[0].top for _, m, _ in people]).reshape(n, 3)
        self.wbottom = np.array([m.people[0].top if m.klass == CYCLIST else m.people[0].bottom for _, m, _ in people]).reshape(n, 3)
        self._stride = np.array([r for _, _, r in people])   # strides a second per m/s
        self.wtrait = {name: f() for name in self.wtrait} if getattr(self, "wtrait", None) else {}
        self.wprofile = ["scripted"] * n
        self.wuid = np.arange(n, dtype=np.int64) + 100000
        self.scripted = True

    def place_people(self, x, z, yaw, speed, dt: float) -> None:
        """Where the scripted people now are, which way they face and how fast they go."""
        x, z = np.asarray(x, dtype=float), np.asarray(z, dtype=float)
        speed = np.asarray(speed, dtype=float)
        if dt > 0.0:
            self.wvx = np.where(np.abs(self.wx) < 1e5, (x - self.wx) / dt, 0.0)
            self.wvz = np.where(np.abs(self.wz) < 1e5, (z - self.wz) / dt, 0.0)
        ground = self.world.terrain.get_height
        self.wy = np.array([ground(float(a), float(b)) if abs(a) < 1e5 else 0.0 for a, b in zip(x, z)])
        self.wx, self.wz, self.wyaw, self.wspeed = x, z, np.asarray(yaw, dtype=float), speed
        self.wrun = (self.wklass != CYCLIST) & (speed > 2.6)
        self.wphase = (self.wphase + self._stride * speed * dt) % 1.0
        self.wodo = (self.wodo + speed * dt) % 1.0e4
        self.wmove = speed
        self.wgait = np.where(self.wklass == CYCLIST, 1, np.where(speed > 0.05, np.where(self.wrun, 2, 1), 0))
        self.wdown = np.clip(self.wdown + np.where(speed < 0.5, 1.0, -1.0) * FOOT_DOWN_RATE * max(dt, 0.0), 0.0, 1.0) \
            * (self.wklass == CYCLIST)

    def _gather(self) -> None:
        """Keep the people where the player is.

        There are kilometres of places to walk and a few dozen people: spread
        over all of them, the player would hardly meet one.  So people exist
        round the player.  Whoever is left far behind is put down again
        somewhere between 100 and 190 m away, more often ahead than behind;
        nobody nearer than 230 m is ever moved, whether in sight or hidden by
        a building, so the person who walked round a corner is still there.
        """
        rng, walks, ego = self.rng, self.sidewalks, self._ego
        ex, ez = float(ego.position[0]), float(ego.position[2])
        if ex < -1e5:
            return
        lead = self.wleader < 0
        if not getattr(self, "_gathered", False):
            # The start of a drive: everyone is put round the player, near and far,
            # so there are people to be seen from the first moment.
            self._gathered = True
            self._settle(np.where(lead)[0], 18.0, 190.0)
            return
        self._gather_turn = getattr(self, "_gather_turn", 0) + 1
        if self._gather_turn % 15:
            return
        far = lead & (self.wstate == WALK) & (np.hypot(self.wx - ex, self.wz - ez) > 230.0)
        if far.any():
            self._settle(np.where(far)[0][:8], 100.0, 190.0)

    def _settle(self, who: np.ndarray, nearest: float, furthest: float) -> None:
        """Put the people ``who`` down between ``nearest`` and ``furthest`` metres from the player."""
        rng, walks, ego = self.rng, self.sidewalks, self._ego
        ex, ez = float(ego.position[0]), float(ego.position[2])
        reach = np.hypot(walks.spot_x - ex, walks.spot_z - ez)
        near = np.where((reach > nearest) & (reach < furthest))[0]
        if not len(near):
            return
        yard = walks.yard[walks.spot_stretch[near]]
        # Ahead of the player sooner than behind: the way they move, or face when stopped.
        speed = float(np.hypot(ego.velocity[0], ego.velocity[2]))
        ahead_x, ahead_z = (ego.velocity[0], ego.velocity[2]) if speed > 1.0 else (math.sin(ego.yaw), math.cos(ego.yaw))
        ahead = (walks.spot_x[near] - ex) * ahead_x + (walks.spot_z[near] - ez) * ahead_z > 0.0
        weight = np.where(ahead, 4.0, 1.0)
        lead = self.wleader < 0
        staying = lead.copy()
        staying[who] = False
        lx, lz = self.wx[staying], self.wz[staying]
        for i in who:
            fits = ~yard if self.wklass[i] == CYCLIST else np.ones(len(near), dtype=bool)
            if not fits.any():
                continue
            for _ in range(3):
                j = int(rng.choice(np.where(fits)[0], p=weight[fits] / weight[fits].sum()))
                spot = int(near[j])
                # Not a crowd in one place: two to a yard, three to a length of paving.
                there = int((np.hypot(lx - walks.spot_x[spot], lz - walks.spot_z[spot]) < 18.0).sum())
                if there < (2 if yard[j] else 3):
                    break
            else:
                continue
            k = int(walks.spot_stretch[spot])
            self.wstretch[i] = k
            self.ws[i] = float(clip(walks.spot_s[spot] + rng.uniform(-14.0, 14.0), walks.lo[k], walks.hi[k]))
            self.wacross[i] = float(walks.across(k, rng))
            self.wdir[i] = float(rng.choice([-1.0, 1.0]))
            self.wstate[i] = WALK
            # Put down going along their way, at their pace (or what they can stop from before the
            # end, the longer way): not turning round on the spot, nor riding fast into the end.
            ahead = walks.hi[k] - self.ws[i] if self.wdir[i] > 0.0 else self.ws[i] - walks.lo[k]
            behind = walks.hi[k] - walks.lo[k] - ahead
            if behind > ahead:
                self.wdir[i], ahead = -self.wdir[i], behind
            _, _, dx, dz = walks.point(np.array([k]), np.array([self.ws[i]]), np.array([self.wacross[i]]))
            self.wyaw[i] = math.atan2(float(dx[0]) * self.wdir[i], float(dz[0]) * self.wdir[i])
            stop = math.sqrt(1.6 * float(self.wdec[i]) * max(float(ahead) - 0.05, 0.0))
            self.wfacing[i], self.wmove[i] = 1.0, min(float(self.wtrait["pace"][i]), stop)
            # Where they now are, for whoever is placed next.
            lx = np.append(lx, walks.spot_x[spot])
            lz = np.append(lz, walks.spot_z[spot])

    def _walk(self, dt: float) -> None:
        rng, walks, w = self.rng, self.sidewalks, self.wtrait
        # Where each was along and across its way, to hold back whoever would step into the car.
        was = (self.ws.copy(), self.wacross.copy(), self.wtarget.copy())
        lead = self.wleader < 0
        state, k = self.wstate, self.wstretch
        walking, crossing = lead & (state == WALK), lead & (state == CROSS)
        waiting, standing = lead & (state == WAIT), lead & (state == STAND)
        pace = np.where(self.wrun, w["run"], w["pace"])
        # How fast each wants to go: its pace while it goes anywhere, slowing to come to a stop
        # at the end of its stretch (where it turns back, waits or crosses) and at the far kerb;
        # and slowly while it is not yet facing the way it wants to go (turning round).
        kerbward = waiting & (np.abs(self.wtarget - self.wacross) > 0.05)
        # (Stopping in the road, they slow to a stand where they are going.)
        going = walking | crossing | (lead & (state == CORNER)) | kerbward | (standing & (self.wmove > 0.0))
        want = np.where(going & ~standing, np.where(kerbward, 0.7 * w["pace"], pace), 0.0)
        cornering = lead & (state == CORNER)
        corner_left = np.hypot(self.wcorner[:, 3] - self.wcorner[:, 0], self.wcorner[:, 4] - self.wcorner[:, 1]) - self.wtarget
        left_to_go = np.where(walking, np.where(self.wdir > 0.0, walks.hi[k] - self.ws, self.ws - walks.lo[k]),
                              np.where(cornering, corner_left, np.abs(self.wtarget - self.wacross)))
        # (Over the side street they slow to come up onto the far kerb, and turn along it.)
        floor = np.where(cornering, 0.3, 0.12)
        braking = walking | crossing | kerbward | cornering
        want = np.where(braking, np.minimum(want, np.maximum(np.sqrt(1.6 * self.wdec * np.maximum(left_to_go - 0.05, 0.0)), floor)),
                        want) * self.wfacing
        # (Turning sharply, they slow the harder: someone stepping off towards the kerb, or a
        # rider swinging round, slows quickly but not in an instant.)
        slowing = self.wdec * (1.0 + 3.0 * (1.0 - self.wfacing))
        self.wmove = np.maximum(self.wmove + clip(want - self.wmove, -slowing * dt, self.wacc * dt), 0.0)
        self.wspeed = np.where(going, self.wmove, 0.0)
        self.ws = np.where(walking, self.ws + self.wdir * self.wspeed * dt, self.ws)
        step = clip(self.wtarget - self.wacross, -self.wspeed * dt, self.wspeed * dt)
        self.wacross = np.where(crossing | standing, self.wacross + step, self.wacross)
        self.wtimer = self.wtimer + dt

        on_foot = self.wklass == PERSON
        # The end of a stretch of sidewalk: turn back, or go to cross.
        ended = walking & ((self.ws > walks.hi[k]) | (self.ws < walks.lo[k]))
        chance = rng.random((3, self.wn))
        jay = walking & on_foot & ~ended & (chance[0] < w["jaywalk"] * self.wspeed * dt)
        for i in np.where(ended | jay)[0]:
            self.ws[i] = float(clip(self.ws[i], walks.lo[k[i]], walks.hi[k[i]]))
            across = int(walks.other[k[i]])
            can = on_foot[i] and across >= 0 and walks.lo[across] + 1.0 < self.ws[i] < walks.hi[across] - 1.0
            end = 1 if self.wdir[i] > 0.0 else 0
            on, on_end = (int(v) for v in self.onward[k[i], end]) if len(self.onward) else (-1, -1)
            if ended[i] and on >= 0 and chance[1, i] < 0.7:
                # The end of the block: over the side street, and on along the next.
                s1 = float(walks.lo[on] if on_end == 0 else walks.hi[on])
                a1 = float(walks.across(on, rng))
                x0, z0, _, _ = walks.point(k[i], self.ws[i], self.wacross[i])
                x1, z1, _, _ = walks.point(on, s1, a1)
                self.wcorner[i] = (x0, z0, walks.height(k[i], self.ws[i], self.wacross[i]), x1, z1,
                                   walks.height(on, s1, a1), on, s1, a1, 1.0 if on_end == 0 else -1.0)
                self.wstate[i], self.wtimer[i] = CORNER_WAIT, 0.0
                continue
            if can and (jay[i] or chance[1, i] < (0.25 if on >= 0 else 0.55)):
                self.wstate[i], self.wtimer[i] = WAIT, 0.0
                self.wtarget[i] = np.sign(self.wacross[i]) * (walks.half[k[i]] + 0.45)
                if jay[i]:
                    self.events.append({"time": self.time, "kind": "jaywalk", "uid": int(self.wuid[i])})
            else:
                self.wdir[i] = -self.wdir[i]
                if walks.yard[k[i]] and rng.random() < 0.8:
                    # At the door, or the end of the yard: stop a while before going back.
                    self.wstate[i], self.wtimer[i] = IDLE, -float(rng.uniform(3.0, 25.0))
        self.wstate = np.where(lead & (state == IDLE) & (self.wtimer >= 0.0), WALK, self.wstate)
        # Waiting: walk to the kerb, look, and go when there is a gap (or without looking).
        to_kerb = clip(self.wtarget - self.wacross, -self.wspeed * dt, self.wspeed * dt)
        self.wacross = np.where(waiting, self.wacross + to_kerb, self.wacross)
        for i in np.where(waiting & (np.abs(self.wtarget - self.wacross) < 0.05) & (self.wtimer > 0.6))[0]:
            if self.tick % 12 != i % 12:
                continue
            careless = rng.random() > w["looks"][i]
            if careless or self.wtimer[i] > 30.0 or self._gap_at(self.wx[i], self.wz[i], w["gap"][i]):
                other = int(walks.other[k[i]])
                self.wstate[i] = CROSS
                self.wrun[i] = rng.random() < w["runs"][i]
                self.wtarget[i] = walks.across(other, rng)
                if careless:
                    self.events.append({"time": self.time, "kind": "stepped_out", "uid": int(self.wuid[i])})
        # At the corner: look, and go over the side street when there is a gap.
        c = self.wcorner
        for i in np.where(lead & (self.wstate == CORNER_WAIT) & (self.wtimer > 0.6))[0]:
            if self.tick % 12 != i % 12:
                continue
            careless = rng.random() > w["looks"][i]
            mx, mz = 0.5 * (c[i, 0] + c[i, 3]), 0.5 * (c[i, 1] + c[i, 4])
            if careless or self.wtimer[i] > 30.0 or (self._gap_at(c[i, 0], c[i, 1], w["gap"][i])
                                                     and self._gap_at(mx, mz, w["gap"][i])):
                self.wstate[i], self.wtimer[i] = CORNER, 0.0
                self.wrun[i] = rng.random() < w["runs"][i]
                self.wtarget[i] = 0.0                       # metres gone over
                if careless:
                    self.events.append({"time": self.time, "kind": "stepped_out", "uid": int(self.wuid[i])})
        over = lead & (self.wstate == CORNER)
        length = np.hypot(c[:, 3] - c[:, 0], c[:, 4] - c[:, 1])
        self.wtarget = np.where(over, np.minimum(self.wtarget + self.wspeed * dt, length), self.wtarget)
        for i in np.where(over & (self.wtarget >= length - 1e-6))[0]:
            self.wstretch[i], self.ws[i], self.wacross[i], self.wdir[i] = int(c[i, 6]), c[i, 7], c[i, 8], c[i, 9]
            self.wstate[i], self.wrun[i], self.wtarget[i] = WALK, False, 0.0
        # Crossing: now and then stop in the road, or think better of it and turn back.
        in_road = crossing & (np.abs(self.wacross) < walks.half[k] - 0.3)
        stop = in_road & (chance[2] < w["stands"] * 40.0 * dt)
        back = in_road & ~stop & (chance[1] < w["hesitates"] * 0.15 * dt)
        for i in np.where(stop)[0]:
            self.wstate[i], self.wtimer[i] = STAND, -float(rng.uniform(2.0, 8.0))
            self.events.append({"time": self.time, "kind": "standing_in_road", "uid": int(self.wuid[i])})
        for i in np.where(back)[0]:
            self.wtarget[i] = -np.sign(self.wtarget[i]) * abs(self.wtarget[i])
        self.wstate = np.where(standing & (self.wtimer >= 0.0), CROSS, self.wstate)
        arrived = crossing & (np.abs(self.wtarget - self.wacross) < 0.03)
        for i in np.where(arrived)[0]:
            other = int(walks.other[k[i]])
            if np.sign(self.wacross[i]) == walks.side[other]:
                self.wstretch[i] = other
            self.wstate[i], self.wrun[i] = WALK, False
            self.wdir[i] = rng.choice([-1.0, 1.0])

        # Where that puts everyone.
        k = self.wstretch
        # A little wandering from side to side as they go along (over eight metres or so: none
        # where they stand), coming and going gently, not dropped all at once as they stop to cross.
        self.wsway = np.clip(self.wsway + np.where(self.wstate == WALK, 1.0, -1.0) * 2.0 * dt, 0.0, 1.0)
        sway = self.wsway * w["wander"] * np.sin(2.0 * math.pi * self.wodo / 8.0 + self.wuid)
        x, z, dx, dz = walks.point(k, self.ws, self.wacross + sway)
        y = walks.height(k, self.ws, self.wacross)
        moving_across = (self.wstate == CROSS) | (self.wstate == STAND) | ((self.wstate == WAIT) & (np.abs(self.wtarget - self.wacross) > 0.05))
        sign = np.sign(self.wtarget - self.wacross)
        hx = np.where(moving_across, -dz * sign, dx * self.wdir)
        hz = np.where(moving_across, dx * sign, dz * self.wdir)
        # Over the side street, straight from corner to corner; stepping down into the road and up again.
        over = lead & (self.wstate == CORNER)
        if over.any():
            c = self.wcorner[over]
            gone = np.hypot(c[:, 3] - c[:, 0], c[:, 4] - c[:, 1])
            part = clip(self.wtarget[over] / np.maximum(gone, 1e-6), 0.0, 1.0)
            x[over], z[over] = c[:, 0] + (c[:, 3] - c[:, 0]) * part, c[:, 1] + (c[:, 4] - c[:, 1]) * part
            kerb = clip(np.minimum(self.wtarget[over], gone - self.wtarget[over]) / 2.0, 0.0, 1.0)
            y[over] = c[:, 2] + (c[:, 5] - c[:, 2]) * part - 0.14 * kerb
            hx[over], hz[over] = c[:, 3] - c[:, 0], c[:, 4] - c[:, 1]
        waiting_corner = lead & (self.wstate == CORNER_WAIT)
        if waiting_corner.any():
            c = self.wcorner[waiting_corner]
            hx[waiting_corner], hz[waiting_corner] = c[:, 3] - c[:, 0], c[:, 4] - c[:, 1]
        # Nobody walks or rides into the player's car.  They may step out in front of it, run at
        # it or cut behind it, but a step that would take them up against its body, or into the
        # road it covers in the next second, is not taken: they stop short, as an animal does,
        # and go on once it has moved off.  (A cyclist rounding a corner across the nose of a car
        # creeping forward, with a hand's width to spare, was run into.)
        held = lead & self._into_ego(x, z)
        if held.any():
            x[held], y[held], z[held] = self.wx[held], self.wy[held], self.wz[held]
            self.ws[held], self.wacross[held], self.wtarget[held] = was[0][held], was[1][held], was[2][held]
            self.wspeed[held] = self.wmove[held] = 0.0
        yaw = np.arctan2(hx, hz)
        # Company keeps its place beside its leader.
        follower = ~lead
        if follower.any():
            of = self.wleader[follower]
            # When the leader turns (about, or towards the kerb), the group turns where it stands:
            # each keeps the place it has (who was behind is now in front), not walking round the
            # leader to the place it had.
            turned = np.abs((yaw[of] - self.waim[of] + math.pi) % (2.0 * math.pi) - math.pi) > 0.5
            if turned.any() and dt > 0.0:
                rows, by = np.where(follower)[0][turned], of[turned]
                ox, oz = np.sin(self.waim[by]), np.cos(self.waim[by])
                vx = oz * self.woff[rows, 0] + ox * self.woff[rows, 1]
                vz = -ox * self.woff[rows, 0] + oz * self.woff[rows, 1]
                nx, nz = np.sin(yaw[by]), np.cos(yaw[by])
                self.woff[rows, 0], self.woff[rows, 1] = vx * nz - vz * nx, vx * nx + vz * nz
            fx, fz = np.sin(yaw[of]), np.cos(yaw[of])
            want_x = x[of] + fz * self.woff[follower, 0] + fx * self.woff[follower, 1]
            want_z = z[of] - fx * self.woff[follower, 0] + fz * self.woff[follower, 1]
            # They walk to their place, a little faster than their leader at most: when the
            # leader turns a corner they come round after, not swung round as if on a pole.
            # Each goes where the leader goes, and closes on its own place by half a metre a
            # second at most.
            gx, gz = self.wx[follower] + (x[of] - self.wx[of]), self.wz[follower] + (z[of] - self.wz[of])
            hx_, hz_ = want_x - gx, want_z - gz
            far = np.hypot(hx_, hz_)
            snap = (np.hypot(want_x - self.wx[follower], want_z - self.wz[follower]) > 6.0) | (dt <= 0.0)
            part = np.where(snap, 1.0, np.minimum(1.0, 0.5 * dt / np.maximum(far, 1e-9)))
            x[follower] = np.where(snap, want_x, gx + hx_ * part)
            z[follower] = np.where(snap, want_z, gz + hz_ * part)
            y[follower], yaw[follower] = y[of], yaw[of]
            self.wstate[follower], self.wspeed[follower], self.wrun[follower] = self.wstate[of], self.wspeed[of], self.wrun[of]
            # (Nor do they walk into the car, keeping up.)
            held = follower & self._into_ego(x, z)
            x[held], y[held], z[held] = self.wx[held], self.wy[held], self.wz[held]
        # Turning: on foot, as quick as a step round; on wheels, no tighter than the bend they can
        # ride at their speed (and slowly where they stand, a foot down, wheeling it round).
        turn = (yaw - self.wyaw + math.pi) % (2.0 * math.pi) - math.pi
        rate = np.where(self.wklass == CYCLIST, np.minimum(self.wturn, self.wbend / np.maximum(self.wmove, 0.1)), self.wturn)
        self.wyaw = self.wyaw + (clip(turn, -rate * dt, rate * dt) if dt > 0.0 else turn)
        rest = (yaw - self.wyaw + math.pi) % (2.0 * math.pi) - math.pi
        # How squarely each now faces the way it wants to go: it goes only as fast as that allows,
        # so the way round is turned before it sets off (never walked or ridden backwards).
        self.wfacing = np.clip(np.cos(rest), 0.0, 1.0) ** 2
        self.waim = yaw
        if follower.any():
            # A leader sets off once its company faces the way too.
            np.minimum.at(self.wfacing, self.wleader[follower], self.wfacing[follower])
        if dt > 0.0:
            self.wvx, self.wvz = (x - self.wx) / dt, (z - self.wz) / dt
            fresh = np.hypot(self.wvx, self.wvz) > 15.0
            self.wvx[fresh] = self.wvz[fresh] = 0.0
        self.wx, self.wy, self.wz = x, y, z
        self._limbs(dt, rest, pace)

    def _limbs(self, dt: float, rest: np.ndarray, pace: np.ndarray) -> None:
        """How each moves its legs (or its wheels): the stride, the push, a foot put down."""
        w = self.wtrait
        speed = self.wspeed
        moving = speed > 0.05
        turning = np.abs(rest) > 0.25
        on_foot = self.wklass == PERSON
        rate = np.where(self.wrun, w["run_rate"], w["rate"])
        share = np.clip(speed / np.maximum(pace, 0.1), 0.35, 1.5) ** 0.6
        # Turning where they stand is stepping round.
        stepping = on_foot & ~moving & turning
        stride = np.where(moving, rate * share, np.where(stepping, 0.6 * rate, 0.0))
        board = self.wboard
        # A board's loop goes by the distance gone (its wheels turn true): a push or a ride.
        loop = np.where(self.wgait == 1, self.wloop[:, 0], self.wloop[:, 1])
        stride = np.where(board, speed / np.maximum(loop, 0.1), stride)
        phase = self.wphase + stride * dt
        wrapped = board & (phase >= 1.0)
        self.wphase = phase % 1.0
        if wrapped.any():
            # At the end of each loop a rider who pushes chooses the next: another push while
            # below their pace (or now and then), else a glide.
            slow = self.wmove < 0.85 * pace
            again = self.rng.random(self.wn) < 0.35
            self.wgait = np.where(wrapped, np.where(self.wkicks & (slow | again), 1, 2), self.wgait)
        rider = self.wklass == CYCLIST
        # Someone on foot who stops settles from the stride they are in to standing (``wdown``
        # going to 1, about a third of a second), and steps off again the quicker.
        settle = on_foot & ~moving & ~stepping
        self.wdown = np.where(on_foot, np.clip(self.wdown + np.where(settle, 3.0, -6.0) * dt, 0.0, 1.0), self.wdown)
        still = settle & (self.wdown >= 1.0)
        self.wgait = np.where(on_foot, np.where(still, 0, np.where(self.wrun & moving, 2, 1)),
                              np.where(board & (self.wgait == 0), np.where(self.wkicks, 1, 2), self.wgait))
        self.wgait = np.where(rider & ~board, 1, self.wgait)
        # A rider slowing to a stop, or wheeling round, puts a foot down; and lifts it to go.
        down = rider & ((self.wmove < 0.5) | (turning & (self.wmove < 1.2)))
        self.wdown = np.where(rider, np.clip(self.wdown + np.where(down, 1.0, -1.0) * FOOT_DOWN_RATE * dt, 0.0, 1.0),
                              self.wdown)
        self.wodo = (self.wodo + speed * dt) % 1.0e4

    def _ego_from(self, rows: np.ndarray):
        """The player's car as each of vehicles ``rows`` has it, in its own frame: how far its
        nearest end is ahead of the vehicle's front (negative: alongside or behind), how far its
        middle is to the vehicle's left, its speed along the vehicle's heading, and how far it
        reaches along and across that heading from its middle [m, m/s]."""
        ego = self._ego
        fx, fz = np.sin(self.yaw[rows]), np.cos(self.yaw[rows])
        dx, dz = ego.position[0] - self.x[rows], ego.position[2] - self.z[rows]
        turned = ego.yaw - self.yaw[rows]
        c, s = np.abs(np.cos(turned)), np.abs(np.sin(turned))
        along = 0.5 * ego.length * c + 0.5 * ego.width * s
        across = 0.5 * ego.length * s + 0.5 * ego.width * c
        ahead = dx * fx + dz * fz - self.half_len[rows] - along
        left = dz * fx - dx * fz
        speed = ego.velocity[0] * fx + ego.velocity[2] * fz
        return ahead, left, speed, along, across

    def _ego_gap(self, x: np.ndarray, z: np.ndarray, radius, ahead_s: float = 0.0) -> np.ndarray:
        """How far each of the points ``(x, z)``, with ``radius`` about it, is from the player's car's body [m];
        with ``ahead_s``, from the body and the road it covers in that many seconds, the way it is going."""
        ego = getattr(self, "_ego", None)
        if ego is None:
            return np.full(np.shape(x), np.inf)
        fx, fz = math.sin(ego.yaw), math.cos(ego.yaw)
        speed = float(ego.velocity[0]) * fx + float(ego.velocity[2]) * fz
        turn = self.__dict__.get("_ego_turn", 0.0)
        gap = np.full(np.shape(x), np.inf)
        # The body where it is, and (with ``ahead_s``) where it will be along the curve it is
        # driving, every few metres over that time: a car turning sweeps the road to its side.
        steps = int(min(math.ceil(abs(speed) * ahead_s / 3.0), 12)) + 1 if ahead_s > 0.0 and abs(speed) * ahead_s > 0.05 else 1
        for t in np.linspace(0.0, ahead_s, steps) if steps > 1 else (0.0,):
            yaw = ego.yaw + turn * t
            if abs(turn) > 1e-3:
                px = ego.position[0] + speed / turn * (math.cos(ego.yaw) - math.cos(yaw))
                pz = ego.position[2] + speed / turn * (math.sin(yaw) - math.sin(ego.yaw))
            else:
                px, pz = ego.position[0] + speed * t * fx, ego.position[2] + speed * t * fz
            hx, hz = math.sin(yaw), math.cos(yaw)
            dx, dz = x - px, z - pz
            along = np.abs(dx * hx + dz * hz) - 0.5 * ego.length
            across = np.abs(dx * hz - dz * hx) - 0.5 * ego.width
            gap = np.minimum(gap, np.hypot(np.maximum(along, 0.0), np.maximum(across, 0.0)))
        return gap - radius

    def _person_gap(self, x: np.ndarray, z: np.ndarray, ahead_s: float) -> np.ndarray:
        """How far each person at ``(x, z)`` is from the player's car (and the road it covers in
        ``ahead_s``) [m], by the box the car meets them as.  Someone on a bicycle is the bicycle: three rings along it, as long as
        it is, not one ring about the rider.  (One ring of the rider's width left the front wheel
        of a bike pointed at the car a hand's width further in than was reckoned, and a cyclist
        who had stopped short of a car turning beside them was hit all the same.)"""
        bike = self.wklass == CYCLIST
        # (Someone on foot is a box too, as the car meets them: its corners, not a ring about them.)
        gap = self._ego_gap(x, z, np.where(bike, BIKE_RING, np.maximum(self.wradius, WALKER_BOX_RING)), ahead_s)
        if bike.any():
            fx, fz = np.sin(self.wyaw), np.cos(self.wyaw)
            for k in (-BIKE_RING_AT, BIKE_RING_AT):
                ring = self._ego_gap(x + fx * k, z + fz * k, BIKE_RING, ahead_s)
                gap = np.where(bike, np.minimum(gap, ring), gap)
        return gap

    def _into_ego(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Which people stepping to ``(x, z)`` would step into the player's car, or into the road it
        is about to cover: nobody steps in from outside, and nobody already that near steps nearer.
        (They may cut across in front of it, run at it or behind it, but they stop short of it.)
        By a car standing still they may pass as near as :data:`WALKER_STILL_CLEAR`: someone
        crossing in front of its bumper, stopped there for keeping their distance, and the car
        waiting for them to cross, stood face to face for good."""
        now = self._person_gap(self.wx, self.wz, WALKER_AHEAD_S)
        then = self._person_gap(x, z, WALKER_AHEAD_S)
        held = (then < WALKER_CLEAR) & ((now >= WALKER_CLEAR) | (then < now - 1e-6))
        ego = getattr(self, "_ego", None)
        if ego is not None and math.hypot(float(ego.velocity[0]), float(ego.velocity[2])) < EGO_STILL:
            # (Clear of where it will have crept to a while later, as well: a car inching up
            # to its stop touched someone it had let pass that near.)
            near = self._person_gap(x, z, WALKER_STILL_AHEAD_S) < WALKER_STILL_CLEAR
            # ...but only past its ends, where they cross: beside it they keep their distance, for a
            # car pulling away on full lock swings its side out (into someone stood by its door).
            fx, fz = math.sin(ego.yaw), math.cos(ego.yaw)
            along = (np.asarray(x) - ego.position[0]) * fx + (np.asarray(z) - ego.position[2]) * fz
            beside = np.abs(along) < 0.5 * ego.length - EGO_STILL_ENDS
            held &= (then < WALKER_STILL_CLEAR) | near | beside
        return held

    def _gap_at(self, x: float, z: float, seconds: float) -> bool:
        """Whether nothing on wheels will reach ``(x, z)`` within ``seconds``."""
        ego = self._ego
        px = np.append(self.x[self.active], ego.position[0])
        pz = np.append(self.z[self.active], ego.position[2])
        vx = np.append(self.vx[self.active], ego.velocity[0])
        vz = np.append(self.vz[self.active], ego.velocity[2])
        rx, rz = x - px, z - pz
        dist = np.hypot(rx, rz)
        speed = np.hypot(vx, vz)
        closing = (vx * rx + vz * rz) / np.maximum(dist, 0.1)
        miss = np.abs(rx * vz - rz * vx) / np.maximum(speed, 0.1)
        danger = (closing > 0.5) & (dist < 6.0 + closing * seconds) & (miss < 6.0)
        return not bool(danger.any())

    # -- reading it -----------------------------------------------------------

    def trailers(self):
        """Pose of every coupled trailer: ``(vehicle index, x, y, z, yaw, pitch)`` arrays."""
        has = np.array([self.models[k].trailer is not None for k in self.model], dtype=bool) & self.active \
            if self.n else np.zeros(0, dtype=bool)
        index = np.where(has)[0]
        if not len(index):
            return index, *(np.zeros(0) for _ in range(5))
        hitch = np.array([self.models[self.model[i]].hitch for i in index])
        length = np.array([self.models[self.model[i]].trailer.length for i in index])
        slide = np.array([self.models[self.model[i]].trailer.opts["slide"] for i in index])
        paths = self.paths
        kx, kz, ky, kyaw = paths.sample(self.route[index], self.s[index] + hitch)
        bogie = length - 1.57 - slide
        bx, bz, by, byaw = paths.sample(self.route[index], self.s[index] + hitch - bogie)
        lat = self.lat[index]
        kx, kz = kx - np.cos(kyaw) * lat, kz + np.sin(kyaw) * lat
        bx, bz = bx - np.cos(byaw) * lat, bz + np.sin(byaw) * lat
        yaw = np.arctan2(kx - bx, kz - bz)
        back = 0.5 * length - 0.95
        pitch = -np.arctan2(ky - by, np.maximum(bogie, 1.0))
        x, z = kx - np.sin(yaw) * back, kz - np.cos(yaw) * back
        y = ky - (ky - by) * back / np.maximum(bogie, 1.0)
        return index, x, y, z, yaw, pitch

    def boxes(self) -> Dict[str, np.ndarray]:
        """Everything that can be hit, as boxes on the ground.

        ``x, z`` centre, ``y`` height of the ground under it, ``yaw``,
        ``half_len``, ``half_wid``, ``top`` how tall [m], ``vx, vz``, ``klass`` (:data:`VEHICLE`,
        :data:`PERSON`, :data:`CYCLIST`), ``uid`` and ``parked`` (see
        :mod:`.parked`).  A semi is two boxes.
        """
        on = self.active if self.n else np.zeros(0, dtype=bool)
        index, tx, ty, tz, tyaw, _ = self.trailers()
        t_len = np.array([0.5 * self.models[self.model[i]].trailer.length for i in index])
        t_top = np.array([self.models[self.model[i]].trailer.height for i in index])
        p = self.parked
        tall = self._tall()
        still, moving = np.zeros(len(p)), np.zeros(int(on.sum()) + len(index) + self.wn)
        cols = {
            "x": [self.x[on], tx, self.wx, p.x], "z": [self.z[on], tz, self.wz, p.z], "y": [self.y[on], ty, self.wy, p.y],
            "yaw": [self.yaw[on], tyaw, self.wyaw, p.yaw],
            "half_len": [self.half_len[on], t_len, self.whalf, p.half_len],
            "half_wid": [self.half_wid[on], np.full(len(index), 1.3), np.full(self.wn, 0.3), p.half_wid],
            "top": [tall[self.model[on]] if self.n else np.zeros(0), t_top, np.full(self.wn, 1.8), tall[p.model]],
            "vx": [self.vx[on], self.vx[index], self.wvx, still], "vz": [self.vz[on], self.vz[index], self.wvz, still],
            "klass": [self.klass[on], np.full(len(index), VEHICLE), self.wklass, np.full(len(p), VEHICLE)],
            "uid": [self.uid[on], self.uid[index], self.wuid, p.uid],
            "turn": [self.turn[on], self.turn[index], np.zeros(self.wn), still],
            "signal": [self.signal[on].astype(float), self.signal[index].astype(float), np.zeros(self.wn), still],
            # Left at the side of the road: 1 parked, 2 with its hazard lights on.
            "parked": [moving, np.where(p.hazard, 2.0, 1.0)],
        }
        return {name: np.concatenate(parts) for name, parts in cols.items()}

    def _tall(self) -> np.ndarray:
        """How tall each model is [m]."""
        if getattr(self, "_tall_of", None) is None or len(self._tall_of) != len(self.models):
            self._tall_of = np.array([m.height for m in self.models], dtype=float)
        return self._tall_of

    def summary(self) -> Dict[str, int]:
        return {"vehicles": int(self.active.sum()) if self.n else 0, "people": int(self.wn), "models": len(self.models)}


__all__ = ["CYCLIST", "Ego", "Model", "PERSON", "Traffic", "TrafficConfig", "VEHICLE", "board_model", "person_model",
           "stride_rate", "traffic_config", "vehicle_model"]
