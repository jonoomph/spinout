# environment.py
"""Gym-style environment wrapper for the Spinout simulator.

This module exposes a minimal :class:`Environment` class that follows the
`gymnasium` API.  The environment is intentionally lightweight – in
``train`` mode nothing is rendered which makes it suitable for automated
testing.  When constructed with ``mode="eval"`` the caller can initialise
the renderer via :meth:`init_renderer` to display a pygame window each step.

To keep the module focused the unit test helpers that previously lived here
have been moved back into ``tests/tests.py`` where they belong.
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple
from itertools import product

import numpy as np

from .glare import SunGlare
from .physics import Terrain, Car
from .roads.plan import (
    DRIVE_LINE_HEIGHT,
    DRIVE_LINE_STEP,
    DRIVE_LINE_WIDTH,
    generate_plan,
    get_safe_start_position_and_rot,
)
from .roads.build import apply_plan, build_road_vertices, build_speed_sign_vertices
from .roads.world import build_world
from .scenario import template_for
from .colors import (
    ROAD_ASPHALT_COLOR,
    ROAD_CONCRETE_COLOR,
    ROAD_GRAVEL_COLOR,
    ROAD_DIRT_TRAIL_COLOR,
    ROAD_GRAVEL_TRAIL_COLOR,
    TERRAIN_GRASS_COLOR,
    TERRAIN_SAND_COLOR,
    TERRAIN_SNOW_COLOR,
    TERRAIN_DIRT_COLOR,
)
from .effects import SkidMarkSystem
from .wind import WindSystem, WindSample
from .control_api import DriverCommand, TelemetrySnapshot, VehicleState
from .planner import PlannerPreviewer
from .drive_line_view import build_line_vertices

if TYPE_CHECKING:  # pragma: no cover - imported for type checking only
    from src.controllers.controller import BaseController


# ---------------------------------------------------------------------------
# Constants shared with the original ``game.py`` script.  They are kept here so
# both the interactive game and the programmatic environment can use the same
# defaults without duplicating definitions.  ``WIDTH`` and ``HEIGHT`` are
# populated at runtime based on the current display.

WIDTH = 0
HEIGHT = 0

WEATHER_MODIFIERS = {"dry": 1.0, "wet": 0.7}

# Grip is a share of dry asphalt's (a peak tyre friction of about 0.85).  Wet, a road keeps
# ``WEATHER_MODIFIERS["wet"]`` of it unless it says otherwise.  Trails (see roads/trails.py), from
# published tyre-road friction tables: loose gravel peaks at about 0.55-0.6 dry and much the same
# wet (the tyre slides on stones rolling over stones, water or not); dry earth at about 0.65-0.68,
# falling to 0.40-0.55 wet, as it turns to mud.
ROAD_TYPES = {
    "asphalt": {"color": ROAD_ASPHALT_COLOR, "friction": 1.0},
    "concrete": {"color": ROAD_CONCRETE_COLOR, "friction": 0.95},
    "gravel": {"color": ROAD_GRAVEL_COLOR, "friction": 0.8},
    "dirt_trail": {"color": ROAD_DIRT_TRAIL_COLOR, "friction": 0.78, "wet_friction": 0.52},
    "gravel_trail": {"color": ROAD_GRAVEL_TRAIL_COLOR, "friction": 0.68, "wet_friction": 0.62},
}
PAVED = ("asphalt", "concrete", "gravel")       # drawn at random as they always were, trails or not
TRAIL_SHARE = 0.12                              # of the drives where a trail could be: a country road

TERRAIN_TYPES = {
    "grass": {"color": TERRAIN_GRASS_COLOR, "friction": 0.7},
    "sand": {"color": TERRAIN_SAND_COLOR, "friction": 0.6},
    "dirt": {"color": TERRAIN_DIRT_COLOR, "friction": 0.6},
    "snow": {"color": TERRAIN_SNOW_COLOR, "friction": 0.5},
}

SURFACES = list(product(WEATHER_MODIFIERS, TERRAIN_TYPES))


def road_grip(road_type: str, weather: str) -> float:
    """A road's grip in some weather, as a share of dry asphalt's."""
    kind = ROAD_TYPES[road_type]
    if weather == "wet":
        return float(kind.get("wet_friction", kind["friction"] * WEATHER_MODIFIERS["wet"]))
    return float(kind["friction"]) * WEATHER_MODIFIERS[weather]


def road_name(road_type: str) -> str:
    """``dirt_trail`` as "Dirt Trail"."""
    return road_type.replace("_", " ").title()
# The car's headlights come on by themselves once the sun is this weak (about 13 degrees up).
HEADLIGHTS_ON_BELOW = 0.12
# The drive is over this near the end of its route [m]: before the car runs out of road, not
# parked in a live lane at the end of it or carried on off the edge of the world.
ROUTE_END_M = 15.0
HEADLIGHT_RANGE_M = 42.0
# How far towards the eye each layer on the road is drawn, so that they never fight (deck: 2).
MARKS_RANK, LINES_RANK = 2.5, 3
EDGING_RANK = 2.2       # the ragged edges of pavement and shoulder: over the verge and shoulder, under any mark
# What each road layer's alpha means to the shader (see roads/paint.py): 1 paint's wear, 2 ground covered.
PAINT_MODES = {"marks": 1, "lines": 1, "edging": 2, "treads": 2, "snow": 2, "ice": 2}
TREADS_RANK = 2.3       # a trail's wheel tracks and worn ground: over the deck, under any mark
SNOW_RANK = 3.4         # snow on the road: over everything on it, paint too
ICE_RANK = 3.6          # and ice over that
SKY_URBAN = {"town": 0.9, "interchange": 0.4, "crossroad": 0.15, "country": 0.03}
CAMERA_NAMES = ("Follow far", "Follow near", "Windscreen", "Free camera", "Roadside", "Drone", "Wheel", "Top down")
FREE_CAMERA = 3
CAR_CAMERAS = (0, 1, 2, 4, 5, 6, 7)                                         # what C goes through, in order
FILMING = {4: "roadside", 5: "drone", 6: "wheel", 7: "top"}                 # those of ``cinema.py``

# Absolute path to bundled data (e.g. car definitions)
DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"


# ---------------------------------------------------------------------------
# Simple Gym-style environment ------------------------------------------------


# The OpenGL window created by ``Environment.init_renderer`` and its flags.
_GL_WINDOW = None


def _window_kind(flags: int) -> int:
    """A window's flags without those F11 changes (fullscreen, resizable, frameless)."""
    import pygame

    return flags & ~(pygame.FULLSCREEN | pygame.RESIZABLE | pygame.NOFRAME)


_TEST_WORLDS: Dict[Tuple[str, str], tuple] = {}


def _test_world(template: str, weather: str):
    """Test world ``template`` (``roads/testworlds.py``), built once and handed out as new each time.

    Nothing about one is drawn from the drive's own stream of chance, so it is the same
    world whichever drive asks first; and what a drive adds to it (things stood in the
    road, junk) is taken out again before the next has it.
    """
    key = (template, weather)
    if key not in _TEST_WORLDS:
        friction = WEATHER_MODIFIERS[weather]
        ground = TERRAIN_TYPES["grass"]
        world = build_world(
            np.random.default_rng([4242, sum(map(ord, template))]), template=template, road_type="asphalt",
            road_friction=road_grip("asphalt", weather), road_color=ROAD_TYPES["asphalt"]["color"],
            skirt_color=ground["color"], terrain_type="grass", color=ground["color"],
            friction=ground["friction"] * friction,
        )
        _TEST_WORLDS[key] = (world, list(world.sites), world.streetscape)
    world, sites, streetscape = _TEST_WORLDS[key]
    if len(world.sites) != len(sites) or world.streetscape is not streetscape or getattr(world, "debris", None) is not None:
        world.sites[:] = sites
        world.streetscape = streetscape
        world.debris = world.debris_radar = world.debris_boxes = None
        world._meshes = None
    return world


class Environment:
    """Spinout simulator wrapped in a Gym-style API.

    Parameters
    ----------
    cfg:
        Optional dictionary with configuration overrides.  The most relevant
        keys are:

        ``render_fps`` (float): Target render cadence for eval mode. When
                             ``dt`` is omitted in eval mode, the outer
                             simulation step defaults to ``1 / render_fps``.
        ``physics_hz`` (float): Target internal physics frequency. When
                             ``substeps`` is omitted, it is derived from
                             ``physics_hz * dt``.
        ``dt`` (float):      Size of each simulation step in seconds.
        ``substeps`` (int):  Number of physics sub-steps per step.
        ``stay_in_lane`` (bool): On generated roads, follow the main lane straight
                             through intersections and omit road closures.
        ``realtime`` (bool): In eval mode, pace simulation against wall clock.
        ``max_realtime_steps_per_frame`` (int | None): Eval-only cap on how
                             many fixed sim steps a single interactive frame
                             may execute to catch up after a hitch. ``None``
                             or values below 1 disable the cap.
        ``max_steps`` (int): Maximum number of steps per episode.
        ``time_limit`` (float): Optional wall clock time limit for an episode.
        ``cost_limit`` (float): Optional accumulated cost limit for an episode.
        ``flat`` (bool):     When ``True`` the environment is a simple flat
                             terrain used by the unit tests.
        ``car_index`` (int): Index into ``data/cars.json`` selecting which car
                             to spawn.

    mode:
        ``"train"`` or ``"eval"``.  In evaluation mode the simulator renders a
        pygame window each step.  In training mode no rendering occurs which
        keeps the simulation lightweight.
    """

    def __init__(
        self,
        cfg: Optional[Dict] = None,
        mode: str = "train",
        status_callback: Optional[Callable[[float, str], None]] = None,
    ):
        self.cfg = cfg or {}
        self.mode = mode
        self.status_callback = status_callback
        self._status_progress = 0.0
        self._status_message = ""

        # Simulation parameters -------------------------------------------------
        self.render_fps = float(self.cfg.get("render_fps", 60.0))
        dt_cfg = self.cfg.get("dt")
        substeps_cfg = self.cfg.get("substeps")
        physics_hz_cfg = self.cfg.get("physics_hz")

        if dt_cfg is None and self.mode == "eval" and self.render_fps > 0.0:
            dt_value = 1.0 / self.render_fps
        else:
            dt_value = float(dt_cfg) if dt_cfg is not None else 0.01

        if physics_hz_cfg is not None and substeps_cfg is None:
            target_physics_hz = max(float(physics_hz_cfg), 1e-6)
            derived_substeps = max(1, int(round(target_physics_hz * dt_value)))
            self.substeps = derived_substeps
        else:
            self.substeps = int(substeps_cfg if substeps_cfg is not None else 5)

        self.dt = float(dt_value)
        self.realtime = bool(self.cfg.get("realtime", self.mode == "eval"))
        max_realtime_steps_cfg = self.cfg.get("max_realtime_steps_per_frame")
        if max_realtime_steps_cfg is None:
            self.max_realtime_steps_per_frame = 4 if self.mode == "eval" else None
        else:
            max_realtime_steps = int(max_realtime_steps_cfg)
            self.max_realtime_steps_per_frame = (
                max_realtime_steps if max_realtime_steps >= 1 else None
            )
        self.max_steps = (
            int(self.cfg["max_steps"]) if "max_steps" in self.cfg else None
        )
        self.time_limit = (
            float(self.cfg["time_limit"]) if "time_limit" in self.cfg else None
        )
        self.cost_limit = (
            float(self.cfg["cost_limit"]) if "cost_limit" in self.cfg else None
        )

        # Internal state --------------------------------------------------------
        self.rng = np.random.default_rng(self.cfg.get("seed"))
        self.step_count = 0
        self.time = 0.0
        self.episode_cost = 0.0
        self.struck, self._struck_ids = [], set()
        self.distance_m = 0.0
        self.top_speed = 0.0
        self.plan: Dict = {}
        self.termination_reason: Optional[str] = None
        self._planner = PlannerPreviewer()
        self.road_signs = None          # what the driver has seen of the stop signs and lights (see sightline.py)
        self._telemetry = TelemetrySnapshot()
        self._prev_velocity = np.zeros(3, dtype=float)
        self._controller: Optional[BaseController] = None
        self._controller_period = 0.0
        self._controller_timer = 0.0
        self._controller_last_command: Optional[DriverCommand] = None
        self._last_driver_command = DriverCommand()
        self._controller_hud = ("No Controller", "Manual Steer")
        self._controller_enabled_last_step = False
        self._controller_following_last_step = False
        self._manual_override_active = False
        self._override_base_steer = 0.0
        # Steering input takes over from an enabled controller until released.
        self.manual_override = bool(self.cfg.get("manual_override", True))
        self.manual_override_deadband = float(self.cfg.get("manual_override_deadband", 1e-3))
        # True for wheels/sticks (absolute position); False for a keyboard.
        self.manual_override_absolute = bool(self.cfg.get("manual_override_absolute", False))
        self._render_accum = 0.0
        self._realtime_anchor: Optional[float] = None
        self._last_realtime_steps_dropped = 0

        # Rendering state ------------------------------------------------------
        self.render_mode = 1
        self.camera_mode = 0
        self.headlights = "auto"   # True, False, or "auto": on as it gets dark
        # The car is drawn as wire, or painted with B (always wire in wireframe, F1).
        # The car is drawn painted; B shows it as wire, with its tyres and shocks.
        self.car_wire = False
        # Sensors drawn fitted to the car ("radar", "lidar"); see ranging.py.
        self.fitted_sensors: set = set()
        # L draws what the radar and lidar see (see ranging.py).
        self.show_ranging = False
        self._ranging = None
        self.surface_idx = 0
        self.surface_info = ""
        self.car_info = ""
        self._last_car_camera_mode = 0
        self._free_camera_active = False
        self.free_cam_pos = np.zeros(3, dtype=float)
        self.free_cam_yaw = 0.0
        self.free_cam_pitch = 0.0
        self.free_cam_speed = 20.0
        self._sun_hold_accum = 0.0
        self.road_layers: dict[str, tuple] = {}

        # Window dimensions (populated when the renderer initialises)
        self.width = 0
        self.height = 0

        # Placeholders; the actual world is created on ``reset``
        self.terrain: Optional[Terrain] = None
        self.car: Optional[Car] = None
        self.rp = None
        self.world = None
        self.skidmarks = SkidMarkSystem()
        self.wind_system: Optional[WindSystem] = None
        self.wind_sample: Optional[WindSample] = None
        self.wind_vectors_enabled = False
        # The turn-signal stalk: "", "left" or "right".  Q and E work it; like a
        # real one it clicks off when the wheel comes back from the turn.
        self.turn_signal = ""
        self._signal_turned = False

    # ------------------------------------------------------------------
    # World generation helpers

    def attach_controller(self, controller: Optional["BaseController"]) -> None:
        """Attach ``controller`` so :meth:`step` can poll it automatically."""

        if controller is self._controller:
            return
        if self._controller is not None:
            self._controller.detach()
        self._controller = controller
        self._controller_last_command = None
        self._controller_timer = 0.0
        self._update_controller_period()
        if controller is not None:
            controller.attach(self)
            controller.reset()
        self._controller_enabled_last_step = bool(controller and controller.enabled)
        self._controller_following_last_step = self._controller_enabled_last_step
        self._controller_hud = self._resolve_hud_labels()

    def _update_controller_period(self) -> None:
        if self._controller is None:
            self._controller_period = 0.0
            return
        rate = max(float(self._controller.control_rate_hz), 1e-3)
        self._controller_period = 1.0 / rate

    def _physics_rate_hz(self) -> float:
        return 1.0 / max(self.dt / max(self.substeps, 1), 1e-9)

    def _resolve_hud_labels(self) -> Tuple[str, str]:
        if self._controller is not None and self._controller.enabled:
            module = self._controller.__class__.__module__.split(".")[-1]
            controller_name = (
                f"{module}.py controller" if module else self._controller.__class__.__name__
            )
            if getattr(self, "_manual_override_active", False):
                return controller_name, "Manual Override"
            if module == "pid":
                steer_label = "PID Steer"
            else:
                pretty = self._controller.__class__.__name__.replace("Controller", "").strip()
                if not pretty:
                    pretty = module or "Auto"
                steer_label = f"{pretty.replace('_', ' ')} Steer"
            return controller_name, steer_label
        return "No Controller", "Manual Steer"

    def _compute_state(self, prev_velocity: np.ndarray) -> VehicleState:
        if self.car is None:
            return VehicleState()
        # In plain numbers, as in ``physics.py``: this is worked out three times a step.
        body = self.car.body
        dt = max(self.dt, 1e-6)
        vx, vy, vz = vel = body.vel.tolist()
        ax, ay, az = [(now - before) / dt for now, before in zip(vel, prev_velocity.tolist())]
        fx, fy, fz = body.rot.rotate3(0, 0, 1)
        rx, ry, rz = body.rot.rotate3(1, 0, 0)
        ux, uy, uz = body.rot.rotate3(0, 1, 0)
        speed = math.sqrt(vx * vx + vy * vy + vz * vz)
        v_ego = vx * fx + vy * fy + vz * fz
        lat_vel_right = vx * rx + vy * ry + vz * rz
        lat_acc_right = ax * rx + ay * ry + az * rz
        long_acc = ax * fx + ay * fy + az * fz
        roll = math.atan2(ux, uy)
        roll_lat = 9.81 * math.sin(roll)
        yaw = math.atan2(fx, fz)
        wx, wy, wz = body.angvel.tolist()
        yaw_rate = wy

        # Keep all intermediate blending in the "right-hand" frame so the
        # existing heuristics continue to behave the same.  Afterwards convert
        # back to a left-positive convention so the telemetry matches the road
        # planner, which treats positive lateral quantities as "left of path".
        centripetal_right = v_ego * yaw_rate
        if abs(lat_acc_right) < abs(centripetal_right) * 0.25 or lat_acc_right * centripetal_right <= 0:
            lat_acc_right = centripetal_right
        else:
            lat_acc_right = 0.5 * (lat_acc_right + centripetal_right)
        lat_vel = -lat_vel_right
        lat_acc = -lat_acc_right
        # Raw device readings.  The rates are taken from how the body's own
        # axes are moving, so they mean the same whatever the handedness of
        # the world's coordinates.
        ay -= -9.81                         # what an accelerometer feels: standing still, gravity held off
        fwd_rate = (wy * fz - wz * fy, wz * fx - wx * fz, wx * fy - wy * fx)
        right_rate = (wy * rz - wz * ry, wz * rx - wx * rz, wx * ry - wy * rx)
        fronts = [w.steer_angle for w in self.car.wheels if w.is_front]
        return VehicleState(
            accelerometer=(ax * fx + ay * fy + az * fz, ax * rx + ay * ry + az * rz, -(ax * ux + ay * uy + az * uz)),
            gyroscope=(-(right_rate[0] * ux + right_rate[1] * uy + right_rate[2] * uz),
                       fwd_rate[0] * ux + fwd_rate[1] * uy + fwd_rate[2] * uz,
                       fwd_rate[0] * rx + fwd_rate[1] * ry + fwd_rate[2] * rz),
            # The wheels' own angle is positive to the right.
            steering_angle=-(sum(fronts) / len(fronts)) if fronts else 0.0,
            speed=speed,
            v_ego=v_ego,
            lat_velocity=lat_vel,
            lat_accel=lat_acc,
            long_accel=long_acc,
            roll=roll,
            roll_lataccel=roll_lat,
            yaw=yaw,
            yaw_rate=yaw_rate,
            pitch=math.asin(max(-1.0, min(1.0, fy))),
            position=tuple(body.pos.tolist()),
            velocity=(vx, vy, vz),
        )

    def _build_snapshot(
        self,
        prev_velocity: np.ndarray,
        preview_hz: Optional[float] = None,
    ) -> TelemetrySnapshot:
        if self.car is None:
            return TelemetrySnapshot()
        state = self._compute_state(prev_velocity)
        preview = self._planner.preview(self.car.body.pos, state.speed, preview_hz)
        target = self._planner.immediate_target(
            self.car.body.pos,
            state.speed,
            state.yaw,
            preview,
        )
        return TelemetrySnapshot(state=state, target=target, future=preview)

    def _refresh_initial_telemetry(self) -> None:
        if self.car is None:
            self._telemetry = TelemetrySnapshot()
            self._prev_velocity = np.zeros(3, dtype=float)
            return
        vel = self.car.body.vel.copy()
        self._prev_velocity = vel.copy()
        self._telemetry = self._build_snapshot(vel)

    def _set_status(self, progress: float, message: str) -> None:
        self._status_progress = progress
        self._status_message = message
        if self.status_callback:
            self.status_callback(progress, message)

    def status(self) -> Tuple[float, str]:
        """Return the last status update produced during setup."""
        return self._status_progress, self._status_message

    def _build_world(self) -> None:
        """(Re)create terrain, roads and the player's car."""

        if getattr(self, "_free_camera_active", False):
            self._exit_free_camera()
        self.camera_mode = 0
        self._last_car_camera_mode = 0
        self._shots = None
        self.wind_vectors_enabled = False
        self.scenario = None
        self.debris = None
        self.holes = None
        from .roads.testworlds import is_test_world

        made_by_hand = is_test_world(self.cfg.get("world"))
        if self.cfg.get("scenario") or made_by_hand:
            # A scenario level, like any world made by hand for tests, is driven in the dry,
            # at noon, with nothing in it that was not put there.
            for key, value in (("weather", "dry"), ("precipitation", "none"), ("sun_time_hours", 12.0),
                               ("debris", "none"), ("parked", "none"), ("traffic", None), ("animals", "none")):
                self.cfg.setdefault(key, value)

        self._draw_day()
        self._set_status(0.2, "Generating terrain...")
        if self.cfg.get("flat"):
            # Deterministic flat terrain used for the physics tests
            self.weather = "dry"
            self.road_type = "asphalt"
            self.terrain_type = "asphalt"
            self.precipitation = "none"
            self.precipitation_strength = 0.0
            self.terrain = Terrain(
                res=120,
                height_scale=0,
                sigma=0,
                terrain_type="asphalt",
                color=[0.2, 0.2, 0.2, 1.0],
            )
            self.terrain.heights[:] = 0
            self.world = None
            rp = None
            self.plan = {}
            self._plan_for_grip()
            self._planner.set_plan(None, None, None)
            self.buildings = {"vertices": np.zeros((0, 10), dtype="f4"), "instances": [], "palette": None, "noise_scale": 0.0}
            self.wind_system = WindSystem(self.rng, self.weather, self.precipitation, calm=True)
            self.wind_sample = self.wind_system.update(0.0)
        else:
            # Procedurally generate a random driving environment
            precip_override = self.cfg.get("precipitation")
            if precip_override not in ("none", "rain"):
                precip_override = None
            strength_override = self.cfg.get("precipitation_strength")
            if strength_override is not None:
                try:
                    strength_override = float(strength_override)
                except (TypeError, ValueError):
                    strength_override = None
            if strength_override is not None:
                strength_override = float(np.clip(strength_override, 0.0, 1.0))

            self.precipitation = "none"
            self.precipitation_strength = 0.0

            weather_override = self.cfg.get("weather")
            if weather_override in ("dry", "wet"):
                self.weather = weather_override
            else:
                self.weather = "wet" if float(self.rng.random()) < 0.50 else "dry"

            (
                self.weather,
                self.precipitation,
                self.precipitation_strength,
            ) = self._choose_precipitation(
                self.weather,
                weather_override=weather_override,
                precip_override=precip_override,
                strength_override=strength_override,
            )
            self.road_type = str(self.rng.choice(list(PAVED), p=[0.7, 0.2, 0.1]))
            self.terrain_type = self.rng.choice(
                list(TERRAIN_TYPES), p=[0.55, 0.15, 0.15, 0.15]
            )
            # ``terrain`` in the config picks the ground (drawn all the same, so the rest is as it was).
            if self.cfg.get("terrain") in TERRAIN_TYPES:
                self.terrain_type = str(self.cfg["terrain"])

            weather_mod = WEATHER_MODIFIERS[self.weather]
            t = TERRAIN_TYPES[self.terrain_type]
            self._set_status(0.5, "Laying roads...")
            # ``world`` in the config picks the layout ("country", "crossroad",
            # "interchange" or "town"); left out, the seed decides.
            scenario = self.cfg.get("scenario")
            template = template_for(scenario, int(self.cfg.get("seed") or 0)) if scenario else self.cfg.get("world")
            self.road_type = self._choose_trail(self.road_type, template, scenario)
            if is_test_world(template):
                # Made by hand: the same road and ground whatever the seed, on asphalt and grass.
                # Built once and kept (see ``_test_world``): a test run uses each many times.
                self.road_type, self.terrain_type = "asphalt", "grass"
                weather_mod = WEATHER_MODIFIERS[self.weather]
                t = TERRAIN_TYPES[self.terrain_type]
                self.world = _test_world(str(template), self.weather)
            else:
                self.world = build_world(
                    self.rng,
                    template=template,
                    road_type=self.road_type,
                    road_friction=road_grip(self.road_type, self.weather),
                    road_color=ROAD_TYPES[self.road_type]["color"],
                    skirt_color=t["color"],
                    terrain_type=self.terrain_type,
                    color=t["color"],
                    friction=t["friction"] * weather_mod,
                    frozen=self.cfg.get("frozen"),
                    stay_in_lane=self.cfg.get("stay_in_lane", False),
                )
            if scenario:
                from .scenario import Scenario

                self.scenario = Scenario(scenario, self.world, seed=int(self.cfg.get("seed") or 0))
                self.scenario.furnish(self.world)
            self.debris = None
            amount = self.cfg.get("debris", "random")
            from .roads.trails import is_trail

            if is_trail(self.road_type) and amount == "random":
                amount = "none"     # a track one lane wide has no room to go round what lies in it
            if not scenario:
                # Things lying in the road (on most drives none): their own stream of chance, so
                # the rest is as it was.  ``debris`` is a level (see ``debris.LEVELS``) or "random".
                # With none, the cones by a few potholes are still put out: they are the road's.
                from .debris import scatter

                if amount in (0, 0.0, False, None, "none"):
                    amount = "none"
                self.debris = scatter(self.world, int(self.world.look_seed), amount)
                if not len(self.debris):
                    self.debris = None
            from .holes import Holes

            self.holes = Holes.of(self.world)
            self._see_holes()
            if scenario:
                # A scene's own junk and potholes.
                self.debris = self.scenario.debris
                self.holes = self.scenario.holes if self.scenario.holes is not None else self.holes
            self.terrain = self.world.terrain
            self.plan = self.world.plan
            rp = self.world.route.drive_line
            self._plan_for_grip()
            self._plan_for_sight()
            self._planner.set_plan(
                self.plan.get("drive_line"),
                self.plan.get("speed_limits"),
                self.plan,
            )
            self.buildings = self.world.buildings
            self.wind_system = WindSystem(
                self.rng,
                self.weather,
                getattr(self, "precipitation", "none"),
            )
            self.wind_sample = self.wind_system.update(0.0)

        self.rp = rp

        if self.terrain_type in TERRAIN_TYPES:
            self.surface_idx = SURFACES.index((self.weather, self.terrain_type))
        else:
            self.surface_idx = 0
        self.surface_info = self._format_surface_info()

        self._set_status(0.7, "Loading car...")

        self._spawn()

    def _spawn(self, station=15.0, speed=0.0, phase=0.0):
        """Start a fresh episode on the loaded terrain and route."""
        with open(DATA_DIR / "cars.json") as f:
            cars = json.load(f)

        car_index = int(self.cfg.get("car_index", 0))
        car_data = cars[car_index]
        self.car = Car(self.terrain, car_data)
        self._paint_car(car_data)
        self.car.show_wind_vectors = self.wind_vectors_enabled
        self.car_info = f"{car_data['make']} {car_data['model']} ({car_data['year']})"

        if self.cfg.get("flat"):
            start_x = self.terrain.width / 4
            start_z = self.terrain.height / 4
            rest_y = (
                self.terrain.get_height(start_x, start_z)
                + self.car.cg_height_m
            )
            self.car.body.pos = np.array([start_x, rest_y, start_z])
        else:
            pos, rot = get_safe_start_position_and_rot(self.terrain, self.rp, station)
            self.car.body.pos, self.car.body.rot = pos, rot
            if speed:
                self.car.body.vel = speed * rot.rotate(np.array([0., 0., 1.]))
                for wheel in self.car.wheels:
                    wheel.ang_vel = speed / wheel.radius
            begin = self.scenario.start() if self.scenario is not None else None
            if begin is not None:
                # A scene says where the car is, the way it points and how fast it is going.
                (x, z), yaw, speed = begin
                self.car.body.pos = np.array([float(x), self.scenario._ground(x, z) + (pos[1] - self.terrain.get_height(pos[0], pos[2])),
                                              float(z)])
                self.car.body.rot = type(rot)(math.cos(0.5 * yaw), 0.0, math.sin(0.5 * yaw), 0.0)
                self.car.body.vel = speed * np.array([math.sin(yaw), 0.0, math.cos(yaw)])
                for wheel in self.car.wheels:
                    wheel.ang_vel = speed / wheel.radius

        self.skidmarks.reset()

        # Reset counters --------------------------------------------------------
        self.step_count = 0
        self.time = phase
        self.episode_cost = 0.0
        self.struck, self._struck_ids = [], set()
        self.distance_m = 0.0
        self.top_speed = 0.0
        self.termination_reason = None
        self._realtime_anchor = None
        self._setup_traffic()
        self.road_signs = None
        if getattr(self, "world", None) is not None:
            from .sightline import RoadSigns

            self.road_signs = RoadSigns(self)

    def _setup_traffic(self) -> None:
        """Other road users, and everything the car can crash into.

        ``cfg["traffic"]``: ``None`` (empty roads), ``"random"``, a density
        from 0 to 1, or a mapping of :class:`~src.sim.traffic.TrafficConfig`
        fields.  ``cfg["collisions"]`` (default on) ends the drive when the
        car touches a vehicle, a person, a building, a post, a sign or a tree,
        at the cost given in ``cfg["crash_penalties"]``.
        """
        from .traffic import Traffic, traffic_config
        from .traffic.collide import CRASH_PENALTIES, Obstacles

        from .rules import StopJudge

        self.crash = None
        self.struck: List[dict] = []                     # what lying in the road has been hit, and its cost
        self.violations: List[dict] = []                 # stop signs and red lights run, and what each cost (see rules.py)
        self._stop_judge = StopJudge()
        self.traffic = None
        self.props = None
        self.wildlife = None
        self.crash_penalties = {**CRASH_PENALTIES, **(self.cfg.get("crash_penalties") or {})}
        world = getattr(self, "world", None)
        self.obstacles = Obstacles.of(world, self.buildings) if self.cfg.get("collisions", True) else None
        if world is None:
            return
        # Its own stream of chance, so that traffic leaves the world as it would have been.
        seed = int(world.look_seed)
        scenario = getattr(self, "scenario", None)
        if scenario is not None:
            # A level brings its own people, things and traffic, and nothing else.
            vehicles = scenario.level.vehicles
            self.traffic = Traffic(world, traffic_config({"vehicles": vehicles, "walkers": 0, "mix": "calm"}
                                                         if scenario.level.world else
                                                         {"vehicles": vehicles, "walkers": 0}, None), seed=seed)
            scenario.attach(self.traffic)
            self.props = scenario
            self.wildlife = scenario.wildlife(world)
            return
        config = traffic_config(self.cfg.get("traffic"), np.random.default_rng([seed, 811]))
        # Vehicles left at the side of the road: most drives have none, a few a great many
        # (``traffic.parked.LEVELS``).  ``parked`` is a level, or "random"; they come with the traffic,
        # or alone where a level is asked for by name.
        parked = self.cfg.get("parked", "random")
        from .roads.trails import is_trail

        if is_trail(getattr(self, "road_type", None)) and parked == "random":
            parked = "none"         # nobody parks on a farm track: there is no room to pass one
        if config is None and isinstance(parked, str) and parked not in ("random", "none"):
            config = traffic_config({"vehicles": 0, "walkers": 0}, None)
        if config is not None:
            self.traffic = Traffic(world, config, seed=seed, parked=parked)
        # Animals and birds: ``animals`` is a level of ``wildlife.LEVELS``, "random" or "none".
        from .wildlife import Wildlife

        self.wildlife = Wildlife.of(world, seed, self.cfg.get("animals", "random"))

    def _sign_image(self, key):
        """The face of a sign, ``key`` = (kind, look seed, text); each is drawn once per world."""
        cache = self.__dict__.setdefault("_sign_images", {})
        if cache.get("world") is not self.world:
            cache.clear()
            cache["world"] = self.world
        if key not in cache:
            from .signs.build import generate_sign

            cache[key] = generate_sign(key[0], seed=key[1], text=key[2],
                                       sign_set=self.world.convention.sign_set).convert("RGBA")
        return cache[key]

    def prepare_renderer(self) -> None:
        """Do what :meth:`init_renderer` can without the GPU: road meshes, sign faces, traffic's meshes.

        Safe to call from another thread, so a loading screen can keep moving
        while it runs; :meth:`init_renderer` then has little left to do.
        """
        world = getattr(self, "world", None)
        if world is None:
            return
        world.road_vertices()
        for sign in world.furniture.signs:
            self._sign_image((sign.kind, world.look_seed + sign.seed % 8, sign.text))
        if self.traffic is not None or getattr(self, "wildlife", None) is not None:
            from .traffic.render import TrafficView

            view = self.__dict__.get("_traffic_view")
            if view is None or view.traffic is not self.traffic or view.wildlife is not self.wildlife:
                self._traffic_view = TrafficView(self.traffic, self.wildlife)

    def _sync_traffic(self):
        """Traffic's renderer with this step's instances in it, or None when there is none to draw.

        The meshes are made the first time; after that a step costs one small
        buffer per mesh, however many views are then drawn of it.
        """
        wildlife = getattr(self, "wildlife", None)
        if (self.traffic is None and wildlife is None) or getattr(self, "render_ctx", None) is None:
            return None
        from .paint import ACTOR_FRAGMENT
        from .shaders import fragment_shader_lit
        from .traffic.render import RANGE_FRAGMENT, ActorRenderer, TrafficView

        ctx = self.render_ctx.ctx
        actors = self.__dict__.get("_actor_renderer")
        if actors is None or actors.ctx is not ctx:
            actors = self._actor_renderer = ActorRenderer(
                ctx, {"lit": fragment_shader_lit, "range": RANGE_FRAGMENT, "gloss": ACTOR_FRAGMENT})
            self._traffic_drawn = None
        view = self.__dict__.get("_traffic_view")
        if view is None or view.traffic is not self.traffic or view.wildlife is not wildlife:
            view = self._traffic_view = TrafficView(self.traffic, wildlife)
            self._traffic_drawn = None
        if self._traffic_drawn is None or self._traffic_drawn[0] is not view:
            actors.load(view.meshes)
            self._traffic_drawn = (view, None)
        if self._traffic_drawn[1] != self.step_count:
            rows = view.instances(self.car.body.pos)
            for mesh in range(len(view.meshes)):
                actors.set_instances(mesh, rows.get(mesh, ()))
            actors.velocity, actors.kinds = view.velocity, view.kinds
            self._traffic_drawn = (view, self.step_count)
        return actors

    def _draw_traffic(self, mvp) -> None:
        actors = self._sync_traffic()
        if actors is None:
            return
        from .paint import CarPaint, traffic_enabled

        scene = self.render_ctx
        name = "lit"
        if traffic_enabled() and "gloss" in actors.programs and scene.mode != 0:
            # Glossy paint, reflecting the picture drawn so far (``paint.py``).
            name = "gloss"
            glossy = scene.__dict__.get("car_paint")
            if glossy is None or glossy.ctx is not scene.ctx:
                glossy = scene.car_paint = CarPaint(scene.ctx)
            glossy.capture([actors.programs[name]])
        program = actors.programs[name]
        scene._apply_common_uniforms(program)
        dark = float(np.clip(1.0 - float(getattr(scene, "sun_intensity", 1.0)) / 0.35, 0.0, 1.0))
        actors.draw(name, mvp, {"noise_scale": 0.0, "terrain_mode": 0, "lamps_on": dark})

    def _paint_car(self, car_data=None) -> None:
        """Give the car this drive's paint: any colour, by the seed (unless the car names its own)."""
        from .carmodel import random_paint

        if getattr(self.car, "paint", None) is None and not (isinstance(car_data, dict) and car_data.get("paint")):
            self.car.paint = random_paint(self.cfg.get("seed"))
        # And its lamps: their tint and brightness, and now and then a headlamp out.
        from .actors.vehicles import random_lamps

        seed = self.cfg.get("seed")
        self.car.lamps = random_lamps(np.random.default_rng(None if seed is None else [int(seed) & 0xFFFFFFFF, 5821]),
                                      player=True)

    def _cast_shadows(self, cam_pos, forward, dt: float) -> Optional[np.ndarray]:
        """Draw what casts a shadow into the sun's depth map for this view (``shadows.py``)."""
        from .carmodel import body_vertices, render_model, wheel_vertices
        from .shadows import SunShadows, enabled

        scene = self.render_ctx
        scene.shadow_on, scene.hero_vp = 0.0, None
        if scene.mode == 0 or not getattr(self, "sun_shadows", True) or not enabled():
            return
        shadows = scene.__dict__.get("sun_shadows")
        if shadows is None or shadows.ctx is not scene.ctx:
            shadows = scene.sun_shadows = SunShadows(scene.ctx)

        def casters(matrix) -> None:
            structures = self.road_layers.get("structures")
            if structures:
                scene.render_lit_mesh(structures[0], matrix)
            # Buildings and plants receive shadows too: not from the map being drawn.
            buildings = getattr(self, "building_renderer", None)
            if buildings is not None:
                buildings.draw(matrix, {"lamps_on": 0.0, "shadow_on": 0.0})
            plants = getattr(self, "plant_renderer", None)
            if plants is not None:
                if "shadow_on" in plants.program:
                    plants.program["shadow_on"].value = 0.0
                plants.draw(matrix)
            actors = self._sync_traffic()
            if actors is not None:
                scene._apply_common_uniforms(actors.programs["lit"])
                actors.draw("lit", matrix, {"noise_scale": 0.0, "terrain_mode": 0})

        car_vertices = None

        def hero(matrix) -> None:
            nonlocal car_vertices
            # The car, alone in a map of its own that moves with it: the one shadow always in
            # the middle of the picture, and the one whose edge must keep still.
            model = render_model(self.car, self.fitted_sensors)
            car_vertices = np.concatenate([body_vertices(self.car, model),
                                           wheel_vertices(self.car, model, self.wheel_spin)])
            scene.render_car_solid(car_vertices, matrix, indices=model.indices)

        middle = np.asarray(self.car.body.pos, dtype=float) if self.car is not None else None
        shadows.draw(scene.light_dir, cam_pos, forward, casters, hero if middle is not None else None, middle)
        if shadows.on > 0.0:
            shadows.bind()
            # (Under rain cloud the light comes from all over: a shadow is only a hint of one.)
            raining = float(scene.rain_intensity) if scene.precipitation == "rain" else 0.0
            scene.shadow_vp, scene.shadow_on = shadows.matrix, shadows.on * (1.0 - 0.85 * min(2.0 * raining, 1.0))
            scene.hero_vp = shadows.hero_matrix
        return car_vertices

    def _ego_box(self):
        """The car as traffic and collisions see it: position, velocity, heading, size."""
        body = self.car.body
        forward = body.rot.rotate(np.array([0.0, 0.0, 1.0]))
        size = self.car.dimensions
        return body.pos, body.vel, math.atan2(forward[0], forward[2]), float(size["length"]), float(size["width"]), \
            float(size["height"])

    def _crash_fault(self, hit) -> str:
        """Whose doing a crash was (see :func:`~src.sim.traffic.collide.crash_fault`)."""
        from .traffic.collide import crash_fault
        from .truth import boxes_of

        position, velocity, yaw, length, _, _ = self._ego_box()
        other_pos = other_vel = None
        boxes = boxes_of(self) if hit.uid is not None else None
        if boxes is not None:
            j = np.flatnonzero(boxes["uid"] == hit.uid)
            if j.size:
                j = int(j[0])
                other_pos = (float(boxes["x"][j]), float(boxes["z"][j]))
                other_vel = np.array([float(boxes["vx"][j]), float(boxes["vz"][j])])
        still_for = self.time - self.__dict__.get("_moving_at", self.time)
        return crash_fault(hit.kind, (float(position[0]), float(position[2])),
                           np.array([float(velocity[0]), float(velocity[2])]), float(yaw), float(length),
                           still_for, other_pos, other_vel)

    def _at_route_end(self) -> bool:
        """Whether the car has come to the end of its route."""
        if getattr(self, "scenario", None) is not None:
            return False                          # a level has a finish of its own
        planner = getattr(self, "_planner", None)
        route = getattr(getattr(self, "world", None), "route", None)
        proj = getattr(planner, "_last_projection", None)
        if route is None or proj is None:
            return False
        # (Routes end short of the map's edge, so this is before the car can leave it too.)
        return float(proj[0]) >= float(route.length) - ROUTE_END_M

    def _step_traffic(self):
        """Move traffic on one step; the :class:`~src.sim.traffic.collide.Hit` if the car has struck something."""
        wildlife = getattr(self, "wildlife", None)
        if self.traffic is None and self.obstacles is None and wildlife is None:
            return None
        from .traffic import Ego
        from .traffic.collide import find_hit

        position, velocity, yaw, length, width, height = self._ego_box()
        if wildlife is not None:
            wildlife.step(self.dt, self.time, Ego(position, velocity, yaw, length, width))
        if self.traffic is not None:
            # Catching up after a slow frame, the car takes each of its steps but
            # traffic takes them as one: it costs as much as the car to move, and
            # moving it several times for one picture only made the next one late.
            self._traffic_owed = self.__dict__.get("_traffic_owed", 0.0) + self.dt
            if self.__dict__.get("_steps_to_come", 0) <= 0:
                if getattr(self, "scenario", None) is not None:
                    self.scenario.step(self, self._traffic_owed)
                self.traffic.step(self._traffic_owed, self.time, Ego(position, velocity, yaw, length, width))
                self._traffic_owed = 0.0
        if not self.cfg.get("collisions", True):
            return None
        bottom = position[1] - self.car.cg_height_m
        hit = find_hit(position, velocity, yaw, 0.5 * length, 0.5 * width, bottom, height, self.obstacles, self.traffic)
        return hit

    def _strike_animals(self) -> List[dict]:
        """An animal the car has just hit, or run over: it costs, and the drive goes on (the animal
        is gone from the world)."""
        wildlife = getattr(self, "wildlife", None)
        if wildlife is None or not len(wildlife) or not self.cfg.get("collisions", True):
            return []
        position, velocity, yaw, length, width, height = self._ego_box()
        bottom = float(position[1]) - self.car.cg_height_m
        # (The car's underside clears the road by ~14 cm: a frog fits beneath it.)
        i = wildlife.struck(float(position[0]), float(position[2]), yaw, 0.5 * length, 0.5 * width, bottom + 0.14,
                            bottom + height, self._wheel_points())
        if i is None:
            return []
        if not hasattr(self, "struck"):
            self.struck = []
        closing = float(math.hypot(velocity[0] - wildlife.vx[i], velocity[2] - wildlife.vz[i]))
        what = wildlife.what(i)
        # Between property and junk; more the faster it was hit.
        most = float(self.crash_penalties.get("animal", 200.0))
        strike = {"kind": "animal", "what": what, "penalty": round(most * float(np.clip(0.3 + closing / 15.0, 0.3, 1.0)), 1),
                  "speed": closing, "position": (float(wildlife.x[i]), float(wildlife.z[i])), "uid": int(wildlife.uid[i])}
        wildlife.knock_out(i)
        self.struck.append(strike)
        self.hud_note(f"Hit a {what}", f"+{strike['penalty']:.0f}")
        return [strike]

    def _strike_debris(self) -> List[dict]:
        """What lying in the road the car has just run into: each costs once, and the drive goes on."""
        debris = getattr(self, "debris", None)
        if debris is None or not len(debris) or not self.cfg.get("collisions", True):
            return []
        position, velocity, yaw, length, width, height = self._ego_box()
        bottom = float(position[1]) - self.car.cg_height_m
        hit = debris.struck(float(position[0]), float(position[2]), yaw, 0.5 * length, 0.5 * width, bottom,
                            bottom + height, wheels=self._wheel_points(), tyre=float(self.car.tire_width),
                            clearance=float(getattr(self.car, "ground_clearance", 0.15)))
        done = self.__dict__.setdefault("_struck_ids", set())
        out = []
        if not hasattr(self, "struck"):
            self.struck = []
        for i in hit:
            if int(i) in done:
                continue
            done.add(int(i))
            from .debris import UID_BASE, strike_cost

            item = debris.items[int(i)]
            speed = float(math.hypot(velocity[0], velocity[2]))
            strike = {"kind": item.kind, "penalty": round(strike_cost(item, speed), 1), "speed": speed,
                      "position": (item.x, item.z), "uid": UID_BASE + int(i)}
            self.struck.append(strike)
            out.append(strike)
            self.hud_note(f"Hit a {item.kind}", f"+{strike['penalty']:.0f}")
        return out

    def _judge_stops(self, speed: float) -> List[dict]:
        """Stop signs and red lights the car has just gone through: each costs once, seen or not, and
        the drive goes on."""
        where, judge = self._planner._last_projection, self.__dict__.get("_stop_judge")
        if where is None or judge is None or not self._planner.stops:
            return []
        ran = judge.step(self._planner.stops, float(where[0]), float(where[1]), speed, self.time)
        for one in ran:
            self.violations.append(one)
            self.hud_note("Ran a red light" if one["kind"] == "red_light" else "Ran a stop sign", f"+{one['penalty']:.0f}")
        return ran

    def _wheel_points(self) -> np.ndarray:
        """Where each wheel meets the road, ``(x, z)``."""
        body = self.car.body
        return np.array([[p[0], p[2]] for p in (body.pos + body.rot.rotate(w.rel_pos) for w in self.car.wheels)])

    def _strike_holes(self) -> List[dict]:
        """Potholes a wheel has just dropped into: each costs once, and the drive goes on."""
        holes = getattr(self, "holes", None)
        if holes is None or not len(holes) or not self.cfg.get("collisions", True):
            return []
        from .holes import UID_BASE, drop_cost

        under = holes.under(self._wheel_points())
        done = self.__dict__.setdefault("_struck_ids", set())
        speed = float(math.hypot(self.car.body.vel[0], self.car.body.vel[2]))
        out = []
        for i in sorted({int(i) for i in under if i >= 0}):
            if UID_BASE + i in done:
                continue
            done.add(UID_BASE + i)
            strike = {"kind": "pothole", "penalty": round(drop_cost(float(holes.depth[i]), speed, 2.0 * float(min(holes.half_len[i], holes.half_wid[i]))), 1), "speed": speed,
                      "position": (float(holes.x[i]), float(holes.z[i])), "uid": UID_BASE + i}
            self.struck.append(strike)
            out.append(strike)
            self.hud_note("Hit a pothole", f"+{strike['penalty']:.0f}")
        return out

    def _see_holes(self) -> None:
        """Which potholes can be seen, under the snow and the water lying on the road now (see
        ``holes.Holes.see``): those that cannot are not told of."""
        holes = getattr(self, "holes", None)
        if holes is None or not len(holes) or not getattr(holes, "where", None):
            return
        from .roads.trails import is_trail

        rain = float(getattr(self, "precipitation_strength", 0.0)) if getattr(self, "precipitation", "none") == "rain" else 0.0
        holes.see(self.world, 1.0 if getattr(self, "weather", "dry") == "wet" else 0.0, rain,
                  is_trail(getattr(self, "road_type", "")))

    def _set_surface(self, weather: str, terrain_type: str) -> None:
        """Update terrain/weather without regenerating the world."""
        weather_override = self.cfg.get("weather") if self.cfg.get("weather") in ("dry", "wet") else None
        precip_override = self.cfg.get("precipitation")
        if precip_override not in ("none", "rain"):
            precip_override = None
        strength_override = self.cfg.get("precipitation_strength")
        if strength_override is not None:
            try:
                strength_override = float(np.clip(float(strength_override), 0.0, 1.0))
            except (TypeError, ValueError):
                strength_override = None

        self.weather, self.precipitation, self.precipitation_strength = self._choose_precipitation(
            weather,
            weather_override=weather_override,
            precip_override=precip_override,
            strength_override=strength_override,
        )

        weather_mod = WEATHER_MODIFIERS[self.weather]
        t = TERRAIN_TYPES[terrain_type]
        self.terrain_type = terrain_type
        self.surface_info = self._format_surface_info()
        calm = bool(self.cfg.get("flat"))
        self.wind_system = WindSystem(
            self.rng,
            weather,
            getattr(self, "precipitation", "none"),
            calm=calm,
        )
        self.wind_sample = self.wind_system.update(0.0)
        # Headless (a replay, a recording) there is nothing to repaint.
        if getattr(self, "render_ctx", None) is not None:
            self.render_ctx.setup_weather(
                weather,
                terrain_type,
                self.road_type,
                getattr(self, "precipitation", "none"),
                getattr(self, "precipitation_strength", 0.0),
            )
            # Refresh fog tint to sky color immediately after weather changes
            self.render_ctx.regenerate_sky_for_sun()

        self.terrain.terrain_type = terrain_type
        self.terrain.color = t["color"]
        friction = t["friction"] * weather_mod
        self.terrain.base_friction = friction
        self.terrain.surface_friction.fill(friction)
        road_mu = road_grip(self.road_type, self.weather)
        self.terrain.road_friction[self.terrain.road_friction > 0] = road_mu
        world = getattr(self, "world", None)
        if world is not None and hasattr(world, "snow") and world.network.drive is None:
            # Snow on the roads comes and goes with the snow on the ground.
            if terrain_type == "snow" and not world.snow:
                from .roads.roadworks import network_seed
                from .roads.snow import plan_snow

                world.snow = plan_snow(world.built, network_seed(world.network), self.cfg.get("frozen"))
            elif terrain_type != "snow":
                world.snow = None
            from .roads.snow import fill_holes, lay_banks

            lay_banks(world.built, world.snow)
            fill_holes(world.built, world.snow)
            from .holes import Holes

            if not getattr(self, "scenario", None):
                self.holes = Holes.of(world)        # (with the holes the snow fills or leaves)
            if world.snow:
                from .roads.snow import stamp_grip

                stamp_grip(self.terrain, world.built, world.snow, road_mu)
            self._see_holes()
            self._plan_for_grip()
            self._plan_for_sight()
            if len(self._planner.s) >= 2:
                self._planner._build_speed_route()     # the cap along the road, for the new grip
        col = np.array(t["color"], dtype="f4")
        if hasattr(self, "t_vertices") and getattr(self, "t_vbo", None) is not None:
            self.t_vertices[:, 3:7] = col
            self.t_vbo.write(self.t_vertices.tobytes())

        if self.plan:
            self.plan["skirt_color"] = list(map(float, t["color"]))
            if getattr(self, "world", None) is not None:
                self.world._meshes = None
            if getattr(self, "render_ctx", None):
                self._build_road_layers()

    def _cycle_surface(self) -> None:
        self.surface_idx = (self.surface_idx + 1) % len(SURFACES)
        weather, terrain = SURFACES[self.surface_idx]
        self._set_surface(weather, terrain)

    def _choose_precipitation(
        self,
        weather: str,
        weather_override: Optional[str] = None,
        precip_override: Optional[str] = None,
        strength_override: Optional[float] = None,
    ) -> tuple[str, str, float]:
        """Pick precipitation and strength based on weather and overrides."""
        precipitation = "none"
        strength = 0.0

        if precip_override is not None:
            precipitation = precip_override
            if precipitation == "rain":
                strength = (
                    float(np.clip(strength_override, 0.0, 1.0))
                    if strength_override is not None
                    else float(self.rng.uniform(0.25, 1.0))
                )
        else:
            if weather == "wet" and float(self.rng.random()) < 0.5:
                precipitation = "rain"
                strength = (
                    float(np.clip(strength_override, 0.0, 1.0))
                    if strength_override is not None
                    else float(self.rng.uniform(0.25, 1.0))
                )

        if precipitation == "rain" and weather != "wet" and weather_override not in ("dry", "wet"):
            weather = "wet"

        return weather, precipitation, strength

    def _plan_for_grip(self) -> None:
        """Brake and corner no harder than a trail or a snowy road allows (planned, not in a hurry).

        Paved roads without snow keep the usual limits: they have the grip for them, wet or dry.
        On the others the plan keeps to under half of what the slipperiest stretches give (ice
        aside), and cruises a little under the posted limit where that is very little.  On a
        snowy road the plan also reads the grip off the ground as it goes, bends and ice and all
        (see ``planner.py``).
        """
        from .roads.trails import is_trail
        from .speed_plan import ComfortLimits

        base, comfort = ComfortLimits(), self._planner.comfort
        for name in ("decel", "lat_accel", "yellow_decel", "hard_decel", "limit_factor"):
            setattr(comfort, name, getattr(base, name))
        self._planner.grip_at = None
        world = getattr(self, "world", None) if not self.cfg.get("flat") else None
        snow = getattr(world, "snow", None) if world is not None else None
        # What the tyres hold sideways here [m/s^2] (``physics.py`` grips at 1.2 times the road's
        # friction): every move round something in the road is kept within a share of it
        # (``hazards.for_grip``), wet roads too.
        grip = road_grip(self.road_type, self.weather) if getattr(self, "road_type", None) in ROAD_TYPES else 1.0
        if snow and world is not None:
            from .roads.snow import lowest_grip

            grip = lowest_grip(snow, world.built, grip)
        self._planner.tyres = 9.81 * 1.2 * grip
        if not snow and not is_trail(getattr(self, "road_type", None)):
            return
        # Where the grip changes along the road (snow, ice), the plan reads it off the ground.
        self._planner.grip_at = self.terrain.get_friction if snow else None
        grip = road_grip(self.road_type, self.weather)
        if snow:
            from .roads.snow import lowest_grip

            grip = lowest_grip(snow, world.built, grip)
        tyres = 9.81 * 0.85 * grip          # m/s^2 the tyres can give
        comfort.decel = min(base.decel, 0.45 * tyres)
        comfort.lat_accel = min(base.lat_accel, 0.45 * tyres)
        comfort.yellow_decel = min(base.yellow_decel, 0.55 * tyres)
        comfort.hard_decel = min(base.hard_decel, 0.9 * tyres)
        comfort.limit_factor = float(np.clip(0.5 + grip, 0.75, 1.0)) * base.limit_factor

    def _draw_day(self) -> None:
        """The hour and the sky of this drive, known with or without a window to draw them in."""
        from .sky import hour_drawn, sample_look

        seed = self.cfg.get("seed")
        # A drive made from a seed has the same sky each time; without one it is left to chance.
        self._day_seed = [int(seed) if seed is not None else int(np.random.default_rng().integers(2**31)), 53]
        self.sky_look = sample_look(np.random.default_rng([*self._day_seed, 7741]))
        if self.cfg.get("sun_use_local_time"):
            now = datetime.now()
            self.sun_hour = now.hour + now.minute / 60.0 + now.second / 3600.0
        elif "sun_time_hours" in self.cfg:
            self.sun_hour = float(self.cfg["sun_time_hours"])
        else:
            self.sun_hour = hour_drawn(self._day_seed)

    def _plan_for_sight(self) -> None:
        """In the dark and in heavy rain, no faster than the car can stop in what can be seen."""
        from .truth import FairPlay, sight_in

        fair, planner = FairPlay(), self._planner
        reach = sight_in(self, fair.reach_m, dark=True)
        planner.see_speed = None
        if reach < fair.reach_m - 1.0:
            brakes = min(float(planner.comfort.hard_decel), 0.7 * float(planner.tyres or 9.81))
            # (It is seen from the windscreen, 2 m behind the nose, and stopped short of by 3 m; the
            # brakes take a third of a second to come on in full after it is known of.)
            late = brakes * (fair.reaction_s + 0.35)
            planner.see_speed = math.sqrt(late * late + 2.0 * brakes * max(reach - 5.0, 1.0)) - late

    def _choose_trail(self, road_type: str, template, scenario) -> str:
        """The drive's road: ``road_type`` as drawn, or, some of the time, a dirt or gravel trail.

        ``road_type`` in the config picks one; ``trails`` False never draws a trail.  Left out, a
        trail is drawn only where one can be (a country road, or a layout still to be drawn),
        from the seed but not from the drive's own stream of chance, so that every world that
        is not a trail is as it was.
        """
        from .roads.trails import TRAIL_TEMPLATES, TRAIL_TYPES, is_trail

        asked = self.cfg.get("road_type")
        if asked in ROAD_TYPES:
            if is_trail(asked) and template not in (None,) + tuple(name for name, _ in TRAIL_TEMPLATES):
                return road_type        # no trail runs through a town or an interchange
            return str(asked)
        if scenario or self.cfg.get("trails") is False or \
                template not in (None,) + tuple(name for name, _ in TRAIL_TEMPLATES):
            return road_type
        seed = self.cfg.get("seed")
        rng = np.random.default_rng([int(seed), 4721]) if seed is not None else np.random.default_rng()
        if float(rng.random()) >= TRAIL_SHARE:
            return road_type
        return str(TRAIL_TYPES[int(rng.integers(len(TRAIL_TYPES)))])

    def _format_surface_info(self) -> str:
        """Human-friendly surface/weather string for the HUD."""
        precip = getattr(self, "precipitation", "none")
        strength = float(getattr(self, "precipitation_strength", 0.0))
        if precip == "rain":
            pct = int(round(np.clip(strength, 0.0, 1.0) * 100))
            precip_text = f"Rain {pct}%"
        else:
            precip_text = "No Rain"
        return (
            f"{precip_text} | "
            f"{self.weather.title()} {road_name(self.road_type)} | {self.terrain_type.title()}"
        )

    def switch_car(self, car_index: int) -> None:
        """Swap to a different car without rebuilding the world.

        The simulation counters are reset but terrain, road and weather remain
        unchanged.  The new car spawns at the original start position so the
        user can quickly compare vehicles on the same track.
        """

        with open(DATA_DIR / "cars.json") as f:
            cars = json.load(f)

        car_index = int(car_index)
        car_data = cars[car_index]

        # Spawn new car at the same safe start used during reset
        if self.cfg.get("flat"):
            start_x = self.terrain.width / 4
            start_z = self.terrain.height / 4
            ground_h = self.terrain.get_height(start_x, start_z)
            rot = self.car.body.rot
            self.car = Car(self.terrain, car_data)
            self._paint_car(car_data)
            self.car.show_wind_vectors = self.wind_vectors_enabled
            self.car.body.pos = np.array([start_x, ground_h + self.car.cg_height_m, start_z])
            self.car.body.rot = rot
        else:
            pos, rot = get_safe_start_position_and_rot(self.terrain, self.rp, 15.0)
            self.car = Car(self.terrain, car_data)
            self._paint_car(car_data)
            self.car.show_wind_vectors = self.wind_vectors_enabled
            self.car.body.pos, self.car.body.rot = pos, rot
        self.car_info = f"{car_data['make']} {car_data['model']} ({car_data['year']})"
        self.cfg["car_index"] = car_index

        self.skidmarks.reset()

        # Reset episode counters
        self.step_count = 0
        self.time = 0.0
        self.episode_cost = 0.0
        self.struck, self._struck_ids = [], set()
        self.distance_m = 0.0
        self.top_speed = 0.0
        self.termination_reason = None
        self._realtime_anchor = None

    # ------------------------------------------------------------------
    # Rendering helpers

    def _compute_follow_camera_pose(self, mode: int, car_dir: np.ndarray, car_up_vec: np.ndarray):
        car_right = self.car.body.rot.rotate(np.array([1, 0, 0]))
        world_up = np.array([0.0, 1.0, 0.0])
        if mode == 2:
            # Where the device's cameras are: top centre of the windscreen,
            # looking out over the hood.
            from .carmodel import mount_pose

            cam_pos = mount_pose(self.car, "camera")[0]
            forward = car_dir / (np.linalg.norm(car_dir) + 1e-8)
            right = car_right / (np.linalg.norm(car_right) + 1e-8)
            up_vec = car_up_vec / (np.linalg.norm(car_up_vec) + 1e-8)
        else:
            cam_dist = 8 if mode == 0 else 4
            cam_hgt = 2 if mode == 0 else 1.2
            cam_pos = self.car.body.pos - car_dir * cam_dist + np.array([0.0, cam_hgt, 0.0])
            forward = self.car.body.pos - cam_pos
            forward /= np.linalg.norm(forward) + 1e-8
            right = np.cross(world_up, forward)
            if np.linalg.norm(right) < 1e-6:
                right = np.array([1.0, 0.0, 0.0])
            else:
                right /= np.linalg.norm(right)
            up_vec = np.cross(forward, right)
            up_vec /= np.linalg.norm(up_vec) + 1e-8
        return cam_pos, forward, right, up_vec

    def _free_camera_axes(self):
        cos_pitch = math.cos(self.free_cam_pitch)
        view_dir = np.array(
            [
                math.sin(self.free_cam_yaw) * cos_pitch,
                math.sin(self.free_cam_pitch),
                math.cos(self.free_cam_yaw) * cos_pitch,
            ],
            dtype=float,
        )
        norm = np.linalg.norm(view_dir)
        if norm < 1e-6:
            view_dir = np.array([0.0, 0.0, 1.0], dtype=float)
            norm = 1.0
        view_dir /= norm
        forward = view_dir
        world_up = np.array([0.0, 1.0, 0.0], dtype=float)
        right = np.cross(world_up, forward)
        right_norm = np.linalg.norm(right)
        if right_norm < 1e-6:
            right = np.array([1.0, 0.0, 0.0], dtype=float)
        else:
            right /= right_norm
        up_vec = np.cross(forward, right)
        up_norm = np.linalg.norm(up_vec)
        if up_norm < 1e-6:
            up_vec = np.array([0.0, 1.0, 0.0], dtype=float)
        else:
            up_vec /= up_norm
        return forward, right, up_vec

    def _update_sun_controls(self, pygame_module):
        """Move sun along its orbit while '+' / '-' are held."""
        if not getattr(self, "render_ctx", None):
            return
        keys = pygame_module.key.get_pressed()
        rate_minutes = 120.0  # minutes per second while held (12 steps of 10 min each)
        plus_pressed = (
            keys[getattr(pygame_module, "K_PLUS", pygame_module.K_EQUALS)]
            or keys[getattr(pygame_module, "K_EQUALS", pygame_module.K_EQUALS)]
            or keys[getattr(pygame_module, "K_KP_PLUS", pygame_module.K_KP_PLUS)]
        )
        minus_pressed = (
            keys[getattr(pygame_module, "K_MINUS", pygame_module.K_MINUS)]
            or keys[getattr(pygame_module, "K_KP_MINUS", pygame_module.K_KP_MINUS)]
        )
        direction = 0.0
        if plus_pressed:
            direction += 1.0
        if minus_pressed:
            direction -= 1.0
        self._setting_clock = direction != 0.0
        if direction == 0.0:
            self._sun_hold_accum = 0.0
            return
        self._sun_hold_accum += self.dt * rate_minutes * direction
        step = int(self._sun_hold_accum / 10.0)  # 10-minute steps
        if step != 0:
            self._sun_hold_accum -= step * 10.0
            delta_hours = (step * 10.0) / 60.0
            new_hour = (self.render_ctx.sun_time_hours + delta_hours) % 24.0
            self.render_ctx.set_sun_time_hours(new_hour, snap_to_hour=False, keep_atmos=True)
            self.render_ctx.regenerate_sky_for_sun()
            self.sun_hour, before = new_hour, self._planner.see_speed
            self._plan_for_sight()
            if self._planner.see_speed != before and len(self._planner.s) >= 2:
                self._planner._build_speed_route()

    def _enter_free_camera(self):
        if self.car is None:
            return
        car_dir = self.car.body.rot.rotate(np.array([0, 0, 1]))
        car_up_vec = self.car.body.rot.rotate(np.array([0, 1, 0]))
        last = getattr(self, "_last_car_camera_mode", 0)
        if last in FILMING:
            cam_pos, forward = self._film(last, 0.0)[:2]
        else:
            cam_pos, forward, _, _ = self._compute_follow_camera_pose(last, car_dir, car_up_vec)
        self.free_cam_pos = np.array(cam_pos, dtype=float)
        forward_norm = forward / (np.linalg.norm(forward) + 1e-8)
        self.free_cam_yaw = math.atan2(forward_norm[0], forward_norm[2])
        self.free_cam_pitch = math.asin(float(np.clip(forward_norm[1], -0.999, 0.999)))
        self._free_camera_active = True
        if self.mode == "eval":
            try:
                import pygame

                if pygame.get_init():
                    pygame.mouse.set_visible(False)
                    pygame.event.set_grab(True)
                    pygame.mouse.get_rel()
            except Exception:
                pass

    def _exit_free_camera(self):
        if not self._free_camera_active:
            return
        self._free_camera_active = False
        if self.mode == "eval":
            try:
                import pygame

                if pygame.get_init():
                    pygame.event.set_grab(False)
                    pygame.mouse.set_visible(True)
                    pygame.mouse.get_rel()
            except Exception:
                pass

    def _set_camera_mode(self, new_mode: int):
        new_mode = int(np.clip(new_mode, 0, len(CAMERA_NAMES) - 1))
        prev = self.camera_mode
        if prev == new_mode:
            return
        if prev == 3:
            self._exit_free_camera()
        if new_mode == 3:
            if prev != 3:
                self._last_car_camera_mode = prev
            self.camera_mode = new_mode
            self._enter_free_camera()
        else:
            self.camera_mode = new_mode
            self._last_car_camera_mode = new_mode

    def _follow_window_size(self) -> None:
        """Draw at the window's size when it changes (F11, or the window dragged larger)."""
        from . import window

        size = window.size()
        if size is None or size == (self.width, self.height) or min(size) < 64:
            return
        self._resize(size)

    def _resize(self, size: Tuple[int, int]) -> None:
        """Draw at ``size`` from now on.

        Only what depends on the size is changed: the projection, and the HUD
        and pause pictures.  Nothing on the graphics card is made again, so
        the switch is instant.
        """
        import pygame
        from .hud import Hud

        global WIDTH, HEIGHT
        self.width, self.height = WIDTH, HEIGHT = int(size[0]), int(size[1])
        self.render_ctx.set_view_size(self.width, self.height, self.__dict__.get("_window_fov", 60.0))
        self.hud_surf = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        old = self.__dict__.get("hud")
        self.hud = Hud((self.width, self.height))
        if old is not None:
            self.hud.show_keys, self.hud.show_details = old.show_keys, old.show_details
            if old._note is not None:
                self.hud.note(*old.last_note)
        self._pause_surf = None

    def hud_note(self, text: str, detail: str = "") -> None:
        """Show a short note at the top of the screen, if there is a screen."""
        self._hud_call("note", text, detail)

    def _hud_call(self, name: str, *args) -> None:
        hud = self.__dict__.get("hud")
        if hud is not None:
            getattr(hud, name)(*args)

    def _terrain_label(self) -> str:
        """The weather and the ground beside the road, e.g. "Wet snow"."""
        return f"{str(self.weather).title()} {self.terrain_type}"

    def _cycle_camera_mode(self):
        # (From the free camera: on from the one it was left for.)
        now = self.camera_mode if self.camera_mode != FREE_CAMERA else getattr(self, "_last_car_camera_mode", 0)
        self._set_camera_mode(CAR_CAMERAS[(CAR_CAMERAS.index(now) + 1) % len(CAR_CAMERAS)])

    def _film(self, mode: int, dt: float):
        """The view of one of the cameras that film the car (``cinema.py``)."""
        from .cinema import Shots

        if self.__dict__.get("_shots") is None:
            self._shots = Shots(self)
        return self._shots.view(FILMING[mode], dt)

    def _toggle_free_camera(self):
        if self.camera_mode == 3:
            self._set_camera_mode(getattr(self, "_last_car_camera_mode", 0))
        else:
            self._set_camera_mode(3)

    @property
    def flying(self) -> bool:
        """The free camera is up: W, A, S and D fly it, and do nothing else."""
        return self.camera_mode == FREE_CAMERA and bool(getattr(self, "_free_camera_active", False))

    def _update_free_camera(self, pygame_module):
        if not self._free_camera_active:
            return
        mx, my = pygame_module.mouse.get_rel()
        sensitivity = 0.0025
        self.free_cam_yaw += mx * sensitivity
        self.free_cam_pitch -= my * sensitivity
        limit = math.radians(89.0)
        self.free_cam_pitch = float(np.clip(self.free_cam_pitch, -limit, limit))

        move = np.zeros(3, dtype=float)
        forward, right, _ = self._free_camera_axes()
        view_forward = forward
        view_right = right
        up = np.array([0.0, 1.0, 0.0], dtype=float)
        keys = pygame_module.key.get_pressed()
        if keys[pygame_module.K_w]:
            move += view_forward
        if keys[pygame_module.K_s]:
            move -= view_forward
        if keys[pygame_module.K_a]:
            move -= view_right
        if keys[pygame_module.K_d]:
            move += view_right
        if keys[pygame_module.K_SPACE]:
            move += up
        if keys[pygame_module.K_LSHIFT] or keys[pygame_module.K_RSHIFT]:
            move -= up

        norm = np.linalg.norm(move)
        if norm > 1e-6:
            move /= norm
            self.free_cam_pos += move * self.free_cam_speed * self.dt

    _DRIVING_LINE_NOSE_M = 1.0  # front overhang past the front axle
    _DRIVING_LINE_AHEAD_M = 150.0

    def _driving_line_vertices(self) -> np.ndarray:
        """Triangle strip (as position + colour vertices) for the live driving line."""
        if self.car is None or self.terrain is None:
            return np.zeros(0, dtype="f4")
        projection = self._planner._last_projection
        if projection is None:
            return np.zeros(0, dtype="f4")
        s_now = float(projection[0])
        # Start at the front bumper so the line leads the car.
        nose = 0.5 * float(getattr(self.car, "wheelbase_m", 2.7)) + self._DRIVING_LINE_NOSE_M
        raw = self._planner.driving_line_points(
            s_now + nose,
            s_now + self._DRIVING_LINE_AHEAD_M,
            DRIVE_LINE_STEP,
        )
        if len(raw) < 2:
            return np.zeros(0, dtype="f4")
        speed_plan = self._planner.speed
        start = max(float(self._planner.s[0]), s_now + nose)
        stations = [start + i * DRIVE_LINE_STEP for i in range(len(raw))]
        if speed_plan.profile.empty:
            accels = [0.0] * len(stations)
        else:
            accels = speed_plan.profile.accel_at(np.array(stations)).tolist()
        setback = float(self._planner.config.stop_setback_m)
        bars = []
        for stop in self._planner.stops:
            if stop.cleared or stop.kind == "end" or not stop.known:
                continue
            kind = "stop"
            if stop.kind == "signal" and stop.state_fn is not None:
                kind = stop.shows(self.time)
                if kind == "green":
                    continue
            bars.append((stop.s + setback, kind))
        # Short of someone in the way: where the front of the car will stop.
        for stop in speed_plan.hazards.values():
            if stop.s + nose >= s_now + nose:
                bars.append((stop.s + nose, "stop"))
        terrain = self.terrain
        route = self.world.route if getattr(self, "world", None) is not None else None
        if route is None:
            def height(x, z):
                return float(terrain.get_height(x, z))
        else:
            # On a bridge the line belongs to the road the route is on, not the
            # one underneath: look for the surface near the route's own height.
            tree = self._route_tree()

            def height(x, z):
                _, i = tree.query((x, z))
                return float(terrain.get_height(x, z, y=float(route.height[i]) + 1.0))
        return build_line_vertices(
            stations,
            [(x, z, nx, nz) for x, z, nx, nz, _ in raw],
            accels,
            height,
            width=DRIVE_LINE_WIDTH,
            lift=DRIVE_LINE_HEIGHT,
            stop_bars=bars,
            offsets=[p[4] for p in raw],
            surface=self._line_surface(),
        )

    _LINE_SURFACE_LATERALS = (-2.25, -1.5, -0.75, 0.0, 0.75, 1.5, 2.25)

    def _line_surface(self):
        """Fast ground height near the road line: ``f(station, metres left) -> height or None``.

        Looking the ground up for every point of the driving line each frame
        is slow, and the ground under the route does not change, so it is
        sampled once per route into a table (stations by lateral offsets).
        """
        planner = self._planner
        positions = planner.positions
        cached = getattr(self, "_line_surface_cache", None)
        if cached is not None and cached[0] is positions and cached[1] is self.terrain:
            return cached[2]
        fn = None
        if positions.shape[0] >= 2:
            s_all = np.asarray(planner.s, dtype=float)
            # About every 2 m is plenty: roads are smooth along their length.
            keep = [0]
            for i in range(1, len(s_all)):
                if s_all[i] - s_all[keep[-1]] >= 2.0 or i == len(s_all) - 1:
                    keep.append(i)
            s_tab = s_all[keep]
            if len(s_tab) >= 2 and np.all(np.diff(s_tab) > 0.0):
                pts = np.asarray(positions, dtype=float)[keep]
                tangents = np.array([planner._tangent_at(float(s)) for s in s_tab])
                normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])
                route = self.world.route if getattr(self, "world", None) is not None else None
                hint = None
                if route is not None:
                    _, near = self._route_tree().query(pts)
                    hint = np.asarray(route.height, dtype=float)[near] + 1.0
                lats = self._LINE_SURFACE_LATERALS
                terrain = self.terrain
                table = []
                for i in range(len(s_tab)):
                    row = []
                    for lat in lats:
                        x, z = pts[i] + normals[i] * lat
                        if hint is None:
                            row.append(float(terrain.get_height(x, z)))
                        else:
                            row.append(float(terrain.get_height(x, z, y=float(hint[i]))))
                    table.append(row)
                # Off the edge of a road's mesh the height can be undefined:
                # use the height under the line itself there.
                grid = np.asarray(table, dtype=float)
                mid = grid[:, len(lats) // 2].copy()
                good = np.isfinite(mid)
                if good.any() and not good.all():
                    mid[~good] = np.interp(s_tab[~good], s_tab[good], mid[good])
                grid = np.where(np.isfinite(grid), grid, mid[:, None])
                table = grid.tolist()
                if np.all(np.isfinite(grid)):
                    stations = s_tab.tolist()
                    lat0, lat_step, last = lats[0], lats[1] - lats[0], len(lats) - 1
                    s_first, s_last, top = stations[0], stations[-1], len(stations) - 2
                    from bisect import bisect_right

                    def fn(s, lateral):
                        u = (lateral - lat0) / lat_step
                        if u < 0.0 or u > last or s < s_first or s > s_last:
                            return None
                        i = min(bisect_right(stations, s) - 1, top)
                        t = (s - stations[i]) / (stations[i + 1] - stations[i])
                        k = min(int(u), last - 1)
                        f = u - k
                        a, b = table[i], table[i + 1]
                        low = a[k] + (a[k + 1] - a[k]) * f
                        return low + (b[k] + (b[k + 1] - b[k]) * f - low) * t
        self._line_surface_cache = (positions, self.terrain, fn)
        return fn

    def set_turn_signal(self, side: str) -> None:
        """Move the turn-signal stalk: ``"left"``, ``"right"`` or ``""`` for off."""
        if side not in ("", "left", "right"):
            raise ValueError(f"turn signal is 'left', 'right' or '', not {side!r}")
        if side != getattr(self, "turn_signal", ""):
            self._signal_since = float(getattr(self, "time", 0.0))
        self.turn_signal = side
        self._signal_turned = False

    def _cancel_turn_signal(self, steering_angle: float) -> None:
        """Click the stalk off once the wheels have turned its way and come back."""
        if not self.turn_signal:
            return
        toward = steering_angle if self.turn_signal == "left" else -steering_angle     # left is positive
        if toward > 0.12:
            self._signal_turned = True
        elif self._signal_turned and toward < 0.03:
            self.set_turn_signal("")

    def _plan_hud(self) -> Optional[str]:
        """One line for the HUD: the planned speed and what the plan is slowing for."""
        planner = self._planner
        if planner.s.size < 2 or planner.speed.profile.empty:
            return None
        target = self._telemetry.target if self._telemetry is not None else None
        if target is None:
            return None
        parts = [f"Plan: {target.speed * 2.23694:.0f} mph"]
        status = planner.speed.status
        names = {"stop_sign": "stop sign", "signal": "signal", "end": "end of route", "yield": "someone in the way"}
        if status.phase == "stopped":
            what = names.get(status.stop_kind, "stop")
            wait = f" {status.wait_remaining:.0f}s" if status.wait_remaining > 0.2 else ""
            parts.append(f"stopped at {what}{wait}")
        elif status.stop_kind and math.isfinite(status.stop_distance) and status.stop_distance < 150.0:
            what = names.get(status.stop_kind, "stop")
            if status.stop_kind == "signal" and status.signal_state:
                what = f"{status.signal_state} signal"
            verb = "stopping for" if status.phase == "braking" else "approaching"
            if status.stop_kind == "signal" and status.signal_state == "green":
                verb = "approaching"
            parts.append(f"{verb} {what} in {status.stop_distance:.0f} m")
        elif status.phase == "braking":
            parts.append("slowing")
        elif status.phase == "accelerating":
            parts.append("speeding up")
        lead = getattr(self._controller, "lead", None) if self._controller_following_last_step else None
        if lead is not None and getattr(self._controller, "following", False):
            what = {5: "person", 6: "cyclist"}.get(lead.kind, "vehicle")
            parts.append(f"following {what} {lead.distance:.0f} m ahead at {max(lead.speed, 0.0) * 2.23694:.0f} mph")
        decider = getattr(self._controller, "decider", None) if self._controller_following_last_step else None
        if decider is not None and decider.reason:
            parts.append(decider.reason)
        route = self.world.route if getattr(self, "world", None) is not None else None
        projection = planner._last_projection
        if route is not None and projection is not None:
            ahead = [m for m in route.maneuvers if 0.0 < m["s"] - projection[0] < 250.0 and m["kind"] != "straight"]
            if ahead:
                label = {"left": "turn left", "right": "turn right", "exit": "take the exit", "merge": "merge"}
                parts.append(f"next: {label.get(ahead[0]['kind'], ahead[0]['kind'])} in {ahead[0]['s'] - projection[0]:.0f} m")
        if self.turn_signal:
            parts.append(f"signal: {self.turn_signal}")
        return "  |  ".join(parts)

    _SIGN_DRAW_DISTANCE_M = 260.0

    def _signs_in_view(self):
        """Sign faces worth drawing: near enough to read, and not behind the camera."""
        boards = self.sign_billboards
        if not boards:
            return boards
        centres = getattr(self, "_sign_centres", None)
        if centres is None or centres[0] is not boards:
            furniture = getattr(getattr(self, "world", None), "furniture", None)
            signs = getattr(furniture, "signs", None)
            if signs is None or len(signs) != len(boards):
                self._sign_centres = (boards, None, None)
                return boards
            # An overhead sign is several metres across and reads from much further off.
            reach = np.array([2.6 if getattr(s, "overhead", False) else 1.0 for s in signs]) * self._SIGN_DRAW_DISTANCE_M
            centres = (boards, np.array([s.position for s in signs], dtype=float), reach ** 2)
            self._sign_centres = centres
        if centres[1] is None:
            return boards
        rc = self.render_ctx
        rel = centres[1] - np.asarray(rc.camera_pos, dtype=float)[:3]
        near = np.einsum("ij,ij->i", rel, rel) < centres[2]
        forward = getattr(rc, "camera_forward", None)
        if forward is not None:
            near &= rel @ np.asarray(forward, dtype=float)[:3] > -6.0
        return [boards[i] for i in np.flatnonzero(near)]

    def _route_tree(self):
        route = self.world.route
        cached = getattr(self, "_route_tree_cache", None)
        if cached is None or cached[0] is not route:
            from scipy.spatial import cKDTree

            cached = (route, cKDTree(route.points))
            self._route_tree_cache = cached
        return cached[1]

    def _render_driving_line(self, mvp) -> None:
        preview = getattr(self._controller, "preview", None)
        verts = preview.vertices(self) if preview is not None and self._controller.enabled else None
        if verts is None:
            verts = self._driving_line_vertices()
        if verts.size == 0:
            return
        rc = self.render_ctx
        # Ribbon, plus room for chevrons (two quads each) and stop bars.
        capacity = int(
            self._DRIVING_LINE_AHEAD_M / DRIVE_LINE_STEP + 2
            + 2 * self._DRIVING_LINE_AHEAD_M / 2.5 + 16
        ) * 6 * 7 * 4
        if getattr(rc, "driving_line_vao", None) is None:
            rc.driving_line_vbo = rc.ctx.buffer(reserve=capacity, dynamic=True)
            rc.driving_line_vao = rc.ctx.vertex_array(
                rc.prog, rc.driving_line_vbo, "in_vert", "in_color"
            )
        data = verts.tobytes()
        if len(data) > rc.driving_line_vbo.size:
            rc.driving_line_vbo.orphan(len(data))
        rc.driving_line_vbo.write(data)
        # A guide laid over the picture, not paint on the road: it takes no shadow and none
        # of the hour's light, and reads the same under a tree, in the car's shadow, at night.
        keep = {name: rc.__dict__.get(name) for name in ("shadow_on", "ambient_k", "light_color", "wetness",
                                                           "headlight_intensity", "light_dir", "sky_light", "ground_light")}
        rc.shadow_on, rc.ambient_k, rc.light_color, rc.wetness, rc.headlight_intensity = 0.0, 1.0, (1.0, 1.0, 1.0), 0.0, 0.0
        rc.sky_light = rc.ground_light = (1.0, 1.0, 1.0)
        rc.light_dir = np.array([0.0, -1.0, 0.0], dtype="f4")
        try:
            rc.render_terrain(rc.driving_line_vao, mvp, 0.0, vertices=len(data) // (7 * 4))
        finally:
            for name, value in keep.items():
                if value is None:
                    rc.__dict__.pop(name, None)
                else:
                    setattr(rc, name, value)

    def _release_road_layers(self) -> None:
        if not getattr(self, "road_layers", None):
            return
        for vao, vbo, _ in self.road_layers.values():
            try:
                vbo.release()
            except Exception:
                pass
            try:
                vao.release()
            except Exception:
                pass
        self.road_layers = {}

    def _release_furniture(self) -> None:
        """Free the GPU buffers of signs and signals from the previous world."""
        for item in getattr(self, "_furniture_buffers", []):
            try:
                item.release()
            except Exception:
                pass
        self._furniture_buffers = []
        self.signal_vao = None
        self.lamp_vao = None
        self.lamp_vbo = None

    def _render_signals(self, mvp) -> None:
        """Signal heads, and their lamps as they show right now."""
        if getattr(self, "signal_vao", None) is not None:
            self.render_ctx.render_lit_mesh(self.signal_vao, mvp)
        if getattr(self, "lamp_vao", None) is None:
            return
        furniture = self.world.furniture
        # Lamps only change a few times a minute: rebuild them when they do.
        states = tuple(
            furniture.programs[head.junction].state(head.group, self.time) for head in furniture.heads
        )
        if states != self._lamp_states:
            self._lamp_states = states
            self.lamp_vbo.write(furniture.lamp_vertices(self.time).tobytes())
        # (The lenses lie a centimetre proud of the housing: brought a shade nearer still,
        # so the two never flicker through each other from down the road.)
        ctx = self.render_ctx.ctx
        offset = ctx.polygon_offset
        ctx.polygon_offset = (-2.0, -6.0)
        self.render_ctx.render_signs(self.lamp_vao, mvp)
        ctx.polygon_offset = offset

    def _build_road_layers(self) -> None:
        if not getattr(self, "render_ctx", None):
            return
        self._release_road_layers()
        if self.rp is None or not self.plan:
            return

        if getattr(self, "world", None) is not None:
            road_layers = self.world.road_vertices()
        else:
            road_layers = build_road_vertices(self.terrain, self.rp, **self.plan)

        def _store_layer(name: str, verts: np.ndarray, noise: float = 0.0):
            if verts.size == 0:
                return
            vbo = self.render_ctx.ctx.buffer(verts.tobytes())
            vao = self.render_ctx.ctx.vertex_array(
                self.render_ctx.prog, vbo, "in_vert", "in_color"
            )
            self.road_layers[name] = (vao, vbo, noise)

        _store_layer("skirt", road_layers.get("skirt", np.zeros(0, dtype="f4")), 0.0)
        _store_layer(
            "deck",
            road_layers.get("deck", np.zeros(0, dtype="f4")),
            self.render_ctx.road_noise,
        )
        relief = road_layers.get("relief", np.zeros(0, dtype="f4"))
        if relief.size:
            # Potholes and bumps: real geometry with normals, lit by sun and headlights.
            vbo = self.render_ctx.ctx.buffer(relief.tobytes())
            vao = self.render_ctx.ctx.vertex_array(
                self.render_ctx.prog, [(vbo, "3f 4f 3f", "in_vert", "in_color", "in_normal")]
            )
            self.road_layers["relief"] = (vao, vbo, self.render_ctx.road_noise)
        # Patches and sealed cracks are asphalt too, and take its grain.
        _store_layer("marks", road_layers.get("marks", np.zeros(0, dtype="f4")), self.render_ctx.road_noise)
        _store_layer("edging", road_layers.get("edging", np.zeros(0, dtype="f4")), 0.0)
        _store_layer("treads", road_layers.get("treads", np.zeros(0, dtype="f4")), 0.0)
        _store_layer("snow", road_layers.get("snow", np.zeros(0, dtype="f4")), 0.0)
        _store_layer("ice", road_layers.get("ice", np.zeros(0, dtype="f4")), 0.0)
        # Paint takes the grain of the asphalt it lies on.
        _store_layer("lines", road_layers.get("lines", np.zeros(0, dtype="f4")), abs(self.render_ctx.road_noise))
        _store_layer("driveline", road_layers.get("driveline", np.zeros(0, dtype="f4")), 0.0)
        structures = road_layers.get("structures", np.zeros(0, dtype="f4"))
        if structures.size:
            # Bridges and tunnels: lit like buildings.
            vbo = self.render_ctx.ctx.buffer(structures.tobytes())
            vao = self.render_ctx.ctx.vertex_array(
                self.render_ctx.prog_lit, [(vbo, "3f 3f 4f", "in_vert", "in_normal", "in_color")]
            )
            self.road_layers["structures"] = (vao, vbo, 0.0)

    def init_renderer(self) -> None:
        """Initialise pygame and GPU resources if ``mode`` is ``eval``.

        The method is intentionally separate from :meth:`__init__` so that a
        caller can display loading progress before the OpenGL context is
        created.  It can safely be called multiple times (e.g. after
        :meth:`reset`).
        """

        if self.mode != "eval":
            return

        # Local imports to avoid pygame dependency in training mode
        import pygame
        import moderngl
        from .render import RenderContext
        from .terrain import build_terrain_triangles
        from .signs.build import generate_speed_limit_sign

        self._set_status(0.8, "Building meshes...")

        from . import window

        if not pygame.display.get_init():
            window.prefer_native_display()
            pygame.display.init()

        if pygame.display.get_surface():
            # The window's own size: the display surface keeps the size it was made at.
            self.width, self.height = window.size() or pygame.display.get_surface().get_size()
        else:
            info = pygame.display.Info()
            self.width, self.height = info.current_w, info.current_h
        global WIDTH, HEIGHT
        WIDTH, HEIGHT = self.width, self.height

        # Keep the OpenGL window this module created.  Re-creating it on every
        # reset tears down the GL context, which crashes under Wayland.  A
        # window made by anyone else (e.g. the splash screen) is replaced: its
        # flags can claim OpenGL while the context belongs to SDL's 2D renderer.
        global _GL_WINDOW
        surface = pygame.display.get_surface()
        reuse = (
            surface is not None
            and _GL_WINDOW is not None
            and surface is _GL_WINDOW[0]
            and _window_kind(surface.get_flags()) == _window_kind(_GL_WINDOW[1])
        )
        if not reuse:
            # Asked for by name: left to itself a Wayland window gets 16 bits of
            # depth, too coarse to place a car on the ground a street away.
            pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
            surface = window.open_gl((self.width, self.height))
            _GL_WINDOW = (surface, surface.get_flags())
            # Bind moderngl to the new GL context (works for GLX and EGL).
            moderngl.init_context()
            window.apply()
        pygame.display.set_caption("Spinout")
        self.clock = pygame.time.Clock()
        self._realtime_anchor = None
        self._window_fov = 60.0
        self.render_ctx = RenderContext(self.width, self.height, seed=self._day_seed)
        # Optional: align sun to configured/local time instead of random sample
        if self.cfg.get("sun_use_local_time") or "sun_time_hours" in self.cfg:
            self.render_ctx.set_sun_time_hours(self.sun_hour)
            self.render_ctx.regenerate_sky_for_sun()
        # A town's glow hides the stars; far out in the country there are thousands.
        template = getattr(getattr(getattr(self, "world", None), "network", None), "template", None)
        self.render_ctx.sky_urban = SKY_URBAN.get(template, 0.2)
        self.render_ctx.setup_weather(
            self.weather,
            self.terrain_type,
            self.road_type,
            getattr(self, "precipitation", "none"),
            getattr(self, "precipitation_strength", 0.0),
        )
        self.render_ctx.regenerate_sky_for_sun()
        if self.car is not None:
            self.car.show_wind_vectors = self.wind_vectors_enabled

        if not pygame.font.get_init():
            pygame.font.init()
        # Terrain
        tb, _ = build_terrain_triangles(self.terrain)
        self.t_vertices = tb
        self.t_vbo = self.render_ctx.ctx.buffer(tb.tobytes())
        self.t_vao = self.render_ctx.ctx.vertex_array(
            self.render_ctx.prog, self.t_vbo, "in_vert", "in_color"
        )

        # Roads (if any)
        self._build_road_layers()
        self._release_furniture()
        self.sign_post_vao = None
        self.sign_billboards = []
        world = getattr(self, "world", None)
        if world is None:
            self.road_layers = {} if self.rp is None else self.road_layers
        else:
            from .signs.build import generate_sign

            furniture = world.furniture
            ctx = self.render_ctx.ctx
            if len(furniture.posts):
                self.sign_post_vbo = ctx.buffer(furniture.posts.tobytes())
                self.sign_post_vao = ctx.vertex_array(
                    self.render_ctx.prog, self.sign_post_vbo, "in_vert", "in_color"
                )
            # Each world draws its own set of looks (clean, faded, scratched,
            # sprayed) for each kind of sign; a handful of signs share a face
            # so that loading stays quick.
            textures = {}
            for sign in furniture.signs:
                key = (sign.kind, world.look_seed + sign.seed % 8, sign.text)
                tex = textures.get(key)
                if tex is None:
                    img = self._sign_image(key)
                    tex = ctx.texture(img.size, 4, img.tobytes())
                    tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                    textures[key] = tex
                vbo = ctx.buffer(sign.verts.tobytes())
                vao = ctx.vertex_array(self.render_ctx.prog_tex, vbo, "in_vert", "in_tex")
                self.sign_billboards.append((vao, tex))
                self._furniture_buffers.append(vbo)
            self._furniture_buffers.extend(textures.values())
            if len(furniture.signal_static):
                vbo = ctx.buffer(furniture.signal_static.tobytes())
                self.signal_vao = ctx.vertex_array(
                    self.render_ctx.prog_lit, [(vbo, "3f 3f 4f", "in_vert", "in_normal", "in_color")]
                )
                self._furniture_buffers.append(vbo)
            lamps = furniture.lamp_vertices(self.time)
            if len(lamps):
                # Lit lenses and street lamps shine by themselves (see lamps.py).
                from .lamps import LampGlow

                old_glow = getattr(self, "lamp_glow", None)
                if old_glow is not None:
                    old_glow.release()
                self.lamp_glow = LampGlow(ctx, furniture.glow)
                self.lamp_vbo = ctx.buffer(lamps.tobytes(), dynamic=True)
                self.lamp_vao = ctx.vertex_array(
                    self.lamp_glow.program, self.lamp_vbo, "in_vert", "in_color"
                )
                self._lamp_states = None

        # Buildings: a few models, each drawn many times (see src/sim/buildings).
        old = getattr(self, "building_renderer", None)
        if old is not None:
            old.release()
        self.building_renderer = None
        building_data = getattr(self, "buildings", None)
        if building_data and building_data.get("instances") and building_data.get("models"):
            from .buildings import BuildingRenderer

            self.building_renderer = BuildingRenderer(
                self.render_ctx.ctx, building_data["models"], building_data["instances"])
        # Bushes, hedges and flower beds round homes (see sim/plants.py).
        old = getattr(self, "plant_renderer", None)
        if old is not None:
            old.release()
        self.plant_renderer = None
        plants = getattr(getattr(self, "world", None), "plants", None)
        if plants and any(len(rows) for rows in plants.values()):
            from .plants import PlantRenderer

            self.plant_renderer = PlantRenderer(self.render_ctx.ctx, plants)
        # Ponds (see sim/water.py).
        old = getattr(self, "water_renderer", None)
        if old is not None:
            old.release()
        self.water_renderer = None
        ponds = getattr(getattr(self, "world", None), "ponds", None)
        if ponds:
            from .water import WaterRenderer

            self.water_renderer = WaterRenderer(self.render_ctx.ctx, ponds)

        self.wheel_spin = [0.0] * 4
        self.hud_surf = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        # The HUD outlives a restart, so the keys panel and a note about the restart stay.
        from .hud import Hud

        if self.__dict__.get("hud") is None or self.hud.size != (self.width, self.height):
            self.hud = Hud((self.width, self.height))
        self._first_draw()

        self._set_status(1.0, "Starting engines...")

    def _first_draw(self) -> None:
        """Draw a speck of ground out of sight, once, before any picture is taken.

        A software renderer (Mesa's llvmpipe) builds a program's shader afresh for the values it
        is first drawn with, and that first build rounds the light a shade differently from the
        ones after it.  With a window the window's own picture came first and took it; without
        one the car cameras' first picture did, and came out one way or another (a pixel of road
        one level apart), so a drive's pictures depended on whether a window was drawn.
        """
        scene = self.render_ctx
        ctx = scene.ctx
        before = ctx.fbo
        target = ctx.framebuffer(color_attachments=[ctx.texture((1, 1), 3)],
                                 depth_attachment=ctx.depth_renderbuffer((1, 1)))
        try:
            target.use()
            ctx.clear(depth=1.0)
            scene.render_terrain(self.t_vao, np.eye(4, dtype="f4"), scene.road_noise, vertices=3)
        finally:
            before.use()
            for attachment in (*target.color_attachments, target.depth_attachment):
                attachment.release()
            target.release()

    def _render(self, dt: float) -> None:
        import pygame
        import numpy as np
        from .car import collect_car_vertices
        from .utils import compute_mvp

        # Work left for the quiet moment before a frame (see ``Radar.poll``).
        waiting, self._before_render = self.__dict__.get("_before_render") or (), []
        for collect in waiting:
            collect()

        car_dir = self.car.body.rot.rotate(np.array([0, 0, 1]))
        car_up_vec = self.car.body.rot.rotate(np.array([0, 1, 0]))

        fov_deg = 60.0
        effective_mode = self.camera_mode if self.camera_mode != FREE_CAMERA else getattr(
            self, "_last_car_camera_mode", 0
        )
        # Filmed, the car has no guide line painted in front of it.
        self._filming = self.camera_mode in FILMING
        if self.camera_mode == FREE_CAMERA and self._free_camera_active:
            forward, right, up_vec = self._free_camera_axes()
            cam_pos = self.free_cam_pos
        elif effective_mode in FILMING:
            cam_pos, forward, right, up_vec, fov_deg, cut = self._film(effective_mode, dt)
            if cut:
                self.render_ctx.cut_to(cam_pos)
        else:
            cam_pos, forward, right, up_vec = self._compute_follow_camera_pose(
                effective_mode, car_dir, car_up_vec
            )
        if self.camera_mode == FREE_CAMERA and not self._free_camera_active:
            self.free_cam_pos = np.array(cam_pos, dtype=float)
        if fov_deg != self.__dict__.get("_window_fov", 60.0):
            self._window_fov = fov_deg
            self.render_ctx.set_view_size(self.width, self.height, fov_deg)

        # From the windscreen the car is drawn without its glass, to see out.
        self._inside_view = self.camera_mode == 2
        ranging = self._ranging_overlay() if self.show_ranging else None
        self._draw_scene(cam_pos, forward, right, up_vec, dt, fov_deg=fov_deg)
        if ranging is not None and len(ranging):
            self.render_ctx.render_debug_lines(ranging, self.render_ctx._current_mvp)
        recorder = self.__dict__.get("recorder")
        if recorder is not None and not self.__dict__.get("_hold_frame"):
            # G: the picture as it is, before the HUD (and the red dot) go over it.
            recorder.capture(self.render_ctx.ctx, dt)
            if recorder.error:
                self.stop_recording()
        self._draw_hud()
        paused = self.__dict__.get("_paused_overlay")
        if paused is not None:
            self.render_ctx.render_overlay(paused, upload=self.__dict__.get("_pause_fresh", True))
        if not self.__dict__.get("_hold_frame"):
            pygame.display.flip()

    def _ranging_overlay(self) -> np.ndarray:
        """What the lidar and radar see now, as coloured marks: ``(n, 7)`` line vertices.

        Lidar returns are short ticks coloured by distance; radar tracks are
        red posts.  Both are read at the lidar's rate.
        """
        from .ranging import Lidar, Radar

        state = self._ranging
        if state is None or state["car"] is not self.car or state["vbo"] is not self.t_vbo:
            state = self._ranging = {"car": self.car, "vbo": self.t_vbo, "lidar": Lidar(self), "radar": Radar(self),
                                     "time": None, "lines": np.zeros((0, 7), dtype="f4")}
        lidar, radar = state["lidar"], state["radar"]
        if state["time"] is not None and 0.0 <= self.time - state["time"] < lidar.period:
            return state["lines"]
        state["time"] = self.time
        position, forward, right, up = lidar.pose()
        scan = lidar.read()
        local = scan.points()
        points = position + local[:, :1] * forward + local[:, 1:2] * right - local[:, 2:3] * up
        near = np.clip(1.0 - np.linalg.norm(local, axis=1) / lidar.config.max_range, 0.0, 1.0)[:, None]
        colour = np.hstack([1.0 - near, 0.3 + 0.7 * near, near, np.ones_like(near)])
        tick = np.array([0.0, 0.06, 0.0])
        lines = [np.hstack([points - tick, colour]), np.hstack([points + tick, colour])]
        lines = [np.stack(lines, axis=1).reshape(-1, 7)]
        position, forward, right, up = radar.pose()
        for track in radar.read().tracks:
            if track.valid:
                foot = position + track.long_dist * forward + track.lat_dist * right
                lines.append(np.array([[*(foot - 0.5 * up), 1.0, 0.1, 0.1, 1.0], [*(foot + 1.5 * up), 1.0, 0.1, 0.1, 1.0]]))
        state["lines"] = np.concatenate(lines).astype("f4")
        return state["lines"]

    def _draw_scene(self, cam_pos, forward, right, up_vec, dt: float, *, size=None, fov_deg: float = 60.0,
                    onboard: bool = False) -> None:
        """Draw the world from one camera into the bound framebuffer.

        ``onboard`` is a camera fixed to the car: it sees the world as it is,
        without the car's own body or the green guide line.
        """
        import numpy as np
        from .car import collect_car_vertices
        from .carmodel import GLASS, _paint, body_vertices, render_model, wheel_vertices
        from .paint import gloss
        from .utils import compute_mvp

        car_dir = self.car.body.rot.rotate(np.array([0, 0, 1]))
        car_up_vec = self.car.body.rot.rotate(np.array([0, 1, 0]))
        width, height = size or (self.width, self.height)
        mvp = compute_mvp(width, height, cam_pos, right, forward, up_vec, fov_deg=fov_deg)
        self.render_ctx.set_camera_pose(cam_pos, forward, right, up_vec)
        self.render_ctx.set_mode(1 if onboard else self.render_mode)
        self.render_ctx.clear()
        # Update headlight placement (rough car front offsets)
        car_right = self.car.body.rot.rotate(np.array([1, 0, 0]))
        half_width = float(self.car.dimensions.get("width", 1.6) * 0.5)
        half_length = float(self.car.dimensions.get("length", 4.0) * 0.5)
        half_height = float(self.car.dimensions.get("height", 1.2) * 0.5)
        # Anchor headlights on the front face, half-way up the body in car-local space
        base_local = np.array(
            [0.0, float(self.car.body_offset + 0.5 * half_height), half_length],
            dtype=float,
        )
        head_base = self.car.body.pos + self.car.body.rot.rotate(base_local)
        lateral = min(0.7, half_width * 0.85)
        left = head_base - car_right * lateral
        right = head_base + car_right * lateral
        # Slight downward tilt relative to the car so beams hit nearby ground while staying car-aligned
        tilt_rad = math.radians(3.0)
        beam_dir = car_dir * math.cos(tilt_rad) - car_up_vec * math.sin(tilt_rad)
        beam_dir /= max(np.linalg.norm(beam_dir), 1e-6)
        # On as the light goes (or as ``headlights`` says: True, False or "auto").
        lights = getattr(self, "headlights", "auto")
        if lights == "auto":
            sun_up = float(getattr(self.render_ctx, "sun_intensity", 0.0))
            lights = float(np.clip((HEADLIGHTS_ON_BELOW - sun_up) / (0.6 * HEADLIGHTS_ON_BELOW), 0.0, 1.0))
        self._lights_on = float(lights)
        # A headlamp that is out: the light of the other alone.
        out = set((getattr(self.car, "lamps", None) or {}).get("lights_out", ()))
        half = 1.0
        if "head_left" in out:
            left, half = right, 0.5
        elif "head_right" in out:
            right, half = left, 0.5
        level = float((getattr(self.car, "lamps", None) or {}).get("head_level", 0.8)) / 0.8
        self.render_ctx.set_headlights(left, right, beam_dir, intensity=1.6 * float(lights) * half * level,
                                       range_m=HEADLIGHT_RANGE_M)

        scene = self.render_ctx
        ctx = scene.ctx
        # (Not in wireframe, where nothing hides anything and the order shows.)
        solid_first = scene.mode != 0
        # Advance wheel spin once, before both passes, so the same world-space
        # geometry serves the shadow map and the paint pass.
        if not onboard:
            # The car: as wire with its tyres and shocks, or painted (B).
            wire = self.car_wire or self.render_mode == 0
            sensors = self.fitted_sensors
            car_lines = collect_car_vertices(self.car, car_up_vec, car_dir, dt, self.wheel_spin, wire=wire,
                                             sensors=sensors)
        car_vertices = self._cast_shadows(cam_pos, forward, dt)

        def draw_solids() -> None:
            structures = self.road_layers.get("structures")
            if structures:
                scene.render_lit_mesh(structures[0], mvp)
            if self.sign_post_vao is not None:
                scene.render_signs(self.sign_post_vao, mvp)
            buildings = getattr(self, "building_renderer", None)
            if buildings is not None:
                scene._apply_common_uniforms(buildings.program)
                # Windows light up as the sun goes down.
                dusk = float(np.clip(1.0 - float(getattr(scene, "sun_intensity", 1.0)) / 0.35, 0.0, 1.0))
                buildings.draw(mvp, {"lamps_on": dusk})
            plants = getattr(self, "plant_renderer", None)
            if plants is not None:
                scene._apply_common_uniforms(plants.program)
                plants.draw(mvp)

        def draw_layer(name: str, depth_rank: int) -> None:
            layer = self.road_layers.get(name)
            if layer:
                vao, _vbo, noise = layer
                ctx.polygon_offset = (-1.0 * depth_rank, -2.0 * depth_rank)
                # Marks lie on one another at one height (a sealed crack across a relaid lane):
                # they are painted in the order they were built, each over the last, and leave no
                # depth of their own to fight over.  The road under them has; so has what stands on it.
                painted = name in ("marks", "edging", "treads", "snow", "ice") and scene.mode != 0
                target = ctx.fbo
                if painted:
                    target.depth_mask = False
                # Only the relief has normals of its own: the rest are lit as flat (see the shader).
                normals = name == "relief" and "has_normals" in vao.program
                if normals:
                    vao.program["has_normals"].value = 1.0
                scene.render_terrain(vao, mvp, noise, paint_mode=PAINT_MODES.get(name, 0) if scene.mode != 0 else 0)
                if normals:
                    vao.program["has_normals"].value = 0.0      # the program is shared: leave it plain
                if painted:
                    target.depth_mask = True

        # Road layers lie only millimetres above the terrain (and each other),
        # closer than the depth buffer can resolve at distance.  Each layer is
        # biased toward the camera, in stacking order, so they never z-fight.
        #
        # What hides the ground is drawn before it: the buildings, then the
        # road's top layers, then what lies under them.  The graphics card
        # then skips the hidden ground instead of shading it and painting over
        # it, and the picture is the same.
        if solid_first:
            draw_solids()
            for name, depth_rank in (("deck", 2), ("relief", 2), ("skirt", 1)):
                draw_layer(name, depth_rank)
            ctx.polygon_offset = (0.0, 0.0)
            scene.render_terrain(self.t_vao, mvp, scene.road_noise)
            draw_layer("edging", EDGING_RANK)
            draw_layer("treads", TREADS_RANK)
            draw_layer("marks", MARKS_RANK)
            draw_layer("lines", LINES_RANK)
            draw_layer("snow", SNOW_RANK)
            draw_layer("ice", ICE_RANK)
        else:
            scene.render_terrain(self.t_vao, mvp, scene.road_noise)
            for name, depth_rank in (("skirt", 1), ("deck", 2), ("relief", 2), ("edging", EDGING_RANK), ("treads", TREADS_RANK),
                                     ("marks", MARKS_RANK), ("lines", LINES_RANK), ("snow", SNOW_RANK),
                                     ("ice", ICE_RANK)):
                draw_layer(name, depth_rank)
        # The green guide is the live driving line: it starts under the car and
        # blends back onto the road line.
        if not onboard and not self.__dict__.get("_filming"):
            ctx.polygon_offset = (-4.0, -8.0)
            self._render_driving_line(mvp)
        ctx.polygon_offset = (0.0, 0.0)
        skid_vertices = self.skidmarks.get_vertices()
        if skid_vertices.size:
            scene.render_skid_marks(skid_vertices, mvp)
        self._render_signals(mvp)
        scene.render_billboards(self._signs_in_view(), mvp)
        if not solid_first:
            draw_solids()
        self._draw_traffic(mvp)
        water = getattr(self, "water_renderer", None)
        if water is not None and water.in_view(cam_pos, forward):
            # After everything solid, so the picture it reflects is complete.
            water.draw(mvp, self.render_ctx, (width, height), self.time)
        if getattr(self, "lamp_vao", None) is not None and getattr(self, "lamp_glow", None) is not None:
            scene = self.render_ctx
            dark = float(np.clip(1.0 - float(getattr(scene, "sun_intensity", 1.0)) / 0.35, 0.0, 1.0))
            self.lamp_glow.draw_halos(mvp, scene, dark)

        if not onboard:
            if not wire:
                model = render_model(self.car, sensors)
                if car_vertices is None:
                    car_vertices = np.concatenate([body_vertices(self.car, model),
                                                   wheel_vertices(self.car, model, self.wheel_spin)])
                body = car_vertices[:len(model.triangles)]
                if getattr(self.car, "lamps", None):
                    from .carmodel import light_lamps
                    light_lamps(body, model, self.car.lamps, getattr(self, "_lights_on", 0.0),
                                float(getattr(self.car, "brake", 0.0)) > 0.05)
                if self.turn_signal:
                    from .carmodel import SIGNAL_LIT, signal_lamps
                    from .indicators import lit
                    if lit(self.time - getattr(self, "_signal_since", 0.0)):
                        body[signal_lamps(model)[self.turn_signal], 6:9] = SIGNAL_LIT
                indices = model.indices
                if getattr(self, "_inside_view", False):
                    if model.inside_indices is not None:
                        indices = model.inside_indices
                    else:
                        car_vertices = car_vertices[~np.all(np.isclose(car_vertices[:, 6:10], GLASS), axis=1)]
                self.render_ctx.render_car_solid(
                    car_vertices, mvp, indices=indices,
                    finish=(_paint(self.car), GLASS,
                            gloss(str(getattr(self.car, "model_name", "")), self.cfg.get("seed"))),
                )
            self.render_ctx.render_car(car_lines, mvp)
        # Water on the road mirrors all that is in the picture by now, the car too.
        # (Slush on a snowy road is wet whatever the weather.)
        if scene.mode != 0 and (scene.wetness > 0.0 or scene.rain_intensity > 0.0 or "snow" in self.road_layers):
            wet = scene.__dict__.get("wet_road")
            if wet is None or wet.ctx is not ctx:
                from .wetroad import WetRoad

                wet = scene.wet_road = WetRoad(ctx)
            wet.draw(self, mvp, scene, with_car=not onboard)
        self.render_ctx.render_weather(mvp, dt)
        # Last of all, the glare of a low sun over the whole picture (``sun_glare = False`` for none).
        scene = self.render_ctx
        if getattr(self, "sun_glare", True) and scene.mode != 0:
            glare = scene.__dict__.get("sun_glare_pass")
            if glare is None or glare.ctx is not scene.ctx:
                glare = scene.sun_glare_pass = SunGlare(scene.ctx)
            world = getattr(self, "world", None)
            glare.draw(scene, mvp, (int(width), int(height)), getattr(self, "terrain", None),
                       (getattr(world, "buildings", None) or {}).get("instances"))

    def stats(self) -> List[Tuple[str, str]]:
        """How the drive has gone so far, as ``(label, value)`` rows for a person to read."""
        rows: List[Tuple[str, str]] = []
        penalties = float(self.crash["penalty"]) if getattr(self, "crash", None) else 0.0
        struck = getattr(self, "struck", None) or []
        ran = getattr(self, "violations", None) or []
        penalties += sum(float(s["penalty"]) for s in struck + ran)
        rows.append(("Score (cost, lower is better)", f"{self.episode_cost:,.0f}"))
        rows.append(("  time", f"{self.episode_cost - penalties:,.0f}"))
        rows.append(("  penalties", f"{penalties:,.0f}"))
        minutes, seconds = divmod(int(self.time + 1e-6), 60)
        rows.append(("Time driving", f"{minutes}:{seconds:02d}"))
        miles = self.distance_m / 1609.344
        rows.append(("Distance", f"{miles:.2f} mi"))
        if self.time > 1.0:
            rows.append(("Average speed", f"{self.distance_m / self.time * 2.23694:.0f} mph"))
        rows.append(("Top speed", f"{self.top_speed * 2.23694:.0f} mph"))
        route = self.world.route if getattr(self, "world", None) is not None else None
        projection = self._planner._last_projection if getattr(self, "_planner", None) is not None else None
        if route is not None and projection is not None and route.length > 0.0:
            done = min(max(float(projection[0]) / route.length, 0.0), 1.0)
            rows.append(("Route", f"{done * 100:.0f}% of {route.length / 1609.344:.1f} mi"))
        stops = getattr(getattr(self, "_planner", None), "speed", None)
        stops = getattr(stops, "stops", []) or []
        signs = [p for p in stops if p.kind == "stop_sign" and p.cleared]
        if signs:
            missed = [v for v in ran if v["kind"] == "stop_sign"]
            cost = f" ({sum(v['penalty'] for v in missed):,.0f})" if missed else ""
            rows.append(("Stop signs", f"{max(len(signs) - len(missed), 0)} stopped, {len(missed)} run{cost}"))
        lights = [p for p in stops if p.kind == "signal" and p.cleared]
        if lights:
            missed = [v for v in ran if v["kind"] == "red_light"]
            cost = f" ({sum(v['penalty'] for v in missed):,.0f})" if missed else ""
            rows.append(("Red lights run", f"{len(missed)} of {len(lights)}{cost}"))
        if struck:
            rows.append(("Junk hit", f"{len(struck)} ({sum(float(s['penalty']) for s in struck):,.0f})"))
        crash = getattr(self, "crash", None)
        if crash:
            whose = {"not_at_fault": ", not the car's fault", "shared": ", partly the car's fault"}.get(crash.get("fault"), "")
            rows.append(("Crash", f"hit a {crash.get('what') or crash['kind']} at {crash['speed'] * 2.23694:.0f} mph{whose}"))
        if self.cfg.get("seed") is not None:
            # Read off to drive the same world again (game.py --seed).
            rows.append(("Seed", str(int(self.cfg["seed"]))))
        return rows

    def show_paused(self, stats: Optional[List[Tuple[str, str]]] = None, **text) -> None:
        """Draw the frozen scene, dimmed, with the drive's stats over it.  Nothing moves."""
        import pygame
        from .pause import draw_pause

        if getattr(self, "render_ctx", None) is None or self.car is None:
            return
        size = (self.width, self.height)
        surf = getattr(self, "_pause_surf", None)
        if surf is None or surf.get_size() != size:
            surf = self._pause_surf = pygame.Surface(size, pygame.SRCALPHA)
            self._pause_key = None
        # The card is drawn and sent to the graphics card again only when what it shows changes.
        rows = stats if stats is not None else self.stats()
        key = (tuple(rows), tuple(sorted((k, repr(v)) for k, v in text.items())))
        self._pause_fresh = key != self.__dict__.get("_pause_key")
        if self._pause_fresh:
            # Where each row is, for clicks (game.py: the seed is copied when clicked).
            self.pause_rows = draw_pause(surf, rows, **text)
            self._pause_key = key
        overlay = getattr(self.render_ctx, "render_overlay", None)
        self._paused_overlay = surf if overlay is not None else None
        self._render(0.0)
        self._paused_overlay = None

    def toggle_recording(self) -> None:
        """G: start recording the screen to an mp4, or stop and save it (see ``recorder.py``)."""
        from . import recorder as rec

        if self.__dict__.get("recorder") is not None:
            self.stop_recording()
            return
        if not rec.available():
            self.hud_note("Recording", "needs ffmpeg")
            return
        self.recorder = rec.Recorder(f"spinout-seed{self.cfg.get('seed')}")
        self.hud_note("Recording", "G to stop")

    def stop_recording(self) -> None:
        """Finish the video being recorded, if one is, and say where it went."""
        recorder = self.__dict__.get("recorder")
        if recorder is None:
            return
        self.recorder = None
        path = recorder.stop()
        if path is not None:
            self.hud_note("Saved", path.name)
            print(f"Recorded {recorder.frames / recorder.fps:.1f} s: {path}")
        elif recorder.error:
            self.hud_note("Recording failed", recorder.error)
            print(f"Recording failed: {recorder.error}")

    def still_frame(self):
        """The scene as it stands, with the HUD, as a picture (None before there is one).

        For a screen drawn over it while a new world is built (``loading.py``):
        once the building starts the scene itself may no longer be drawn.
        """
        import pygame

        if getattr(self, "render_ctx", None) is None or self.car is None:
            return None
        self._hold_frame = True
        try:
            self._render(0.0)
        finally:
            self._hold_frame = False
        w, h = int(self.render_ctx.width), int(self.render_ctx.height)
        data = self.render_ctx.ctx.screen.read(viewport=(0, 0, w, h), components=3)
        return pygame.transform.flip(pygame.image.frombuffer(data, (w, h), "RGB"), False, True)

    def show_picture(self, surf, changed=None) -> None:
        """Show a full-screen picture on its own (the scene is not drawn) and put it on screen.

        ``changed``, when given, is the only part of it that is not as it was the last time.
        """
        import pygame

        ctx = self.render_ctx.ctx
        ctx.screen.use()
        ctx.clear(0.0, 0.0, 0.0, 1.0)
        self.render_ctx.render_overlay(surf, changed=changed)
        pygame.display.flip()

    def resume(self) -> None:
        """Carry on after a pause from where the clock stood (no catching up)."""
        self._realtime_anchor = None

    def _draw_hud(self) -> None:
        import numpy as np
        from . import window
        from .hud import HudInfo

        # The HUD is brought up to date every other frame (30 times a second)
        # and shown on all of them; most of the time nothing on it has changed.
        self._hud_frame = self.__dict__.get("_hud_frame", -1) + 1
        if self._hud_frame % 2 and self.render_ctx.hud_tex is not None:
            self.render_ctx.render_hud(self.hud_surf, upload=False)
            return

        car = self.car
        speed = float(np.linalg.norm(car.body.vel))
        controller = self._controller
        following = bool(self._controller_following_last_step)
        override = bool(getattr(self, "_manual_override_active", False)) and following
        openpilot = following and str(getattr(controller, "name", "")).startswith("openpilot")
        if override:
            driver = "You're steering"
        elif following and getattr(controller, "preview", None) is not None:
            driver = controller.preview.label()
        elif following:
            driver = "openpilot on" if openpilot else "Auto-steer on"
        else:
            driver = "You're driving"
        gear = getattr(car, "current_gear", None)
        if getattr(car, "in_reverse", False) or (gear is not None and gear < 0):
            gear_label = "R"
        else:
            gear_label = f"D{gear}" if gear else "D"

        sun_time = getattr(self.render_ctx, "sun_time_hours", None)
        clock = ""
        if sun_time is not None:
            clock = f"{int(sun_time) % 24:02d}:{int((sun_time * 60.0) % 60):02d}"
        car_dir = car.body.rot.rotate(np.array([0, 0, 1]))
        comp_n = getattr(self.render_ctx, "compass_north", np.array([0.0, 0.0, 1.0]))
        comp_e = getattr(self.render_ctx, "compass_east", np.array([1.0, 0.0, 0.0]))
        heading_deg = math.degrees(math.atan2(float(np.dot(car_dir, comp_e)), float(np.dot(car_dir, comp_n))))

        on = lambda flag: "On" if flag else "Off"  # noqa: E731
        model = self.car_info.split(" (")[0].split(" ", 1)[-1]
        states = {
            "auto": on(following and not openpilot),
            "terrain": self._terrain_label(),
            "wet": on(getattr(self.render_ctx, "wetness", 0.0) > 0.0),
            "clock": clock,
            "car": model,
            "camera": CAMERA_NAMES[self.camera_mode] if 0 <= self.camera_mode < len(CAMERA_NAMES) else "",
            "signal": self.turn_signal.title(),
            "openpilot": "On" if openpilot else "",
            "render": on(self.render_mode == 0),
            "car_wire": on(self.car_wire),
            "sensors": on(self.show_ranging),
            "wind": on(self.wind_vectors_enabled),
            "details": on(self.hud.show_details),
            "recording": on(self.__dict__.get("recorder") is not None),
            "fullscreen": on(window.is_fullscreen()),
        }

        details = ()
        if self.hud.show_details:
            steer_angle = next(w.steer_angle for w in car.wheels if w.is_front)
            wind = "calm"
            if self.wind_sample is not None and self.wind_sample.speed_mph > 0.15:
                wind = f"{self.wind_sample.compass_label} {self.wind_sample.speed_mph:.1f} mph"
            rows = [
                ("FPS", f"{self.clock.get_fps():.0f} draw  ·  {self._physics_rate_hz():.0f} physics"),
                ("Driver", " · ".join(self._controller_hud)),
                ("Steer", f"{math.degrees(steer_angle):.1f}°"),
            ]
            plan = self._plan_hud()
            if plan:
                parts = plan.split("  |  ")
                rows.append(("Plan", parts[0].replace("Plan: ", "")))
                rows += [("", part) for part in parts[1:]]
            rows += [("Wind", wind), ("Surface", self.surface_info.replace(" | ", " · ")), ("Car", self.car_info)]
            details = tuple(rows)

        # Parked: at rest or creeping in gear, with no one pressing the pedal or driving.
        command = self.__dict__.get("_last_driver_command")
        parked = speed < 1.1 and not following and (command is None or command.throttle < 0.05)

        info = HudInfo(
            speed_mph=speed * 2.23694,
            gear=gear_label,
            rpm=getattr(car, "engine_rpm", None),
            driver=driver,
            auto=following and not override,
            override=override,
            signal=self.turn_signal,
            clock=clock,
            setting_clock=bool(self.__dict__.get("_setting_clock", False)),
            heading_deg=heading_deg,
            parked=parked,
            free_camera=self.camera_mode == 3,
            recording=None if self.__dict__.get("recorder") is None else self.recorder.seconds,
            states=states,
            details=details,
        )
        dirty_rects = self.hud.draw(self.hud_surf, info)
        # Nothing changed: show what the graphics card already has.
        self.render_ctx.render_hud(self.hud_surf, dirty_rects, upload=bool(dirty_rects))

    def render_camera(self, position, forward, right, up, size=(1928, 1208), fov_deg: float = 40.0,
                      onboard: bool = True) -> np.ndarray:
        """Picture of the world from a camera, ``(height, width, 3)`` uint8 RGB.

        ``fov_deg`` is the horizontal field of view.  ``onboard`` is a camera
        on the car, which does not see the car itself; pass ``False`` for one
        looking at it from outside.  The renderer must be running
        (``mode="eval"`` and ``init_renderer``); the window's own picture is
        not disturbed.
        """
        if getattr(self, "render_ctx", None) is None:
            raise RuntimeError("render_camera needs the renderer: call init_renderer() first")
        width, height = int(size[0]), int(size[1])
        ctx = self.render_ctx.ctx
        targets = self.__dict__.setdefault("_camera_targets", {})
        if (width, height) not in targets:
            targets[(width, height)] = ctx.framebuffer(
                color_attachments=[ctx.texture((width, height), 3)],
                depth_attachment=ctx.depth_renderbuffer((width, height)),
            )
        target = targets[(width, height)]
        fov_y = math.degrees(2.0 * math.atan(math.tan(math.radians(fov_deg) / 2.0) * height / width))
        view = self.render_ctx
        keep = (view.width, view.height, view.projection, view.camera_pos.copy(), view.camera_forward.copy(),
                view.camera_right.copy(), view.camera_up.copy(), view.mode)
        try:
            target.use()
            view.set_view_size(width, height, fov_y)
            with view.weather_for("car" if onboard else "outside", self.time):
                self._draw_scene(position, forward, right, up, 0.0, size=(width, height), fov_deg=fov_y, onboard=onboard)
            data = target.read(components=3, alignment=1)
        finally:
            view.width, view.height, view.projection = keep[0], keep[1], keep[2]
            view.set_camera_pose(keep[3], keep[4], keep[5], keep[6])
            view.set_mode(keep[7])
            ctx.screen.use()
        return np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)[::-1].copy()

    # ------------------------------------------------------------------
    # API methods

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None):
        """Reset the environment and return the initial observation."""

        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if options is not None:
            self.cfg.update(options)
        self._build_world()
        return self._reset_drive()

    def restart_at(self, station: float, *, speed: float = 0., phase: float = 0.):
        """Restart on this route, in metres, m/s and simulation seconds. Preserve the renderer."""
        if self.world is None or self.scenario is not None:
            raise ValueError("An approach needs a generated road")
        if not (0 <= station < self.world.route.length and 0 <= speed < math.inf and 0 <= phase < math.inf):
            raise ValueError("Invalid approach position, speed or phase")
        if self._free_camera_active:
            self._exit_free_camera()
        self._shots = None
        self.set_turn_signal("")
        self._planner.set_plan(self.plan["drive_line"], self.plan.get("speed_limits"), self.plan)
        self._spawn(station, speed, phase)
        # Do not count the lines we skipped as violations or seen signs.
        for stop in self._planner.stops:
            if stop.s < station:
                stop.cleared = True
        self._planner._time = phase
        return self._reset_drive()

    def _reset_drive(self):
        self._traffic_owed, self._steps_to_come = 0.0, 0
        self._refresh_initial_telemetry()
        self._controller_timer = 0.0
        self._controller_last_command = None
        self._render_accum = 0.0
        self._realtime_anchor = None
        if self._controller is not None:
            self._update_controller_period()
            self._controller.reset()
        self._controller_enabled_last_step = bool(self._controller and self._controller.enabled)
        self._controller_following_last_step = self._controller_enabled_last_step
        # Nothing of the last drive's commands is held for the driver to take over from.
        self._manual_override_active = False
        self._override_base_steer = 0.0
        self._last_driver_command = DriverCommand()
        self._controller_hud = self._resolve_hud_labels()
        return self._get_obs()

    # ------------------------------------------------------------------
    def _get_obs(self) -> Dict:
        """Assemble the observation dict for the current state."""

        return self._telemetry.as_observation()

    # ------------------------------------------------------------------
    def _eval_step_budget(self) -> int:
        """Return how many fixed simulation steps to execute this call."""

        self._last_realtime_steps_dropped = 0
        if not self.realtime or self.dt <= 0.0:
            return 1

        now = time.perf_counter()
        if self._realtime_anchor is None:
            self._realtime_anchor = now - self.time

        target = self._realtime_anchor + self.time + self.dt
        remaining = target - now
        if remaining > 0.0:
            time.sleep(remaining)
            return 1

        lag = now - target
        steps = 1 + int(lag / self.dt)
        cap = self.max_realtime_steps_per_frame
        if cap is not None and steps > cap:
            self._last_realtime_steps_dropped = steps - cap
            # Interactive mode should recover cleanly after a hitch rather
            # than burst through a large backlog and feel like fast-forward.
            self._realtime_anchor = now - (self.time + cap * self.dt)
            return cap
        return steps

    def _advance_once(self, manual_cmd: DriverCommand):
        """Advance the simulation by one fixed outer step."""

        controller_preview = None
        controller_enabled = self._controller is not None and self._controller.enabled
        # The driver takes over by steering: while there is steering input the
        # controller stands by, and it picks up again when the input is released.
        overriding = (
            controller_enabled
            and self.manual_override
            and abs(manual_cmd.steer) > self.manual_override_deadband
        )
        following = controller_enabled and not overriding
        resuming = following and not self._controller_following_last_step
        if controller_enabled:
            controller_preview = self._controller.preview_rate_hz
        if resuming:
            if self._controller_enabled_last_step:
                # Stateful perception can stay active while the driver steers.
                resume = getattr(self._controller, "resume_from_override", self._controller.reset)
                resume()
            self._controller_last_command = None
            self._controller_timer = 0.0
        # Driving line: while nobody is following it, it is re-drawn from under
        # the car every step; once a controller is following it is held in place.
        state_now = self._compute_state(self._prev_velocity)
        # The line leaves the way the car is going: a car sliding sideways (after a hard steer)
        # goes where it travels, not where its nose points, and a line along the nose ran on out.
        vel = self.car.body.vel
        course = state_now.yaw
        if state_now.v_ego > 1.0:
            slip = (math.atan2(float(vel[0]), float(vel[2])) - course + math.pi) % (2.0 * math.pi) - math.pi
            # (Only when it really slides: in an ordinary bend the tyres' small slip angle is no matter.)
            sliding = min(max((abs(slip) - 0.04) / 0.06, 0.0), 1.0)
            course += min((state_now.v_ego - 1.0) / 3.0, 1.0) * sliding * slip
        self._planner.update_merge(
            self.car.body.pos,
            course,
            state_now.speed,
            -state_now.v_ego * state_now.yaw_rate,
            hold=following and not resuming,
        )
        # Speed plan: held steady while a controller follows it with the
        # pedals, otherwise re-drawn from the car's own speed.
        speed_following = (
            following
            and bool(getattr(self._controller, "controls_speed", False))
            and manual_cmd.throttle <= 0.02
            and manual_cmd.brake <= 0.02
        )
        if self.road_signs is not None:
            self.road_signs.look(self._planner.stops, self.time)
        self._planner.update_speed_plan(
            self.car.body.pos,
            state_now.v_ego,
            state_now.long_accel,
            self.time,
            following=speed_following,
        )

        applied_cmd = manual_cmd
        needs_update = False
        if following:
            period = self._controller_period or self.dt
            self._controller_timer += self.dt
            needs_update = (
                self._controller_last_command is None
                or self._controller_timer >= max(period - 1e-9, 0.0)
            )
        if not needs_update:
            # Nobody is to look at the plan ahead this step: only find the car on it.
            self._planner.locate(self.car.body.pos, state_now.speed, controller_preview)
        if following:
            if needs_update:
                telemetry_before = self._build_snapshot(
                    self._prev_velocity,
                    preview_hz=controller_preview,
                )
                applied_cmd = (
                    self._controller
                    .step(telemetry_before, manual_cmd)
                    .clipped()
                )
                self._controller_last_command = applied_cmd
                self._controller_timer = 0.0
            else:
                applied_cmd = self._controller_last_command or manual_cmd
            self._override_base_steer = float(applied_cmd.steer)
        elif overriding:
            observe = getattr(self._controller, "observe_override", None)
            if observe is not None:
                observe(state_now)
            # A keyboard ramps its steering up from zero, so add it to what the
            # controller was holding at takeover (no jump mid-corner).  A wheel
            # or stick reports where the driver actually has it, so use it as is.
            base = 0.0 if self.manual_override_absolute else self._override_base_steer
            applied_cmd = DriverCommand(
                steer=base + manual_cmd.steer,
                throttle=manual_cmd.throttle,
                brake=manual_cmd.brake,
            ).clipped()
            self._controller_last_command = None
            self._controller_timer = 0.0
        else:
            self._controller_last_command = None
            self._controller_timer = 0.0
            self._override_base_steer = 0.0

        self._manual_override_active = overriding
        self._controller_following_last_step = following
        self._last_driver_command = applied_cmd
        self._controller_hud = self._resolve_hud_labels()
        self._controller_enabled_last_step = controller_enabled

        if following and self.car.in_reverse and not self.car.select_reverse(False):
            # A controller drives forwards: if it is handed a car rolling
            # backwards, the car is stopped first and then put in drive.
            applied_cmd = DriverCommand(steer=applied_cmd.steer, throttle=0.0, brake=1.0)

        self.car.steer = float(applied_cmd.steer)
        self.car.accel = float(applied_cmd.throttle)
        self.car.brake = float(applied_cmd.brake)

        if self.wind_system is not None:
            self.wind_sample = self.wind_system.update(self.dt)
            if self.car is not None:
                self.car.set_wind(self.wind_sample.vector)
                ctx_r = getattr(self, "render_ctx", None)
                if ctx_r is not None:
                    # Clouds drift with the wind (the pattern moves against its offset).
                    wv = np.asarray(self.wind_sample.vector, dtype=float)
                    speed = float(np.hypot(wv[0], wv[-1]))
                    scale = (0.6 + 0.12 * speed) / max(speed, 1e-6)
                    ctx_r.cloud_wind = (-wv[0] * scale, -wv[-1] * scale)
        else:
            if self.car is not None:
                self.car.set_wind(None)
        if getattr(self, "render_ctx", None) and self.car is not None:
            self.car.show_wind_vectors = self.wind_vectors_enabled

        sub_dt = self.dt / self.substeps
        velocity_before = self.car.body.vel.copy()
        for _ in range(self.substeps):
            self.car.update(sub_dt)
            events = getattr(self.car, "slip_events", [])
            self.skidmarks.step(sub_dt, events)

        self.step_count += 1
        self.time += self.dt

        self._telemetry = self._build_snapshot(velocity_before)
        self._prev_velocity = velocity_before
        self._cancel_turn_signal(self._telemetry.state.steering_angle)
        obs = self._get_obs()

        step_cost = self.dt
        speed_now = float(np.linalg.norm(self.car.body.vel))
        self.distance_m += speed_now * self.dt
        self.top_speed = max(self.top_speed, speed_now)
        hit = self._step_traffic()
        struck = self._strike_debris() + self._strike_holes() + self._strike_animals()
        ran = self._judge_stops(speed_now)
        for strike in struck + ran:
            step_cost += strike["penalty"]
        if speed_now >= 0.3 or self.__dict__.get("_moving_at", math.inf) > self.time:
            self._moving_at = self.time               # (the last time the car was moving)
        if hit is not None:
            from .traffic.collide import FAULT_SHARE

            fault = self._crash_fault(hit)
            self.crash = {"kind": hit.kind, "fault": fault,
                          "penalty": float(self.crash_penalties.get(hit.kind, 0.0)) * FAULT_SHARE[fault],
                          "what": hit.what or hit.kind,
                          "speed": hit.speed, "position": hit.position, "uid": hit.uid}
            step_cost += self.crash["penalty"]
        self.episode_cost += step_cost

        terminated = False
        self.termination_reason = None
        pos = self.car.body.pos
        if (
            pos[0] < 0
            or pos[0] > self.terrain.width
            or pos[2] < 0
            or pos[2] > self.terrain.height
        ):
            terminated = True
            self.termination_reason = "off_terrain"
        elif hit is not None or getattr(self.car, "is_upside_down", False):
            terminated = True
            self.termination_reason = "crash"
        elif self._at_route_end():
            terminated = True
            self.termination_reason = "route_end"

        truncated = False
        trunc_reason = None
        if self.max_steps is not None and self.step_count >= self.max_steps:
            truncated = True
            trunc_reason = "max_steps"
        elif self.time_limit is not None and self.time >= self.time_limit:
            truncated = True
            trunc_reason = "time_limit"
        elif self.cost_limit is not None and self.episode_cost >= self.cost_limit:
            truncated = True
            trunc_reason = "cost_limit"

        info = {
            "step_cost": step_cost,
            "episode_cost": self.episode_cost,
            "plan": self.plan,
            "driver_command": self._last_driver_command.as_dict(),
            "telemetry": self._telemetry.as_observation(),
        }
        if self._controller is not None and self._controller.enabled:
            info["controller"] = self._controller.name
        if hit is not None:
            info["crash"] = dict(self.crash)
        if struck:
            info["struck"] = struck
        if ran:
            info["violations"] = ran
        if self.traffic is not None:
            info["traffic"] = self.traffic.summary()
        if getattr(self, "wildlife", None) is not None:
            info["wildlife"] = self.wildlife.summary()
        if terminated:
            info["reason"] = self.termination_reason
        elif truncated:
            info["reason"] = trunc_reason

        reward = -step_cost
        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    def step(self, command: DriverCommand | Dict[str, float] | None = None, events=None,
             steps: Optional[int] = None):
        """Advance the simulation by one step.

        Parameters
        ----------
        command:
            ``DriverCommand`` instance or legacy dictionary with ``steer``,
            ``accel`` and ``brake`` entries.  When ``None`` the command defaults
            to zero.
        events:
            Optional iterable of pygame events to process for keybinds when in
            evaluation mode.  If ``None`` the function will poll ``pygame``
            directly.
        steps:
            How many fixed simulation steps to run; left out, the clock decides
            (one, or more to catch up in real time).  A replay passes the
            number each frame of the recorded drive ran.
        """

        if self.mode == "eval":
            import pygame

            if events is None:
                events = pygame.event.get()
            for e in events:
                if e.type == pygame.KEYDOWN:
                    on_off = lambda flag: "on" if flag else "off"  # noqa: E731
                    if e.key == pygame.K_F1:
                        self.render_mode = 0
                        self.hud_note("Wireframe")
                    elif e.key == pygame.K_F2:
                        self.render_mode = 1
                        self.hud_note("Textured")
                    elif e.key == pygame.K_F3:
                        self._hud_call("toggle_details")
                    elif e.key == pygame.K_h:
                        self._hud_call("toggle_keys")
                    elif e.key == pygame.K_F11:
                        from . import window

                        self.hud_note("Fullscreen" if window.toggle() else "Window")
                    elif e.key == pygame.K_ESCAPE:
                        if self.camera_mode == 3:
                            self._set_camera_mode(getattr(self, "_last_car_camera_mode", 0))
                    elif e.key == pygame.K_c:
                        self._cycle_camera_mode()
                        self.hud_note("Camera", CAMERA_NAMES[self.camera_mode])
                    elif e.key == pygame.K_f:
                        self._toggle_free_camera()
                        if self.camera_mode == 3:
                            self.hud_note("Free camera", "WASD to fly, Esc to return")
                        else:
                            self.hud_note("Camera", CAMERA_NAMES[self.camera_mode])
                    elif e.key == pygame.K_l:
                        self.show_ranging = not self.show_ranging
                        self.hud_note("Sensors", on_off(self.show_ranging))
                    elif e.key == pygame.K_b:
                        self.car_wire = not self.car_wire
                        self.hud_note("Car wireframe", on_off(self.car_wire))
                    elif e.key == pygame.K_v:
                        self.render_ctx.wetness = (
                            0.0 if self.render_ctx.wetness > 0.0 else 1.0
                        )
                        self.hud_note("Wet road", on_off(self.render_ctx.wetness > 0.0))
                    elif e.key == pygame.K_g:
                        self.toggle_recording()
                    elif e.key == pygame.K_t:
                        self._cycle_surface()
                        self.hud_note("Terrain", self._terrain_label())
                    elif e.key == pygame.K_w and not self.flying:     # (flying, W is forward)
                        self.wind_vectors_enabled = not self.wind_vectors_enabled
                        if self.car is not None:
                            self.car.show_wind_vectors = self.wind_vectors_enabled
                        self.hud_note("Wind arrows", on_off(self.wind_vectors_enabled))
                    elif e.key in (pygame.K_q, pygame.K_e):
                        side = "left" if e.key == pygame.K_q else "right"
                        self.set_turn_signal("" if self.turn_signal == side else side)
                    elif e.key == pygame.K_r:
                        obs = self.reset()
                        self.init_renderer()
                        self.hud_note("Starting over")
                        return obs, 0.0, False, False, {"reset": True}
                    elif pygame.K_1 <= e.key <= pygame.K_6:
                        self.switch_car(e.key - pygame.K_1)
                        self.hud_note("Car", self.car_info)

            self._follow_window_size()
            if self.camera_mode == 3:
                self._update_free_camera(pygame)
            self._update_sun_controls(pygame)

        if self.car is None:
            raise RuntimeError("Environment must be reset before stepping.")

        manual_cmd = (
            command
            if isinstance(command, DriverCommand)
            else DriverCommand.from_action(command)
        ).clipped()

        steps_to_run = 1
        if steps is not None:
            steps_to_run = max(int(steps), 1)
            self._last_realtime_steps_dropped = 0
        elif self.mode == "eval":
            steps_to_run = self._eval_step_budget()

        total_reward = 0.0
        steps_ran = 0
        obs = self._get_obs()
        terminated = False
        truncated = False
        info = {
            "step_cost": 0.0,
            "episode_cost": self.episode_cost,
            "plan": self.plan,
            "driver_command": self._last_driver_command.as_dict(),
            "telemetry": self._telemetry.as_observation(),
        }
        for index in range(steps_to_run):
            self._steps_to_come = steps_to_run - 1 - index
            obs, reward, terminated, truncated, info = self._advance_once(manual_cmd)
            total_reward += reward
            steps_ran += 1
            if terminated or truncated:
                break

        # How many fixed steps this call ran: what a recording keeps to replay it.
        self.last_step_count = steps_ran
        if steps_ran > 1:
            info["step_cost"] = self.dt * steps_ran
            info["sim_steps"] = steps_ran
        if self._last_realtime_steps_dropped > 0:
            info["realtime_steps_dropped"] = self._last_realtime_steps_dropped

        # ``skip_render``: a replay running ahead to where it is to be watched from.
        if self.mode == "eval" and getattr(self, "render_ctx", None) and not getattr(self, "skip_render", False):
            render_period = 0.0 if self.render_fps <= 0.0 else 1.0 / self.render_fps
            sim_advanced = self.dt * steps_ran
            self._render_accum += sim_advanced
            if render_period <= 0.0 or self._render_accum >= render_period - 1e-9:
                render_dt = self._render_accum if render_period > 0.0 else sim_advanced
                self._render(render_dt)
                self._render_accum = 0.0
                self.clock.tick()
        return obs, total_reward, terminated, truncated, info
