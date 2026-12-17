"""The loading screen: a car in a dark showroom while the world is built.

A car picked at random rolls slowly towards the camera out of the dark, stops
and settles on its springs, mirrored in a black floor.  In front of it people
walk, run and cycle across the screen from left to right, as if a crossing
just out of frame had opened, and now and then an animal trots, scampers or
waddles across with them, or a bird flies through.  The car, the people, the
animals and when they come are different every time.

The world is generated on a background thread while this is drawn.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pygame

from src.sim.actors.mesh import about, rot_x
from src.sim.actors.vehicles import CAR_KINDS, build_vehicle
from src.sim.environment import Environment
from src.sim.traffic.render import (
    INSTANCE_FLOATS, WHEEL_ROWS, ActorMesh, ActorRenderer, mesh_of, pose_rows,
)
from src.sim.traffic.sim import CYCLIST, Model, board_model, person_model, stride_rate, vehicle_model
from src.sim.utils import compute_mvp


@dataclass
class SplashConfig:
    """What the loading screen shows and for how long.

      min_duration: the least it is shown [s], so the car has arrived and settled
      fade_out: how long it takes to go dark once it is time to start [s]
      wait_for_key: once the world is ready, stay until a key or button is pressed
      people, cyclists, boards: how many different figures are made to draw the crowd from (boards:
        people on scooters, electric scooters, skateboards and one-wheels)
      busy: people entering per second, on average
      animals: how many different animals are made to draw from
      animal_every: seconds between animals, on average (the first comes early)
      seed: fixes the car and the crowd (None: different every time)
    """

    min_duration: float = 5.5
    fade_out: float = 0.45
    wait_for_key: bool = True
    people: int = 14
    cyclists: int = 5
    boards: int = 4
    busy: float = 0.9
    animals: int = 5
    animal_every: float = 3.5
    seed: Optional[int] = None


# -- the scene ---------------------------------------------------------------

CAMERA = np.array([0.0, 1.05, -13.0])
LOOK_AT = np.array([0.0, 0.85, 0.0])
FOV_DEG = 26.0
CAR_STOP = np.array([0.9, 0.0, 1.0])        # where the car comes to rest
CAR_YAW = math.pi + 0.62                    # three-quarters on, nose towards the middle of the screen
CAR_ROLL_IN = 3.2                           # metres it rolls before stopping
WALK_Z = (-4.9, -2.2)                       # the strip people cross in, in front of the car
PITCH_LEVELS = 41                           # poses of the body between nose up and nose down
PITCH_MAX = math.radians(2.4)

SHOWROOM_FRAGMENT = """
#version 330
in vec4 color;
in float dist;
in vec3 v_pos;
in float v_fade;
uniform float mirror;       // 0 for the scene, else how bright its image in the floor is
uniform float gain;
out vec4 out_color;
void main() {
    vec3 c = pow(color.rgb, vec3(1.0 / 2.2)) * v_fade * gain;
    if (mirror > 0.0) {
        if (v_pos.y > 0.0) discard;
        // A polished floor, not a mirror: the image dims with depth.
        c *= mirror * exp(v_pos.y * 0.75);
    }
    out_color = vec4(c, mirror > 0.0 ? 1.0 : color.a);
}
"""

FLAT_VERTEX = """
#version 330
in vec2 in_pos;
in vec2 in_uv;
out vec2 uv;
void main() { gl_Position = vec4(in_pos, 0.0, 1.0); uv = in_uv; }
"""

FLAT_FRAGMENT = """
#version 330
in vec2 uv;
uniform sampler2D image;
uniform vec4 tint;
uniform float textured;
out vec4 out_color;
void main() { out_color = tint * mix(vec4(1.0), texture(image, uv), textured); }
"""

# A faint pool of light on the floor under the car.
FLOOR_VERTEX = """
#version 330
in vec3 in_pos;
uniform mat4 mvp;
out vec3 at;
void main() { gl_Position = mvp * vec4(in_pos, 1.0); at = in_pos; }
"""

FLOOR_FRAGMENT = """
#version 330
in vec3 at;
uniform vec3 centre;
uniform float gain;
out vec4 out_color;
void main() {
    vec2 d = (at.xz - centre.xz) / vec2(5.5, 3.6);
    float pool = exp(-dot(d, d));
    out_color = vec4(vec3(0.075, 0.08, 0.09) * pool * gain, 1.0);
}
"""


def car_mesh(model: Model) -> ActorMesh:
    """The car with a pose for every turn of its wheels at every pitch of its body.

    Row ``level * WHEEL_ROWS + turn``: the body (everything but the wheels)
    tips about the axle line, the wheels stay on the floor.
    """
    mesh, _ = mesh_of(model)
    vehicle = build_vehicle(model.spec)
    wheels = {wheel.bone for wheel in vehicle.wheels}
    body = [bone for bone in range(mesh.poses.shape[1]) if bone not in wheels]
    radius = float(model.spec.wheel_radius)
    poses = np.tile(mesh.poses, (PITCH_LEVELS, 1, 1, 1))
    for level in range(PITCH_LEVELS):
        angle = PITCH_MAX * (2.0 * level / (PITCH_LEVELS - 1) - 1.0)
        tip = about(rot_x(angle), (0.0, radius, 0.0))[:3, :]
        poses[level * WHEEL_ROWS:(level + 1) * WHEEL_ROWS, body] = tip
    return ActorMesh(mesh.vertices, poses.astype("f4"), "wheel", radius)


class CarMotion:
    """The car's arrival: a slow roll, a stop, and the body rocking on its springs."""

    def __init__(self, rng) -> None:
        self.start = float(rng.uniform(0.5, 0.8))          # s before it shows
        self.cruise = float(rng.uniform(1.5, 1.9))         # m/s
        self.braking = float(rng.uniform(2.0, 3.2))        # m/s^2
        self.rock_hz = float(rng.uniform(1.15, 1.5))
        self.damping = float(rng.uniform(0.16, 0.26))
        self.dive = math.radians(float(rng.uniform(1.0, 1.5)))    # nose-down under this braking
        stop_distance = self.cruise ** 2 / (2.0 * self.braking)
        self.cruise_time = max(CAR_ROLL_IN - stop_distance, 0.0) / self.cruise
        self.distance = 0.0
        self.speed = self.cruise
        self.pitch = 0.0
        self.pitch_rate = 0.0
        self.time = 0.0

    @property
    def remaining(self) -> float:
        return CAR_ROLL_IN - self.distance

    @property
    def light(self) -> float:
        """How far out of the dark the car is, 0..1."""
        x = float(np.clip((self.time - self.start) / 2.0, 0.0, 1.0))
        return x * x * (3.0 - 2.0 * x)

    def step(self, dt: float) -> None:
        self.time += dt
        if self.time < self.start:
            return
        for _ in range(4):
            h = dt / 4.0
            moving_for = self.time - self.start
            slowing = self.braking if (moving_for > self.cruise_time and self.speed > 0.0) else 0.0
            self.speed = max(self.speed - slowing * h, 0.0)
            if self.speed == 0.0:
                slowing = 0.0
            self.distance += self.speed * h
            # The body is a damped spring pushed nose-down by braking; when the
            # car stops the push goes, and it rocks back and settles.
            w = 2.0 * math.pi * self.rock_hz
            rest = self.dive * slowing / 2.6
            self.pitch_rate += (-w * w * (self.pitch - rest) - 2.0 * self.damping * w * self.pitch_rate) * h
            self.pitch += self.pitch_rate * h

    def instance(self, mesh: ActorMesh, paint, second) -> np.ndarray:
        forward = np.array([math.sin(CAR_YAW), 0.0, math.cos(CAR_YAW)])
        position = CAR_STOP - forward * self.remaining
        turns = self.distance / (2.0 * math.pi * mesh.wheel_radius)
        at = (turns % 1.0) * WHEEL_ROWS
        whole = math.floor(at)
        level = int(round((float(np.clip(self.pitch / PITCH_MAX, -1.0, 1.0)) + 1.0) * 0.5 * (PITCH_LEVELS - 1)))
        row = np.zeros(INSTANCE_FLOATS, dtype="f4")
        row[0:3] = position
        row[3] = CAR_YAW
        row[6:9], row[9:12] = paint, second
        row[12] = level * WHEEL_ROWS + whole % WHEEL_ROWS
        row[13] = level * WHEEL_ROWS + (whole + 1) % WHEEL_ROWS
        row[14] = at - whole
        row[15] = 1.0 if (self.time - self.start > self.cruise_time and self.light > 0.0) else 0.0
        row[16] = self.light
        return row[None, :]


@dataclass
class Passer:
    """Someone crossing in front of the car."""

    mesh: int
    x: float
    z: float
    speed: float
    gait: int                   # 1 walking, 2 running; ignored on a bicycle
    travelled: float            # strides on foot, metres on wheels
    rate: float                 # strides per metre on foot
    paint: tuple
    second: tuple
    cyclist: bool
    sway: float
    loops: tuple = ()           # on a board: metres in a push and in a ride (its loops go by distance)
    pushes: bool = False        # on a board it pushes along (a kick scooter, a skateboard)


class Crowd:
    """People entering at the left edge at random and leaving at the right."""

    def __init__(self, models: List[Model], rng, busy: float, edge: float) -> None:
        self.models = models
        self.rng = rng
        self.busy = busy
        self.edge = edge                    # half the width of what the camera sees at the far side of the strip
        self.passers: List[Passer] = []
        self.wait = float(rng.uniform(0.9, 1.6))
        self.time = 0.0

    def _enter(self) -> None:
        from src.sim.actors.people import random_person_spec
        from src.sim.actors.vehicles import CAR_PAINTS, _paint

        rng = self.rng
        # Nobody shares the screen with their double: only someone not already crossing comes in.
        crossing = {p.mesh for p in self.passers}
        free = [k for k in range(len(self.models)) if k not in crossing]
        if not free:
            return
        k = free[int(rng.integers(len(free)))]
        model = self.models[k]
        person = model.people[0]
        cyclist = model.klass == CYCLIST
        # Bicycles keep to the camera's side of the strip, people on foot nearer the car.
        z = float(rng.uniform(WALK_Z[0], WALK_Z[0] + 0.9) if cyclist else rng.uniform(WALK_Z[0] + 1.1, WALK_Z[1]))
        clothes = random_person_spec(int(rng.integers(1 << 30)))
        loops = ()
        if model.kind == "board":
            from src.sim.actors.boards import POWERED, loop_length

            spec = model.spec
            speed = spec.cruise * float(rng.uniform(0.9, 1.1))
            loops = (loop_length(spec, "kick"), loop_length(spec, "ride"))
            gait = 2 if spec.kind in POWERED else int(rng.choice([1, 2]))
            rate = 0.0
            paint, second = spec.paint, clothes.top
        elif cyclist:
            speed = float(rng.uniform(3.2, 6.0))
            gait, rate = 0, 0.0
            paint, second = _paint(rng, CAR_PAINTS)[1], clothes.top
        else:
            running = rng.random() < 0.22
            speed = person.walk_speed * float(rng.uniform(0.9, 1.15))
            if running:
                speed = min(3.0 * person.walk_speed, float(rng.uniform(2.6, 4.2)))
            gait = 2 if running else 1
            rate = stride_rate(person, "run" if running else "walk", speed) / speed
            paint, second = clothes.top, clothes.bottom
        x = -self.edge - 1.5
        # Not on top of someone who has just come in on the same line.
        for other in self.passers:
            if abs(other.z - z) < 0.55 and other.x - x < 1.2 + (speed - other.speed) * 3.0:
                return
        self.passers.append(Passer(k, x, z, speed, gait, float(rng.random()), rate, tuple(paint), tuple(second),
                                   cyclist, float(rng.uniform(0.0, 6.28)), loops,
                                   bool(loops) and model.spec.kind not in ("e_scooter", "onewheel")))

    def step(self, dt: float) -> None:
        self.time += dt
        self.wait -= dt
        if self.wait <= 0.0:
            self._enter()
            # They come in bunches: often another right behind, then a gap.
            close = self.rng.random() < 0.45
            self.wait = float(self.rng.uniform(0.15, 0.6) if close else self.rng.exponential(1.0 / self.busy) + 0.3)
        for p in self.passers:
            p.x += p.speed * dt
            if p.loops:
                # On a board, through its loop by the distance gone; at the end of each, someone
                # who pushes chooses the next: another push, or a glide.
                p.travelled += p.speed * dt / p.loops[0 if p.gait == 1 else 1]
                if p.travelled >= 1.0:
                    p.travelled -= 1.0
                    if p.pushes:
                        p.gait = 1 if self.rng.random() < 0.45 else 2
                continue
            p.travelled += p.speed * dt * (1.0 if p.cyclist else p.rate)
        self.passers = [p for p in self.passers if p.x < self.edge + 2.5]

    def instances(self, meshes: List[ActorMesh], offset: int) -> Dict[int, np.ndarray]:
        out: Dict[int, List[np.ndarray]] = {}
        for p in self.passers:
            mesh = meshes[offset + p.mesh]
            row = np.zeros(INSTANCE_FLOATS, dtype="f4")
            row[0:3] = (p.x, 0.0, p.z + 0.04 * math.sin(0.8 * self.time + p.sway))
            row[3] = 0.5 * math.pi
            row[6:9], row[9:12] = p.paint, p.second
            row[12:15] = pose_rows(mesh, np.array([p.travelled]), np.array([p.gait]))[0]
            row[16] = 1.0
            out.setdefault(offset + p.mesh, []).append(row)
        return {mesh: np.asarray(rows) for mesh, rows in out.items()}


# Who may come by, and how: on foot (walking or at a run) or, for a bird, flying through.
CRITTERS = {"dog": 3.0, "cat": 2.0, "squirrel": 2.0, "sheep": 1.0, "cow": 0.6, "duck": 1.5, "frog": 0.8,
            "iguana": 0.6, "bearded_dragon": 0.6, "crow": 1.2, "dove": 1.2, "robin": 0.8, "hawk": 0.4}


@dataclass
class Critter:
    """An animal crossing in front of the car."""

    mesh: int                   # which of the animal meshes
    x: float
    y: float
    z: float
    speed: float
    gait: int                   # its loop, an index into GAITS
    rate: float                 # loops a second
    phase: float
    coat: tuple
    marking: tuple
    bob: float


class Critters:
    """Now and then an animal crosses with the people, left to right, at its own pace: a dog at a
    trot, a squirrel in a dash, a duck waddling; or a bird flies through, over their heads."""

    def __init__(self, specs, rng, every: float, edge: float) -> None:
        from src.sim.actors.animals import GAITS, loop_rate

        self.specs, self.rng, self.every, self.edge = specs, rng, every, edge
        self._gaits, self._rate = GAITS, loop_rate
        self.critters: List[Critter] = []
        self.wait = float(rng.uniform(1.2, 2.5))             # one early, while the world is still being made
        self.time = 0.0

    def _enter(self) -> None:
        rng = self.rng
        busy = {c.mesh for c in self.critters}
        free = [k for k in range(len(self.specs)) if k not in busy]
        if not free:
            return
        k = free[int(rng.integers(len(free)))]
        spec = self.specs[k]
        kind = spec.kind
        z = float(rng.uniform(WALK_Z[0] + 0.3, WALK_Z[1] - 0.2))
        y = 0.0
        if spec.family == "bird" and rng.random() < 0.7:
            gait = "fly" if rng.random() < 0.7 or kind.glides < 0.3 else "glide"
            speed = kind.fly * float(rng.uniform(0.45, 0.65))
            y = float(rng.uniform(1.3, 2.6))
            z = float(rng.uniform(WALK_Z[0] - 1.0, WALK_Z[1] + 1.5))
        elif rng.random() < 0.35 and spec.family != "turtle":
            gait = "run"
            speed = min(kind.run * float(rng.uniform(0.35, 0.6)), 5.5)
        else:
            gait = "walk"
            speed = kind.walk * float(rng.uniform(0.9, 1.2))
        # (Slow ones are hurried along a little: a frog or an iguana at its own pace takes a minute.)
        speed = max(speed, 0.9)
        x = -self.edge - 1.5 - spec.length
        for other in self.critters:
            if abs(other.z - z) < 1.0 and other.x - x < 2.5:
                return
        rate = kind.flap_hz if gait == "fly" else self._rate(spec, gait, speed)
        self.critters.append(Critter(k, x, y, z, speed, self._gaits.index(gait), rate, float(rng.random()),
                                     tuple(spec.coat), tuple(spec.marking), float(rng.uniform(0.0, 6.28))))

    def step(self, dt: float) -> None:
        self.time += dt
        self.wait -= dt
        if self.wait <= 0.0:
            self._enter()
            self.wait = float(self.rng.exponential(self.every) + 1.5)
        for c in self.critters:
            c.x += c.speed * dt
            c.phase = (c.phase + c.rate * dt) % 1.0
        self.critters = [c for c in self.critters if c.x < self.edge + 3.0 + self.specs[c.mesh].length]

    def instances(self, meshes: List[ActorMesh], offset: int) -> Dict[int, np.ndarray]:
        out: Dict[int, List[np.ndarray]] = {}
        for c in self.critters:
            mesh = meshes[offset + c.mesh]
            row = np.zeros(INSTANCE_FLOATS, dtype="f4")
            flying = c.y > 0.0
            row[0:3] = (c.x, c.y + (0.12 * math.sin(1.3 * self.time + c.bob) if flying else 0.0), c.z)
            row[3] = 0.5 * math.pi
            row[6:9], row[9:12] = c.coat, c.marking
            row[12:15] = pose_rows(mesh, np.array([c.phase]), np.array([c.gait]))[0]
            row[16] = 1.0
            out.setdefault(offset + c.mesh, []).append(row)
        return {mesh: np.asarray(rows) for mesh, rows in out.items()}


class Showroom:
    """The GPU side of the loading screen."""

    def __init__(self, size: Tuple[int, int], config: SplashConfig) -> None:
        import moderngl

        self.gl = moderngl
        self.size = size
        self.config = config
        self.ctx = moderngl.get_context()
        seed = config.seed if config.seed is not None else int(time.time_ns() % (1 << 31))
        self.rng = rng = np.random.default_rng(seed)

        self.flat = self.ctx.program(vertex_shader=FLAT_VERTEX, fragment_shader=FLAT_FRAGMENT)
        self.quad = self.ctx.buffer(reserve=6 * 4 * 4, dynamic=True)
        self.quad_vao = self.ctx.vertex_array(self.flat, [(self.quad, "2f 2f", "in_pos", "in_uv")])
        self.title = self._title()
        samples = min(4, int(self.ctx.max_samples))
        self.target = self.ctx.framebuffer(
            color_attachments=[self.ctx.renderbuffer(size, samples=samples)],
            depth_attachment=self.ctx.depth_renderbuffer(size, samples=samples),
        )
        # Smoothed edges are resolved into this, which is then drawn to the window.
        self.resolved = self.ctx.texture(size, 3)
        self.resolve = self.ctx.framebuffer(color_attachments=[self.resolved])
        self.actors: Optional[ActorRenderer] = None
        self.floor = self.ctx.program(vertex_shader=FLOOR_VERTEX, fragment_shader=FLOOR_FRAGMENT)
        far = 60.0
        corners = np.array([[-far, 0, -far], [far, 0, -far], [-far, 0, far], [-far, 0, far], [far, 0, -far], [far, 0, far]], dtype="f4")
        self.floor_vbo = self.ctx.buffer(corners.tobytes())
        self.floor_vao = self.ctx.vertex_array(self.floor, [(self.floor_vbo, "3f", "in_pos")])

        forward = LOOK_AT - CAMERA
        forward /= np.linalg.norm(forward)
        right = np.cross([0.0, 1.0, 0.0], forward)
        right /= np.linalg.norm(right)
        up = np.cross(forward, right)
        self.mvp = compute_mvp(size[0], size[1], CAMERA, right, forward, up, fov_deg=FOV_DEG)
        aspect = size[0] / size[1]
        self.edge = (WALK_Z[1] - CAMERA[2]) * math.tan(math.radians(FOV_DEG) / 2.0) * aspect

        self.car = CarMotion(rng)
        self.car_model = vehicle_model(int(rng.integers(1 << 30)), str(rng.choice(CAR_KINDS)))
        self.crowd_models = [person_model(int(rng.integers(1 << 30))) for _ in range(config.people)]
        self.crowd_models += [vehicle_model(int(rng.integers(1 << 30)), "bicycle") for _ in range(config.cyclists)]
        for model in self.crowd_models[config.people:]:
            model.klass = CYCLIST
        from src.sim.actors.boards import BOARD_KINDS

        self.crowd_models += [board_model(int(rng.integers(1 << 30)), str(rng.choice(BOARD_KINDS)))
                              for _ in range(config.boards)]
        self.crowd = Crowd(self.crowd_models, rng, config.busy, self.edge)
        from src.sim.actors.animals import random_animal_spec

        names, weights = list(CRITTERS), np.array(list(CRITTERS.values()))
        picks = rng.choice(len(names), size=min(config.animals, len(names)), replace=False, p=weights / weights.sum())
        self.animal_specs = [random_animal_spec(int(rng.integers(1 << 30)), names[int(i)]) for i in picks]
        self.critters = Critters(self.animal_specs, rng, config.animal_every, self.edge)
        self.meshes: List[ActorMesh] = []
        self.gain = 1.0
        self.prompt = None                  # "press any key", made when first wanted
        self.prompt_time = 0.0

    def _prompt(self):
        size = max(16, int(self.size[1] * 0.03))
        font = pygame.font.SysFont(None, size, bold=True)
        surface = font.render("P R E S S   A N Y   K E Y   T O   B E G I N", True, (255, 255, 255)).convert_alpha()
        texture = self.ctx.texture(surface.get_size(), 4, pygame.image.tobytes(surface, "RGBA", True))
        texture.filter = (self.gl.LINEAR, self.gl.LINEAR)
        return texture

    def _title(self):
        size = max(28, int(self.size[1] * 0.085))
        font = pygame.font.SysFont(None, size, bold=True, italic=True)
        surface = font.render("SPINOUT", True, (255, 255, 255)).convert_alpha()
        texture = self.ctx.texture(surface.get_size(), 4, pygame.image.tobytes(surface, "RGBA", True))
        texture.filter = (self.gl.LINEAR, self.gl.LINEAR)
        return texture

    def build(self) -> None:
        """Make the meshes (a few tenths of a second; the title is already up)."""
        spec = self.car_model.spec
        from src.sim.traffic.render import animal_mesh

        self.meshes = [car_mesh(self.car_model)] + [mesh_of(model)[0] for model in self.crowd_models]
        self.meshes += [animal_mesh(spec) for spec in self.animal_specs]
        self.actors = ActorRenderer(self.ctx, {"showroom": SHOWROOM_FRAGMENT})
        self.actors.load(self.meshes)
        self.car_paint = tuple(spec.paint)
        self.car_second = tuple(spec.opts.get("cargo", spec.paint)) if isinstance(spec.opts, dict) else tuple(spec.paint)

    def step(self, dt: float) -> None:
        if self.actors is None:
            return
        self.car.step(dt)
        self.crowd.step(dt)
        self.critters.step(dt)

    def _rect(self, left: float, top: float, width: float, height: float, tint, texture=None) -> None:
        """A rectangle in pixels from the top left."""
        w, h = self.size
        x0, x1 = 2.0 * left / w - 1.0, 2.0 * (left + width) / w - 1.0
        y0, y1 = 1.0 - 2.0 * (top + height) / h, 1.0 - 2.0 * top / h
        data = np.array([x0, y0, 0, 0, x1, y0, 1, 0, x0, y1, 0, 1, x0, y1, 0, 1, x1, y0, 1, 0, x1, y1, 1, 1], dtype="f4")
        self.quad.write(data.tobytes())
        self.flat["tint"].value = tuple(tint)
        self.flat["textured"].value = 0.0 if texture is None else 1.0
        if texture is not None:
            texture.use(0)
            self.flat["image"].value = 0
        self.quad_vao.render(self.gl.TRIANGLES)

    def draw(self, progress: float, waiting: bool = False) -> None:
        """Draw a frame; ``waiting`` puts "press any key" where the loading bar was."""
        gl, ctx = self.gl, self.ctx
        self.target.use()
        ctx.viewport = (0, 0, *self.size)
        self.target.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)
        if self.actors is not None:
            rows = {0: self.car.instance(self.meshes[0], self.car_paint, self.car_second)}
            rows.update(self.crowd.instances(self.meshes, 1))
            rows.update(self.critters.instances(self.meshes, 1 + len(self.crowd_models)))
            for mesh in range(len(self.meshes)):
                self.actors.set_instances(mesh, rows.get(mesh, ()))
            light = {
                "light_dir": (-0.45, 0.8, -0.55), "light_color": (1.3, 1.27, 1.23), "ambient_k": 0.26,
                "sky_light": (0.72, 0.76, 0.84), "ground_light": (0.30, 0.30, 0.28),
                "cam_pos": tuple(CAMERA), "wetness": 0.6, "headlight_range": 0.0, "headlight_intensity": 0.0,
                "headlight_dir": (0.0, 0.0, 1.0), "lamps_on": 1.0, "gain": self.gain,
            }
            ctx.enable(gl.DEPTH_TEST)
            ctx.disable(gl.BLEND)
            # The floor's faint sheen, then everything's image in it, then everything itself.
            self.floor["mvp"].write(self.mvp.T.tobytes())
            self.floor["centre"].value = tuple(CAR_STOP)
            self.floor["gain"].value = self.gain * self.car.light
            self.target.depth_mask = False
            self.floor_vao.render(gl.TRIANGLES)
            self.target.depth_mask = True
            self.actors.draw("showroom", self.mvp, {**light, "mirror_y": -1.0, "mirror": 0.5})
            ctx.enable(gl.BLEND)
            self.actors.draw("showroom", self.mvp, {**light, "mirror_y": 1.0, "mirror": 0.0})
        ctx.copy_framebuffer(self.resolve, self.target)
        ctx.screen.use()
        ctx.viewport = (0, 0, *self.size)
        ctx.disable(gl.DEPTH_TEST)
        ctx.disable(gl.BLEND)
        w, h = self.size
        self._rect(0, 0, w, h, (1.0, 1.0, 1.0, 1.0), self.resolved)
        ctx.enable(gl.BLEND)
        ctx.blend_func = gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA
        tw, th = self.title.size
        margin = int(0.045 * h)
        self._rect(w - margin - tw, margin, tw, th, (1.0, 1.0, 1.0, 1.0), self.title)
        # A hairline under the title fills as the world is built.
        bar_top = margin + th + int(0.012 * h)
        if waiting:
            # The bar gives way to the words, which breathe slowly.
            if self.prompt is None:
                self.prompt = self._prompt()
            pw, ph = self.prompt.size
            scale = min(1.0, tw / pw)
            pw, ph = int(pw * scale), int(ph * scale)
            glow = 0.55 + 0.45 * math.sin(2.4 * self.prompt_time)
            rise = min(self.prompt_time / 0.6, 1.0)
            self._rect(w - margin - pw, bar_top + int(0.004 * h), pw, ph, (1.0, 1.0, 1.0, glow * rise), self.prompt)
            return
        self._rect(w - margin - tw, bar_top, tw, max(2, h // 400), (1.0, 1.0, 1.0, 0.16))
        self._rect(w - margin - tw, bar_top, tw * float(np.clip(progress, 0.0, 1.0)), max(2, h // 400), (1.0, 1.0, 1.0, 0.9))

    def release(self) -> None:
        if self.actors is not None:
            self.actors.release()
        for item in (self.quad_vao, self.quad, self.flat, self.title, self.prompt, self.floor_vao, self.floor_vbo, self.floor,
                     self.resolve, self.resolved,
                     *self.target.color_attachments, self.target.depth_attachment, self.target):
            try:
                item.release()
            except Exception:
                pass


# -- loading -----------------------------------------------------------------


def _load_environment(progress: Dict[str, float], env_cfg: Optional[Dict] = None) -> Tuple[Environment, Dict]:
    """Create the environment while streaming progress updates."""

    def status_cb(p: float, _msg: str) -> None:
        progress["target"] = max(progress.get("target", 0.0), p)

    env = Environment(cfg=dict(env_cfg or {}), mode="eval", status_callback=status_cb)
    obs = env.reset()
    progress["target"] = max(progress.get("target", 0.0), 0.85)
    # Everything the renderer needs that can be made away from the GPU, so that
    # starting it afterwards is quick.
    env.prepare_renderer()
    progress["target"] = 1.0
    return env, obs


def open_window(size: Optional[Tuple[int, int]] = None):
    """The game's OpenGL window, which the loading screen and then the game draw in."""
    import moderngl

    from src.sim import environment

    if size is None:
        info = pygame.display.Info()
        size = (info.current_w, info.current_h)
    # The game draws in this window too, and needs the depth to place things far off.
    pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
    from src.sim import window

    surface = window.open_gl(size)
    moderngl.init_context()

    window.apply()      # fullscreen over the panels, unless F11 has asked for a window
    # The environment keeps a window it knows to be OpenGL rather than opening another.
    environment._GL_WINDOW = (surface, surface.get_flags())
    return surface


def run(screen: pygame.Surface, config: SplashConfig = SplashConfig(), env_cfg: Optional[Dict] = None,
        frames: Optional[list] = None) -> Tuple[Environment, Dict]:
    """Show the loading screen on ``screen`` (see :func:`open_window`) until the world is ready.

    Returns the :class:`Environment`, its renderer initialised, and its first
    observation.  ``frames``, if given, collects ``(time, rgb bytes)`` of a
    frame every tenth of a second, for looking at afterwards.
    """
    size = screen.get_size()
    room = Showroom(size, config)
    progress: Dict[str, float] = {"value": 0.0, "target": 0.0}
    result: Dict[str, object] = {}

    def load() -> None:
        try:
            result["env"], result["obs"] = _load_environment(progress, env_cfg)
        except BaseException as error:           # raised again on the main thread
            result["error"] = error

    # The title first, at once; then the meshes; then the world, in the background.
    room.draw(0.0)
    pygame.display.flip()
    room.build()
    threading.Thread(target=load, daemon=True).start()

    clock = pygame.time.Clock()
    shown = 0.0
    fading = None
    waiting = pressed = False
    next_frame = 0.0
    while True:
        dt = min(clock.tick(60) / 1000.0, 0.05)
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                pygame.quit()
                raise SystemExit
            if event.type in (pygame.KEYDOWN, pygame.MOUSEBUTTONDOWN, pygame.JOYBUTTONDOWN) and waiting:
                pressed = True
        shown += dt
        ready = "env" in result or "error" in result
        # Ready and settled: now it only waits to be told to begin.
        waiting = ready and fading is None and shown >= config.min_duration and config.wait_for_key
        if waiting:
            room.prompt_time += dt
        # The bar keeps a little in hand for the renderer, which starts when this ends.
        target = 0.92 * (1.0 if ready else progress["target"])
        progress["value"] += (target - progress["value"]) * min(6.0 * dt, 1.0)
        if ready and fading is None and ("error" in result or (
                shown >= config.min_duration and (pressed or not config.wait_for_key))):
            fading = 0.0
            waiting = False
        if fading is not None:
            fading += dt
            room.gain = max(0.0, 1.0 - fading / config.fade_out)
        room.step(dt)
        room.draw(progress["value"], waiting)
        if frames is not None and shown >= next_frame:
            frames.append((shown, room.ctx.screen.read(components=3)))
            next_frame += 0.1
        pygame.display.flip()
        if fading is not None and fading >= config.fade_out:
            break

    room.release()
    if "error" in result:
        raise result["error"]
    env = result["env"]
    env.init_renderer()
    return env, result.get("obs", {})
