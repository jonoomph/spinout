"""Drawing traffic: every vehicle and person in a handful of draw calls.

Each different mesh is sent to the GPU once, with every pose it will ever take
(a turn of the wheels, a walking stride, a running stride, a turn of the
pedals) baked into one texture of bone matrices.  From then on a frame costs
one small buffer of per-instance numbers (where, which way, what colours,
which two poses to blend) and one instanced draw per mesh; nothing is posed
on the CPU.

:func:`mesh_of` makes the vertex and pose data and needs no GPU.
:class:`ActorRenderer` owns the GPU side, and draws the same instances either
lit (the game view and the cameras) or as distances (radar and lidar).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..actors.mesh import Part, wheel_pose
from ..actors.animals import CYCLE_ROWS, FUR, GAITS, MARKING, build_animal, pose_animal
from ..actors.boards import build_board, build_board_rider, pose_board_rider
from ..actors.people import build_person, build_rider, pose_person, pose_rider
from ..actors.vehicles import build_vehicle
from .sim import CYCLIST, VEHICLE, Model, Traffic

MAX_BONES = 48
_ANIMAL = 9              # the kind radar and lidar report an animal as (``wildlife.ANIMAL``)
WHEEL_ROWS = 32          # poses in one turn of a wheel
STRIDE_ROWS = 24         # poses in one walking or running stride
PEDAL_ROWS = 96          # poses in one turn of the cranks (the wheels turn 10 degrees from one to the next)
PEDAL_GEARING = 3        # turns of a bicycle's wheels to one of its cranks
INSTANCE_FLOATS = 19
INSTANCE_FORMAT = "3f 3f 3f 3f 3f 1f 1f 2f /i"
INSTANCE_NAMES = ("i_pos", "i_rot", "i_paint", "i_second", "i_anim", "i_brake", "i_fade", "i_id")
MAX_INSTANCES = 192      # of one mesh

# Tags: how a vertex takes its colour.  A lamp to one side of the middle also blinks amber
# when that side's turn signal is lit.  A lamp's own colour is not a colour but what it gives
# out (see :func:`_lamps`).
PLAIN, FIRST, SECOND, GLASS, HEADLIGHT, TAILLIGHT = 0.0, 1.0, 2.0, 3.0, 4.0, 5.0
HEAD_SIGNAL, TAIL_SIGNAL = 6.0, 7.0


@dataclass
class ActorMesh:
    """One mesh ready for the GPU.

    ``vertices`` is ``(n, 12)``: x y z, normal, r g b a, tag, bone.
    ``poses`` is ``(rows, bones, 3, 4)``.  ``wheel_radius`` and ``cycle``
    say how the pose advances with distance: ``"wheel"`` meshes turn one row
    set per wheel turn, ``"pedal"`` ones per turn of the cranks (and a last row
    with a foot down, stopped), ``"stride"`` ones hold a walk, a run and a
    standing pose, and ``"board"`` ones a push, a ride and a foot down.
    """

    vertices: np.ndarray
    poses: np.ndarray
    cycle: str
    wheel_radius: float = 0.34


def _tagged(model, first: Part, second: Optional[Part]) -> np.ndarray:
    tri = np.asarray(model.triangles, dtype="f4")
    parts = np.asarray(model.parts)
    out = np.zeros((len(tri), 12), dtype="f4")
    out[:, :10] = tri
    out[:, 11] = np.asarray(model.bones)
    for part, tag in ((first, FIRST), (second, SECOND)):
        if part is None:
            continue
        chosen = parts == int(part)
        if not chosen.any():
            continue
        # Keep only how light or dark each vertex is; its colour comes with the instance.
        light = tri[chosen, 6:9].mean(axis=1)
        typical = float(np.median(light))
        shade = np.clip(light / typical, 0.45, 1.5) if typical > 0.03 else np.ones_like(light)
        out[chosen, 6:9] = shade[:, None]
        out[chosen, 10] = tag
    out[parts == int(Part.GLASS), 10] = GLASS
    out[parts == int(Part.HEADLIGHT), 10] = HEADLIGHT
    out[parts == int(Part.TAILLIGHT), 10] = TAILLIGHT
    # The lamps at the corners (not one in the middle, as on a motorcycle, nor a bar across
    # the tail) are the turn signals as well: a whole triangle to one side.
    corner = np.repeat(np.abs(tri[:, 0].reshape(-1, 3).mean(axis=1)) > 0.3, 3) if len(tri) % 3 == 0 else np.zeros(len(tri), bool)
    out[corner & (parts == int(Part.HEADLIGHT)), 10] = HEAD_SIGNAL
    out[corner & (parts == int(Part.TAILLIGHT)), 10] = TAIL_SIGNAL
    return out


def _lamps(out: np.ndarray, spec) -> np.ndarray:
    """Write ``spec``'s lamps into the colours of ``out``'s lamp vertices.

    A headlamp's colour is the light it gives (its tint times how bright it
    is; black for one that does not work).  A tail lamp's is red: how bright
    with the lights on, green: how bright under the brake (0 for a brake lamp
    that does not work), blue: its shade of red.  Each lamp is a side's (the
    vehicle's left is -x); lamps that all sit on the middle (a motorcycle's)
    are one, the left.
    """
    tag = out[:, 10]
    head = (np.abs(tag - HEADLIGHT) < 0.5) | (np.abs(tag - HEAD_SIGNAL) < 0.5)
    tail = (np.abs(tag - TAILLIGHT) < 0.5) | (np.abs(tag - TAIL_SIGNAL) < 0.5)
    whole = len(out) % 3 == 0
    x = np.repeat(out[:, 0].reshape(-1, 3).mean(axis=1), 3) if whole else out[:, 0]
    gone = set(getattr(spec, "lights_out", ()))

    def side(chosen, kind):
        middle = chosen.any() and np.abs(out[chosen, 0]).max() < 0.3
        left = np.ones(len(out), bool) if middle else x < 0.0
        return chosen & ((left & (f"{kind}_left" in gone)) | (~left & (f"{kind}_right" in gone)))

    level = float(getattr(spec, "head_level", 0.8))
    out[head, 6:9] = np.asarray(getattr(spec, "headlight", (1.0, 0.93, 0.75)), dtype="f4") * level
    out[side(head, "head"), 6:9] = 0.0
    out[tail, 6] = float(getattr(spec, "tail_level", 0.4))
    out[tail, 7] = float(getattr(spec, "brake_level", 0.95))
    out[tail, 8] = float(getattr(spec, "tail_hue", 0.3))
    out[side(tail, "brake"), 7] = 0.0
    return out


def _rows(matrices: List[np.ndarray]) -> np.ndarray:
    return np.asarray(matrices, dtype="f4")[:, :, :3, :]


def mesh_of(model: Model) -> Tuple[ActorMesh, Optional[ActorMesh]]:
    """The mesh of ``model``, and of its trailer if it pulls one."""
    turn = 2.0 * math.pi
    if model.kind == "person":
        body = build_person(model.people[0])
        pace = model.people[0].walk_speed
        poses = [pose_person(body, "walk", k / STRIDE_ROWS, pace) for k in range(STRIDE_ROWS)]
        poses += [pose_person(body, "run", k / STRIDE_ROWS) for k in range(STRIDE_ROWS)]
        poses.append(pose_person(body, "stand"))
        return ActorMesh(_tagged(body, Part.TOP, Part.BOTTOM), _rows(poses), "stride"), None
    if model.kind == "board":
        rider = build_board_rider(build_board(model.spec), model.people[0])
        poses = [pose_board_rider(rider, loop, k / STRIDE_ROWS) for loop in ("kick", "ride") for k in range(STRIDE_ROWS)]
        poses.append(pose_board_rider(rider, "stand"))
        return ActorMesh(_tagged(rider, Part.PAINT, Part.TOP), _rows(poses), "board", float(model.spec.wheel_radius)), None
    vehicle = build_vehicle(model.spec)
    radius = float(model.spec.wheel_radius)
    if model.kind in ("bicycle", "cyclist"):
        rider = build_rider(vehicle, model.people[0])
        poses = [pose_rider(rider, turn * k / PEDAL_ROWS, PEDAL_GEARING * turn * k / PEDAL_ROWS) for k in range(PEDAL_ROWS)]
        # Stopped with a foot down, at every turn of the cranks and the wheels: blending to it
        # never turns the wheels (a blend of two turns of a wheel shrinks it).
        poses += [pose_rider(rider, turn * k / PEDAL_ROWS, PEDAL_GEARING * turn * k / PEDAL_ROWS, foot_down=True)
                  for k in range(PEDAL_ROWS)]
        return ActorMesh(_lamps(_tagged(rider, Part.PAINT, Part.TOP), model.spec), _rows(poses), "pedal", radius), None
    if model.kind == "motorcycle":
        rider = build_rider(vehicle, *model.people)
        poses = [pose_rider(rider, turn * k / WHEEL_ROWS) for k in range(WHEEL_ROWS)]
        return ActorMesh(_lamps(_tagged(rider, Part.PAINT, Part.TOP), model.spec), _rows(poses), "wheel", radius), None
    poses = [wheel_pose(vehicle, turn * k / WHEEL_ROWS) for k in range(WHEEL_ROWS)]
    mesh = ActorMesh(_lamps(_tagged(vehicle, Part.PAINT, Part.CARGO), model.spec), _rows(poses), "wheel", radius)
    trailer = None
    if vehicle.trailer is not None:
        t = vehicle.trailer
        poses = [wheel_pose(t, turn * k / WHEEL_ROWS) for k in range(WHEEL_ROWS)]
        trailer = ActorMesh(_lamps(_tagged(t, Part.PAINT, Part.CARGO), model.trailer), _rows(poses), "wheel",
                            float(model.trailer.wheel_radius))
    return mesh, trailer


def animal_mesh(spec) -> ActorMesh:
    """An animal's mesh, with every loop of :data:`~src.sim.actors.animals.GAITS` baked in, one after another."""
    model = build_animal(spec)
    poses = [pose_animal(model, gait, k / CYCLE_ROWS) for gait in GAITS for k in range(CYCLE_ROWS)]
    return ActorMesh(_tagged(model, FUR, MARKING), _rows(poses), "loops")


def pose_rows(mesh: ActorMesh, travelled: np.ndarray, gait: Optional[np.ndarray] = None,
              down: Optional[np.ndarray] = None) -> np.ndarray:
    """``(n, 3)`` first row, second row and blend for instances of ``mesh``.

    ``travelled`` is metres rolled for wheels and pedals, and strides walked
    for people, whose ``gait`` is 0 standing, 1 walking, 2 running.  For an
    animal it is how far through its loop it is, and ``gait`` which loop.  On a
    board it is how far through its loop, ``gait`` 1 a push and 2 a ride.  A
    rider stopping puts a foot down: ``down`` (0 to 1) blends to that pose.
    """
    if mesh.cycle == "board":
        at = (travelled % 1.0) * STRIDE_ROWS
        whole = np.floor(at)
        base = np.where(np.asarray(gait) == 1, 0, STRIDE_ROWS)
        first, second, blend = base + whole % STRIDE_ROWS, base + (whole + 1) % STRIDE_ROWS, at - whole
        return _foot_down(first, second, blend, down, 2 * STRIDE_ROWS)
    if mesh.cycle == "loops":
        at = (travelled % 1.0) * CYCLE_ROWS
        whole = np.floor(at)
        base = np.asarray(gait, dtype=float) * CYCLE_ROWS
        return np.column_stack([base + whole % CYCLE_ROWS, base + (whole + 1) % CYCLE_ROWS, at - whole])
    if mesh.cycle == "stride":
        at = (travelled % 1.0) * STRIDE_ROWS
        whole = np.floor(at)
        base = np.where(gait == 2, STRIDE_ROWS, 0)
        first, second = base + whole % STRIDE_ROWS, base + (whole + 1) % STRIDE_ROWS
        still = gait == 0
        rows = np.column_stack([np.where(still, 2 * STRIDE_ROWS, first), np.where(still, 2 * STRIDE_ROWS, second),
                                np.where(still, 0.0, at - whole)])
        if down is not None:
            # Coming to a stand: from the stride they are in to standing, as ``down`` goes to 1.
            settling = ~still & (np.asarray(down) > 1e-3)
            near = np.where(at - whole < 0.5, first, second)
            rows[settling] = np.column_stack([near, np.full(len(near), 2 * STRIDE_ROWS),
                                              np.asarray(down, dtype=float)])[settling]
        return rows
    rows = PEDAL_ROWS if mesh.cycle == "pedal" else WHEEL_ROWS
    turns = travelled / (2.0 * math.pi * mesh.wheel_radius) / (PEDAL_GEARING if mesh.cycle == "pedal" else 1)
    at = (turns % 1.0) * rows
    whole = np.floor(at)
    if mesh.cycle == "pedal" and len(mesh.poses) > PEDAL_ROWS:
        # (Down: from the nearer of the two poses to the same one with a foot down.)
        near = np.where(at - whole < 0.5, whole % rows, (whole + 1) % rows)
        return _foot_down(whole % rows, (whole + 1) % rows, at - whole, down, PEDAL_ROWS + near, near)
    return np.column_stack([whole % rows, (whole + 1) % rows, at - whole])


def _foot_down(first, second, blend, down, row, start=None) -> np.ndarray:
    """Rows and blend, going over to the foot-down pose in ``row`` as ``down`` goes from 0 to 1
    (from the pose ``start``, or ``first``)."""
    if down is None:
        return np.column_stack([first, second, blend])
    down = np.clip(np.asarray(down, dtype=float), 0.0, 1.0)
    lowered = down > 1e-3
    start = first if start is None else start
    return np.column_stack([np.where(lowered, start, first), np.where(lowered, row, second),
                            np.where(lowered, down, blend)])


VERTEX = """
#version 330
in vec3 in_vert;
in vec3 in_normal;
in vec4 in_color;
in float in_tag;
in float in_bone;

in vec3 i_pos;
in vec3 i_rot;        // yaw, pitch, roll
in vec3 i_paint;
in vec3 i_second;
in vec3 i_anim;       // first pose row, second pose row, blend
in float i_brake;      // brake light, plus 2 for the left signal lit and 4 for the right
in float i_fade;
in vec2 i_id;         // kind, slot (for radar and lidar)

uniform sampler2D poses;
uniform mat4 mvp;
uniform float mirror_y;       // -1 draws the reflection in a floor at y = 0
uniform float lamps_on;
uniform vec3 light_dir;
uniform vec3 light_color;
uniform vec3 cam_pos;
uniform float wetness;
uniform float ambient_k;
uniform vec3  headlight_pos0;
uniform vec3  headlight_pos1;
uniform vec3  headlight_dir;
uniform float headlight_intensity;
uniform float headlight_range;

out vec4 color;
out float dist;
out vec3 v_pos;
out float v_fade;
flat out float v_kind;
out vec3 v_normal;
out float v_shine;            // for glossy paint (``paint.py``): 0 none .. 1 mirror; glass as -0.8

mat4 bone(float row) {
    int x = int(in_bone + 0.5) * 3;
    int y = int(row + 0.5);
    return transpose(mat4(texelFetch(poses, ivec2(x, y), 0), texelFetch(poses, ivec2(x + 1, y), 0),
                          texelFetch(poses, ivec2(x + 2, y), 0), vec4(0.0, 0.0, 0.0, 1.0)));
}

void main() {
    mat4 pose = bone(i_anim.x) * (1.0 - i_anim.z) + bone(i_anim.y) * i_anim.z;
    vec3 p = (pose * vec4(in_vert, 1.0)).xyz;
    vec3 n = mat3(pose) * in_normal;

    float cy = cos(i_rot.x), sy = sin(i_rot.x);
    float cp = cos(i_rot.y), sp = sin(i_rot.y);
    float cr = cos(-i_rot.z), sr = sin(-i_rot.z);
    mat3 yaw = mat3(cy, 0.0, -sy, 0.0, 1.0, 0.0, sy, 0.0, cy);
    mat3 pitch = mat3(1.0, 0.0, 0.0, 0.0, cp, sp, 0.0, -sp, cp);
    mat3 roll = mat3(cr, sr, 0.0, -sr, cr, 0.0, 0.0, 0.0, 1.0);
    mat3 turn = yaw * pitch * roll;
    vec3 world = turn * p + i_pos;
    vec3 N = normalize(turn * n);
    world.y *= mirror_y;
    N.y *= mirror_y;
    gl_Position = mvp * vec4(world, 1.0);

    // Lamps: their lenses take the light like anything else; what they give out is in in_color.
    bool head = (in_tag > 3.5 && in_tag < 4.5) || (in_tag > 5.5 && in_tag < 6.5);
    bool tail = (in_tag > 4.5 && in_tag < 5.5) || in_tag > 6.5;
    vec3 base = in_color.rgb;
    if (in_tag > 0.5 && in_tag < 1.5) base = i_paint * in_color.r;
    else if (in_tag > 1.5 && in_tag < 2.5) base = i_second * in_color.r;
    else if (head) base = vec3(0.78, 0.80, 0.80);
    else if (tail) base = vec3(0.55, 0.05, 0.04);

    vec3 L = normalize(light_dir);
    float NdotL = max(dot(N, L), 0.0);
    float w = clamp(wetness, 0.0, 1.0);
    vec3 albedo = decoded(base) * mix(1.0, 0.85, w);
    vec3 lambert = albedo * (sky_lit(N) + 0.75 * NdotL * light_color);

    vec3 Hdir = normalize(headlight_dir);
    float hl = 0.0;
    for (int i = 0; i < 2; ++i) {
        vec3 toL = world - ((i == 0) ? headlight_pos0 : headlight_pos1);
        float distL = length(toL);
        if (distL < headlight_range && distL > 0.001) {
            float spot = max(dot(toL / distL, Hdir), 0.0);
            float att = pow(max(0.0, 1.0 - distL / headlight_range), 2.0);
            hl += spot * att * max(abs(dot(N, Hdir)), 0.25);
        }
    }
    lambert += albedo * (HEADLAMPS * headlight_intensity * hl);

    vec3 V = normalize(cam_pos - world);
    float spec = pow(max(dot(V, reflect(-L, N)), 0.0), 16.0) * (0.15 + 0.25 * w);
    vec3 col = lambert + spec * light_color;
    // Lamps give their own light, whatever lights them: headlights when lit, tail lights
    // dimly, brake lights brightly, each vehicle's as bright as its own (and not at all for
    // one that does not work).  An unlit lens is a dark red, so a lit one stands out by day.
    float brake = mod(i_brake, 2.0);
    float signal = in_vert.x < 0.0 ? mod(floor(i_brake * 0.5 + 0.01), 2.0) : floor(i_brake * 0.25 + 0.01);
    if (head) col = max(col, in_color.rgb * lamps_on);
    if (tail) {
        float stop = brake * in_color.g;
        float glow = max(in_color.r * lamps_on, stop);
        vec3 red = mix(vec3(1.0, 0.0, 0.02), vec3(1.0, 0.045, 0.02), in_color.b);
        vec3 lit = red * (0.15 + 0.85 * glow) + vec3(0.0, 0.025, 0.015) * stop;
        col = mix(col * 0.6, lit, min(glow * 1.6, 1.0));
    }
    if (in_tag > 5.5) col = mix(col, vec3(1.0, 0.62, 0.08), signal);

    color = vec4(min(col, vec3(1.0)), in_color.a);
    v_fade = i_fade;
    dist = length(world - cam_pos);
    v_pos = world;
    v_kind = i_id.x + 32.0 * i_id.y;
    v_normal = N;
    // Vehicles' paint shines, each its own amount (from its colours), and their glass.
    float vehicle = step(3.5, i_id.x) * step(i_id.x, 4.5);
    float pick = fract(sin(dot(i_paint + 0.37 * i_second, vec3(12.9898, 78.233, 37.719))) * 43758.5453);
    float gloss = 0.12 + 0.86 * pow(pick, 1.4);
    v_shine = vehicle * ((in_tag > 0.5 && in_tag < 1.5) ? gloss : ((in_tag > 2.5 && in_tag < 3.5) ? -0.8 : 0.0));
}
"""

# For radar and lidar: the same as ``ranging.py``'s, with which actor it is in the fourth number.
RANGE_FRAGMENT = """
#version 330
in vec3 v_pos;
flat in float v_kind;
uniform vec3 origin;
out vec4 hit;
void main() {
    vec3 ray = v_pos - origin;
    vec3 n = normalize(cross(dFdx(v_pos), dFdy(v_pos)));
    if (dot(n, ray) > 0.0) n = -n;
    hit = vec4(length(ray), n.x, n.y, v_kind + (n.z < 0.0 ? 16.0 : 0.0));
}
"""


def _indexed(vertices):
    """Share only identical GPU rows, including material, bone and normal seams."""
    rows = np.ascontiguousarray(vertices, dtype="f4")
    keys = rows.view(np.dtype((np.void, rows.strides[0]))).ravel()
    _, first, indices = np.unique(keys, return_index=True, return_inverse=True)
    # Keep nearby vertices together for the GPU vertex cache.
    order = np.argsort(first)
    remap = np.empty(len(first), dtype="u2" if len(first) <= 65536 else "u4")
    remap[order] = np.arange(len(first))
    return rows[first[order]], remap[indices]


def _visible(positions, radii, mvp, mirror_y):
    """Test the six clip planes for this camera, including reflection passes."""
    planes = np.concatenate((mvp[3] + mvp[:3], mvp[3] - mvp[:3]))
    planes[:, 1] *= mirror_y
    distances = positions @ planes[:, :3].T + planes[:, 3]
    return np.all(distances >= -radii[:, None] * np.linalg.norm(planes[:, :3], axis=1), axis=1)


class ActorRenderer:
    """Meshes on the GPU and the instances of them to draw.

    ``programs`` maps a name to a fragment shader; each is linked with the
    vertex shader above, and :meth:`draw` takes the name.
    """

    def __init__(self, ctx, fragments: Dict[str, str]) -> None:
        self.ctx = ctx
        from ..shaders import with_light

        self.programs = {name: ctx.program(vertex_shader=with_light(VERTEX), fragment_shader=source)
                         for name, source in fragments.items()}
        self.meshes: List[ActorMesh] = []
        self._vbos: list = []
        self._instances: list = []
        self._vaos: List[Dict[str, object]] = []
        self._counts: List[int] = []
        self._base: List[int] = []
        self._poses = None
        self.velocity = np.zeros((1, 3))          # of each slot, for radar: slot 0 is anything still
        self.kinds = np.zeros(1, dtype=np.int64)

    def load(self, meshes: List[ActorMesh]) -> None:
        """Send ``meshes`` to the GPU, replacing whatever was there."""
        self.release(programs=False)
        self.meshes = list(meshes)
        self._data = [np.empty((0, INSTANCE_FLOATS), dtype="f4") for _ in meshes]
        # Bone rotations preserve length. Adding the largest translation bounds
        # every posed vertex, including blends between two rows of the pose table.
        self._radii = np.array([np.linalg.norm(m.vertices[:, :3], axis=1).max()
                                + np.linalg.norm(m.poses[..., 3], axis=-1).max() + 0.01
                                for m in meshes], dtype="f4")
        rows = sum(len(m.poses) for m in meshes)
        table = np.zeros((max(rows, 1), MAX_BONES * 3, 4), dtype="f4")
        at = 0
        for mesh in meshes:
            bones = mesh.poses.shape[1]
            if bones > MAX_BONES:
                raise ValueError(f"a mesh has {bones} bones; at most {MAX_BONES} can be drawn")
            table[at:at + len(mesh.poses), :bones * 3] = mesh.poses.reshape(len(mesh.poses), bones * 3, 4)
            self._base.append(at)
            at += len(mesh.poses)
            vertices, indices = _indexed(mesh.vertices)
            vbo = self.ctx.buffer(vertices)
            ibo = self.ctx.buffer(indices)
            inst = self.ctx.buffer(reserve=MAX_INSTANCES * INSTANCE_FLOATS * 4, dynamic=True)
            vaos = {}
            for name, program in self.programs.items():
                wanted = [(vbo, "3f 3f 4f 1f 1f", "in_vert", "in_normal", "in_color", "in_tag", "in_bone"),
                          (inst, INSTANCE_FORMAT, *INSTANCE_NAMES)]
                vaos[name] = self.ctx.vertex_array(program, _present(program, wanted), index_buffer=ibo,
                                                   index_element_size=indices.itemsize)
            self._vbos.extend((vbo, ibo))
            self._instances.append(inst)
            self._vaos.append(vaos)
            self._counts.append(0)
        self._poses = self.ctx.texture((MAX_BONES * 3, table.shape[0]), 4, table.tobytes(), dtype="f4")
        import moderngl

        self._poses.filter = (moderngl.NEAREST, moderngl.NEAREST)

    def set_instances(self, mesh: int, data: np.ndarray) -> None:
        """What to draw of mesh ``mesh``: ``(n, 19)`` rows of position, yaw pitch roll, first
        colour, second colour, pose rows and blend (see :func:`pose_rows`), brake, fade, kind, slot."""
        data = np.asarray(data, dtype="f4").reshape(-1, INSTANCE_FLOATS)[:MAX_INSTANCES]
        if len(data):
            data = data.copy()
            data[:, 12:14] += self._base[mesh]
        self._data[mesh] = data
        self._counts[mesh] = len(data)

    def draw(self, name: str, mvp: np.ndarray, uniforms: Optional[dict] = None) -> None:
        """Draw every instance with program ``name``; ``mvp`` as a ``(4, 4)`` array."""
        import moderngl

        if self._poses is None or not any(self._counts):
            return
        program = self.programs[name]
        program["mvp"].write(np.asarray(mvp, dtype="f4").T.tobytes())
        defaults = {"mirror_y": 1.0, "lamps_on": 0.0, **(uniforms or {})}
        for key, value in defaults.items():
            if key in program:
                program[key].value = value
        self._poses.use(5)
        if "poses" in program:
            program["poses"].value = 5
        data = np.concatenate(self._data)
        ids = np.repeat(np.arange(len(self._counts)), self._counts)
        keep = _visible(data[:, :3], self._radii[ids], np.asarray(mvp), defaults["mirror_y"])
        visible = data[keep]
        counts = np.bincount(ids[keep])
        start = 0
        for i in np.flatnonzero(counts):
            count = int(counts[i])
            self._instances[i].write(visible[start:start+count])
            self._vaos[i][name].render(moderngl.TRIANGLES, instances=count)
            start += count

    def release(self, programs: bool = True) -> None:
        for vaos in self._vaos:
            for vao in vaos.values():
                vao.release()
        for item in (*self._vbos, *self._instances, *([self._poses] if self._poses is not None else [])):
            item.release()
        self._vbos, self._instances, self._vaos, self._counts, self._base, self._poses = [], [], [], [], [], None
        if programs:
            for program in self.programs.values():
                program.release()
            self.programs = {}


def _present(program, content):
    """``content`` without the attributes the linker dropped from ``program``, their bytes skipped."""
    sizes = {"f": 4}
    out = []
    for buffer, layout, *names in content:
        per_instance = layout.endswith("/i")
        fields = layout.replace("/i", "").split()
        parts, kept = [], []
        for spec, name in zip(fields, names):
            if name in program:
                parts.append(spec)
                kept.append(name)
            else:
                parts.append(f"{int(spec[:-1]) * sizes[spec[-1]]}x")
        if kept:
            out.append((buffer, " ".join(parts) + (" /i" if per_instance else ""), *kept))
    return out


class TrafficView:
    """The meshes of a :class:`Traffic` (and of a drive's animals) and, each step, the instances near the car."""

    def __init__(self, traffic: Optional[Traffic], wildlife=None) -> None:
        self.traffic = traffic
        self.wildlife = wildlife
        self.meshes: List[ActorMesh] = []
        self.mesh_index: List[int] = []           # of each of traffic's models
        self.trailer_index: Dict[int, int] = {}
        self.animal_index: List[int] = []         # of each of the animals' models
        for spec in (wildlife.specs if wildlife is not None else ()):
            self.animal_index.append(len(self.meshes))
            self.meshes.append(animal_mesh(spec))
        for k, model in enumerate(traffic.models if traffic is not None else ()):
            mesh, trailer = mesh_of(model)
            self.mesh_index.append(len(self.meshes))
            self.meshes.append(mesh)
            if trailer is not None:
                self.trailer_index[k] = len(self.meshes)
                self.meshes.append(trailer)
        self.velocity = np.zeros((1, 3))
        self.kinds = np.zeros(1, dtype=np.int64)

    def instances(self, centre, radius: float = 320.0) -> Dict[int, np.ndarray]:
        """Instance rows by mesh for everything within ``radius`` of ``centre`` (x, y, z).

        Also sets ``velocity[slot]`` and ``kinds[slot]`` for what radar and
        lidar then report; slot 0 is the still world.
        """
        t = self.traffic
        cx, cz = float(centre[0]), float(centre[2])
        out: Dict[int, List[np.ndarray]] = {}
        velocity, kinds = [np.zeros((1, 3))], [np.zeros(1, dtype=np.int64)]
        slot = 1

        def add(mesh_ids, x, y, z, yaw, pitch, roll, paint, second, travelled, gait, brake, klass, vx, vz, down=None):
            nonlocal slot
            n = len(x)
            if not n:
                return
            rows = np.zeros((n, INSTANCE_FLOATS), dtype="f4")
            rows[:, 0], rows[:, 1], rows[:, 2] = x, y, z
            rows[:, 3], rows[:, 4], rows[:, 5] = yaw, pitch, roll
            rows[:, 6:9], rows[:, 9:12] = paint, second
            rows[:, 15], rows[:, 16] = brake, 1.0
            rows[:, 17] = klass
            rows[:, 18] = slot + np.arange(n)
            slot += n
            velocity.append(np.column_stack([vx, np.zeros(n), vz]))
            kinds.append(np.asarray(klass, dtype=np.int64))
            for mesh_id in np.unique(mesh_ids):
                chosen = mesh_ids == mesh_id
                rows[chosen, 12:15] = pose_rows(self.meshes[mesh_id], travelled[chosen], None if gait is None else gait[chosen],
                                                None if down is None else down[chosen])
                out.setdefault(int(mesh_id), []).append(rows[chosen])

        w = self.wildlife
        if w is not None and w.n:
            near = np.where((np.abs(w.x - cx) < radius) & (np.abs(w.z - cz) < radius))[0]
            add(np.asarray(self.animal_index)[w.model[near]], w.x[near], w.y[near] + w.alt[near], w.z[near], w.yaw[near],
                w.pitch[near], w.roll[near], w.coat[near], w.marking[near], w.phase[near], w.gait[near],
                np.zeros(len(near)), np.full(len(near), _ANIMAL), w.vx[near], w.vz[near])
        if t is None:
            self.velocity = np.concatenate(velocity)
            self.kinds = np.concatenate(kinds)
            return {mesh_id: np.concatenate(rows) for mesh_id, rows in out.items()}
        if t.n:
            near = np.where(t.active & (np.abs(t.x - cx) < radius) & (np.abs(t.z - cz) < radius))[0]
            mesh_ids = np.asarray(self.mesh_index)[t.model[near]]
            lamps = t.brake_light + 2.0 * (t.lamps() > 0) + 4.0 * (t.lamps() < 0)
            add(mesh_ids, t.x[near], t.y[near], t.z[near], t.yaw[near], t.pitch[near], t.roll[near], t.paint[near],
                t.paint2[near], t.odo[near], None, lamps[near], t.klass[near], t.vx[near], t.vz[near])
            if self.trailer_index:
                index, x, y, z, yaw, pitch = t.trailers()
                keep = np.isin(index, near)
                index, x, y, z, yaw, pitch = index[keep], x[keep], y[keep], z[keep], yaw[keep], pitch[keep]
                mesh_ids = np.array([self.trailer_index[int(t.model[i])] for i in index], dtype=np.int64)
                add(mesh_ids, x, y, z, yaw, pitch, t.roll[index], t.paint[index], t.paint2[index], t.odo[index], None,
                    lamps[index], t.klass[index], t.vx[index], t.vz[index])
        p = t.parked
        if len(p):
            near = np.where((np.abs(p.x - cx) < radius) & (np.abs(p.z - cz) < radius))[0]
            zeros = np.zeros(len(near))
            # (Both signal lamps at once: its hazard lights.)
            add(np.asarray(self.mesh_index)[p.model[near]], p.x[near], p.y[near], p.z[near], p.yaw[near], zeros,
                p.roll[near], p.paint[near], p.paint2[near], zeros, None, 6.0 * t.hazard_lamps()[near],
                np.full(len(near), VEHICLE), zeros, zeros)
        if t.wn:
            near = np.where((np.abs(t.wx - cx) < radius) & (np.abs(t.wz - cz) < radius))[0]
            mesh_ids = np.asarray(self.mesh_index)[t.wmodel[near]]
            gait = t.wgait[near]
            cyclist = (t.wklass[near] == CYCLIST) & ~t.wboard[near]
            travelled = np.where(cyclist, t.wodo[near], t.wphase[near])
            zeros = np.zeros(len(near))
            add(mesh_ids, t.wx[near], t.wy[near], t.wz[near], t.wyaw[near], zeros, zeros, t.wtop[near], t.wbottom[near],
                travelled, gait, zeros, t.wklass[near], t.wvx[near], t.wvz[near], t.wdown[near])
        self.velocity = np.concatenate(velocity)
        self.kinds = np.concatenate(kinds)
        return {mesh_id: np.concatenate(rows) for mesh_id, rows in out.items()}


__all__ = ["ActorMesh", "ActorRenderer", "RANGE_FRAGMENT", "TrafficView", "VERTEX", "animal_mesh", "mesh_of", "pose_rows"]
