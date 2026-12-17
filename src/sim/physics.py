# physics.py
import math
import numpy as np
from scipy.ndimage import gaussian_filter
from .colors import TERRAIN_DEFAULT_COLOR
from .constants import AIR_DENSITY

# A wheel in a bank of snow beside the road (``roads/snow.py``, ``SnowRoad.bank_at``) grips as on
# loose snow, and the snow it ploughs through holds it back: by ``BANK_DRAG`` of the weight it
# carries for each metre of snow standing over where it rests, and by ``BANK_BODY_DRAG`` more for
# what stands over the car's floor as well (the body ploughs it too); at most ``BANK_DRAG_MAX``
# of that weight.  A bank half a metre high holds a wheel in it back by about 0.6 of its weight:
# with the two wheels of one side in it, a car slows by about 0.3 g and is pulled round into it.
BANK_GRIP = 0.30
BANK_DRAG = 1.4
BANK_BODY_DRAG = 1.0
BANK_DRAG_MAX = 1.5

# Maximum discrete input steps shared with ``controls``.
STEER_MAX = 128
ACCEL_MAX = 32
BRAKE_MAX = 32


# The physics runs 300 times a second on vectors of three numbers, where
# numpy's general routines spend nearly all their time on bookkeeping.  So the
# wheel and body updates are written out in plain floats.  They do the same
# arithmetic in the same order as the vector form, so a drive comes out the
# same to the last bit: keep the order of the terms when changing them.

def _cross3(a, b):
    """``np.cross`` of two 3-vectors."""
    ax, ay, az = a.tolist()
    bx, by, bz = b.tolist()
    return np.array([ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx])


def _norm3(v):
    """``np.linalg.norm`` of a vector."""
    return math.sqrt(v.dot(v))


class Quaternion:
    def __init__(self, w=1, x=0, y=0, z=0):
        self.arr = np.array([w, x, y, z], dtype=float)

    @property
    def w(self):
        return self.arr[0]

    @property
    def x(self):
        return self.arr[1]

    @property
    def y(self):
        return self.arr[2]

    @property
    def z(self):
        return self.arr[3]

    def multiply(self, other):
        a0, a1, a2, a3 = self.arr.tolist()
        b0, b1, b2, b3 = other.arr.tolist()
        w = a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3
        x = a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2
        y = a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1
        z = a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0
        return Quaternion(w, x, y, z)

    def conjugate(self):
        return Quaternion(self.w, -self.x, -self.y, -self.z)

    def rotate(self, v):
        return np.array(self.rotate3(*(v.tolist() if isinstance(v, np.ndarray) else v)))

    def rotate3(self, v0, v1, v2):
        """:meth:`rotate` for three plain numbers, as a tuple of three."""
        # q * (0, v) * conjugate(q), written out term by term.
        a0, a1, a2, a3 = self.arr.tolist()
        w = -a1 * v0 - a2 * v1 - a3 * v2
        x = a0 * v0 + a2 * v2 - a3 * v1
        y = a0 * v1 - a1 * v2 + a3 * v0
        z = a0 * v2 + a1 * v1 - a2 * v0
        c1, c2, c3 = -a1, -a2, -a3
        return (
            w * c1 + x * a0 + y * c3 - z * c2,
            w * c2 - x * c3 + y * a0 + z * c1,
            w * c3 + x * c2 - y * c1 + z * a0,
        )

    def from_axis_angle(self, axis, angle):
        s = math.sin(angle / 2)
        self.arr[0] = math.cos(angle / 2)
        self.arr[1:] = axis * s

    def normalize(self):
        mag = np.linalg.norm(self.arr)
        if mag > 0:
            self.arr /= mag


class RigidBody:
    def __init__(self, mass, inertia):
        self.mass = mass
        self.inertia = np.array(inertia, dtype=float)
        self.pos = np.zeros(3, dtype=float)
        self.rot = Quaternion()
        self.vel = np.zeros(3, dtype=float)
        self.angvel = np.zeros(3, dtype=float)
        self.force = np.zeros(3, dtype=float)
        self.torque = np.zeros(3, dtype=float)

    def apply_force(self, f, at_pos):
        self.force += f
        rel_pos = at_pos - self.pos
        torque = _cross3(rel_pos, f)
        self.torque += torque

    def update(self, dt):
        fx, fy, fz = self.force.tolist()
        tx, ty, tz = self.torque.tolist()
        vx, vy, vz = self.vel.tolist()
        px, py, pz = self.pos.tolist()
        ox, oy, oz = self.angvel.tolist()
        mass = self.mass
        vx += fx / mass * dt
        vy += fy / mass * dt
        vz += fz / mass * dt
        self.vel[:] = (vx, vy, vz)
        self.pos[:] = (px + vx * dt, py + vy * dt, pz + vz * dt)
        # Compute world-space inertia tensor
        w, x, y, z = self.rot.arr.tolist()
        R = np.array(
            [
                [1 - 2 * (y**2 + z**2), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x**2 + z**2), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x**2 + y**2)],
            ]
        )
        I_world = (R * self.inertia) @ R.T
        hx, hy, hz = (I_world @ self.angvel).tolist()
        ax, ay, az = np.linalg.solve(
            I_world,
            np.array([tx - (oy * hz - oz * hy), ty - (oz * hx - ox * hz), tz - (ox * hy - oy * hx)]),
        ).tolist()
        ox += ax * dt
        oy += ay * dt
        oz += az * dt
        self.angvel[:] = (ox, oy, oz)
        angvel_mag = math.sqrt(ox * ox + oy * oy + oz * oz)
        if angvel_mag > 0:
            half = angvel_mag * dt / 2
            sn = math.sin(half)
            dq = Quaternion(math.cos(half), ox / angvel_mag * sn, oy / angvel_mag * sn, oz / angvel_mag * sn)
            self.rot = dq.multiply(self.rot)
            self.rot.normalize()
        self.force[:] = 0
        self.torque[:] = 0


class Wheel:
    def __init__(
        self,
        rel_pos,
        radius,
        suspension_travel,
        spring_k,
        damper_k,
        is_front,
        is_driven,
        width,
    ):
        self.rel_pos = rel_pos
        self.radius = radius
        self.suspension_travel = suspension_travel
        self.spring_k = spring_k
        self.damper_k = damper_k
        self.is_front = is_front
        self.is_driven = is_driven
        self.width = width
        self.steer_angle = 0
        self.ang_vel = 0
        self.target_steer = 0
        self.slip_ratio = 0.0
        self.is_grounded = True
        # Amount of suspension compression used in physics calculations
        # (0 = fully extended, suspension_travel = fully compressed)
        self.compression = 0.0
        # Flag indicating the suspension has reached its travel limit and
        # the wheel is "bottomed out" against the chassis
        self.bottomed = False


class PowerTrain:
    def __init__(self, torque_curve, gear_ratios, final_drive, stall_rpm=None, reverse_ratio=None):
        """Simple powertrain using engine torque curves and gearing.

        ``reverse_ratio`` is the gearbox's one reverse gear (left out: taken
        to be about its first gear's, as it is in most gearboxes).
        ``reverse`` says whether it is the gear engaged.
        """
        # torque_curve keys come in as strings from JSON, convert and sort
        self.curve = sorted((float(rpm), torque) for rpm, torque in torque_curve.items())
        self.gear_ratios = gear_ratios
        self.final_drive = final_drive
        self.is_cvt = len(gear_ratios) == 2
        self.reverse_ratio = float(reverse_ratio) if reverse_ratio else 0.9 * max(gear_ratios or [1.0])
        self.reverse = False
        self.current_gear = 1
        self.current_ratio = gear_ratios[0] if gear_ratios else 1.0
        self.rpm = 0.0
        # For CVTs target the rpm that provides peak power rather than torque
        self.cvt_power_rpm = max(self.curve, key=lambda x: x[0] * x[1])[0]
        self.idle_rpm = self.curve[0][0]
        self.max_rpm = self.curve[-1][0]
        # stall speed assumption for automatic transmissions
        default_stall = min(2200, max(1500, self.max_rpm * 0.3))
        self.stall_rpm = stall_rpm if stall_rpm is not None else default_stall

    def _torque_at_rpm(self, rpm):
        if rpm <= self.curve[0][0]:
            return self.curve[0][1]
        if rpm >= self.curve[-1][0]:
            return self.curve[-1][1]
        for (r0, t0), (r1, t1) in zip(self.curve[:-1], self.curve[1:]):
            if r0 <= rpm <= r1:
                ratio = (rpm - r0) / (r1 - r0)
                return t0 + ratio * (t1 - t0)
        return self.curve[-1][1]

    def compute_wheel_torque(self, wheel_speed, throttle):
        """Return wheel torque and update current gear and rpm."""
        # wheel_speed is rad/s of the wheels (estimated from vehicle speed)
        if self.reverse:
            # One gear, and no other to change up to: the engine runs up to its
            # limiter and the car goes no faster.  The torque is returned as a
            # size; the car applies it backwards.
            ratio = self.current_ratio = self.reverse_ratio
            self.current_gear = -1
            rpm_est = wheel_speed * ratio * self.final_drive * 60 / (2 * math.pi)
            if throttle > 0 and wheel_speed < 5.0 and self.stall_rpm:
                rpm_est = max(rpm_est, self.stall_rpm)          # the converter lets it rev from rest
            limited = rpm_est >= self.max_rpm
            self.rpm = max(self.idle_rpm, min(rpm_est, self.max_rpm))
            return 0.0 if limited else self._torque_at_rpm(self.rpm) * ratio * self.final_drive
        if self.current_gear < 1:
            self.current_gear = 1
        if self.is_cvt:
            max_ratio = max(self.gear_ratios)
            min_ratio = min(self.gear_ratios)
            if wheel_speed > 0:
                desired = (
                    self.cvt_power_rpm * 2 * math.pi / 60
                ) / (wheel_speed * self.final_drive)
            else:
                desired = max_ratio
            ratio = max(min(desired, max_ratio), min_ratio)
            self.current_ratio = ratio
            mid = (max_ratio + min_ratio) / 2
            self.current_gear = 1 if ratio >= mid else 2
        else:
            current_ratio = self.gear_ratios[self.current_gear - 1]
            wheel_rpm = wheel_speed * 60 / (2 * math.pi)
            rpm_est = wheel_rpm * current_ratio * self.final_drive
            # simple stall behaviour: allow engine to rev even at low wheel speed
            if throttle > 0 and wheel_speed < 5.0 and self.stall_rpm:
                rpm_est = max(rpm_est, self.stall_rpm)

            shift_up = self.max_rpm * 0.9
            shift_down = self.max_rpm * 0.4

            if rpm_est > shift_up and self.current_gear < len(self.gear_ratios):
                self.current_gear += 1
                current_ratio = self.gear_ratios[self.current_gear - 1]
                rpm_est = wheel_rpm * current_ratio * self.final_drive
            elif rpm_est < shift_down and self.current_gear > 1:
                self.current_gear -= 1
                current_ratio = self.gear_ratios[self.current_gear - 1]
                rpm_est = wheel_rpm * current_ratio * self.final_drive

            ratio = current_ratio
            self.current_ratio = ratio
            rpm_est = max(self.idle_rpm, min(rpm_est, self.max_rpm))
            self.rpm = rpm_est
            engine_torque = self._torque_at_rpm(self.rpm)
            return engine_torque * ratio * self.final_drive


        rpm_est = wheel_speed * ratio * self.final_drive * 60 / (2 * math.pi)
        rpm_est = max(self.idle_rpm, min(rpm_est, self.max_rpm))
        self.rpm = rpm_est
        engine_torque = self._torque_at_rpm(self.rpm)
        return engine_torque * ratio * self.final_drive


class Terrain:
    def __init__(
        self,
        width: float = 400.0,
        height: float = 1200.0,
        # Use a coarse default resolution so rectangular maps match the
        # original ~50×50 square mesh in complexity
        res: int = 30,
        height_scale: float = 100.0,
        sigma: float = 5.0,
        terrain_type: str = "grass",
        color=None,
        friction: float = 1.0,
        rng=None,
    ):
        self.width = width
        self.height = height
        # Maintain roughly square cells regardless of aspect ratio
        self.res_x = res
        self.res_z = int(round((height / width) * (res - 1))) + 1
        # Preserve legacy attribute for callers assuming square terrain
        self.res = self.res_x
        self.cell_size_x = width / (self.res_x - 1)
        self.cell_size_z = height / (self.res_z - 1)
        # With ``rng`` the terrain is the same every time for the same seed.
        draw = rng.uniform if rng is not None else np.random.uniform
        noise = draw(-height_scale, height_scale, (self.res_x, self.res_z))
        # Use equal smoothing in both axes (meters)
        self.heights = gaussian_filter(noise, sigma=[sigma, sigma])
        self.terrain_type = terrain_type
        self.color = color or list(TERRAIN_DEFAULT_COLOR)
        self.base_friction = friction
        self.surface_friction = np.full((self.res_x, self.res_z), friction, dtype=float)
        # Separate map for road friction so terrain choice does not affect roads
        self.road_friction = np.zeros((self.res_x, self.res_z), dtype=float)
        # Optional road surface geometry used for collision queries
        self.road_surface = None
        # Design elevations of the road the heightmap was graded for
        self.road_design = None

    def _height_from_grid(self, x, z):
        x, z = float(x), float(z)
        if x < 0 or x > self.width or z < 0 or z > self.height:
            return float("-inf")
        cell_x, cell_z = self.cell_size_x, self.cell_size_z
        ix, iz = int(x / cell_x), int(z / cell_z)
        if ix > self.res_x - 2:
            ix = self.res_x - 2
        if iz > self.res_z - 2:
            iz = self.res_z - 2
        fx = (x - ix * cell_x) / cell_x
        fz = (z - iz * cell_z) / cell_z
        at = self.heights.item
        h0 = at(ix, iz) * (1 - fx) + at(ix + 1, iz) * fx
        h1 = at(ix, iz + 1) * (1 - fx) + at(ix + 1, iz + 1) * fx
        return h0 * (1 - fz) + h1 * fz

    def get_height(self, x, z, include_roads: bool = True, include_features: bool = True, y=None):
        """Ground height.  ``include_features`` adds potholes and bumps.

        Where one road passes over another there are two surfaces at the same
        spot; ``y`` (the height of whatever is asking) picks the one it is on.
        Without it the lower one is returned.
        """
        base = self._height_from_grid(x, z)
        if not include_roads:
            return base
        road_surface = getattr(self, "road_surface", None)
        if road_surface is not None:
            road_h = road_surface.height_at(x, z, include_features, y=y)
            if road_h is not None:
                return self._beside_road(road_surface, x, z, y, float(road_h), base)
        return base

    VERGE_OVER = 0.03       # m the ground may stand over a road's verge before it counts

    def _beside_road(self, road_surface, x, z, y, road_h, base):
        """The height beside a road: its graded verge, or the ground where that stands higher.

        A road answers for a strip well beyond its pavement.  A hillside or the plot of a house
        within that strip is drawn at the ground's own height, and is as solid as it looks.
        """
        over = base - road_h - self.VERGE_OVER
        if over <= 0.0:
            return road_h
        open_ground = getattr(road_surface, "open_ground", None)
        if open_ground is None or not open_ground(x, z, y):
            return road_h
        return road_h + over

    # How deep the snow of a bank beside a road stands over where a tyre was last asked about to
    # rest (see ``get_contact_height``): 0 out of any.
    snow_bank = 0.0

    def get_contact_height(self, x, z, vx, vz, radius, y=None):
        """Height a tyre of ``radius`` rolling along ``(vx, vz)`` rests at; and sets ``snow_bank``.

        In a bank of snow it rides partway up the bank, over the ground the bank lies on.
        """
        road_surface = getattr(self, "road_surface", None)
        self.snow_bank = 0.0
        if road_surface is not None:
            road_h = road_surface.contact_height(x, z, vx, vz, radius, y=y)
            if road_h is not None:
                snow, hold = getattr(road_surface, "last_bank", (0.0, 0.0))   # (before asking again)
                h = self._beside_road(road_surface, x, z, y, float(road_h), self._height_from_grid(x, z))
                if snow > 0.0:
                    self.snow_bank = snow - hold
                    h += hold
                return h
        return self._height_from_grid(x, z)

    NORMAL_REUSE = 0.04     # m: a slope measured over 0.2 m is reused this close by

    def get_normal(self, x, z, y=None):
        return np.array(self.normal_at(x, z, y))

    def normal_at(self, x, z, y=None):
        """:meth:`get_normal` as a tuple of three numbers."""
        dx = 0.1
        if x < dx or x > self.width - dx or z < dx or z > self.height - dx:
            return 0.0, 1.0, 0.0
        # A wheel moves a few centimetres between steps, and the slope is measured over 20: the
        # one just measured near here (at the same level) serves again.  Four lookups saved of five.
        recent = self.__dict__.setdefault("_normals", [])
        reuse = self.NORMAL_REUSE
        for px, pz, py, n in recent:
            if abs(px - x) < reuse and abs(pz - z) < reuse and \
                    (y is None) == (py is None) and (y is None or abs(py - y) < 0.3):
                return n
        n = self._measure_normal(x, z, y, dx)
        recent.insert(0, (x, z, y, n))
        del recent[8:]
        return n

    def _measure_normal(self, x, z, y, dx):
        # The slope of the road itself: a pothole changes how far a wheel
        # drops, not which way the road pushes back.
        dyx = self.get_height(x + dx, z, True, False, y) - self.get_height(x - dx, z, True, False, y)
        dyz = self.get_height(x, z + dx, True, False, y) - self.get_height(x, z - dx, True, False, y)
        nx, nz = -dyx / (2 * dx), -dyz / (2 * dx)
        norm = math.sqrt(nx * nx + 1.0 + nz * nz)
        if norm == 0 or not math.isfinite(norm):
            return 0.0, 1.0, 0.0
        return nx / norm, 1.0 / norm, nz / norm

    def get_friction(self, x, z):
        if x < 0 or x > self.width or z < 0 or z > self.height:
            return self.base_friction
        ix = min(max(int(x / self.cell_size_x), 0), self.res_x - 1)
        iz = min(max(int(z / self.cell_size_z), 0), self.res_z - 1)
        road_mu = self.road_friction.item(ix, iz)
        if road_mu > 0:
            return float(road_mu)
        return float(self.surface_friction.item(ix, iz))


class Car:
    def __init__(self, terrain, car_data=None):
        self.terrain = terrain
        # Slopes kept from before (while the world was being built) are not this ground's.
        if isinstance(getattr(terrain, "__dict__", None), dict):
            terrain.__dict__.pop("_normals", None)
        # Load parameters from car_data
        mass = car_data["mass_kg"]
        inertia = np.array(car_data["inertia_diagonal"], dtype=float)
        wheelbase = car_data["wheelbase_m"]
        track = car_data["track_m"]
        tire = car_data["tire"]
        tire_width = tire["width_mm"] / 1000.0
        sidewall = tire_width * (tire["aspect_ratio_pct"] / 100.0)
        rim_radius = tire["rim_diameter_in"] * 0.0254 / 2
        radius_calc = rim_radius + sidewall
        if "wheel_radius_m" in car_data:
            radius_raw = car_data["wheel_radius_m"]
            if abs(radius_raw - radius_calc) / radius_calc > 0.02:
                print(
                    f"Warning: wheel radius mismatch for {car_data['model']}, using tire-derived value"
                )
                radius = radius_calc
            else:
                radius = radius_raw
        else:
            radius = radius_calc
        self.cg_height_m = car_data.get("cg_height_m", radius)
        # What the body looks like (see carmodel.py); none of it changes the physics.
        self.category = car_data.get("category", "")
        self.model_name = car_data.get("model", "")
        self.body_style = car_data.get("body_style")
        self.paint = car_data.get("paint")
        suspension_travel = car_data.get("suspension_travel_m", 0.25)
        brake_info = car_data.get("brakes", {"base_torque_nm": 8000, "front_bias_pct": 65})
        self.brake_base_torque = brake_info.get("base_torque_nm", 8000)
        self.brake_bias = brake_info.get("front_bias_pct", 65)
        self.ground_clearance = car_data.get("ground_clearance_m", 0.15)
        engine_data = car_data.get("engine", {})
        torque_curve = engine_data.get("torque_curve", {})
        gear_ratios = engine_data.get("gear_ratios", [1.0])
        final_drive = engine_data.get("final_drive", 1.0)
        stall_rpm = engine_data.get("stall_rpm")
        self.powertrain = PowerTrain(torque_curve, gear_ratios, final_drive, stall_rpm,
                                     engine_data.get("reverse_ratio"))
        self.drive_efficiency = engine_data.get("drivetrain_efficiency", 0.05)
        trans = car_data.get("transmission", {})
        self.trans_type = trans.get("type", "auto")
        self.lockup_speed = trans.get("lockup_speed_mps", 5.0)
        self.engine_rpm = 0.0
        self.current_gear = 1
        spring_k_front = car_data["spring_k_N_per_m"]["front"]
        spring_k_rear = car_data["spring_k_N_per_m"]["rear"]
        damper_k_front = car_data["damper_k_Ns_per_m"]["front"]
        damper_k_rear = car_data["damper_k_Ns_per_m"]["rear"]
        drag_coeff = car_data["drag_coeff"]
        self.frontal_area = car_data.get("frontal_area_m2", 2.2)
        rr_data = car_data.get("rolling_resistance", 0.015)
        if isinstance(rr_data, dict):
            self.c_rr0 = rr_data.get("c_rr0", 0.015)
            self.rr_k_v = rr_data.get("k_v", 0.0002)
        else:
            self.c_rr0 = rr_data
            self.rr_k_v = 0.0002
        dimensions = car_data["dimensions_m"]
        weight_distribution = car_data["weight_distribution_pct"]
        drive_type = car_data["drive_type"]

        # Optional steering response tuning. ``strength`` blends between
        # linear (0) and cubic (1) response while ``gain`` scales the result.
        steer_curve = car_data.get("steering_curve", {})
        self.steer_curve_gain = steer_curve.get("gain", 1.0)
        self.steer_curve_strength = steer_curve.get("strength", 0.5)
        # Maximum steering angle at very low speed and scaling factor for
        # speed-sensitive limiting (speed at which the limit halves).
        self.max_steer_angle = math.radians(car_data.get("steer_angle_deg", 30))
        self.speed_steer_scale = car_data.get("steering_speed_scale", 10.0)
        # Steering filter rate (s⁻¹).  τ = 1/rate.  Default 20 → τ=50 ms.
        # Real EPS systems: 25–50 s⁻¹ (τ≈20–40 ms).
        self.steering_rate = car_data.get("steering_rate", 20.0)
        self.wheelbase_m = wheelbase

        # Tire stiffness controls how quickly forces saturate with slip and slip angle.
        tire_stiffness = car_data.get("tire_stiffness", {})
        self.long_stiffness = tire_stiffness.get("longitudinal", 10.0)
        self.lat_stiffness = tire_stiffness.get("lateral", 5.0)
        self.front_lat_scale = car_data.get("front_lat_scale", 1.1)

        self.body = RigidBody(mass, inertia)
        # quick sanity check for inertia vs box estimate
        l, w, h = dimensions["length"], dimensions["width"], dimensions["height"]
        box = np.array([
            mass * (h**2 + l**2) / 12,
            mass * (w**2 + l**2) / 12,
            mass * (w**2 + h**2) / 12,
        ])
        diff = np.abs(inertia - box) / box
        if np.any(diff > 0.35):
            print(f"Warning: inertia for {car_data['model']} differs by >35%")
        self.dimensions = dimensions
        self.weight_distribution = weight_distribution
        self.drag_coeff = drag_coeff
        self.driveline_drag = car_data.get("driveline_drag_nm_s", 0.2)
        self.bearing_drag = car_data.get("bearing_drag_nm_s", 0.07)
        self.brake_pad_drag = car_data.get("brake_pad_drag_nm", 2.5)
        self.tire_width = tire_width
        self.is_upside_down = False
        self.slip_events: list[dict] = []
        self.wind_velocity = np.zeros(3, dtype=float)
        self.show_wind_vectors = False

        # Calculate body_offset so the body's geometric centre aligns with the CG
        half_length = dimensions["length"] / 2
        half_width = dimensions["width"] / 2
        half_height = dimensions["height"] / 2
        self.body_offset = half_height - self.cg_height_m + self.ground_clearance

        # Collision points aligned with the rendered box. Include edge
        # midpoints and center on the roof, floor, and sides so the car does
        # not clip into the ground when rolling onto its side or roof.
        top_y = half_height + self.body_offset
        bottom_y = -half_height + self.body_offset
        mid_y = self.body_offset
        self.collision_points = [
            # top corners
            np.array([ half_width,  top_y,  half_length]),
            np.array([-half_width, top_y,  half_length]),
            np.array([ half_width,  top_y, -half_length]),
            np.array([-half_width, top_y, -half_length]),
            # top edge midpoints and center
            np.array([0.0,      top_y,  half_length]),
            np.array([0.0,      top_y, -half_length]),
            np.array([ half_width, top_y, 0.0]),
            np.array([-half_width, top_y, 0.0]),
            np.array([0.0,      top_y, 0.0]),
            # bottom corners
            np.array([ half_width,  bottom_y,  half_length]),
            np.array([-half_width, bottom_y,  half_length]),
            np.array([ half_width,  bottom_y, -half_length]),
            np.array([-half_width, bottom_y, -half_length]),
            # bottom edge midpoints and center
            np.array([0.0,      bottom_y,  half_length]),
            np.array([0.0,      bottom_y, -half_length]),
            np.array([ half_width, bottom_y, 0.0]),
            np.array([-half_width, bottom_y, 0.0]),
            np.array([0.0,      bottom_y, 0.0]),
            # side centers and edge midpoints
            np.array([ half_width, mid_y,  half_length]),
            np.array([ half_width, mid_y, -half_length]),
            np.array([-half_width, mid_y,  half_length]),
            np.array([-half_width, mid_y, -half_length]),
            np.array([ half_width, mid_y, 0.0]),
            np.array([-half_width, mid_y, 0.0]),
        ]

        # Wheel positions with static compression relative to the CG
        wheel_y = -(self.cg_height_m - radius)
        g = 9.81
        front_load = mass * g * weight_distribution["front"] / 100 / 2
        rear_load = mass * g * weight_distribution["rear"] / 100 / 2
        front_comp = front_load / spring_k_front
        rear_comp = rear_load / spring_k_rear
        self.wheels = []
        self._build_wheels(
            wheel_y,
            track,
            wheelbase,
            radius,
            suspension_travel,
            spring_k_front,
            spring_k_rear,
            damper_k_front,
            damper_k_rear,
            drive_type,
            tire_width,
            weight_distribution,
            front_comp,
            rear_comp,
        )
        self.steer = 0
        self.accel = 0
        self.brake = 0
        self.drive_torque_per_wheel = 0.0
        engine_brake = engine_data.get("engine_brake", {})
        self.engine_brake_curve = sorted((float(rpm), torque) for rpm, torque in engine_brake.items())

    def apply_inputs(self, steer_steps, accel_steps, brake_steps):
        """Apply discrete control steps to the car.

        ``steer_steps`` is in ``[-128,128]`` and ``accel_steps``/``brake_steps``
        are in ``[0,32]``.  They are normalised here so the rest of the physics
        code continues to operate on ``[-1,1]`` / ``[0,1]`` ranges.
        """

        raw = steer_steps / STEER_MAX
        self.steer = self._steering_curve(raw)
        self.accel = accel_steps / ACCEL_MAX
        self.brake = brake_steps / BRAKE_MAX

    def set_wind(self, wind_vec):
        """Set the ambient wind velocity affecting the car's aerodynamics."""

        if wind_vec is None:
            self.wind_velocity[:] = 0.0
        else:
            self.wind_velocity[:] = wind_vec

    def _steering_curve(self, x):
        """Map raw steering input ``x`` in ``[-1,1]`` through a shallow S curve.

        ``steer_curve_strength`` blends between linear and cubic response while
        ``steer_curve_gain`` scales the result.  The output is clamped back to
        ``[-1, 1]``.
        """

        f = self.steer_curve_strength
        curved = (1 - f) * x + f * x**3
        curved *= self.steer_curve_gain
        return max(-1.0, min(1.0, curved))

    def _update_powertrain(self):
        driven = [w for w in self.wheels if w.is_driven]
        if not driven:
            self.drive_torque_per_wheel = 0.0
            self.engine_rpm = self.powertrain.idle_rpm
            self.current_gear = 0
            return

        # estimate wheel speed from vehicle linear speed for more stable shifting
        speed = _norm3(self.body.vel)
        wheel_speed = speed / driven[0].radius
        base_torque = self.powertrain.compute_wheel_torque(wheel_speed, self.accel)
        self.engine_rpm = self.powertrain.rpm
        self.current_gear = self.powertrain.current_gear
        if self.accel <= 0:
            engine_brake = self._engine_brake_torque(self.engine_rpm)
            if self.trans_type == "auto":
                factor = 0.3 if speed < self.lockup_speed else 1.0
            else:
                factor = 1.0 if (self.brake > 0 or self.accel > 0) else 0.0
            ratio = self.powertrain.current_ratio
            total_torque = (
                -engine_brake
                * ratio
                * self.powertrain.final_drive
                * self.drive_efficiency
                * factor
            )
        else:
            total_torque = base_torque * self.accel
        if self.powertrain.reverse:
            total_torque = -total_torque            # the same engine, turning the wheels the other way
        self.drive_torque_per_wheel = total_torque / len(driven)

    @property
    def in_reverse(self) -> bool:
        return bool(self.powertrain.reverse)

    def select_reverse(self, reverse: bool) -> bool:
        """Move the lever between drive and reverse; True if that is now the gear.

        A gearbox only takes the other direction at a standstill: while the
        car is rolling the lever is locked out and nothing changes.
        """
        reverse = bool(reverse)
        if reverse == self.powertrain.reverse:
            return True
        forward = self.body.rot.rotate(np.array([0.0, 0.0, 1.0]))
        if abs(float(np.dot(self.body.vel, forward))) > 0.5:
            return False
        self.powertrain.reverse = reverse
        if not reverse:
            self.powertrain.current_gear = 1
        return True

    def _build_wheels(
        self,
        wheel_y,
        track,
        wheelbase,
        radius,
        suspension_travel,
        spring_k_front,
        spring_k_rear,
        damper_k_front,
        damper_k_rear,
        drive_type,
        tire_width,
        weight_distribution,
        front_comp,
        rear_comp,
    ):
        front_pct = weight_distribution["front"] / 100
        rear_pct = weight_distribution["rear"] / 100
        front_z = wheelbase * rear_pct
        rear_z = -wheelbase * front_pct
        positions = [
            (-track / 2, wheel_y - front_comp, front_z),
            (track / 2, wheel_y - front_comp, front_z),
            (-track / 2, wheel_y - rear_comp, rear_z),
            (track / 2, wheel_y - rear_comp, rear_z),
        ]
        springs = [spring_k_front, spring_k_front, spring_k_rear, spring_k_rear]
        dampers = [damper_k_front, damper_k_front, damper_k_rear, damper_k_rear]
        fronts = [True, True, False, False]
        drivens = [
            drive_type in ["FWD", "AWD"],
            drive_type in ["FWD", "AWD"],
            drive_type in ["RWD", "AWD"],
            drive_type in ["RWD", "AWD"],
        ]
        comps = [front_comp, front_comp, rear_comp, rear_comp]
        for pos, sk, dk, f, d, comp in zip(positions, springs, dampers, fronts, drivens, comps):
            w = Wheel(
                np.array(pos, dtype=float),
                radius,
                suspension_travel,
                sk,
                dk,
                f,
                d,
                tire_width,
            )
            w.compression = comp
            self.wheels.append(w)

    def _apply_gravity_drag(self):
        # All of it acts at the centre of gravity, so none of it turns the car.
        body = self.body
        mass = body.mass
        vx, vy, vz = body.vel.tolist()
        wx, wy, wz = self.wind_velocity.tolist()
        fx, fy, fz = body.force.tolist()
        fy += -9.81 * mass
        rx, ry, rz = vx - wx, vy - wy, vz - wz
        rel_speed = math.sqrt(rx * rx + ry * ry + rz * rz)
        if rel_speed > 1e-6:
            drag_mag = 0.5 * AIR_DENSITY * self.drag_coeff * self.frontal_area * rel_speed**2
            fx += -drag_mag * (rx / rel_speed)
            fy += -drag_mag * (ry / rel_speed)
            fz += -drag_mag * (rz / rel_speed)

        ground_speed = math.sqrt(vx * vx + vy * vy + vz * vz)
        if ground_speed > 1e-6:
            rr_mag = mass * 9.81 * (self.c_rr0 + self.rr_k_v * ground_speed)
            fx += -rr_mag * (vx / ground_speed)
            fy += -rr_mag * (vy / ground_speed)
            fz += -rr_mag * (vz / ground_speed)
        body.force[:] = (fx, fy, fz)

    def _surface_mark_color(self, friction):
        base = np.array(getattr(self.terrain, "color", [0.12, 0.1, 0.08])[:3], dtype=float)
        if friction >= 0.93:
            return [0.05, 0.05, 0.05]
        if friction >= 0.8:
            return [0.08, 0.07, 0.06]
        dark = np.clip(base * 0.45, 0.02, 0.4)
        return dark.tolist()

    def _update_wheel(self, index, wheel, dt, g_front, g_rear, load):
        """One wheel's part in the step; adds its force and torque to ``load``.

        ``load`` is ``[fx, fy, fz, tx, ty, tz]``; ``g_front`` and ``g_rear``
        are the weight a front and a rear wheel carries at rest (negative, down).
        """
        body = self.body
        bx, by, bz = body.pos.tolist()
        ox, oy, oz = body.rot.rotate3(*wheel.rel_pos.tolist())
        px, py, pz = bx + ox, by + oy, bz + oz
        terrain = self.terrain
        if px < 0 or px > terrain.width or pz < 0 or pz > terrain.height:
            wheel.is_grounded = False
            wheel.compression = 0.0
            return 0
        vx, vy, vz = body.vel.tolist()
        ground_h = terrain.get_contact_height(px, pz, vx, vz, wheel.radius, py)
        snow = terrain.snow_bank
        raw_comp = ground_h + wheel.radius - py
        wheel.is_grounded = raw_comp > 0 and not self.is_upside_down
        compression = (
            min(max(0.0, raw_comp), wheel.suspension_travel)
            if wheel.is_grounded
            else 0.0
        )
        wheel.bottomed = wheel.is_grounded and raw_comp > wheel.suspension_travel
        wheel.compression = compression
        if not wheel.is_grounded:
            wheel.bottomed = False
            return 0
        # The contact from the centre of gravity, and its speed over the ground.
        rx, ry, rz = px - bx, py - by, pz - bz
        wx, wy, wz = body.angvel.tolist()
        cvx = vx + (wy * rz - wz * ry)
        cvy = vy + (wz * rx - wx * rz)
        cvz = vz + (wx * ry - wy * rx)
        bump = 0.0
        if wheel.bottomed:
            bump = wheel.spring_k * 50 * (raw_comp - wheel.suspension_travel)
        elif compression > wheel.suspension_travel * 0.9:
            bump = wheel.spring_k * 10 * (compression - wheel.suspension_travel * 0.9)
        spring_f = wheel.spring_k * compression + bump
        damper_f = -wheel.damper_k * cvy
        normal_f = max(0, spring_f + damper_f)
        if normal_f == 0:
            return 1
        nx, ny, nz = terrain.normal_at(px, pz, py)
        fx, fy, fz = nx * normal_f, ny * normal_f, nz * normal_f
        load[0] += fx
        load[1] += fy
        load[2] += fz
        load[3] += ry * fz - rz * fy
        load[4] += rz * fx - rx * fz
        load[5] += rx * fy - ry * fx
        along = cvx * nx + cvy * ny + cvz * nz
        cvx, cvy, cvz = cvx - nx * along, cvy - ny * along, cvz - nz * along
        if wheel.is_front:
            speed = math.sqrt(vx * vx + vy * vy + vz * vz)
            steer_limit = self.max_steer_angle / (1 + speed / self.speed_steer_scale)
            target = -self.steer * steer_limit
            wheel.target_steer = min(max(target, -steer_limit), steer_limit)
            wheel.steer_angle += (wheel.target_steer - wheel.steer_angle) * self.steering_rate * dt
        else:
            wheel.steer_angle = 0
        # The way the wheel points, and to its right, along the ground.
        hx, hy, hz = body.rot.rotate3(math.sin(wheel.steer_angle), 0.0, math.cos(wheel.steer_angle))
        along = hx * nx + hy * ny + hz * nz
        hx, hy, hz = hx - nx * along, hy - ny * along, hz - nz * along
        size = math.sqrt(hx * hx + hy * hy + hz * hz) or 1
        hx, hy, hz = hx / size, hy / size, hz / size
        sx, sy, sz = ny * hz - nz * hy, nz * hx - nx * hz, nx * hy - ny * hx
        size = math.sqrt(sx * sx + sy * sy + sz * sz) or 1
        sx, sy, sz = sx / size, sy / size, sz / size
        long_v = cvx * hx + cvy * hy + cvz * hz
        lat_v = cvx * sx + cvy * sy + cvz * sz
        alpha = math.atan2(lat_v, abs(long_v) + 0.1)
        slip = (wheel.ang_vel * wheel.radius - long_v) / (abs(long_v) + 0.1)
        # Braked wheels lock for good once the car has all but stopped.  A
        # firm brake locks them from a walking pace; a light one lets the car
        # roll on down to a crawl, so a gentle stop ends gently.
        lock_speed = 0.03 + 0.27 * min(1.0, self.brake / 0.25) if self.brake > 0 else 0.0
        is_static = self.brake > 0 and abs(long_v) < lock_speed and abs(wheel.ang_vel) < 0.1
        base_mu = terrain.get_friction(px, pz)
        if snow > 0.0:
            base_mu = min(base_mu, BANK_GRIP)
        mu = (1.4 if is_static else 1.2) * base_mu
        width_factor = wheel.width / 0.2
        max_fric = mu * normal_f * width_factor
        # How stiff a tyre is at small slip is its own (its carcass and tread), not the road's: the
        # road sets only how much force it can give before it slides.  So the slope at small slip is
        # the same on any ground, and the force runs out sooner where there is less grip (on ice,
        # almost at once).  On dry asphalt (grip 1) this is the tyre as it always was.
        soft = 1.0 / max(base_mu, 0.05)
        long_f = max_fric * math.tanh(self.long_stiffness * slip * soft)
        lat_stiff = self.lat_stiffness * (self.front_lat_scale if wheel.is_front else 1.0)
        lat_f = -max_fric * math.tanh(lat_stiff * alpha * soft)
        if is_static:
            # Held by the brake: the tyre carries its share of the car's weight down the slope.
            weight = g_front if wheel.is_front else g_rear
            along = 0.0 * nx + weight * ny + 0.0 * nz
            long_f += -((0.0 - along * nx) * hx + (weight - along * ny) * hy + (0.0 - along * nz) * hz)
        total_f = math.hypot(long_f, lat_f)
        if total_f > max_fric > 0:
            scale = max_fric / total_f
            long_f *= scale
            lat_f *= scale
        grip_scale = 1.0 / max(0.55, base_mu + 1e-3)
        ref_angle = math.radians(14.0) * max(0.75, base_mu)
        long_ratio = abs(slip) * grip_scale
        lat_ratio = abs(alpha) / max(ref_angle, 1e-3)
        slip_index = max(long_ratio, lat_ratio)
        if slip_index < 0.03:
            slip_index = 0.0
        low_speed_cutoff = 0.08 if self.brake <= 0 else 0.35
        if abs(long_v) < low_speed_cutoff:
            wheel.slip_ratio = 0.0
        else:
            wheel.slip_ratio = min(slip_index, 1.0)
        slip_strength = wheel.slip_ratio
        fx, fy, fz = hx * long_f + sx * lat_f, hy * long_f + sy * lat_f, hz * long_f + sz * lat_f
        if snow > 0.0:
            # Ploughing through a bank of snow: held back against the way the wheel moves over
            # the ground, the more the deeper the snow over it (and over the floor of the car).
            ground_v = math.sqrt(cvx * cvx + cvy * cvy + cvz * cvz)
            if ground_v > 1e-3:
                share = min(BANK_DRAG * snow + BANK_BODY_DRAG * max(snow - self.ground_clearance, 0.0),
                            BANK_DRAG_MAX)
                weight = -(g_front if wheel.is_front else g_rear)
                held = share * weight * min(1.0, ground_v / 0.5) / ground_v
                fx -= cvx * held
                fy -= cvy * held
                fz -= cvz * held
        load[0] += fx
        load[1] += fy
        load[2] += fz
        load[3] += ry * fz - rz * fy
        load[4] += rz * fx - rx * fz
        load[5] += rx * fy - ry * fx
        drive_t = (
            self.drive_torque_per_wheel
            if wheel.is_driven and wheel.is_grounded
            else 0
        )
        brake_sign = 0
        if self.brake > 0 and wheel.is_grounded:
            if abs(wheel.ang_vel) > 0.1:
                brake_sign = math.copysign(1, wheel.ang_vel)
            elif abs(long_v) > 0.01:
                brake_sign = math.copysign(1, long_v)
        front_bias = self.brake_bias / 100
        base = self.brake_base_torque * (front_bias if wheel.is_front else (1 - front_bias))
        brake_t = -self.brake * base * brake_sign if brake_sign else 0
        friction_t = 0 if is_static else -long_f * wheel.radius
        if self.brake > 0 and abs(long_v) < lock_speed and wheel.is_grounded:
            wheel.ang_vel = 0
        else:
            extra_t = 0.0
            if wheel.is_driven:
                extra_t -= self.driveline_drag * wheel.ang_vel
            extra_t -= self.bearing_drag * wheel.ang_vel
            pad_sign = 0.0
            if abs(wheel.ang_vel) > 0.1:
                pad_sign = math.copysign(1, wheel.ang_vel)
            elif abs(long_v) > 0.01:
                pad_sign = math.copysign(1, long_v)
            pad_t = -self.brake_pad_drag * pad_sign
            ang_acc = (drive_t + brake_t + friction_t + extra_t + pad_t) / 10
            wheel.ang_vel += ang_acc * dt
        event_kind = None
        slip_velocity = math.hypot(long_v, lat_v)
        slip_trigger = 0.42
        speed_trigger = 0.35
        if base_mu < 0.75:
            grip_modifier = max(0.6, base_mu / 0.75)
            slip_trigger *= grip_modifier
            speed_trigger *= grip_modifier
        if slip_strength > slip_trigger and slip_velocity > speed_trigger:
            if wheel.is_driven and self.accel > 0.4 and slip > 0.35:
                event_kind = "drive"
            elif self.brake > 0.35 and abs(long_v) > 0.5 and abs(slip) > 0.35:
                event_kind = "brake"
            elif abs(lat_v) > 0.8:
                event_kind = "slide"

        if wheel.is_grounded and event_kind is not None:
            contact = np.array([px, ground_h + 0.02, pz], dtype=float)
            norm_load = self.body.mass * 9.81 / 4.0
            load_scale = min(1.5, normal_f / (norm_load + 1e-6)) if norm_load > 0 else 1.0
            slip_excess = max(0.0, slip_strength - slip_trigger)
            norm_excess = slip_excess / (1.0 - slip_trigger + 1e-6)
            mark_intensity = float(
                np.clip(norm_excess * (0.6 + 0.4 * load_scale), 0.0, 1.0)
            )
            event = {
                "index": index,
                "position": contact,
                "right": np.array([sx, sy, sz]),
                "forward": np.array([hx, hy, hz]),
                "width": float(wheel.width),
                "intensity": mark_intensity,
                "kind": event_kind,
                "slip": float(slip),
                "lat_slip": float(alpha),
                "long_v": float(long_v),
                "load": float(normal_f),
                "mu": float(base_mu),
                "base_color": self._surface_mark_color(base_mu),
                "driven": wheel.is_driven,
                "surface_height": float(ground_h),
            }
            self.slip_events.append(event)

        return 1

    def _engine_brake_torque(self, rpm):
        curve = self.engine_brake_curve
        if not curve:
            return 0.0
        if rpm <= curve[0][0]:
            return curve[0][1]
        if rpm >= curve[-1][0]:
            return curve[-1][1]
        for (r0, t0), (r1, t1) in zip(curve[:-1], curve[1:]):
            if r0 <= rpm <= r1:
                ratio = (rpm - r0) / (r1 - r0)
                return t0 + ratio * (t1 - t0)
        return curve[-1][1]

    def _handle_collisions(self):
        for point in self.collision_points:
            pos = self.body.pos + self.body.rot.rotate(point)
            ground_h = self.terrain.get_height(pos[0], pos[2], y=pos[1] + 1.0)
            if pos[1] > ground_h:
                continue
            normal = self.terrain.get_normal(pos[0], pos[2])
            rel_pos = pos - self.body.pos
            vel = self.body.vel + _cross3(self.body.angvel, rel_pos)
            penetration = ground_h - pos[1]
            spring_f = 35000 * penetration
            damper_f = -3000 * vel[1]
            n_force = max(0, spring_f + damper_f)
            if n_force == 0:
                continue
            self.body.apply_force(normal * n_force, pos)
            contact_vel = vel - normal * np.dot(vel, normal)
            fric_dir = -contact_vel / (np.linalg.norm(contact_vel) + 0.01)
            fric_force = (
                fric_dir
                * n_force
                * 0.8
                * self.terrain.get_friction(pos[0], pos[2])
            )
            self.body.apply_force(fric_force, pos)

    def update(self, dt):
        self._apply_gravity_drag()
        self._update_powertrain()
        self.is_upside_down = self.body.rot.rotate3(0.0, 1.0, 0.0)[1] < -0.7
        g_front = -9.81 * self.body.mass * self.weight_distribution["front"] / 100 / 2
        g_rear = -9.81 * self.body.mass * self.weight_distribution["rear"] / 100 / 2
        load = self.body.force.tolist() + self.body.torque.tolist()
        grounded = 0
        self.slip_events = []
        bottomed = False
        for i, w in enumerate(self.wheels):
            grounded += self._update_wheel(i, w, dt, g_front, g_rear, load)
            bottomed = bottomed or w.bottomed
        self.body.force[:] = load[:3]
        self.body.torque[:] = load[3:]
        if self.is_upside_down or grounded < 2 or bottomed:
            self._handle_collisions()
        self.body.update(dt)
