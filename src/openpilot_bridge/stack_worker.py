"""The simulated car's hardware, as the whole of openpilot sees it.

This file runs under *openpilot's* Python (``~/apps/openpilot/.venv``) next
to a running openpilot (``system/manager``), and plays the parts of the car
and of the comma device that the simulator stands in for:

  cameras       the two road cameras, as full-size frames
  sensors       accelerometer, gyroscope, GPS
  the car       a 2020 Toyota Corolla on the CAN bus: wheel speeds, steering
                angle and torque, pedals, gear, cruise control state, and
                its radar's tracks
  the panda     the box between openpilot and the car's CAN bus

and reads back what openpilot sends to the car, off the CAN bus as the car
would: a steering torque (``STEERING_LKA``) and an acceleration
(``ACC_CONTROL``).  It is modelled on openpilot's own simulator bridge
(``tools/sim``), which fakes a Honda Civic whatever the simulated car is and
reads openpilot's intentions rather than its CAN messages.

    python stack_worker.py OPENPILOT_DIR SOCKET_PATH

The simulator sends ``{"state": ...}`` a hundred times a second and
``{"frames": ...}`` twenty times a second; every state is answered with what
openpilot is commanding.  See :mod:`src.openpilot_bridge.stack`.
"""

from __future__ import annotations

import sys
import threading
import time
import traceback
from multiprocessing.connection import Client

import numpy as np

CAR = "TOYOTA_COROLLA_TSS2"
W, H = 1928, 1208              # the comma device's camera frames
MS_TO_KPH = 3.6
# A flat stretch of world to hang the simulator's metres on.
BASE_LAT, BASE_LON, METRES_PER_DEG = 32.75308505188913, -117.2095393365393, 100000.0


def rgb_to_nv12(rgb: np.ndarray, scale: int, stride: int, y_height: int, size: int) -> bytes:
    """An RGB picture as a full-size NV12 camera frame, each pixel ``scale`` wide.

    The arithmetic is that of openpilot's ``tools/sim/lib/camerad.py``.
    """
    r, g, b = (rgb[:, :, k].astype(np.uint16) for k in range(3))
    y = ((((b * 13 + g * 65 + r * 33) + 64) >> 7) + 16).astype(np.uint8)

    def box(c):
        return ((c[0::2, 0::2] + c[0::2, 1::2] + c[1::2, 0::2] + c[1::2, 1::2] + 2) >> 2).astype(np.int32)

    rs, gs, bs = box(r), box(g), box(b)
    u = np.clip((bs * 56 - gs * 37 - rs * 19 + 0x8080) >> 8, 0, 255).astype(np.uint8)
    v = np.clip((rs * 56 - gs * 47 - bs * 9 + 0x8080) >> 8, 0, 255).astype(np.uint8)

    def grow(target, plane):
        for i in range(scale):
            for j in range(scale):
                target[i::scale, j::scale] = plane

    frame = np.zeros(size, dtype=np.uint8)
    planes = frame[:stride * (y_height + H // 2)].reshape(-1, stride)
    grow(planes[:H, :W], y)
    uv = planes[y_height:y_height + H // 2, :W].reshape(H // 2, W // 2, 2)
    grow(uv[:, :, 0], u)
    grow(uv[:, :, 1], v)
    return frame.tobytes()


class Hardware:
    """Everything the simulator stands in for, publishing to openpilot."""

    def __init__(self) -> None:
        import openpilot.cereal.messaging as messaging
        from msgq.visionipc import VisionIpcServer
        from opendbc.can.packer import CANPacker
        from opendbc.can.parser import CANParser
        from opendbc.car import Bus
        from opendbc.car.toyota.values import DBC
        from openpilot.cereal import log
        from openpilot.cereal.visionipc import VisionStreamType
        from openpilot.common.params import Params
        from openpilot.selfdrive.pandad.pandad_api_impl import can_capnp_to_list, can_list_to_can_capnp
        from openpilot.system.camerad.cameras.nv12_info import get_nv12_info

        self.messaging, self.log, self.streams = messaging, log, VisionStreamType
        self.to_capnp, self.from_capnp = can_list_to_can_capnp, can_capnp_to_list
        dbc = DBC[CAR][Bus.pt]
        self.packer = CANPacker(dbc)
        self.radar_packer = CANPacker(DBC[CAR][Bus.radar])
        self.radar_uids: dict = {}      # the object each radar track last held
        # What openpilot sends to the car.
        self.commands = CANParser(dbc, [("STEERING_LKA", 100), ("ACC_CONTROL", 33)], 0)
        self.sendcan = messaging.sub_sock("sendcan", conflate=False, timeout=0)
        self.pm = messaging.PubMaster(["can", "pandaStates", "accelerometer", "gyroscope", "gpsLocationExternal",
                                       "driverStateV2", "driverMonitoringState", "peripheralState",
                                       "narrowRoadCameraState", "wideRoadCameraState"])
        self.sm = messaging.SubMaster(["carParams", "selfdriveState", "carState", "carControl", "controlsState",
                                       "deviceState", "modelV2"])
        self.params = Params()
        self.obd_multiplexing = False

        self.stride, self.y_height, _, self.frame_size = get_nv12_info(W, H)
        self.vipc = VisionIpcServer("camerad")
        for stream in (VisionStreamType.VISION_STREAM_NARROW_ROAD, VisionStreamType.VISION_STREAM_WIDE_ROAD):
            self.vipc.create_buffers_with_sizes(stream, 5, W, H, self.frame_size, self.stride, self.stride * self.y_height)
        self.vipc.start_listener()
        self.frame_id = 0

        self.lock = threading.Lock()
        self.state: dict = {}
        self.ticks = 0
        self.torque_cmd = 0.0      # of +-1500, positive to the left
        self.steer_request = False
        self.accel_cmd = 0.0       # m/s^2
        self.cancel_request = False
        self.last_command_time = 0.0

    # -- the car ------------------------------------------------------------

    def can_messages(self, s: dict) -> list:
        make = self.packer.make_can_msg
        kph = s["speed"] * MS_TO_KPH
        wheel_deg = s["steering_wheel_deg"]
        whole = np.floor(wheel_deg / 1.5) * 1.5          # the sensor's coarse and fine parts
        engaged = bool(s["cruise_active"])
        set_kph = s["set_speed"] * MS_TO_KPH
        msgs = [
            # powertrain bus
            make("WHEEL_SPEEDS", 0, {f"WHEEL_SPEED_{w}": kph for w in ("FL", "FR", "RL", "RR")}),
            make("STEER_ANGLE_SENSOR", 0, {"STEER_ANGLE": whole, "STEER_FRACTION": wheel_deg - whole,
                                           "STEER_RATE": s["steering_wheel_rate_deg"]}),
            make("STEER_TORQUE_SENSOR", 0, {"STEER_TORQUE_EPS": s["eps_torque"], "STEER_TORQUE_DRIVER": s["driver_torque"],
                                            "STEER_ANGLE": 0, "STEER_OVERRIDE": int(abs(s["driver_torque"]) > 100)}),
            make("EPS_STATUS", 0, {"LKA_STATE": 5 if s["steer_active"] else 1, "TYPE": 1}),
            make("PCM_CRUISE", 0, {"GAS_RELEASED": int(not s["gas_pressed"]), "CRUISE_ACTIVE": int(engaged),
                                   "CRUISE_STATE": (7 if s["speed"] < 0.05 else 8) if engaged else 0,
                                   "ACCEL_NET": s["long_accel"]}),
            make("PCM_CRUISE_2", 0, {"MAIN_ON": int(s["cruise_main"]), "SET_SPEED": set_kph if engaged else 0,
                                     "BRAKE_PRESSED": int(s["brake_pressed"]), "PCM_FOLLOW_DISTANCE": 2,
                                     "LOW_SPEED_LOCKOUT": 0}),
            make("PCM_CRUISE_SM", 0, {"MAIN_ON": int(s["cruise_main"]), "UI_SET_SPEED": set_kph / 1.609344 if engaged else 0}),
            make("BRAKE_MODULE", 0, {"BRAKE_PRESSED": int(s["brake_pressed"])}),
            make("GEAR_PACKET", 0, {"GEAR": 0, "DRIVE_ENGAGED": 1}),          # in D
            make("BODY_CONTROL_STATE", 0, {}),                                # doors shut, belt on
            make("BODY_CONTROL_STATE_2", 0, {"UNITS": 2, "UI_SPEED": kph / 1.609344}),   # mph
            make("ESP_CONTROL", 0, {}),
            make("LIGHT_STALK", 0, {}),
            make("BLINKERS_STATE", 0, {"TURN_SIGNALS": {"left": 1, "right": 2}.get(s["blinker"], 3)}),
            make("VSC1S07", 0, {}),
            # camera bus: the car's own camera, which openpilot takes the place of
            make("ACC_CONTROL", 2, {"ACC_TYPE": 1}),
            make("PCS_HUD", 2, {}),
            make("PRE_COLLISION", 2, {}),
            make("LKAS_HUD", 2, {}),
        ]
        if self.ticks % 10 == 0:
            # The blind-spot monitor.  Seen from the start, it is in the car's
            # fingerprint, and openpilot then reads it (and will not change
            # lanes into someone beside).
            left_adj, left_app, right_adj, right_app = s.get("blindspot", (False,) * 4)
            msgs.append(make("BSM", 0, {"L_ADJACENT": int(left_adj), "L_APPROACHING": int(left_app),
                                        "R_ADJACENT": int(right_adj), "R_APPROACHING": int(right_app),
                                        "ADJACENT_ENABLED": 1, "APPROACHING_ENABLED": 1}))
        return msgs + self.radar_messages(s)

    def radar_messages(self, s: dict) -> list:
        """The Corolla's radar, on its own bus: 16 tracks 20 times a second.

        ``s["radar_tracks"]`` holds what the simulator's radar sees ahead, as
        ``(uid, long_dist, lat_dist, rel_speed)`` for each track, with a uid of 0
        for an empty one.
        """
        make = self.radar_packer.make_can_msg
        msgs = []
        if self.ticks % 5 == 0:
            seen = list(s.get("radar_tracks", ()))[:16]
            counter = self.ticks // 5 % 256
            for track in range(16):
                uid, dist, lat, speed = seen[track] if track < len(seen) else (0, 300.0, 0.0, 0.0)
                valid = int(uid != 0 and dist < 250.0)
                # A slot that now holds a different object starts a new track.
                new = int(valid and self.radar_uids.get(track) != uid)
                self.radar_uids[track] = uid
                msgs.append(make(0x180 + track, 1, {
                    "LONG_DIST": float(np.clip(dist, 0.0, 300.0)), "LAT_DIST": float(np.clip(lat, -50.0, 50.0)),
                    "REL_SPEED": float(np.clip(speed, -100.0, 100.0)), "NEW_TRACK": new, "VALID": valid,
                    "COUNTER": counter}))
                msgs.append(make(0x190 + track, 1, {"REL_ACCEL": 0, "SCORE": 100 * valid, "COUNTER": counter}))
        if self.ticks % 10 == 0:
            msgs.append(make("STATUS_MSG", 1, {"RADAR_STATUS": 1, "RADAR_PRE_FAULT": 0}))
        return msgs

    def read_commands(self) -> None:
        """What openpilot put on the bus for the car since last time."""
        raw = self.messaging.drain_sock_raw(self.sendcan)
        if not raw:
            return
        packets = [(nanos, [m for m in msgs if m[2] == 0]) for nanos, msgs in self.from_capnp(raw, "sendcan")]
        updated = self.commands.update(packets, sendcan=True)
        steer, accel = self.commands.vl["STEERING_LKA"], self.commands.vl["ACC_CONTROL"]
        with self.lock:
            self.torque_cmd = float(steer["STEER_TORQUE_CMD"])
            self.steer_request = bool(steer["STEER_REQUEST"])
            self.accel_cmd = float(accel["ACCEL_CMD"])
            self.cancel_request = bool(accel["CANCEL_REQ"])
            if updated:
                self.last_command_time = time.monotonic()

    def panda_state(self, s: dict) -> None:
        if self.params.get_bool("ObdMultiplexingEnabled") != self.obd_multiplexing:
            self.obd_multiplexing = not self.obd_multiplexing
            self.params.put_bool("ObdMultiplexingChanged", True, block=True)
        car = self.sm["carParams"]
        dat = self.messaging.new_message("pandaStates", 1)
        dat.valid = True
        dat.pandaStates[0] = {
            "ignitionLine": True, "pandaType": "blackPanda", "controlsAllowed": bool(s["cruise_active"]),
            "safetyModel": "toyota", "alternativeExperience": car.alternativeExperience,
            # The car tells the panda how to check it; pass that on.
            "safetyParam": car.safetyConfigs[0].safetyParam if len(car.safetyConfigs) else 73,
        }
        self.pm.send("pandaStates", dat)

    # -- the device ---------------------------------------------------------

    def sensors(self, s: dict) -> None:
        # The device's sensor chips sit turned in its case: openpilot's
        # locationd reads (x, y, z) of the car from (-z, -y, -x) of the chip.
        for name, field, key in (("accelerometer", "acceleration", "accelerometer"),
                                 ("gyroscope", "gyroUncalibrated", "gyroscope")):
            x, y, z = s[key]
            dat = self.messaging.new_message(name, valid=True)
            reading = getattr(dat, name)
            reading.timestamp = dat.logMonoTime
            getattr(reading, "init")(field)
            getattr(reading, field).v = [-z, -y, -x]
            self.pm.send(name, dat)

    def gps(self, s: dict) -> None:
        north, east = s["position_ne"]
        bearing = np.radians(s["bearing_deg"])
        dat = self.messaging.new_message("gpsLocationExternal", valid=True)
        dat.gpsLocationExternal = {
            "unixTimestampMillis": int(time.time() * 1000), "flags": 1, "horizontalAccuracy": 1.0,
            "verticalAccuracy": 1.0, "speedAccuracy": 0.1, "bearingAccuracyDeg": 0.1,
            "vNED": [float(s["speed"] * np.cos(bearing)), float(s["speed"] * np.sin(bearing)), 0.0],
            "bearingDeg": float(s["bearing_deg"]),
            "latitude": BASE_LAT + north / METRES_PER_DEG, "longitude": BASE_LON + east / METRES_PER_DEG,
            "altitude": float(s["altitude"]), "speed": float(s["speed"]),
            "source": self.log.GpsLocationData.SensorSource.ublox,
        }
        self.pm.send("gpsLocationExternal", dat)

    def slow_states(self) -> None:
        dat = self.messaging.new_message("driverStateV2")
        dat.driverStateV2.leftDriverData.faceOrientation = [0.0, 0.0, 0.0]
        dat.driverStateV2.leftDriverData.faceProb = 1.0
        dat.driverStateV2.rightDriverData.faceOrientation = [0.0, 0.0, 0.0]
        dat.driverStateV2.rightDriverData.faceProb = 1.0
        self.pm.send("driverStateV2", dat)
        dat = self.messaging.new_message("driverMonitoringState", valid=True)
        monitoring = dat.driverMonitoringState
        monitoring.alertLevel = self.log.DriverMonitoringState.AlertLevel.none
        monitoring.activePolicy = self.log.DriverMonitoringState.MonitoringPolicy.vision
        monitoring.visionPolicyState.faceDetected = True
        monitoring.visionPolicyState.isDistracted = False
        monitoring.visionPolicyState.awarenessPercent = 100
        self.pm.send("driverMonitoringState", dat)
        dat = self.messaging.new_message("peripheralState")
        dat.valid = True
        dat.peripheralState = {"pandaType": self.log.PandaState.PandaType.blackPanda, "voltage": 12000,
                               "current": 5678, "fanSpeedRpm": 1000}
        self.pm.send("peripheralState", dat)

    def camera_frames(self, road: np.ndarray, wide: np.ndarray) -> None:
        frames = []
        for image in (road, wide):
            scale = W // image.shape[1]
            if image.shape[:2] != (H // scale, W // scale):
                raise ValueError(f"camera picture {image.shape} is not {W}x{H} divided by a whole number")
            frames.append(rgb_to_nv12(image, scale, self.stride, self.y_height, self.frame_size))
        # Both cameras took their picture at the same instant.
        now = self.messaging.new_message("narrowRoadCameraState").logMonoTime
        for frame, stream, name in zip(frames, (self.streams.VISION_STREAM_NARROW_ROAD, self.streams.VISION_STREAM_WIDE_ROAD),
                                       ("narrowRoadCameraState", "wideRoadCameraState")):
            self.vipc.send(stream, frame, self.frame_id, now, now)
            dat = self.messaging.new_message(name, valid=True)
            setattr(dat, name, {"frameId": self.frame_id, "transform": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]})
            self.pm.send(name, dat)
        self.frame_id += 1

    # -- running ------------------------------------------------------------

    def tick(self) -> None:
        """A hundredth of a second of car and device."""
        with self.lock:
            s = dict(self.state)
        self.sm.update(0)
        self.read_commands()
        if not s:
            return
        self.pm.send("can", self.to_capnp(self.can_messages(s)))
        self.sensors(s)
        if self.ticks % 10 == 0:
            self.gps(s)
            self.slow_states()
        if self.ticks % 50 == 0:
            self.panda_state(s)
        self.ticks += 1

    def status(self) -> dict:
        """What openpilot is asking of the car and saying to the driver."""
        sm = self.sm
        selfdrive = sm["selfdriveState"]
        with self.lock:
            fresh = time.monotonic() - self.last_command_time < 0.5
            reply = {
                "torque_cmd": self.torque_cmd if fresh else 0.0, "steer_request": self.steer_request and fresh,
                "accel_cmd": self.accel_cmd if fresh else 0.0, "cancel_request": self.cancel_request and fresh,
            }
        reply.update({
            "alive": bool(sm.alive["selfdriveState"]),
            "enabled": bool(selfdrive.enabled), "active": bool(selfdrive.active),
            "engageable": bool(selfdrive.engageable),
            "alert": f"{selfdrive.alertText1} {selfdrive.alertText2}".strip(),
            "car": str(sm["carParams"].carFingerprint) if sm.seen["carParams"] else "",
            "op_speed": float(sm["carState"].vEgo), "op_steering_deg": float(sm["carState"].steeringAngleDeg),
            "can_valid": bool(sm["carState"].canValid),
            "desired_curvature": float(sm["controlsState"].desiredCurvature),
            "started": bool(sm["deviceState"].started),
            "model_frames": int(sm.recv_frame["modelV2"]),
        })
        return reply


def loop(function, hz: float, stop: threading.Event) -> None:
    period, due = 1.0 / hz, time.monotonic()
    while not stop.is_set():
        try:
            function()
        except Exception:      # say so and carry on: the car must keep talking
            traceback.print_exc()
        due += period
        delay = due - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        else:
            due = time.monotonic()


def main() -> None:
    openpilot_dir, address = sys.argv[1], sys.argv[2]
    sys.path.insert(0, openpilot_dir)
    connection = Client(address, family="AF_UNIX")
    hardware = Hardware()
    stop = threading.Event()
    frames: list = []
    have_frames = threading.Event()

    def camera() -> None:
        while not stop.is_set():
            if have_frames.wait(0.1):
                have_frames.clear()
                hardware.camera_frames(*frames[-1])
                del frames[:-1]

    threads = [threading.Thread(target=loop, args=(hardware.tick, 100.0, stop), daemon=True),
               threading.Thread(target=camera, daemon=True)]
    for thread in threads:
        thread.start()
    connection.send({"ready": True})
    try:
        while True:
            message = connection.recv()
            if message is None:
                break
            if "frames" in message:
                frames.append(message["frames"])
                have_frames.set()
            if "state" in message:
                with hardware.lock:
                    hardware.state = message["state"]
                connection.send(hardware.status())
    except EOFError:
        pass
    finally:
        stop.set()


if __name__ == "__main__":
    main()
