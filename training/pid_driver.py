"""Track the image planner with SpinOut's existing steering and pedal controllers."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np

from src.controllers.longitudinal import SpeedController
from src.controllers.pid import PIDSteeringController
from src.sim.control_api import DriverCommand
from src.sim.device import Device
from . import pid_plan
from .preview import Preview
from .sim import FPS, Views


class PlanPreview(Preview):
    modes = ("Blue model / dashed green planner", "Model only")

    def guide(self, origin, axes, reference):
        return reference  # already in world coordinates

    def label(self):
        return "Lane following · no navigation"


class LanePreview(PlanPreview):
    modes = (*PlanPreview.modes, "Blue PID path / white predicted lane edges")

    def label(self):
        if self.sample is None or not hasattr(self.sample[0], "objects"):
            return super().label()
        values = self.sample[0].objects
        control = ("No control", "Stop sign", "Red light", "Yellow light", "Green light")[int(values[0])]
        line = f" · Line {values[4]:.0f} m" if values[4] >= 0 else ""
        return f"Prediction · {control}{line}"

    def boundaries(self, frame, plan):
        # The lane predictions share arc-length stations with the fitted PID path.
        forward = np.interp(pid_plan.LANE_METRES, pid_plan.METRES, plan[:, 0])
        for edge in frame.lanes[1:]:
            yield np.column_stack((forward, edge))


class Tracker(PIDSteeringController):
    """Hold each 10 Hz plan while both controllers track it at 60 Hz."""

    def __init__(self):
        super().__init__(control_rate_hz=60.)
        self.preview_rate_hz = FPS
        self.speed = SpeedController()

    def reset_controls(self):
        super().reset()
        self.speed.reset()

    def reset(self):
        self.reset_controls()
        self.current = None
        self.next_capture = 0.

    def follow(self, state, manual):
        if self.current is None:
            return DriverCommand()
        self.current.state = state
        steer = super().step(self.current, manual).steer
        throttle, brake = self.speed.step(self.current, self._env.car, self.dt)
        return DriverCommand(steer, throttle, brake)


class LaneDriver(Tracker):
    def __init__(self, checkpoint, interactive=False):
        import onnxruntime as ort

        super().__init__()
        self.name = "Lane planner + PID"
        options = ort.SessionOptions()
        options.intra_op_num_threads = 6 if interactive else 2
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(checkpoint), options, providers=["CPUExecutionProvider"])
        self.output = self.session.get_outputs()[0].name
        if self.output not in ("distance_plan", "pid_plan"):
            raise ValueError("Expected a lane planner checkpoint")
        if self.output == "distance_plan":
            self.name = "60 m lane planner + PID"
        preview = LanePreview if any(x.name == "lanes" for x in self.session.get_outputs()) else PlanPreview
        self.objects = any(x.name == "objects" for x in self.session.get_outputs())
        self.preview = preview() if interactive else None
        self.worker = None
        self.pending = None

    def on_attach(self):
        self.device = Device(self._env)
        self.views = Views(self.device, full_road=self.objects)
        if self.preview is not None:
            self.worker = ThreadPoolExecutor(max_workers=1)

    def on_detach(self):
        if self.worker is not None:
            self.worker.shutdown(wait=False, cancel_futures=True)
            self.worker = None

    def reset(self):
        super().reset()
        width = next(x.shape[1] for x in self.session.get_inputs() if x.name == "memory")
        self.memory = np.zeros((1, width), dtype='f')
        if self.pending is not None:
            self.pending.cancel()
            self.pending = None
        if self.preview is not None:
            self.preview.clear()

    def accept(self, outputs):
        plan, self.memory = outputs[:2]
        spatial = self.output == "distance_plan"
        self.current = pid_plan.decode(self.captured, plan[0], distance_plan=spatial)
        if self.preview is not None:
            if isinstance(self.preview, LanePreview):
                self.pose.lanes = outputs[2].reshape(3, len(pid_plan.LANE_METRES))
            if self.objects:
                self.pose.objects = outputs[3][0]
            line = pid_plan.path(self.current, plan[0] if spatial else None)
            self.preview.update(self.pose, line, self.reference)

    def resume_from_override(self):
        # The actuators were under manual control. Perception never stopped.
        self.reset_controls()

    def observe_override(self, state):
        self.observe(state)

    def step(self, telemetry, manual):
        if not self.enabled:
            return manual
        self.observe(telemetry.state)
        return self.follow(telemetry.state, manual)

    def observe(self, state):
        if self.pending is not None and self.pending.done():
            self.accept(self.pending.result())
            self.pending = None
        if self.pending is None and self._env.time + 1e-9 >= self.next_capture:
            self.captured = state
            road, wide = self.views()
            inputs = dict(road=road[None], wide=wide[None], memory=self.memory,
                          scalars=pid_plan.sensors(self.captured)[None])
            names = [self.output, "next_memory"]
            if isinstance(self.preview, LanePreview):
                names.append("lanes")
                if self.objects:
                    names.append("objects")
            if self.worker is None:
                self.accept(self.session.run(names, inputs))
            else:
                self.pending = self.worker.submit(self.session.run, names, inputs)
                # Display only. Capture the reference at the same instant as the images.
                _, forward, right, up = self.device.pose()
                self.pose = SimpleNamespace(position=np.array(self.captured.position),
                                            axes=np.stack([forward, right, up]))
                planner = self._env._planner
                self.reference = np.empty((0, 2))
                if planner._last_projection is not None:
                    start = planner._last_projection[0]
                    points = planner.driving_line_points(start, start + pid_plan.METRES[-1])
                    self.reference = np.asarray(points).reshape(-1, 5)[:, :2]
            self.next_capture = self._env.time + 1 / FPS
