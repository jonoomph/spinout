"""openpilot's driving model, served to the simulator over a socket.

This file runs under *openpilot's* Python (``~/apps/openpilot/.venv``), not
the simulator's, so it imports nothing from Spinout.  It is started by
:class:`src.openpilot_bridge.model.OpenpilotModel`:

    python worker.py OPENPILOT_DIR SOCKET_PATH

Each request carries one picture from each camera and the car's speed; each
reply carries what the model saw (lane lines, road edges, its planned path)
and what it wants the car to do (curvature and acceleration).

What comes from openpilot itself: the model file, the layout of its outputs
(``Parser``, ``ModelConstants``, ``Plan``), the camera-to-model warp
(``get_warp_matrix``) and the colour conversion constants of its simulator
bridge.  The model is run with onnxruntime on the CPU rather than tinygrad,
which keeps the install to two packages.
"""

from __future__ import annotations

import base64
import pickle
import sys
import time
from multiprocessing.connection import Client

import numpy as np

MODEL_FILE = "openpilot/selfdrive/modeld/models/driving_supercombo.onnx"
DT_MDL = 0.05                  # the model runs 20 times a second
LONG_SMOOTH_SECONDS = 0.3      # as in openpilot's modeld.py
MIN_LAT_CONTROL_SPEED = 0.3


def rgb_to_yuv6(rgb: np.ndarray) -> np.ndarray:
    """A (256, 512, 3) RGB picture as the model's six half-size planes.

    Same integer BT.601 arithmetic as openpilot's ``tools/sim/lib/camerad.py``;
    the planes are ordered as ``frames_to_tensor`` in tinygrad's
    ``compile_warp.py``: four interleaved samplings of Y, then U, then V.
    """
    r, g, b = (rgb[:, :, k].astype(np.int32) for k in range(3))
    y = np.clip((((b * 13 + g * 65 + r * 33) + 64) >> 7) + 16, 0, 255).astype(np.uint8)

    def box(c):
        return (c[0::2, 0::2] + c[0::2, 1::2] + c[1::2, 0::2] + c[1::2, 1::2] + 2) >> 2

    rs, gs, bs = box(r), box(g), box(b)
    u = np.clip((bs * 56 - gs * 37 - rs * 19 + 0x8080) >> 8, 0, 255).astype(np.uint8)
    v = np.clip((rs * 56 - gs * 47 - bs * 9 + 0x8080) >> 8, 0, 255).astype(np.uint8)
    return np.stack([y[0::2, 0::2], y[1::2, 0::2], y[0::2, 1::2], y[1::2, 1::2], u, v])


class Warp:
    """Nearest-pixel warp of a camera picture into the model's view."""

    def __init__(self, matrix: np.ndarray, source_shape, size=(512, 256)) -> None:
        width, height = size
        h_src, w_src = source_shape[:2]
        x, y = np.meshgrid(np.arange(width), np.arange(height))
        sx = matrix[0, 0] * x + matrix[0, 1] * y + matrix[0, 2]
        sy = matrix[1, 0] * x + matrix[1, 1] * y + matrix[1, 2]
        sw = matrix[2, 0] * x + matrix[2, 1] * y + matrix[2, 2]
        self.cols = np.clip(np.round(sx / sw), 0, w_src - 1).astype(np.intp)
        self.rows = np.clip(np.round(sy / sw), 0, h_src - 1).astype(np.intp)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        return image[self.rows, self.cols]


class Model:
    def __init__(self, openpilot_dir: str, threads: int = 4) -> None:
        sys.path.insert(0, openpilot_dir)
        import onnxruntime as ort
        from openpilot.common.transformations.model import get_warp_matrix
        from openpilot.selfdrive.modeld.constants import ModelConstants, Plan
        from openpilot.selfdrive.modeld.parse_model_outputs import Parser

        self.get_warp_matrix, self.constants, self.plan = get_warp_matrix, ModelConstants, Plan
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(f"{openpilot_dir}/{MODEL_FILE}", options, providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        self.slices = pickle.loads(base64.b64decode(meta["output_slices"]))
        self.inputs = {i.name: (tuple(i.shape), np.uint8 if "uint8" in i.type else np.float32)
                       for i in self.session.get_inputs()}
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.parser = Parser()
        self.warps: dict = {}
        self.reset()

    def reset(self) -> None:
        # The model carries its own memory of recent frames from call to call.
        self.state = {name: np.zeros(shape, dtype) for name, (shape, dtype) in self.inputs.items()
                      if name.startswith("state_")}
        self.prev_desire = np.zeros(self.constants.DESIRE_LEN, np.float32)
        self.prev_curvature = 0.0
        self.prev_accel = 0.0

    def view(self, image: np.ndarray, intrinsics: np.ndarray, wide: bool) -> np.ndarray:
        key = (wide, image.shape, intrinsics.tobytes())
        if key not in self.warps:
            # The device is mounted level and straight: no calibration angles.
            self.warps[key] = Warp(self.get_warp_matrix(np.zeros(3), intrinsics, wide), image.shape)
        return self.warps[key](image)

    def run(self, request: dict) -> dict:
        if request.get("reset"):
            self.reset()
        v_ego = max(float(request["v_ego"]), 0.0)
        road = self.view(request["road_image"], request["road_intrinsics"], False)
        wide = self.view(request["wide_image"], request["wide_intrinsics"], True)

        # A desire (turn, lane change) is given as a one-frame pulse.
        desire = np.zeros(self.constants.DESIRE_LEN, np.float32)
        wanted = int(request.get("desire", 0))
        if 0 < wanted < len(desire):
            desire[wanted] = 1.0
        pulse = np.where(desire - self.prev_desire > 0.99, desire, 0.0).astype(np.float32)
        self.prev_desire = desire

        lat_action_t = float(request.get("lat_delay", 0.2)) + DT_MDL + DT_MDL / 2
        long_action_t = float(request.get("long_delay", 0.15)) + LONG_SMOOTH_SECONDS + DT_MDL + DT_MDL / 2
        feed = dict(self.state)
        feed["new_img"] = np.stack([rgb_to_yuv6(road), rgb_to_yuv6(wide)])
        feed["desire"] = pulse
        feed["traffic_convention"] = np.array([[1.0, 0.0]], np.float32)   # drive on the right
        feed["action_t"] = np.array([[lat_action_t, long_action_t]], np.float32)

        started = time.perf_counter()
        result = dict(zip(self.output_names, self.session.run(None, feed)))
        elapsed = time.perf_counter() - started
        for name in self.state:
            self.state[name] = result[f"next_{name}"]
        raw = result["outputs"][0]
        out = self.parser.parse_outputs({k: raw[np.newaxis, s].copy() for k, s in self.slices.items()})

        # As get_action_from_model in openpilot's modeld.py (which cannot be
        # imported without the message-passing stack).
        accel = float(out["action"][0, 1])
        curvature = float(out["action"][0, 0]) / max(2.5, v_ego) ** 2
        should_stop = v_ego < 0.3 and accel < 0.1
        alpha = 1.0 - np.exp(-DT_MDL / LONG_SMOOTH_SECONDS)
        accel = alpha * accel + (1.0 - alpha) * self.prev_accel
        if v_ego <= MIN_LAT_CONTROL_SPEED:
            curvature = self.prev_curvature
        self.prev_accel, self.prev_curvature = accel, curvature

        plan = out["plan"][0]
        reply = {
            "curvature": curvature,            # 1/m, positive to the RIGHT (openpilot's sign)
            "accel": accel,                    # m/s^2
            "should_stop": bool(should_stop),
            "position": plan[:, self.plan.POSITION],
            "position_std": out["plan_stds"][0][:, self.plan.POSITION],
            "velocity": plan[:, self.plan.VELOCITY],
            "lane_lines": out["lane_lines"][0],
            "lane_line_probs": out["lane_lines_prob"][0, 1::2],
            "lane_line_stds": out["lane_lines_stds"][0, :, 0, 0],
            "road_edges": out["road_edges"][0],
            "road_edge_stds": out["road_edges_stds"][0, :, 0, 0],
            "desire_state": out["desire_state"][0].reshape(-1),
            "lead_prob": out["lead_prob"][0],
            "engaged_prob": float(out["meta"][0, 0]),
            "model_seconds": elapsed,
        }
        if request.get("views"):
            reply["road_view"], reply["wide_view"] = road, wide
        return reply


def main() -> None:
    openpilot_dir, address = sys.argv[1], sys.argv[2]
    connection = Client(address, family="AF_UNIX")
    model = Model(openpilot_dir)
    connection.send({"ready": True})
    while True:
        try:
            request = connection.recv()
        except EOFError:
            return
        if request is None:
            return
        try:
            connection.send(model.run(request))
        except Exception as error:   # report, don't die silently
            connection.send({"error": repr(error)})


if __name__ == "__main__":
    main()
