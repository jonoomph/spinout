"""openpilot's model process, with the network run by onnxruntime.

Runs under openpilot's Python in place of the ``modeld`` its manager would
start.  Everything is openpilot's own ``modeld``: reading the camera frames,
warping them to the model's view, the desire and action inputs, parsing the
outputs and publishing ``modelV2`` and ``cameraOdometry``.  The one change is
the engine that evaluates the network.  On a PC openpilot uses tinygrad's
single-threaded CPU backend, which takes several tenths of a second a frame
where the model must run twenty times a second; onnxruntime runs the same
``driving_supercombo.onnx`` on several cores in a few hundredths.

With ``SPINOUT_TURN_ON_SIGNAL=1`` there is one addition.  openpilot as it
stands uses the turn signal only to change lanes, above 20 mph; its model also
understands "turn left" and "turn right", which nothing in openpilot asks of
it any more.  With the flag, a turn signal below 20 mph asks the model for
that turn, so that it can take a junction.

    python stack_modeld.py <openpilot dir>
"""

from __future__ import annotations

import os
import sys

import numpy as np

THREADS = int(os.environ.get("SPINOUT_MODEL_THREADS", "4"))


def main(openpilot_dir: str) -> None:
    sys.path.insert(0, openpilot_dir)
    import onnxruntime as ort
    from openpilot.selfdrive.modeld import modeld
    from openpilot.selfdrive.modeld.helpers import MODELS_DIR

    class OnnxModelState(modeld.ModelState):
        def __init__(self, cam_w: int, cam_h: int, chestnut: bool) -> None:
            super().__init__(cam_w, cam_h, chestnut)
            options = ort.SessionOptions()
            options.intra_op_num_threads = THREADS
            self.session = ort.InferenceSession(str(MODELS_DIR / "driving_supercombo.onnx"), options,
                                                providers=["CPUExecutionProvider"])
            self.types = {i.name: np.dtype(self.input_shapes[i.name][1]) for i in self.session.get_inputs()}
            self.names = [o.name for o in self.session.get_outputs()]
            # What the network remembers from one frame to the next.
            self.memory = {name: np.zeros(self.input_shapes[name][0], dtype=self.types[name]) for name in self.state_pairs}

        def run(self, bufs, transforms, inputs, after_enqueue=None):
            for i, key in enumerate(self.vision_input_names):
                np.copyto(self.frames[i], np.frombuffer(bufs[key].data, dtype=np.uint8, count=self.frame_copy_size))
                self.npy["tfm"][i] = transforms[key]
            inputs["desire_pulse"][0] = 0
            self.npy["desire"][:] = np.where(inputs["desire_pulse"] - self.prev_desire > .99, inputs["desire_pulse"], 0)
            self.prev_desire[:] = inputs["desire_pulse"]
            self.npy["traffic_convention"][:] = inputs["traffic_convention"]
            self.npy["action_t"][:] = inputs["action_t"]

            self.copy_inputs()
            feed = {"new_img": self.run_warp(**self.warp_inputs).numpy()}
            feed.update({name: self.npy[name] for name in self.types if name in self.npy})
            feed.update(self.memory)
            results = dict(zip(self.names, self.session.run(None, {k: v.astype(self.types[k], copy=False) for k, v in feed.items()})))
            if after_enqueue is not None:
                after_enqueue()
            for name, next_name in self.state_pairs.items():
                self.memory[name] = results[next_name]
            output = results["outputs"][0].astype(np.float32)
            return self.parser.parse_outputs(self.slice_outputs(output, self.output_slices))

        def warmup(self) -> None:
            super().warmup()
            for memory in self.memory.values():
                memory[:] = 0

    modeld.ModelState = OnnxModelState

    if os.environ.get("SPINOUT_TURN_ON_SIGNAL") == "1":
        from openpilot.cereal import log
        from openpilot.selfdrive.controls.lib import desire_helper

        class TurningDesireHelper(desire_helper.DesireHelper):
            def update(self, carstate, lateral_active, lane_change_prob):
                super().update(carstate, lateral_active, lane_change_prob)
                slow = carstate.vEgo < desire_helper.LANE_CHANGE_SPEED_MIN
                if lateral_active and slow and carstate.leftBlinker != carstate.rightBlinker:
                    self.desire = log.Desire.turnLeft if carstate.leftBlinker else log.Desire.turnRight

        modeld.DesireHelper = TurningDesireHelper

    modeld.main()


if __name__ == "__main__":
    main(sys.argv[1])
