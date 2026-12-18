"""Compare both plan horizons on identical images while the expert drives."""
import numpy as np

from src.controllers.pid import PIDDriveController
from src.sim.device import Device
from . import pid_plan
from .pid_trial import OUT, world
from .sim import Views, _drive, run_many

AHEAD = (10, 20, 30, 60)


def compare(seed):
    import onnxruntime as ort

    env = world(seed, "country")
    views = Views(Device(env))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    sessions = [ort.InferenceSession(str(OUT / f"{name}.onnx"), opts, providers=["CPUExecutionProvider"])
                for name in ("planner", "distance")]
    memories = [np.zeros((1, 256), dtype="f") for _ in sessions]
    rows = []

    class Teacher(PIDDriveController):
        def step(self, telemetry, manual):
            road, wide = views()
            state = telemetry.state
            inputs = dict(road=road[None], wide=wide[None], scalars=pid_plan.sensors(state)[None])
            planner = env._planner
            s = planner._last_projection[0]
            guide = planner.driving_line_points(s, s + max(AHEAD) + 1)
            xy = np.asarray(guide)[:, :2] - np.asarray(state.position)[[0, 2]]
            right = xy @ [np.cos(state.yaw), -np.sin(state.yaw)]
            ref = np.interp(AHEAD, np.arange(len(right)), right, right=np.nan)
            row = [ref]
            for i, session in enumerate(sessions):
                out, memories[i] = session.run(None, dict(inputs, memory=memories[i]))
                plan = pid_plan.decode(state, out[0], distance_plan=bool(i))
                line = pid_plan.path(plan, out[0] if i else None)
                stations = pid_plan.METRES if i else plan.future.distance
                row.append(np.interp(AHEAD, stations, line[:, 1], right=np.nan))
            rows.append(row)
            return super().step(telemetry, manual)

    env.attach_controller(Teacher())
    env._controller.enable()
    _drive(env, 40, lambda: None)
    return np.asarray(rows)


if __name__ == "__main__":
    rows = np.concatenate(run_many(compare, [(s,) for s in (101, 102, 103)], 3))
    np.save(OUT / "matched.npy", rows)
    ref, old, new = rows.transpose(1, 0, 2)
    for i, metres in enumerate(AHEAD):
        valid = np.isfinite(ref[:, i])
        overlap = valid & np.isfinite(old[:, i])
        print(metres, "m", valid.sum(), "frames, straight/new MAE",
              np.mean(abs(ref[valid, i])), np.mean(abs(new[valid, i] - ref[valid, i])))
        if overlap.any():
            print("matched", overlap.sum(), "old/new MAE",
                  *(np.mean(abs(p[overlap, i] - ref[overlap, i])) for p in (old, new)))
